import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiTBlock(nn.Module):
    """带 AdaLN 语义调制 + Qwen Cross-Attention 的 DiT 基础块"""
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj1 = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.q_cross = nn.Linear(dim, dim)
        self.kv_cross = nn.Linear(dim, dim * 2)
        self.proj2 = nn.Linear(dim, dim)

        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def _reshape_heads(self, x: torch.Tensor):
        B, N, D = x.shape
        return x.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, c_pool: torch.Tensor, c_tok: torch.Tensor, c_mask: torch.Tensor):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c_pool).chunk(6, dim=-1)

        h = self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q, k, v = self._reshape_heads(q), self._reshape_heads(k), self._reshape_heads(v)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view_as(x)
        x = x + gate_msa.unsqueeze(1) * self.proj1(attn)

        h = self.norm2(x)
        q = self._reshape_heads(self.q_cross(h))
        k, v = self.kv_cross(c_tok).chunk(2, dim=-1)
        k, v = self._reshape_heads(k), self._reshape_heads(v)
        safe_mask = c_mask.clone()
        safe_mask[:, 0] = True
        attn_mask = safe_mask[:, None, None, :]
        c_attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        c_attn = c_attn.transpose(1, 2).contiguous().view_as(x)
        x = x + self.proj2(c_attn)

        h = self.norm3(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x


class PixelDriftingDiT(nn.Module):
    """patch_size=4 + Nearest 卷积上采样头（无竖纹、无黑边）"""
    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 4,
        text_dim: int = 1024,
        dim: int = 384,
        depth: int = 8,
        num_heads: int = 6,
        use_noise_cond: bool = False,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.dim = dim
        self.grid = img_size // patch_size
        self.use_noise_cond = use_noise_cond
        num_patches = self.grid * self.grid

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, dim) * 0.02)

        self.text_tok_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, dim))
        self.text_pool_proj = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        self.blocks = nn.ModuleList([DiTBlock(dim, num_heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, eps=1e-6)

        if use_noise_cond:
            # 论文式 random style embeddings + 粗噪声 embedding 注入所有 block 的 AdaLN 条件
            self.style_codebook = nn.Embedding(64, dim)
            self.style_proj = nn.Linear(dim, dim)
            self.noise_proj = nn.Sequential(
                nn.Linear(192, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )
            for proj in (self.style_proj, self.noise_proj):
                for m in proj.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, std=0.02)
                        nn.init.zeros_(m.bias)

        self.decoder = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(dim, dim // 2, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(dim // 2, dim // 4, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(dim // 4, 3, kernel_size=3, padding=1, padding_mode="replicate"),
        )

    def forward(self, z: torch.Tensor, text_tokens: torch.Tensor, text_mask: torch.Tensor, text_pooled: torch.Tensor):
        B = z.shape[0]
        x = self.patch_embed(z).flatten(2).transpose(1, 2) + self.pos_embed
        c_tok = self.text_tok_proj(text_tokens)
        c_pool = self.text_pool_proj(text_pooled)

        if self.use_noise_cond:
            coarse = F.avg_pool2d(z.float(), kernel_size=16, stride=16).flatten(1) * 16.0  # [B,192]
            # 由粗噪声确定性生成 32 个离散 style 索引 (0..63)
            cdf = 0.5 * (1.0 + torch.erf(coarse[:, :32] / math.sqrt(2.0)))
            style_idx = torch.floor(cdf * 64.0).long().clamp(0, 63)
            style_emb = self.style_codebook(style_idx).sum(dim=1)
            style_cond = self.style_proj(style_emb.to(c_pool.dtype))
            noise_cond = self.noise_proj(coarse.to(c_pool.dtype))
            c_pool = c_pool + style_cond + noise_cond

        for blk in self.blocks:
            x = blk(x, c_pool, c_tok, text_mask)

        x = self.final_norm(x).transpose(1, 2).view(B, self.dim, self.grid, self.grid)
        return torch.tanh(self.decoder(x))