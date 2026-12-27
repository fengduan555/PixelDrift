from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
CLIP_DIR = ROOT_DIR / "models" / "clip-vit-base-patch32"


class JointDriftingLoss(nn.Module):
    """精准条件对齐 + 高分辨率加权的多尺度图文漂移场（含边缘锐度漂移）"""
    def __init__(
        self,
        vis_model_name: str = "vit_small_patch14_dinov2.lvd142m",
        vis_img_size: int = 224,
        temps: tuple = (0.05, 0.15, 0.35),
        txt_weight: float = 5.0,
        vis_loss_weight: float = 0.5,
        edge_loss_weight: float = 0.0,
        pixel_use_neg: bool = False,
        dino_use_neg: bool = True,
        dino_neg_weight: float = 1.0,
        neg_queue_size: int = 1024,
        diversity_weight: float = 0.0,
        diversity_margin: float = 0.1,
        noises_per_prompt: int = 1,
        clip_diversity_weight: float = 0.0,
        clip_diversity_margin: float = 0.05,
        clip_dir: str = str(CLIP_DIR),
        noise_recon_weight: float = 0.0,
        noise_code_dim: int = 16,
    ):
        super().__init__()
        self.vis_img_size = vis_img_size
        self.temps = temps
        self.txt_weight = txt_weight
        self.vis_loss_weight = vis_loss_weight
        self.edge_loss_weight = edge_loss_weight
        self.pixel_use_neg = pixel_use_neg
        self.dino_use_neg = dino_use_neg
        self.dino_neg_weight = dino_neg_weight
        self.neg_queue_size = neg_queue_size
        self.diversity_weight = diversity_weight
        self.diversity_margin = diversity_margin
        self.noises_per_prompt = noises_per_prompt
        self.clip_diversity_weight = clip_diversity_weight
        self.clip_diversity_margin = clip_diversity_margin
        self.clip_model = None
        if clip_diversity_weight > 0:
            from transformers import CLIPModel
            self.clip_model = CLIPModel.from_pretrained(str(clip_dir)).eval()
            for p in self.clip_model.parameters():
                p.requires_grad_(False)
            self.register_buffer("clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
            self.register_buffer("clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

        self.noise_recon_weight = noise_recon_weight
        self.noise_code_dim = noise_code_dim
        self.noise_head = None
        if noise_recon_weight > 0:
            # 固定随机正交投影：把粗粒度噪声投影到低维 latent code
            gen = torch.Generator().manual_seed(12345)
            basis = torch.randn(3 * 8 * 8, noise_code_dim, generator=gen)
            q, _ = torch.linalg.qr(basis)
            self.register_buffer("noise_proj_basis", q.float())
            self.noise_head = nn.Sequential(
                nn.Linear(384, 128),
                nn.SiLU(),
                nn.Linear(128, noise_code_dim),
            )
        self.real_vis_bank = None
        self.real_text_bank = None
        self.neg_queue = None
        self.neg_queue_text = None
        self._queue_ptr = 0
        self._queue_count = 0

        self.vis_model = timm.create_model(
            vis_model_name, pretrained=True, num_classes=0, dynamic_img_size=True
        ).eval()
        for p in self.vis_model.parameters():
            p.requires_grad_(False)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def extract_gen_vis(self, gen_img_m11: torch.Tensor) -> torch.Tensor:
        x = (gen_img_m11 + 1.0) * 0.5
        x = F.interpolate(x, size=(self.vis_img_size, self.vis_img_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        f = self.vis_model(x).float()
        return F.normalize(f, dim=-1)

    def extract_gen_clip(self, gen_img_m11: torch.Tensor) -> torch.Tensor:
        x = (gen_img_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - self.clip_mean) / self.clip_std
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            f = self.clip_model.get_image_features(pixel_values=x)
            if hasattr(f, "pooler_output"):
                f = f.pooler_output
        return F.normalize(f.float(), dim=-1)

    def set_real_bank(self, real_vis_feats: torch.Tensor, real_text_pooled: torch.Tensor):
        """设置全量真实特征库（用于语义空间正漂移候选）。"""
        device = self.mean.device
        self.real_vis_bank = real_vis_feats.detach().float().to(device)
        self.real_text_bank = real_text_pooled.detach().float().to(device)

    @torch.no_grad()
    def _enqueue_negatives(self, f: torch.Tensor, t: torch.Tensor):
        """把当前 batch 的生成特征/文本特征写入环形负样本队列。"""
        if self.neg_queue_size <= 0:
            return
        f = f.detach().float()
        t = t.detach().float()
        if self.neg_queue is None:
            self.neg_queue = torch.empty(self.neg_queue_size, f.shape[-1], dtype=torch.float32, device=f.device)
            self.neg_queue_text = torch.empty(self.neg_queue_size, t.shape[-1], dtype=torch.float32, device=t.device)
        b = f.shape[0]
        if b >= self.neg_queue_size:
            self.neg_queue.copy_(f[-self.neg_queue_size:])
            self.neg_queue_text.copy_(t[-self.neg_queue_size:])
            self._queue_ptr = 0
            self._queue_count = self.neg_queue_size
            return
        idx = (torch.arange(b, device=f.device) + self._queue_ptr) % self.neg_queue_size
        self.neg_queue[idx] = f
        self.neg_queue_text[idx] = t
        self._queue_ptr = (self._queue_ptr + b) % self.neg_queue_size
        self._queue_count = min(self.neg_queue_size, self._queue_count + b)

    @torch.no_grad()
    def _compute_drift_sets(
        self,
        f_gen: torch.Tensor,
        t_gen: torch.Tensor,
        f_pos: torch.Tensor,
        t_pos: torch.Tensor,
        f_neg: torch.Tensor = None,
        t_neg: torch.Tensor = None,
        scale_by_dim: bool = True,
        neg_weight: float = 1.0,
        mask_self_neg: bool = False,
    ):
        """支持独立正/负样本集合的漂移场（正负对称核加权），并返回诊断统计。"""
        denom = (f_gen.shape[-1] ** 0.5) if scale_by_dim else 1.0
        d_pos = torch.cdist(f_gen, f_pos, p=2) / denom + self.txt_weight * torch.cdist(t_gen, t_pos, p=2)
        has_neg = f_neg is not None
        if has_neg:
            d_neg = torch.cdist(f_gen, f_neg, p=2) / denom + self.txt_weight * torch.cdist(t_gen, t_neg, p=2)
            if mask_self_neg:
                eye = torch.eye(f_gen.shape[0], dtype=torch.bool, device=f_gen.device)
                d_neg = d_neg.masked_fill(eye, float("inf"))

        v_pos_total = torch.zeros_like(f_gen)
        v_neg_total = torch.zeros_like(f_gen) if has_neg else None
        pos_ent_sum = 0.0
        neg_ent_sum = 0.0
        pos_eff_sum = 0.0
        neg_eff_sum = 0.0
        num_temps = len(self.temps)
        eps = 1e-12
        for tau in self.temps:
            w_pos = F.softmax(-d_pos / tau, dim=-1)
            v_pos = w_pos @ f_pos - f_gen
            v_pos_total = v_pos_total + v_pos

            p_logp = w_pos * torch.log(w_pos.clamp_min(eps))
            pos_h = -p_logp.sum(dim=-1)
            pos_ent_sum = pos_ent_sum + pos_h.mean()
            pos_eff_sum = pos_eff_sum + torch.exp(pos_h).mean()

            if has_neg:
                w_neg = F.softmax(-d_neg / tau, dim=-1)
                v_neg = w_neg @ f_neg - f_gen
                v_neg_total = v_neg_total + v_neg

                n_logp = w_neg * torch.log(w_neg.clamp_min(eps))
                neg_h = -n_logp.sum(dim=-1)
                neg_ent_sum = neg_ent_sum + neg_h.mean()
                neg_eff_sum = neg_eff_sum + torch.exp(neg_h).mean()

        v_pos_avg = v_pos_total / num_temps
        if has_neg:
            v_neg_avg = v_neg_total / num_temps
            v_total = v_pos_avg - neg_weight * v_neg_avg
            v_pos_norm = torch.linalg.vector_norm(v_pos_avg, dim=-1)
            v_neg_norm = torch.linalg.vector_norm(v_neg_avg, dim=-1)
            cos = (v_pos_avg * v_neg_avg).sum(dim=-1) / (v_pos_norm * v_neg_norm).clamp_min(eps)
            stats = {
                "v_pos_norm": float(v_pos_norm.mean().item()),
                "v_neg_norm": float(v_neg_norm.mean().item()),
                "v_ratio": float((v_pos_norm.mean() / v_neg_norm.mean().clamp_min(eps)).item()),
                "v_cos": float(cos.mean().item()),
                "w_pos_entropy": float((pos_ent_sum / num_temps).item()),
                "w_neg_entropy": float((neg_ent_sum / num_temps).item()),
                "w_pos_eff": float((pos_eff_sum / num_temps).item()),
                "w_neg_eff": float((neg_eff_sum / num_temps).item()),
            }
        else:
            v_total = v_pos_avg
            v_pos_norm = torch.linalg.vector_norm(v_pos_avg, dim=-1)
            stats = {
                "v_pos_norm": float(v_pos_norm.mean().item()),
                "v_neg_norm": 0.0,
                "v_ratio": 0.0,
                "v_cos": 0.0,
                "w_pos_entropy": float((pos_ent_sum / num_temps).item()),
                "w_neg_entropy": 0.0,
                "w_pos_eff": float((pos_eff_sum / num_temps).item()),
                "w_neg_eff": 0.0,
            }
        v_net_norms = torch.linalg.vector_norm(v_total, dim=-1)
        stats["v_net_norm"] = float(v_net_norms.mean().item())
        stats["v_vis_norms"] = v_net_norms.detach().cpu()
        return v_total, stats

    @torch.no_grad()
    def _compute_drift(
        self,
        f_gen: torch.Tensor,
        f_real: torch.Tensor,
        t_cur: torch.Tensor,
        scale_by_dim: bool = True,
        use_neg: bool = True,
        exclude_self: bool = False,
        neg_weight: float = 1.0,
    ) -> torch.Tensor:
        denom = (f_gen.shape[-1] ** 0.5) if scale_by_dim else 1.0

        d_txt = torch.cdist(t_cur, t_cur, p=2)
        d_pos = torch.cdist(f_gen, f_real, p=2) / denom + self.txt_weight * d_txt
        v_total = torch.zeros_like(f_gen)
        if use_neg:
            d_neg = torch.cdist(f_gen, f_gen, p=2) / denom + self.txt_weight * d_txt
            if exclude_self:
                eye = torch.eye(f_gen.shape[0], dtype=torch.bool, device=f_gen.device)
                d_neg = d_neg.masked_fill(eye, float("inf"))
            for tau in self.temps:
                w_pos = F.softmax(-d_pos / tau, dim=-1)
                w_neg = F.softmax(-d_neg / tau, dim=-1)
                v_pos = w_pos @ f_real - f_gen
                v_neg = w_neg @ f_gen - f_gen
                v_total = v_total + (v_pos - neg_weight * v_neg)
        else:
            for tau in self.temps:
                w_pos = F.softmax(-d_pos / tau, dim=-1)
                v_pos = w_pos @ f_real - f_gen
                v_total = v_total + v_pos

        return v_total / len(self.temps)

    def _pixel_scale_loss(
        self,
        gen_img: torch.Tensor,
        real_img: torch.Tensor,
        t_cur: torch.Tensor,
        pool_k: int,
    ) -> torch.Tensor:
        if pool_k > 1:
            g = F.avg_pool2d(gen_img, kernel_size=pool_k, stride=pool_k).flatten(1)
            r = F.avg_pool2d(real_img, kernel_size=pool_k, stride=pool_k).flatten(1)
        else:
            g = gen_img.flatten(1)
            r = real_img.flatten(1)

        v = self._compute_drift(
            g.detach(), r, t_cur, scale_by_dim=True,
            use_neg=self.pixel_use_neg, exclude_self=True,
        )
        target = (g.detach() + v).detach()
        return ((g - target) ** 2).sum(dim=1).mean() / 1000.0

    def _edge_scale_loss(
        self,
        gen_img: torch.Tensor,
        real_img: torch.Tensor,
        t_cur: torch.Tensor,
        pool_k: int,
    ) -> torch.Tensor:
        """像素差分梯度空间漂移：强化像素画横纵硬边缘，抑制 L2 均值模糊"""
        if pool_k > 1:
            g_im = F.avg_pool2d(gen_img, kernel_size=pool_k, stride=pool_k)
            r_im = F.avg_pool2d(real_img, kernel_size=pool_k, stride=pool_k)
        else:
            g_im, r_im = gen_img, real_img

        g_dx = (g_im[:, :, :, 1:] - g_im[:, :, :, :-1]).flatten(1)
        g_dy = (g_im[:, :, 1:, :] - g_im[:, :, :-1, :]).flatten(1)
        r_dx = (r_im[:, :, :, 1:] - r_im[:, :, :, :-1]).flatten(1)
        r_dy = (r_im[:, :, 1:, :] - r_im[:, :, :-1, :]).flatten(1)

        g = torch.cat([g_dx, g_dy], dim=1)
        r = torch.cat([r_dx, r_dy], dim=1)

        v = self._compute_drift(
            g.detach(), r, t_cur, scale_by_dim=True,
            use_neg=self.pixel_use_neg, exclude_self=True,
        )
        target = (g.detach() + v).detach()
        return ((g - target) ** 2).sum(dim=1).mean() / 2000.0

    def _hinge_from_features(self, feats: torch.Tensor, margin: float, drop_mask=None):
        """计算同 prompt 多噪声 hinge；若有 CFG dropout，排除含无条件样本的噪声对。"""
        k = self.noises_per_prompt
        b = feats.shape[0]
        zero = feats.new_zeros(())
        if k <= 1 or b % k != 0:
            return zero, 0.0, 0.0, 0.0
        f = F.normalize(feats.view(b // k, k, -1).float(), dim=-1)
        sim = f @ f.transpose(1, 2)
        dist = 1.0 - sim
        ii = torch.triu_indices(k, k, offset=1, device=f.device)
        pair_dist = dist[:, ii[0], ii[1]]
        if drop_mask is not None:
            dg = drop_mask.view(b // k, k).bool()
            valid = (~dg[:, ii[0]]) & (~dg[:, ii[1]])
            valid_ratio = float(valid.float().mean().item())
            if not valid.any():
                return zero, 0.0, 0.0, valid_ratio
            pd = pair_dist[valid]
        else:
            valid_ratio = 1.0
            pd = pair_dist.reshape(-1)
        loss = F.relu(margin - pd).pow(2).mean()
        d_same = float(pd.mean().item())
        sat = float((pd >= margin).float().mean().item())
        return loss, d_same, sat, valid_ratio

    @torch.no_grad()
    def _noise_code(self, z: torch.Tensor):
        # z: [B, 3, 128, 128] -> 8x8 平均池化 -> 16 维正交投影
        coarse = F.avg_pool2d(z.float(), kernel_size=16, stride=16).flatten(1)  # [B,192]
        coarse = coarse * 16.0  # 还原 std ~ 1
        return coarse @ self.noise_proj_basis

    def forward(
        self,
        gen_img: torch.Tensor,
        real_img: torch.Tensor,
        real_vis_feat: torch.Tensor,
        text_pooled: torch.Tensor,
        drop_mask: torch.Tensor = None,
        z: torch.Tensor = None,
    ):
        gen_f = gen_img.float()
        real_f = real_img.float()
        t_cur = text_pooled.float()
        f_real_vis = real_vis_feat.float()
        f_gen_vis = self.extract_gen_vis(gen_img)

        loss_rgb = 0.0
        for pool_k, w in ((8, 0.5), (4, 0.5), (2, 1.0), (1, 2.0)):
            loss_rgb = loss_rgb + w * self._pixel_scale_loss(gen_f, real_f, t_cur, pool_k)
        loss_rgb = loss_rgb / 4.0

        if self.edge_loss_weight > 0:
            loss_edge = 0.0
            for pool_k, w in ((2, 0.5), (1, 1.5)):
                loss_edge = loss_edge + w * self._edge_scale_loss(gen_f, real_f, t_cur, pool_k)
            loss_edge = loss_edge / 2.0
            edge_val = float(loss_edge.item())
        else:
            loss_edge = 0.0
            edge_val = 0.0

        # 语义空间：正样本用全量真实特征库（若设置），负样本用生成特征队列
        if self.real_vis_bank is not None:
            pos_f, pos_t = self.real_vis_bank, self.real_text_bank
        else:
            pos_f, pos_t = f_real_vis, t_cur

        if self.dino_use_neg:
            if self._queue_count > 0:
                f_neg = self.neg_queue[: self._queue_count]
                t_neg = self.neg_queue_text[: self._queue_count]
                mask_self = False
            else:
                f_neg = f_gen_vis.detach()
                t_neg = t_cur
                mask_self = True
        else:
            f_neg, t_neg, mask_self = None, None, False

        v_vis, dino_stats = self._compute_drift_sets(
            f_gen_vis.detach(), t_cur, pos_f, pos_t,
            f_neg, t_neg, scale_by_dim=False,
            neg_weight=self.dino_neg_weight,
            mask_self_neg=mask_self,
        )
        if self.dino_use_neg:
            self._enqueue_negatives(f_gen_vis.detach(), t_cur)

        target_vis = (f_gen_vis.detach() + v_vis).detach()
        loss_vis = ((f_gen_vis - target_vis) ** 2).sum(dim=1).mean()

        # 同 prompt 多噪声的 DINO 语义多样性 hinge（防止模式塌缩时负漂移消失）
        loss_div = f_gen_vis.new_zeros(())
        d_same_val = 0.0
        sat_val = 0.0
        valid_ratio_val = 1.0
        if self.diversity_weight > 0 and self.noises_per_prompt > 1:
            loss_div, d_same_val, sat_val, valid_ratio_val = self._hinge_from_features(
                f_gen_vis, self.diversity_margin, drop_mask=drop_mask
            )

        # CLIP 图像特征多样性 hinge（与评估特征一致，更难被纯纹理扰动绕过）
        loss_div_clip = f_gen_vis.new_zeros(())
        d_same_clip_val = 0.0
        sat_clip_val = 0.0
        if (
            self.clip_diversity_weight > 0
            and self.clip_model is not None
            and self.noises_per_prompt > 1
        ):
            f_clip = self.extract_gen_clip(gen_img)
            loss_div_clip, d_same_clip_val, sat_clip_val, valid_ratio_val = self._hinge_from_features(
                f_clip, self.clip_diversity_margin, drop_mask=drop_mask
            )

        loss_noise = loss_rgb.new_zeros(())
        noise_cos_val = 0.0
        if self.noise_recon_weight > 0 and self.noise_head is not None and z is not None:
            code = self._noise_code(z)
            pred = self.noise_head(f_gen_vis.float())
            loss_noise = F.mse_loss(pred, code)
            noise_cos_val = float(F.cosine_similarity(pred.detach(), code, dim=-1).mean().item())

        total_loss = (
            loss_rgb
            + self.edge_loss_weight * loss_edge
            + self.vis_loss_weight * loss_vis
            + self.diversity_weight * loss_div
            + self.clip_diversity_weight * loss_div_clip
            + self.noise_recon_weight * loss_noise
        )
        metrics = {
            "loss": float(total_loss.item()),
            "l_vis": float(loss_vis.item()),
            "l_rgb": float(loss_rgb.item()),
            "l_edge": edge_val,
            "l_div": float(loss_div.item()),
            "d_same": d_same_val,
            "div_sat_ratio": sat_val,
            "l_div_clip": float(loss_div_clip.item()),
            "d_same_clip": d_same_clip_val,
            "div_sat_ratio_clip": sat_clip_val,
            "div_valid_ratio": valid_ratio_val,
            "l_noise": float(loss_noise.item()),
            "noise_cos": noise_cos_val,
            **dino_stats,
        }
        metrics["v_net_rms"] = float(loss_vis.item() ** 0.5)
        return total_loss, metrics