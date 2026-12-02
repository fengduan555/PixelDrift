import copy
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from tqdm import tqdm

from dit import PixelDriftingDiT
from drifting_loss import JointDriftingLoss

CACHE_PATH = Path("D:/PixelDrift/data/cache/dataset_128.pt")
OUT_DIR = Path("D:/PixelDrift/outputs")
SAMPLE_DIR = OUT_DIR / "samples"

# ===== 采样与长训配置 =====
PROMPTS_PER_BATCH = 8    # 每步抽 8 条不同 Prompt
NOISES_PER_PROMPT = 2    # 每条 Prompt 配 2 份不同噪声 -> 实际 batch = 16
STEPS = 20000            # 扩到几千张图后的推荐长训步数（小数据试跑可先改 5000）
WARMUP_STEPS = 500
LR = 2e-4
MIN_LR = 2e-5
CFG_DROP_PROB = 0.1
EMA_DECAY = 0.995
SAMPLE_EVERY = 500
SAVE_EVERY = 1000
MILESTONE_EVERY = 5000

# 升级后的模型容量（~55M 参数；如果 8GB 显存报 OOM，把 dim 改回 384 或把 PROMPTS_PER_BATCH 改为 6）
MODEL_CFG = {
    "patch_size": 4,
    "dim": 512,
    "depth": 10,
    "num_heads": 8,
}


def get_lr(step: int) -> float:
    if step < WARMUP_STEPS:
        return LR * step / max(1, WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / max(1, STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def update_ema(ema_model, model, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


@torch.no_grad()
def sample_preview(ema_model, data, fixed_z, sample_idx, save_path: Path, device: str):
    """上排 4 张 = 噪声 A，下排 4 张 = 同一组 Prompt 配噪声 B，直接检验抽卡多样性"""
    ema_model.eval()
    idx_pair = torch.cat([sample_idx, sample_idx], dim=0)  # [8]
    t_tok = data["text_tokens"][idx_pair].to(device, dtype=torch.bfloat16)
    t_msk = data["text_mask"][idx_pair].to(device)
    t_pld = data["text_pooled"][idx_pair].to(device, dtype=torch.bfloat16)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gen = ema_model(fixed_z, t_tok, t_msk, t_pld)
    gen = (gen.float().clamp(-1, 1) + 1.0) * 0.5
    save_image(gen, save_path, nrow=4)
    ema_model.train()


def main():
    device = "cuda"
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading cache from {CACHE_PATH} ...")
    data = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)

    # 消除 Qwen3 隐藏层的公共各向异性偏置
    tok_mean = data["text_tokens"].float().mean(dim=(0, 1), keepdim=True)
    data["text_tokens"] = (data["text_tokens"].float() - tok_mean).half()
    data["uncond_tokens"] = (data["uncond_tokens"].float() - tok_mean[0]).half()

    pld_mean = data["text_pooled"].float().mean(dim=0, keepdim=True)
    data["text_pooled"] = F.normalize(data["text_pooled"].float() - pld_mean, dim=-1).half()
    data["uncond_pooled"] = F.normalize(data["uncond_pooled"].float() - pld_mean[0], dim=-1).half()

    N = data["images"].shape[0]
    meta = data["meta"]
    batch_size = PROMPTS_PER_BATCH * NOISES_PER_PROMPT
    print(f"Samples: {N} | Batch: {PROMPTS_PER_BATCH} prompts x {NOISES_PER_PROMPT} noises = {batch_size}")

    model = PixelDriftingDiT(
        img_size=meta["img_size"],
        text_dim=meta["text_dim"],
        **MODEL_CFG,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"PixelDriftingDiT params: {n_params:.2f}M | cfg={MODEL_CFG}")

    criterion = JointDriftingLoss(
        vis_model_name=meta["vis_model"],
        vis_img_size=meta["vis_img_size"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=1e-2)

    # 选 4 条参考 Prompt，每条配 2 份固定噪声（共 8 张预览）
    sample_idx = torch.linspace(0, N - 1, steps=min(4, N)).long()
    fixed_z = torch.randn(len(sample_idx) * 2, 3, meta["img_size"], meta["img_size"], device=device)
    real_ref = data["images"][sample_idx].float() / 255.0
    save_image(real_ref, SAMPLE_DIR / "0000_real_ref.png", nrow=4)

    u_tok = data["uncond_tokens"].to(device)
    u_msk = data["uncond_mask"].to(device)
    u_pld = data["uncond_pooled"].to(device)

    pbar = tqdm(range(1, STEPS + 1), desc="Training PixelDrift (8x2)")
    for step in pbar:
        cur_lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # 抽 8 条 Prompt，并各复制 2 份以搭配 2 份独立噪声
        base_idx = torch.randint(0, N, (PROMPTS_PER_BATCH,))
        idx = base_idx.repeat_interleave(NOISES_PER_PROMPT)

        real_img = (data["images"][idx].to(device, dtype=torch.float32) / 127.5) - 1.0
        real_vis = data["real_vis_feats"][idx].to(device)

        t_tok = data["text_tokens"][idx].to(device)
        t_msk = data["text_mask"][idx].to(device)
        t_pld = data["text_pooled"][idx].to(device)

        # 按样本独立做 CFG Dropout
        drop = torch.rand(batch_size, device=device) < CFG_DROP_PROB
        if drop.any():
            t_tok = torch.where(drop[:, None, None], u_tok.unsqueeze(0), t_tok)
            t_msk = torch.where(drop[:, None], u_msk.unsqueeze(0), t_msk)
            t_pld = torch.where(drop[:, None], u_pld.unsqueeze(0), t_pld)

        z = torch.randn_like(real_img)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_img = model(z, t_tok, t_msk, t_pld)
            loss, metrics = criterion(gen_img, real_img, real_vis, t_pld)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        update_ema(ema_model, model, EMA_DECAY)

        if step % 20 == 0:
            pbar.set_postfix(
                loss=f"{metrics['loss']:.4f}",
                vis=f"{metrics['l_vis']:.4f}",
                rgb=f"{metrics['l_rgb']:.4f}",
                lr=f"{cur_lr:.1e}",
            )

        if step % SAMPLE_EVERY == 0:
            sample_preview(ema_model, data, fixed_z, sample_idx, SAMPLE_DIR / f"step_{step:05d}.png", device)

        if step % SAVE_EVERY == 0 or step == STEPS:
            payload = {
                "step": step,
                "model": model.state_dict(),
                "ema": ema_model.state_dict(),
                "meta": meta,
                "model_cfg": MODEL_CFG,
                "tok_mean": tok_mean.half(),
                "pld_mean": pld_mean.half(),
            }
            torch.save(payload, OUT_DIR / "ckpt_latest.pt")
            if step % MILESTONE_EVERY == 0:
                torch.save(payload, OUT_DIR / f"ckpt_step_{step:05d}.pt")

    print(f"训练完成！去 {SAMPLE_DIR} 查看上下两排同 Prompt 异噪声的对比效果。")


if __name__ == "__main__":
    main()