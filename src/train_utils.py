r"""
训练脚本公共工具函数（供 train.py / train_v5.py / train_v5c.py 复用）：
  - 学习率 warmup + cosine 调度
  - EMA 权重滑动平均
  - 文本特征去均值中心化（消除 Qwen3 隐藏层公共各向异性偏置）
  - 样本分组索引构建
  - 预览图生成与 checkpoint 保存
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.utils import save_image


def get_lr(step: int, total_steps: int, lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def update_ema(ema_model, model, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def center_text_features(data: dict):
    """原地对缓存中的 Qwen3 文本特征做去均值中心化，并返回 (tok_mean, pld_mean)。"""
    tok_mean = data["text_tokens"].float().mean(dim=(0, 1), keepdim=True)
    data["text_tokens"] = (data["text_tokens"].float() - tok_mean).half()
    data["uncond_tokens"] = (data["uncond_tokens"].float() - tok_mean[0]).half()

    pld_mean = data["text_pooled"].float().mean(dim=0, keepdim=True)
    data["text_pooled"] = F.normalize(data["text_pooled"].float() - pld_mean, dim=-1).half()
    data["uncond_pooled"] = F.normalize(data["uncond_pooled"].float() - pld_mean[0], dim=-1).half()
    return tok_mean, pld_mean


def build_caption_groups(captions: list[str], save_map_path: Path = None):
    """按唯一 caption 排序分组，返回 (unique_captions, caption_to_gid, group_indices)。"""
    unique_captions = sorted(set(captions))
    caption_to_gid = {c: i for i, c in enumerate(unique_captions)}
    group_indices = [[] for _ in range(len(unique_captions))]
    for i, c in enumerate(captions):
        group_indices[caption_to_gid[c]].append(i)
    if save_map_path is not None:
        save_map_path.write_text(
            json.dumps({f"group_{i}": c for i, c in enumerate(unique_captions)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return unique_captions, caption_to_gid, group_indices


@torch.no_grad()
def sample_preview(ema_model, data: dict, fixed_z: torch.Tensor, sample_idx: torch.Tensor, save_path: Path, device: str):
    """上排 4 张 = 噪声 A，下排 4 张 = 同一组 Prompt 配噪声 B，直接检验抽卡多样性。"""
    was_training = ema_model.training
    ema_model.eval()
    idx_pair = torch.cat([sample_idx, sample_idx], dim=0)
    t_tok = data["text_tokens"][idx_pair].to(device, dtype=torch.bfloat16)
    t_msk = data["text_mask"][idx_pair].to(device)
    t_pld = data["text_pooled"][idx_pair].to(device, dtype=torch.bfloat16)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gen = ema_model(fixed_z, t_tok, t_msk, t_pld)
    gen = (gen.float().clamp(-1, 1) + 1.0) * 0.5
    save_image(gen, save_path, nrow=4)
    if was_training:
        ema_model.train()


def save_checkpoint(
    path: Path,
    step: int,
    model,
    ema_model,
    meta: dict,
    model_cfg: dict,
    tok_mean: torch.Tensor,
    pld_mean: torch.Tensor,
):
    payload = {
        "step": step,
        "model": model.state_dict(),
        "ema": ema_model.state_dict(),
        "meta": meta,
        "model_cfg": model_cfg,
        "tok_mean": tok_mean.half(),
        "pld_mean": pld_mean.half(),
    }
    torch.save(payload, path)
    return payload
