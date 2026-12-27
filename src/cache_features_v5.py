r"""
v5 特征缓存：
  - 原图像 uint8
  - Qwen3 文本特征（token/pooled/uncond）
  - DINOv2-Small 特征：
      real_vis_feats  : CLS 384 (归一化)
      real_vis_patch8 : 8x8 patch 网格 flatten 后归一化 (24576)
  - DINO 输入统一：128 -> nearest 140 -> ImageNet norm -> forward_features
用法：
  python src/cache_features_v5.py --raw-dir data/group_experiment/train_raw \
      --cache-path data/group_experiment/dataset_v5.pt
"""

import argparse
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from cache_features import (
    QWEN_DIR,
    VIS_MODEL_NAME,
    center_crop_nearest,
    clean_caption,
    encode_texts_qwen,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
IMG_SIZE = 128
VIS_INPUT_SIZE = 140
PATCH_GRID = 8
DINO_DIM = 384


@torch.no_grad()
def encode_images_dinov2_v5(images_u8: torch.Tensor, device: str = "cuda", batch_size: int = 16):
    model = timm.create_model(
        VIS_MODEL_NAME, pretrained=True, num_classes=0, dynamic_img_size=True
    ).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    cls_feats, patch_feats = [], []
    for i in tqdm(range(0, len(images_u8), batch_size), desc="Encoding images (DINOv2 v5)"):
        x = images_u8[i : i + batch_size].to(device, dtype=torch.float32) / 255.0
        x = F.interpolate(x, size=(VIS_INPUT_SIZE, VIS_INPUT_SIZE), mode="nearest")
        x = (x - mean) / std
        tokens = model.forward_features(x)  # [B, 1 + 10*10, 384]
        b = tokens.shape[0]
        grid = int(round((tokens.shape[1] - 1) ** 0.5))
        cls = F.normalize(tokens[:, 0, :].float(), dim=-1)
        patches = tokens[:, 1:, :].reshape(b, grid, grid, DINO_DIM).permute(0, 3, 1, 2).contiguous()
        patches = F.adaptive_avg_pool2d(patches, (PATCH_GRID, PATCH_GRID))
        patches = patches.flatten(2).transpose(1, 2).reshape(b, -1)
        patches = F.normalize(patches.float(), dim=-1)
        cls_feats.append(cls.half().cpu())
        patch_feats.append(patches.half().cpu())
    return torch.cat(cls_feats, dim=0), torch.cat(patch_feats, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data/group_experiment/train_raw")
    parser.add_argument("--cache-path", type=Path, default=ROOT_DIR / "data/group_experiment/dataset_v5.pt")
    parser.add_argument("--qwen-dir", type=Path, default=QWEN_DIR)
    args = parser.parse_args()

    pngs = sorted(args.raw_dir.glob("*.png"))
    assert pngs, f"No PNG files under {args.raw_dir}"
    imgs, captions = [], []
    for p in tqdm(pngs, desc="Loading images"):
        txt = p.with_suffix(".txt")
        if not txt.exists():
            continue
        imgs.append(torch.from_numpy(np.asarray(center_crop_nearest(Image.open(p), IMG_SIZE), dtype=np.uint8).transpose(2, 0, 1)))
        captions.append(clean_caption(txt.read_text(encoding="utf-8").strip()))
    images_u8 = torch.stack(imgs, dim=0)
    print(f"Loaded {len(images_u8)} images, {len(set(captions))} unique captions")

    text_tokens, text_mask, text_pooled, u_tok, u_msk, u_pld = encode_texts_qwen(
        captions, qwen_dir=args.qwen_dir
    )
    cls_feats, patch_feats = encode_images_dinov2_v5(images_u8)

    payload = {
        "images": images_u8,
        "text_tokens": text_tokens,
        "text_mask": text_mask,
        "text_pooled": text_pooled,
        "real_vis_feats": cls_feats,
        "real_vis_patch8": patch_feats,
        "uncond_tokens": u_tok,
        "uncond_mask": u_msk,
        "uncond_pooled": u_pld,
        "captions": captions,
        "meta": {
            "img_size": IMG_SIZE,
            "text_dim": int(text_tokens.shape[-1]),
            "vis_dim": int(cls_feats.shape[-1]),
            "vis_patch_dim": int(patch_feats.shape[-1]),
            "vis_model": VIS_MODEL_NAME,
            "vis_input_size": VIS_INPUT_SIZE,
            "patch_grid": PATCH_GRID,
            "feature_version": "v5",
        },
    }
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.cache_path)
    mb = args.cache_path.stat().st_size / (1024 * 1024)
    print(f"Saved {args.cache_path} ({mb:.1f} MB)")
    print("Meta:", payload["meta"])


if __name__ == "__main__":
    main()
