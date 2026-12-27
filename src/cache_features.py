"""
D:\PixelDrift\src\cache_features.py
离线提取：
  1) 128x128 像素图张量 (uint8)
  2) 本地 Qwen3-0.6B 倒数第 2 层 token 特征 + 归一化 pooled 向量 (fp16)
  3) 冻结 DINOv2-Small 真实图视觉特征 (fp16)
"""

import argparse
from pathlib import Path
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data/raw"
QWEN_DIR = ROOT_DIR / "models/Qwen3-0.6B"
CACHE_PATH = ROOT_DIR / "data/cache/dataset_128.pt"

IMG_SIZE = 128
MAX_TEXT_LEN = 64
BATCH_SIZE = 16
VIS_MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
VIS_IMG_SIZE = 224


def center_crop_nearest(img: Image.Image, size: int) -> Image.Image:
    rgb = img.convert("RGBA").convert("RGB") if img.mode == "P" else img.convert("RGB")
    w, h = rgb.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = rgb.crop((left, top, left + side, top + side))
    return cropped.resize((size, size), Image.Resampling.NEAREST)


def clean_caption(text: str) -> str:
    # 去掉旧 LoRA 的触发词前缀，保留纯内容描述
    parts = [p.strip() for p in text.split(",") if p.strip()]
    parts = [p for p in parts if p.lower() != "px_style"]
    return ", ".join(parts)


@torch.no_grad()
def encode_texts_qwen(captions: list[str], device: str = "cuda", qwen_dir: Path = QWEN_DIR):
    print(f"[1/2] Loading Qwen3 from {qwen_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(str(qwen_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModel.from_pretrained(str(qwen_dir)).to(device, dtype=torch.bfloat16).eval()

    def _encode_batch(texts: list[str]):
        enc = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=MAX_TEXT_LEN,
            return_tensors="pt",
        ).to(device)
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
        )
        # 取倒数第 2 层隐藏状态，语义更均衡
        hidden = out.hidden_states[-2].float()  # [B, L, D]
        mask = enc["attention_mask"].bool()     # [B, L]

        mask_f = mask.unsqueeze(-1).float()
        pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = F.normalize(pooled, dim=-1)
        return hidden.half().cpu(), mask.cpu(), pooled.half().cpu()

    all_tokens, all_masks, all_pooled = [], [], []
    for i in tqdm(range(0, len(captions), BATCH_SIZE), desc="Encoding texts (Qwen3)"):
        tok, msk, pld = _encode_batch(captions[i : i + BATCH_SIZE])
        all_tokens.append(tok)
        all_masks.append(msk)
        all_pooled.append(pld)

    # 额外缓存一条空文本特征，供训练时 CFG Dropout 使用
    u_tok, u_msk, u_pld = _encode_batch([""])

    del model
    torch.cuda.empty_cache()

    return (
        torch.cat(all_tokens, dim=0),
        torch.cat(all_masks, dim=0),
        torch.cat(all_pooled, dim=0),
        u_tok[0],
        u_msk[0],
        u_pld[0],
    )


@torch.no_grad()
def encode_images_dinov2(images_u8: torch.Tensor, device: str = "cuda"):
    print(f"[2/2] Loading {VIS_MODEL_NAME} via timm ...")
    vis_model = timm.create_model(
        VIS_MODEL_NAME,
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
    ).to(device, dtype=torch.float16).eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float16).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float16).view(1, 3, 1, 1)

    feats = []
    for i in tqdm(range(0, len(images_u8), BATCH_SIZE), desc="Encoding images (DINOv2)"):
        x = images_u8[i : i + BATCH_SIZE].to(device, dtype=torch.float16) / 255.0
        x = F.interpolate(x, size=(VIS_IMG_SIZE, VIS_IMG_SIZE), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        f = vis_model(x).float()
        f = F.normalize(f, dim=-1)
        feats.append(f.half().cpu())

    del vis_model
    torch.cuda.empty_cache()
    return torch.cat(feats, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--qwen-dir", type=Path, default=QWEN_DIR)
    parser.add_argument("--cache-path", type=Path, default=CACHE_PATH)
    args = parser.parse_args()
    raw_dir, qwen_dir, cache_path = args.raw_dir, args.qwen_dir, args.cache_path

    pngs = sorted(raw_dir.glob("*.png"))
    assert pngs, f"No PNG files found in {raw_dir}"

    imgs_list, captions = [], []
    for p in tqdm(pngs, desc="Loading 128px images"):
        txt_path = p.with_suffix(".txt")
        if not txt_path.exists():
            continue
        img = center_crop_nearest(Image.open(p), IMG_SIZE)
        arr = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)  # [3, H, W]
        imgs_list.append(torch.from_numpy(arr))
        captions.append(clean_caption(txt_path.read_text(encoding="utf-8").strip()))

    images_u8 = torch.stack(imgs_list, dim=0)
    print(f"Loaded {len(images_u8)} valid (image, caption) pairs.")

    text_tokens, text_mask, text_pooled, u_tok, u_msk, u_pld = encode_texts_qwen(captions, qwen_dir=qwen_dir)
    real_vis_feats = encode_images_dinov2(images_u8)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "images": images_u8,               # [N, 3, 128, 128] uint8
        "text_tokens": text_tokens,        # [N, 64, 1024] fp16
        "text_mask": text_mask,            # [N, 64] bool
        "text_pooled": text_pooled,        # [N, 1024] fp16
        "real_vis_feats": real_vis_feats,  # [N, 384] fp16
        "uncond_tokens": u_tok,            # [64, 1024] fp16
        "uncond_mask": u_msk,              # [64] bool
        "uncond_pooled": u_pld,            # [1024] fp16
        "captions": captions,
        "meta": {
            "img_size": IMG_SIZE,
            "text_dim": int(text_tokens.shape[-1]),
            "vis_dim": int(real_vis_feats.shape[-1]),
            "vis_model": VIS_MODEL_NAME,
            "vis_img_size": VIS_IMG_SIZE,
        },
    }
    torch.save(payload, cache_path)
    size_mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"Done! Saved cache -> {cache_path} ({size_mb:.1f} MB)")
    print("Meta:", payload["meta"])


if __name__ == "__main__":
    main()