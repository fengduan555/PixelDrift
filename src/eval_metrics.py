r"""
用三个核心指标评估生成图质量：
  1) KID           : 生成分布 vs 真实分布（Inception-v3 pool3，小样本无偏）
  2) CLIPScore     : 文本-图像对齐（CLIP ViT-B/32）
  3) 同 prompt 多样性: 同 prompt 多 seed 生成图的 CLIP 特征距离

用法：
  python src/eval_metrics.py --ckpt outputs/runs/run_xxx/checkpoints/ckpt_latest.pt
  python src/eval_metrics.py                      # 自动使用最新 run 的 ckpt_latest.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import Inception_V3_Weights, inception_v3
from transformers import AutoModel, AutoTokenizer, CLIPModel

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
from dit import PixelDriftingDiT  # noqa: E402

QWEN_DIR = ROOT_DIR / "models/Qwen3-0.6B"
CLIP_DIR = ROOT_DIR / "models/clip-vit-base-patch32"
CACHE_PATH = ROOT_DIR / "data/cache/dataset_128.pt"
RUNS_DIR = ROOT_DIR / "outputs/runs"
MAX_TEXT_LEN = 64


def resolve_latest_ckpt():
    candidates = sorted(
        RUNS_DIR.glob("*/checkpoints/ckpt_latest.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No ckpt_latest.pt found under {RUNS_DIR}")
    return candidates[0]


def load_generator(ckpt_path: Path, device: str, cache_path: Path = None):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    model_cfg = ckpt.get("model_cfg", {"patch_size": 4, "dim": 384, "depth": 8, "num_heads": 6})
    model = PixelDriftingDiT(
        img_size=meta["img_size"],
        text_dim=meta["text_dim"],
        **model_cfg,
    ).to(device).eval()
    model.load_state_dict(ckpt["ema"])

    if "tok_mean" in ckpt and "pld_mean" in ckpt:
        tok_mean = ckpt["tok_mean"].float().to(device)
        pld_mean = ckpt["pld_mean"].float().to(device)
    else:
        fallback_cache = cache_path if cache_path is not None else CACHE_PATH
        data = torch.load(fallback_cache, map_location="cpu", weights_only=False)
        tok_mean = data["text_tokens"].float().mean(dim=(0, 1), keepdim=True).to(device)
        pld_mean = data["text_pooled"].float().mean(dim=0, keepdim=True).to(device)

    return model, meta, ckpt, tok_mean, pld_mean


@torch.no_grad()
def encode_prompts(captions, tokenizer, qwen, tok_mean, pld_mean, device, batch_size=16):
    tok_list, mask_list, pld_list = [], [], []
    for i in range(0, len(captions), batch_size):
        batch = captions[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=MAX_TEXT_LEN,
            return_tensors="pt",
        ).to(device)
        out = qwen(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True)
        hidden = out.hidden_states[-2].float()
        mask = enc["attention_mask"].bool()
        mask_f = mask.unsqueeze(-1).float()
        pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = F.normalize(pooled, dim=-1)

        t_tok = (hidden - tok_mean).to(dtype=torch.bfloat16)
        t_pld = F.normalize(pooled - pld_mean, dim=-1).to(dtype=torch.bfloat16)
        tok_list.append(t_tok.cpu())
        mask_list.append(mask.cpu())
        pld_list.append(t_pld.cpu())
    return torch.cat(tok_list, dim=0), torch.cat(mask_list, dim=0), torch.cat(pld_list, dim=0)


@torch.no_grad()
def generate_images(model, meta, tok, mask, pld, num_per_prompt, device, base_seed=1234):
    """每条 prompt 用固定 seed 生成 num_per_prompt 张图，返回 uint8 [N,3,H,W] CPU。"""
    n = tok.shape[0]
    H = meta["img_size"]
    out_imgs = []
    t_start = time.time()
    for i in range(n):
        z_gen = torch.Generator(device=device).manual_seed(base_seed + i)
        z = torch.randn(num_per_prompt, 3, H, H, device=device, generator=z_gen)
        t_tok = tok[i : i + 1].expand(num_per_prompt, -1, -1).to(device)
        t_msk = mask[i : i + 1].expand(num_per_prompt, -1).to(device)
        t_pld = pld[i : i + 1].expand(num_per_prompt, -1).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model(z, t_tok, t_msk, t_pld)
        arr = ((gen.float().clamp(-1, 1) + 1.0) * 127.5).round().clamp(0, 255).byte().cpu()
        out_imgs.append(arr)
    imgs = torch.cat(out_imgs, dim=0)
    print(f"Generated {imgs.shape[0]} images in {time.time() - t_start:.1f}s")
    return imgs


def build_clip(clip_dir: Path, device: str):
    clip = CLIPModel.from_pretrained(str(clip_dir)).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(clip_dir))
    return clip, tokenizer


@torch.no_grad()
def clip_image_features(clip, imgs_u8, device, batch_size=64):
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
    feats = []
    for i in range(0, imgs_u8.shape[0], batch_size):
        x = imgs_u8[i : i + batch_size].to(device, dtype=torch.float32) / 255.0
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        f = clip.get_image_features(pixel_values=x)
        if hasattr(f, "pooler_output"):
            f = f.pooler_output
        f = F.normalize(f.float(), dim=-1)
        feats.append(f.cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def clip_text_features(clip, tokenizer, texts, device, batch_size=64):
    feats = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], padding=True, truncation=True, return_tensors="pt").to(device)
        f = clip.get_text_features(**enc)
        if hasattr(f, "pooler_output"):
            f = f.pooler_output
        f = F.normalize(f.float(), dim=-1)
        feats.append(f.cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def inception_features(imgs_u8, device, batch_size=32):
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights, aux_logits=True)
    model.fc = nn.Identity()
    model.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    for i in range(0, imgs_u8.shape[0], batch_size):
        x = imgs_u8[i : i + batch_size].to(device, dtype=torch.float32) / 255.0
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        f = model(x)
        if hasattr(f, "logits"):
            f = f.logits
        feats.append(f.float().cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(feats, dim=0)


def compute_kid(feats_real: torch.Tensor, feats_gen: torch.Tensor) -> float:
    """KID (polynomial kernel, degree=3) 无偏估计。"""
    x = feats_real.double()
    y = feats_gen.double()
    d = x.shape[1]

    def kmat(a, b):
        return ((a @ b.T) / d + 1.0) ** 3

    n, m = x.shape[0], y.shape[0]
    kxx = kmat(x, x)
    kyy = kmat(y, y)
    kxx.fill_diagonal_(0.0)
    kyy.fill_diagonal_(0.0)
    kxy = kmat(x, y)
    mmd = kxx.sum() / (n * (n - 1)) + kyy.sum() / (m * (m - 1)) - 2.0 * kxy.sum() / (n * m)
    return float(mmd)


def pairwise_cosine_distance(feats: torch.Tensor) -> torch.Tensor:
    f = F.normalize(feats.float(), dim=-1)
    sim = f @ f.T
    dist = 1.0 - sim
    return dist


def compute_diversity(gen_clip, real_clip, real_text, num_per_prompt, topk_similar=4):
    n_prompts = gen_clip.shape[0] // num_per_prompt
    dist_g = pairwise_cosine_distance(gen_clip)  # [N, N]
    same_vals = []
    first_idx = []
    for i in range(n_prompts):
        s = i * num_per_prompt
        e = s + num_per_prompt
        first_idx.append(s)
        block = dist_g[s:e, s:e]
        k = num_per_prompt
        idx = torch.triu_indices(k, k, offset=1)
        same_vals.append(block[idx[0], idx[1]].mean())
    div_same = torch.stack(same_vals).mean().item()

    first = torch.tensor(first_idx)
    dist_first = dist_g[first][:, first]
    idx = torch.triu_indices(n_prompts, n_prompts, offset=1)
    div_diff = dist_first[idx[0], idx[1]].mean().item()

    dist_r = pairwise_cosine_distance(real_clip)
    idx_r = torch.triu_indices(dist_r.shape[0], dist_r.shape[0], offset=1)
    div_real = dist_r[idx_r[0], idx_r[1]].mean().item()

    # 对每个 prompt，找文本最相近的 K 条真实 prompt，计算对应真实图之间的平均 CLIP 距离
    rt = F.normalize(real_text.float(), dim=-1)
    tsim = rt @ rt.T
    tsim.fill_diagonal_(-1e9)
    k = min(topk_similar, rt.shape[0] - 1)
    top_idx = tsim.topk(k, dim=-1).indices
    sim_vals = []
    for i in range(n_prompts):
        ids = top_idx[i]
        block = dist_r[ids][:, ids]
        ii = torch.triu_indices(k, k, offset=1)
        sim_vals.append(block[ii[0], ii[1]].mean())
    div_real_similar = torch.stack(sim_vals).mean().item()

    return {
        "div_same_prompt": div_same,
        "div_diff_prompt": div_diff,
        "div_real_pairs": div_real,
        "div_real_similar_prompts": div_real_similar,
        "noise_sensitivity_ratio": div_same / div_diff if div_diff > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=None, help="模型权重路径（默认最新 run）")
    parser.add_argument("--num-per-prompt", type=int, default=4, help="每条 prompt 生成张数")
    parser.add_argument("--limit-prompts", type=int, default=0, help="只用前 N 条 prompt（0=全部）")
    parser.add_argument("--base-seed", type=int, default=1234, help="固定生成 seed 起点")
    parser.add_argument("--clip-dir", type=Path, default=CLIP_DIR)
    parser.add_argument("--out", type=Path, default=None, help="指标 JSON 输出路径（默认 run 目录下）")
    args = parser.parse_args()

    device = "cuda"
    ckpt_path = args.ckpt if args.ckpt is not None else resolve_latest_ckpt()
    run_dir = ckpt_path.parent.parent
    out_path = args.out if args.out is not None else run_dir / "eval_metrics.json"

    print(f"[1/6] Loading cache and checkpoint: {ckpt_path}")
    data = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    real_imgs = data["images"]
    captions = data["captions"]
    if args.limit_prompts and args.limit_prompts > 0:
        captions = captions[: args.limit_prompts]
        real_imgs = real_imgs[: args.limit_prompts]

    model, meta, ckpt, tok_mean, pld_mean = load_generator(ckpt_path, device)

    print(f"[2/6] Loading Qwen3 and encoding {len(captions)} prompts ...")
    qwen_tokenizer = AutoTokenizer.from_pretrained(str(QWEN_DIR))
    if qwen_tokenizer.pad_token is None:
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token
    qwen = AutoModel.from_pretrained(str(QWEN_DIR)).to(device, dtype=torch.bfloat16).eval()
    tok, mask, pld = encode_prompts(captions, qwen_tokenizer, qwen, tok_mean, pld_mean, device)
    del qwen
    torch.cuda.empty_cache()

    print(f"[3/6] Generating {len(captions) * args.num_per_prompt} images ...")
    gen_imgs = generate_images(
        model, meta, tok, mask, pld, args.num_per_prompt, device, base_seed=args.base_seed
    )
    del model
    torch.cuda.empty_cache()

    print("[4/6] Computing CLIP features (text / real / generated) ...")
    clip, clip_tokenizer = build_clip(args.clip_dir, device)
    text_feats = clip_text_features(clip, clip_tokenizer, captions, device)
    real_clip = clip_image_features(clip, real_imgs, device)
    gen_clip = clip_image_features(clip, gen_imgs, device)
    del clip
    torch.cuda.empty_cache()

    print("[5/6] Computing Inception features and KID ...")
    real_inc = inception_features(real_imgs, device)
    gen_inc = inception_features(gen_imgs, device)
    kid = compute_kid(real_inc, gen_inc)

    print("[6/6] Computing CLIPScore and diversity ...")
    gen_clip_by_prompt = gen_clip.view(len(captions), args.num_per_prompt, -1)
    clip_sim = (gen_clip_by_prompt * text_feats.unsqueeze(1)).sum(dim=-1)  # [P, K]
    clip_raw = clip_sim.mean().item()
    diversity = compute_diversity(gen_clip, real_clip, text_feats, args.num_per_prompt)

    metrics = {
        "kid": kid,
        "kid_x1000": kid * 1000.0,
        "clipscore_raw": clip_raw,
        "clipscore": 2.5 * max(clip_raw, 0.0),
        "div_same_prompt": diversity["div_same_prompt"],
        "div_diff_prompt": diversity["div_diff_prompt"],
        "div_real_pairs": diversity["div_real_pairs"],
        "div_real_similar_prompts": diversity["div_real_similar_prompts"],
        "noise_sensitivity_ratio": diversity["noise_sensitivity_ratio"],
    }
    result = {
        "run": run_dir.name,
        "ckpt": str(ckpt_path),
        "step": int(ckpt.get("step", 0)),
        "num_prompts": len(captions),
        "num_per_prompt": args.num_per_prompt,
        "num_generated": int(gen_imgs.shape[0]),
        "base_seed": args.base_seed,
        "metrics": metrics,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Eval Result ===")
    print(f"run: {result['run']} | step: {result['step']} | prompts: {len(captions)} x {args.num_per_prompt}")
    print(f"KID (x1000)         : {metrics['kid_x1000']:.4f}   (lower is better)")
    print(f"CLIPScore (raw cos) : {metrics['clipscore_raw']:.4f}   (higher is better)")
    print(f"CLIPScore (x2.5)    : {metrics['clipscore']:.4f}")
    print(f"div_same_prompt     : {metrics['div_same_prompt']:.4f}")
    print(f"div_diff_prompt     : {metrics['div_diff_prompt']:.4f}")
    print(f"div_real_pairs      : {metrics['div_real_pairs']:.4f}")
    print(f"div_real_similar    : {metrics['div_real_similar_prompts']:.4f}")
    print(f"noise_ratio(same/diff): {metrics['noise_sensitivity_ratio']:.4f}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
