r"""
针对 group_tag 小规模实验的评估脚本：
  - 每个 group prompt 生成固定多张图
  - KID（生成 vs group_val 真实图）
  - CLIPScore（生成图 vs group prompt）
  - 同 group 多样性（生成 vs 真实验证集）
"""

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
from eval_metrics import (  # noqa: E402
    QWEN_DIR,
    build_clip,
    clip_image_features,
    clip_text_features,
    compute_kid,
    encode_prompts,
    generate_images,
    inception_features,
    load_generator,
)
from transformers import AutoModel, AutoTokenizer  # noqa: E402

DEFAULT_GROUP_DIR = ROOT_DIR / "data" / "group_experiment"


def load_val_images(val_parquet: Path):
    rows = pq.read_table(val_parquet).to_pylist()
    imgs, groups = [], []
    for r in rows:
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)
        imgs.append(torch.from_numpy(arr))
        groups.append(r["group_tag"])
    return torch.stack(imgs, dim=0), groups


def pairwise_cos_distance(feats: torch.Tensor) -> torch.Tensor:
    f = F.normalize(feats.float(), dim=-1)
    return 1.0 - f @ f.T


def mean_within_group(dist: torch.Tensor, groups, names):
    vals = {}
    for g in names:
        idx = [i for i, x in enumerate(groups) if x == g]
        if len(idx) < 2:
            continue
        sub = dist[idx][:, idx]
        ii = torch.triu_indices(len(idx), len(idx), offset=1)
        vals[g] = sub[ii[0], ii[1]].mean().item()
    return float(np.mean(list(vals.values()))) if vals else 0.0, vals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--group-dir", type=Path, default=DEFAULT_GROUP_DIR)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--num-per-prompt", type=int, default=32)
    parser.add_argument("--base-seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = "cuda"
    group_info = json.loads((args.group_dir / "group_prompts.json").read_text(encoding="utf-8"))
    names = list(group_info.keys())
    prompts = [group_info[g]["prompt"] for g in names]
    val_imgs, val_groups = load_val_images(args.group_dir / "group_val.parquet")
    print(f"prompts={len(prompts)} | val_images={val_imgs.shape[0]}")

    model, meta, ckpt, tok_mean, pld_mean = load_generator(args.ckpt, device, cache_path=args.cache)
    qwen_tokenizer = AutoTokenizer.from_pretrained(str(QWEN_DIR))
    if qwen_tokenizer.pad_token is None:
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token
    qwen = AutoModel.from_pretrained(str(QWEN_DIR)).to(device, dtype=torch.bfloat16).eval()
    tok, mask, pld = encode_prompts(prompts, qwen_tokenizer, qwen, tok_mean, pld_mean, device)
    del qwen
    torch.cuda.empty_cache()

    gen_imgs = generate_images(
        model, meta, tok, mask, pld, args.num_per_prompt, device, base_seed=args.base_seed
    )
    del model
    torch.cuda.empty_cache()

    clip, clip_tokenizer = build_clip(ROOT_DIR / "models/clip-vit-base-patch32", device)
    text_feats = clip_text_features(clip, clip_tokenizer, prompts, device)
    gen_clip = clip_image_features(clip, gen_imgs, device)
    val_clip = clip_image_features(clip, val_imgs, device)
    del clip
    torch.cuda.empty_cache()

    gen_inc = inception_features(gen_imgs, device)
    val_inc = inception_features(val_imgs, device)
    kid = compute_kid(val_inc, gen_inc)

    gen_groups = [g for g in names for _ in range(args.num_per_prompt)]
    gen_clip_by_prompt = gen_clip.view(len(names), args.num_per_prompt, -1)
    clip_sim = (gen_clip_by_prompt * text_feats.unsqueeze(1)).sum(dim=-1)
    clip_raw = clip_sim.mean().item()

    gen_dist = pairwise_cos_distance(gen_clip)
    val_dist = pairwise_cos_distance(val_clip)
    gen_within, gen_within_dict = mean_within_group(gen_dist, gen_groups, names)
    val_within, val_within_dict = mean_within_group(val_dist, val_groups, names)

    # 组间距离：向量化计算全量跨 group 样本对均值（不再截断到每组 1 张）
    def between_group_mean(dist: torch.Tensor, groups: list[str]) -> float:
        gids = torch.tensor([names.index(g) for g in groups], device=dist.device)
        mask = gids[:, None] != gids[None, :]
        if not mask.any():
            return 0.0
        return float(dist[mask].mean().item())

    gen_between = between_group_mean(gen_dist, gen_groups)
    val_between = between_group_mean(val_dist, val_groups)

    metrics = {
        "kid": kid,
        "kid_x1000": kid * 1000.0,
        "clipscore_raw": clip_raw,
        "clipscore": 2.5 * max(clip_raw, 0.0),
        "div_gen_within_group": gen_within,
        "div_gen_between_group": gen_between,
        "div_real_val_within_group": val_within,
        "div_real_val_between_group": val_between,
        "gen_within_over_real_within": gen_within / val_within if val_within > 0 else 0.0,
        "gen_within_over_gen_between": gen_within / gen_between if gen_between > 0 else 0.0,
        "gen_within_by_group": gen_within_dict,
        "real_within_by_group": val_within_dict,
    }
    result = {
        "run": args.ckpt.parent.parent.name,
        "ckpt": str(args.ckpt),
        "step": int(ckpt.get("step", 0)),
        "num_groups": len(names),
        "num_per_prompt": args.num_per_prompt,
        "num_generated": int(gen_imgs.shape[0]),
        "metrics": metrics,
    }
    out = args.out if args.out is not None else args.ckpt.parent.parent / "eval_group.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Group Eval Result ===")
    print(f"run: {result['run']} | step: {result['step']} | prompts: {len(names)} x {args.num_per_prompt}")
    print(f"KID (x1000)                  : {metrics['kid_x1000']:.4f} (lower better)")
    print(f"CLIPScore (raw)              : {metrics['clipscore_raw']:.4f} (higher better)")
    print(f"gen within-group diversity   : {metrics['div_gen_within_group']:.4f}")
    print(f"real val within-group div    : {metrics['div_real_val_within_group']:.4f}")
    print(f"gen within / real within     : {metrics['gen_within_over_real_within']:.4f}")
    print(f"gen within / gen between     : {metrics['gen_within_over_gen_between']:.4f}")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
