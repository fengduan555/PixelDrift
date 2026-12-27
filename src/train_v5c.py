r"""
v5c 训练脚本：论文式 normalized drift field
  - DINOv2 CLS + patch8 + pixel pool8/pool4 多分支
  - per-group 条件正负漂移
  - feature scale normalization + 多温度 normalized kernel + drift normalization
  - 不使用直接像素 MSE
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
from dit import PixelDriftingDiT  # noqa: E402
from drifting_loss_v5c import ConditionalDriftV5C  # noqa: E402
from train_utils import (  # noqa: E402
    build_caption_groups,
    center_text_features,
    get_lr,
    sample_preview,
    save_checkpoint,
    update_ema,
)

RUNS_DIR = ROOT_DIR / "outputs" / "runs"
DEFAULT_CACHE = ROOT_DIR / "data/group_experiment/dataset_v5.pt"
MODEL_CFG = {"patch_size": 4, "dim": 384, "depth": 8, "num_heads": 6}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--prompts-per-batch", type=int, default=6)
    parser.add_argument("--noises-per-prompt", type=int, default=2)
    parser.add_argument("--queue-size", type=int, default=128)
    parser.add_argument("--cls-weight", type=float, default=1.0)
    parser.add_argument("--patch-weight", type=float, default=1.0)
    parser.add_argument("--pool8-weight", type=float, default=0.25)
    parser.add_argument("--pool4-weight", type=float, default=0.25)
    parser.add_argument("--edge-weight", type=float, default=0.0)
    parser.add_argument("--clip-align-weight", type=float, default=0.0)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--use-noise-cond", action="store_true", help="启用 style/noise embedding 注入 AdaLN 条件")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"

    run_dir = RUNS_DIR / args.run_name
    if run_dir.exists():
        raise FileExistsError(run_dir)
    sample_dir = run_dir / "samples"
    ckpt_dir = run_dir / "checkpoints"
    sample_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print("Run dir:", run_dir)

    metrics_path = run_dir / "metrics.csv"
    mf = open(metrics_path, "w", encoding="utf-8", newline="")
    mf.write(
        "step,lr,loss,l_drift_cls,l_drift_patch8,l_drift_pool8,l_drift_pool4,l_edge,"
        "l_clip_align,clip_sim,"
        "v_pos_cls,v_neg_cls,v_ratio_cls,w_pos_eff_cls,w_neg_eff_cls,d_same_cls,"
        "v_pos_patch,v_neg_patch,v_ratio_patch,w_pos_eff_patch,w_neg_eff_patch,d_same_patch,"
        "v_pos_pool8,v_neg_pool8,d_same_pool8,d_same_pool4,grad_norm,elapsed_sec\n"
    )
    mf.flush()
    groups_path = run_dir / "drift_groups.csv"
    gf = open(groups_path, "w", encoding="utf-8", newline="")
    gf.write(
        "step,group,count,l_cls,l_patch8,l_pool8,l_pool4,"
        "v_pos_cls,v_neg_cls,v_pos_patch8,v_neg_patch8,"
        "w_pos_eff_cls,w_neg_eff_cls,w_pos_eff_patch8,w_neg_eff_patch8,"
        "d_same_cls,d_same_patch8,d_same_pool8,d_same_pool4\n"
    )
    gf.flush()

    model_cfg = dict(MODEL_CFG)
    model_cfg["use_noise_cond"] = args.use_noise_cond
    config = {
        "version": "v5c",
        "cache": str(args.cache),
        "steps": args.steps,
        "prompts_per_batch": args.prompts_per_batch,
        "noises_per_prompt": args.noises_per_prompt,
        "queue_size": args.queue_size,
        "cls_weight": args.cls_weight,
        "patch_weight": args.patch_weight,
        "pool8_weight": args.pool8_weight,
        "pool4_weight": args.pool4_weight,
        "edge_weight": args.edge_weight,
        "clip_align_weight": args.clip_align_weight,
        "ema_decay": args.ema_decay,
        "seed": args.seed,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "init_ckpt": str(args.init_ckpt) if args.init_ckpt else None,
        "use_noise_cond": args.use_noise_cond,
        "model_cfg": model_cfg,
    }
    (run_dir / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Loading cache:", args.cache)
    data = torch.load(args.cache, map_location="cpu", weights_only=False)
    if "real_vis_patch8" not in data:
        raise KeyError("cache lacks real_vis_patch8")

    tok_mean, pld_mean = center_text_features(data)

    unique_captions, _, group_indices = build_caption_groups(
        data["captions"], save_map_path=run_dir / "drift_group_map.json"
    )
    print("Groups:", len(unique_captions), [len(x) for x in group_indices])

    meta = data["meta"]
    model = PixelDriftingDiT(img_size=meta["img_size"], text_dim=meta["text_dim"], **model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    if args.init_ckpt is not None:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        missing_e, unexpected_e = ema_model.load_state_dict(ck["ema"], strict=False)
        print("Initialized model/ema from", args.init_ckpt, "step", ck.get("step"))
        print("  missing keys:", len(missing), "unexpected keys:", len(unexpected))
    print("PixelDriftingDiT params: %.2fM | use_noise_cond=%s" % (
        sum(p.numel() for p in model.parameters()) / 1e6, args.use_noise_cond))

    criterion = ConditionalDriftV5C(
        vis_model_name=meta["vis_model"],
        vis_input_size=meta.get("vis_input_size", 140),
        patch_grid=meta.get("patch_grid", 8),
        queue_size=args.queue_size,
        cls_weight=args.cls_weight,
        patch_weight=args.patch_weight,
        pool8_weight=args.pool8_weight,
        pool4_weight=args.pool4_weight,
        edge_weight=args.edge_weight,
        clip_align_weight=args.clip_align_weight,
    ).to(device)
    criterion.set_group_banks(data["real_vis_feats"], data["real_vis_patch8"], data["images"], group_indices)
    if args.clip_align_weight > 0:
        criterion.set_clip_texts(unique_captions)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-2)

    N = data["images"].shape[0]
    sample_idx = torch.linspace(0, N - 1, steps=min(4, N)).long()
    fixed_z = torch.randn(len(sample_idx) * 2, 3, meta["img_size"], meta["img_size"], device=device)
    save_image(data["images"][sample_idx].float() / 255.0, sample_dir / "0000_real_ref.png", nrow=4)

    num_groups = len(unique_captions)
    start = time.time()
    pbar = tqdm(range(1, args.steps + 1), desc=f"Training v5c ({args.prompts_per_batch}x{args.noises_per_prompt})")
    for step in pbar:
        cur_lr = get_lr(step, args.steps, args.lr, args.min_lr, args.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        g_order = torch.randperm(num_groups)[: args.prompts_per_batch].tolist()
        idx_list, gid_list = [], []
        for gid in g_order:
            cand = group_indices[gid]
            chosen = torch.randperm(len(cand))[: args.noises_per_prompt].tolist()
            for j in chosen:
                idx_list.append(cand[j])
                gid_list.append(gid)
        idx = torch.tensor(idx_list, dtype=torch.long)
        group_ids = torch.tensor(gid_list, dtype=torch.long, device=device)

        real_img = (data["images"][idx].to(device, dtype=torch.float32) / 127.5) - 1.0
        t_tok = data["text_tokens"][idx].to(device)
        t_msk = data["text_mask"][idx].to(device)
        t_pld = data["text_pooled"][idx].to(device)
        z = torch.randn_like(real_img)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_img = model(z, t_tok, t_msk, t_pld)
        loss, metrics = criterion(gen_img, group_ids, real_img=real_img)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        update_ema(ema_model, model, args.ema_decay)
        elapsed = time.time() - start

        mf.write(
            f"{step},{cur_lr:.8g},{metrics['loss']:.8g},"
            f"{metrics['l_drift_cls']:.8g},{metrics['l_drift_patch8']:.8g},"
            f"{metrics['l_drift_pool8']:.8g},{metrics['l_drift_pool4']:.8g},{metrics['l_edge']:.8g},"
            f"{metrics['l_clip_align']:.8g},{metrics['clip_sim']:.8g},"
            f"{metrics['v_pos_cls']:.8g},{metrics['v_neg_cls']:.8g},{metrics['v_ratio_cls']:.8g},"
            f"{metrics['w_pos_eff_cls']:.8g},{metrics['w_neg_eff_cls']:.8g},{metrics['d_same_cls']:.8g},"
            f"{metrics['v_pos_patch']:.8g},{metrics['v_neg_patch']:.8g},{metrics['v_ratio_patch']:.8g},"
            f"{metrics['w_pos_eff_patch']:.8g},{metrics['w_neg_eff_patch']:.8g},{metrics['d_same_patch']:.8g},"
            f"{metrics['v_pos_pool8']:.8g},{metrics['v_neg_pool8']:.8g},"
            f"{metrics['d_same_pool8']:.8g},{metrics['d_same_pool4']:.8g},"
            f"{float(grad_norm):.8g},{elapsed:.4f}\n"
        )
        mf.flush()
        for gs in metrics["group_stats"]:
            gf.write(
                f"{step},group_{gs['group']},{gs.get('count', 0)},"
                f"{gs.get('l_cls', 0):.8g},{gs.get('l_patch8', 0):.8g},"
                f"{gs.get('l_pool8', 0):.8g},{gs.get('l_pool4', 0):.8g},"
                f"{gs.get('v_pos_cls', 0):.8g},{gs.get('v_neg_cls', 0):.8g},"
                f"{gs.get('v_pos_patch8', 0):.8g},{gs.get('v_neg_patch8', 0):.8g},"
                f"{gs.get('w_pos_eff_cls', 0):.8g},{gs.get('w_neg_eff_cls', 0):.8g},"
                f"{gs.get('w_pos_eff_patch8', 0):.8g},{gs.get('w_neg_eff_patch8', 0):.8g},"
                f"{gs.get('d_same_cls', 0):.8g},{gs.get('d_same_patch8', 0):.8g},"
                f"{gs.get('d_same_pool8', 0):.8g},{gs.get('d_same_pool4', 0):.8g}\n"
            )
        if step % 20 == 0:
            gf.flush()
            pbar.set_postfix(
                loss=f"{metrics['loss']:.3f}",
                cls=f"{metrics['l_drift_cls']:.3f}",
                patch=f"{metrics['l_drift_patch8']:.3f}",
                pix=f"{metrics['l_drift_pool8']:.3f}",
                ratio=f"{metrics['v_ratio_cls']:.2f}",
                lr=f"{cur_lr:.1e}",
            )

        if step % 500 == 0 or step == args.steps:
            sample_preview(ema_model, data, fixed_z, sample_idx, sample_dir / f"step_{step:05d}.png", device)
        if step % 1000 == 0 or step == args.steps:
            save_checkpoint(
                ckpt_dir / "ckpt_latest.pt", step, model, ema_model, meta, model_cfg, tok_mean, pld_mean
            )

    mf.close()
    gf.close()
    print("训练完成！样图:", sample_dir, "| 权重:", ckpt_dir, "| 指标:", metrics_path)


if __name__ == "__main__":
    main()
