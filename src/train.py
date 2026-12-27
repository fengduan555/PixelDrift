import argparse
import copy
import json
import time
from pathlib import Path
import torch
from torchvision.utils import save_image
from tqdm import tqdm

from dit import PixelDriftingDiT
from drifting_loss import JointDriftingLoss
from train_utils import (
    build_caption_groups,
    center_text_features,
    get_lr,
    sample_preview,
    save_checkpoint,
    update_ema,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT_DIR / "data/cache/dataset_128.pt"
OUT_DIR = ROOT_DIR / "outputs"
RUNS_DIR = OUT_DIR / "runs"

# ===== 采样与训练配置 =====
PROMPTS_PER_BATCH = 12   # 每步抽 12 条不同 Prompt（无放回）
NOISES_PER_PROMPT = 1    # 每条 Prompt 配 1 份噪声 -> 实际 batch = 12
STEPS = 5000             # 当前 140 张图快速验证步数（扩到几千张图后改为 20000）
WARMUP_STEPS = 500
LR = 2e-4
MIN_LR = 2e-5
CFG_DROP_PROB = 0.1
EMA_DECAY = 0.995
SAMPLE_EVERY = 500
SAVE_EVERY = 1000
MILESTONE_EVERY = 5000

# 小数据快速收敛配置（~25M 参数；扩到几千张图后可升回 dim=512, depth=10, num_heads=8）
MODEL_CFG = {
    "patch_size": 4,
    "dim": 384,
    "depth": 8,
    "num_heads": 6,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS, help="训练总步数（默认使用脚本内 STEPS）")
    parser.add_argument("--cache", type=Path, default=CACHE_PATH, help="训练特征缓存路径")
    parser.add_argument("--run-name", type=str, default=None, help="run 目录名称（留空使用时间戳）")
    parser.add_argument("--prompts-per-batch", type=int, default=PROMPTS_PER_BATCH)
    parser.add_argument("--noises-per-prompt", type=int, default=NOISES_PER_PROMPT)
    parser.add_argument("--txt-weight", type=float, default=5.0, help="漂移损失文本距离权重")
    parser.add_argument("--edge-loss-weight", type=float, default=0.0)
    parser.add_argument("--dino-neg-weight", type=float, default=1.0, help="DINO 负漂移权重（0 表示关闭）")
    parser.add_argument("--neg-queue-size", type=int, default=1024, help="DINO 生成特征负样本队列大小")
    parser.add_argument("--diversity-weight", type=float, default=0.0, help="同 prompt DINO 多样性 hinge 权重")
    parser.add_argument("--diversity-margin", type=float, default=0.1, help="同 prompt DINO hinge 最小余弦距离")
    parser.add_argument("--clip-diversity-weight", type=float, default=0.0, help="同 prompt CLIP 多样性 hinge 权重")
    parser.add_argument("--clip-diversity-margin", type=float, default=0.05, help="同 prompt CLIP hinge 最小余弦距离")
    parser.add_argument("--noise-recon-weight", type=float, default=0.0, help="噪声重建辅助损失权重")
    parser.add_argument("--noise-code-dim", type=int, default=16, help="噪声重建低维 code 维度")
    parser.add_argument(
        "--real-bank",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="语义正漂移是否使用全量真实特征库（默认开启）",
    )
    parser.add_argument("--pixel-use-neg", action="store_true", help="像素空间是否启用负漂移（默认关闭）")
    parser.add_argument(
        "--distinct-targets",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="同 prompt 多噪声是否配对该 prompt 组内不同真实图",
    )
    args = parser.parse_args()
    steps = args.steps
    prompts_per_batch = args.prompts_per_batch
    noises_per_prompt = args.noises_per_prompt

    device = "cuda"
    run_name = args.run_name if args.run_name else time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / run_name
    if run_dir.exists():
        raise FileExistsError(f"Run dir already exists: {run_dir}")
    sample_dir = run_dir / "samples"
    ckpt_dir = run_dir / "checkpoints"
    sample_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run dir: {run_dir}")

    metrics_path = run_dir / "metrics.csv"
    metrics_file = open(metrics_path, "w", encoding="utf-8", newline="")
    metrics_file.write(
        "step,lr,loss,l_rgb,l_vis,l_edge,l_div,d_same,div_sat_ratio,"
        "l_div_clip,d_same_clip,div_sat_ratio_clip,div_valid_ratio,"
        "l_noise,noise_cos,"
        "v_pos_norm,v_neg_norm,v_ratio,v_cos,v_net_norm,v_net_rms,"
        "w_pos_entropy,w_neg_entropy,w_pos_eff,w_neg_eff,grad_norm,elapsed_sec\n"
    )
    metrics_file.flush()
    print(f"Metrics CSV: {metrics_path}")

    drift_groups_path = run_dir / "drift_groups.csv"
    drift_groups_file = open(drift_groups_path, "w", encoding="utf-8", newline="")
    drift_groups_file.write("step,group,count,v_vis_norm_mean,v_vis_norm_max\n")
    drift_groups_file.flush()

    config_payload = {
        "steps": steps,
        "prompts_per_batch": prompts_per_batch,
        "noises_per_prompt": noises_per_prompt,
        "txt_weight": args.txt_weight,
        "edge_loss_weight": args.edge_loss_weight,
        "dino_neg_weight": args.dino_neg_weight,
        "neg_queue_size": args.neg_queue_size,
        "diversity_weight": args.diversity_weight,
        "diversity_margin": args.diversity_margin,
        "clip_diversity_weight": args.clip_diversity_weight,
        "clip_diversity_margin": args.clip_diversity_margin,
        "noise_recon_weight": args.noise_recon_weight,
        "noise_code_dim": args.noise_code_dim,
        "real_bank": args.real_bank,
        "distinct_targets": args.distinct_targets,
        "pixel_use_neg": args.pixel_use_neg,
        "model_cfg": MODEL_CFG,
        "lr": LR,
        "min_lr": MIN_LR,
        "cfg_drop_prob": CFG_DROP_PROB,
        "ema_decay": EMA_DECAY,
        "cache": str(args.cache),
    }
    (run_dir / "train_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    print(f"Loading cache from {args.cache} ...")
    data = torch.load(args.cache, map_location="cpu", weights_only=False)
    train_captions = data.get("captions", [])
    unique_captions, caption_to_gid, group_indices = build_caption_groups(
        train_captions, save_map_path=run_dir / "drift_group_map.json"
    )
    caption_to_indices = {c: group_indices[caption_to_gid[c]] for c in unique_captions}
    usable_captions = [c for c in unique_captions if len(caption_to_indices[c]) >= noises_per_prompt]
    use_distinct_targets = (
        args.distinct_targets
        and noises_per_prompt > 1
        and len(usable_captions) >= prompts_per_batch
    )
    if args.distinct_targets and not use_distinct_targets:
        print("[warn] distinct-targets requested but not enough repeated captions; fallback to legacy sampling")
    print(
        f"Distinct targets: {use_distinct_targets} | unique_captions={len(unique_captions)} "
        f"| usable_for_multi_noise={len(usable_captions)}"
    )

    # 消除 Qwen3 隐藏层的公共各向异性偏置
    tok_mean, pld_mean = center_text_features(data)

    N = data["images"].shape[0]
    meta = data["meta"]
    batch_size = prompts_per_batch * noises_per_prompt
    print(f"Samples: {N} | Batch: {prompts_per_batch} prompts x {noises_per_prompt} noises = {batch_size}")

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
        txt_weight=args.txt_weight,
        edge_loss_weight=args.edge_loss_weight,
        pixel_use_neg=args.pixel_use_neg,
        dino_use_neg=args.dino_neg_weight > 0,
        dino_neg_weight=args.dino_neg_weight,
        neg_queue_size=args.neg_queue_size,
        diversity_weight=args.diversity_weight,
        diversity_margin=args.diversity_margin,
        noises_per_prompt=noises_per_prompt,
        clip_diversity_weight=args.clip_diversity_weight,
        clip_diversity_margin=args.clip_diversity_margin,
        noise_recon_weight=args.noise_recon_weight,
        noise_code_dim=args.noise_code_dim,
    ).to(device)
    if args.real_bank:
        criterion.set_real_bank(data["real_vis_feats"], data["text_pooled"])
    print(
        f"Loss cfg: txt_weight={criterion.txt_weight} | pixel_use_neg={criterion.pixel_use_neg} "
        f"| dino_use_neg={criterion.dino_use_neg} | dino_neg_weight={criterion.dino_neg_weight} "
        f"| neg_queue_size={criterion.neg_queue_size} | real_bank={args.real_bank} "
        f"| edge_loss_weight={criterion.edge_loss_weight} "
        f"| diversity_weight={criterion.diversity_weight} | diversity_margin={criterion.diversity_margin} "
        f"| clip_diversity_weight={criterion.clip_diversity_weight} "
        f"| clip_diversity_margin={criterion.clip_diversity_margin} "
        f"| noise_recon_weight={criterion.noise_recon_weight} "
        f"| noise_code_dim={criterion.noise_code_dim} "
        f"| noises_per_prompt={criterion.noises_per_prompt}"
    )

    opt_params = list(model.parameters())
    if criterion.noise_head is not None:
        opt_params += list(criterion.noise_head.parameters())
        n_head = sum(p.numel() for p in criterion.noise_head.parameters()) / 1e6
        print(f"Noise recon head params: {n_head:.4f}M")
    optimizer = torch.optim.AdamW(opt_params, lr=LR, betas=(0.9, 0.95), weight_decay=1e-2)

    # 选 4 条参考 Prompt，每条配 2 份固定噪声（共 8 张预览）
    sample_idx = torch.linspace(0, N - 1, steps=min(4, N)).long()
    fixed_z = torch.randn(len(sample_idx) * 2, 3, meta["img_size"], meta["img_size"], device=device)
    real_ref = data["images"][sample_idx].float() / 255.0
    save_image(real_ref, sample_dir / "0000_real_ref.png", nrow=4)

    u_tok = data["uncond_tokens"].to(device)
    u_msk = data["uncond_mask"].to(device)
    u_pld = data["uncond_pooled"].to(device)

    start_time = time.time()
    pbar = tqdm(range(1, steps + 1), desc=f"Training PixelDrift ({prompts_per_batch}x{noises_per_prompt})")
    for step in pbar:
        cur_lr = get_lr(step, steps, LR, MIN_LR, WARMUP_STEPS)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if use_distinct_targets:
            # 每个 prompt 组选取组内不同真实图作为各噪声的配对目标
            group_order = torch.randperm(len(usable_captions))[:prompts_per_batch].tolist()
            idx_list = []
            for gi in group_order:
                cand = caption_to_indices[usable_captions[gi]]
                chosen = torch.randperm(len(cand))[:noises_per_prompt].tolist()
                idx_list.extend(cand[j] for j in chosen)
            idx = torch.tensor(idx_list, dtype=torch.long)
        else:
            # 无放回抽取 prompts_per_batch 条不同 Prompt，各配 noises_per_prompt 份独立噪声
            base_idx = torch.randperm(N)[:prompts_per_batch]
            idx = base_idx.repeat_interleave(noises_per_prompt)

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
            loss, metrics = criterion(gen_img, real_img, real_vis, t_pld, drop_mask=drop, z=z)

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        update_ema(ema_model, model, EMA_DECAY)

        elapsed = time.time() - start_time
        metrics_file.write(
            f"{step},{cur_lr:.8g},{metrics['loss']:.8g},{metrics['l_rgb']:.8g},"
            f"{metrics['l_vis']:.8g},{metrics['l_edge']:.8g},{metrics['l_div']:.8g},"
            f"{metrics['d_same']:.8g},{metrics['div_sat_ratio']:.8g},"
            f"{metrics['l_div_clip']:.8g},{metrics['d_same_clip']:.8g},"
            f"{metrics['div_sat_ratio_clip']:.8g},{metrics['div_valid_ratio']:.8g},"
            f"{metrics['l_noise']:.8g},{metrics['noise_cos']:.8g},"
            f"{metrics['v_pos_norm']:.8g},{metrics['v_neg_norm']:.8g},"
            f"{metrics['v_ratio']:.8g},{metrics['v_cos']:.8g},"
            f"{metrics['v_net_norm']:.8g},{metrics['v_net_rms']:.8g},"
            f"{metrics['w_pos_entropy']:.8g},{metrics['w_neg_entropy']:.8g},"
            f"{metrics['w_pos_eff']:.8g},{metrics['w_neg_eff']:.8g},"
            f"{float(grad_norm):.8g},{elapsed:.4f}\n"
        )
        metrics_file.flush()

        v_norms = metrics.get("v_vis_norms")
        if v_norms is not None and train_captions:
            gids = [caption_to_gid.get(train_captions[int(j)], -1) for j in idx]
            group_vals = {}
            for gid, val in zip(gids, v_norms.tolist()):
                group_vals.setdefault(gid, []).append(val)
            for gid, vals in group_vals.items():
                mean_v = sum(vals) / len(vals)
                max_v = max(vals)
                drift_groups_file.write(
                    f"{step},group_{gid},{len(vals)},{mean_v:.8g},{max_v:.8g}\n"
                )
            if step % 20 == 0:
                drift_groups_file.flush()

        if step % 20 == 0:
            pbar.set_postfix(
                loss=f"{metrics['loss']:.4f}",
                vis=f"{metrics['l_vis']:.4f}",
                rgb=f"{metrics['l_rgb']:.4f}",
                edge=f"{metrics['l_edge']:.4f}",
                div=f"{metrics['l_div']:.4f}",
                lr=f"{cur_lr:.1e}",
            )

        if step % SAMPLE_EVERY == 0 or step == steps:
            sample_preview(ema_model, data, fixed_z, sample_idx, sample_dir / f"step_{step:05d}.png", device)

        if step % SAVE_EVERY == 0 or step == steps:
            payload = save_checkpoint(
                ckpt_dir / "ckpt_latest.pt", step, model, ema_model, meta, MODEL_CFG, tok_mean, pld_mean
            )
            if step % MILESTONE_EVERY == 0:
                torch.save(payload, ckpt_dir / f"ckpt_step_{step:05d}.pt")

    metrics_file.close()
    drift_groups_file.close()
    print(f"训练完成！样图: {sample_dir} | 权重: {ckpt_dir} | 指标: {metrics_path} | 分组漂移: {drift_groups_path}")


if __name__ == "__main__":
    main()