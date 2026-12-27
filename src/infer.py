r"""
D:\PixelDrift\src\infer.py
加载本地 Qwen3-0.6B + 训练好的 EMA 权重，支持交互式输入中/英文 Prompt 单步出图。

用法：
  交互模式（推荐，加载一次连续测多句）：
    python src\infer.py
  单次命令行模式：
    python src\infer.py --prompt "1girl, solo, blue hair, night street" --num 4 --seed 42 --cfg 1.5
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from dit import PixelDriftingDiT

ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN_DIR = ROOT_DIR / "models/Qwen3-0.6B"
CACHE_PATH = ROOT_DIR / "data/cache/dataset_128.pt"
RUNS_DIR = ROOT_DIR / "outputs/runs"
CKPT_PATH = ROOT_DIR / "outputs/ckpt_latest.pt"
OUT_DIR = ROOT_DIR / "outputs/infer"

MAX_TEXT_LEN = 64


def resolve_default_ckpt() -> Path:
    """自动查找 outputs/runs 下最新的 ckpt_latest.pt，找不到则回退到 outputs/ckpt_latest.pt"""
    candidates = sorted(
        RUNS_DIR.glob("*/checkpoints/ckpt_latest.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else CKPT_PATH


def load_centering_stats(cache_path: Path, device: str):
    """兼容旧权重：从缓存复现 train.py 中的去均值偏移"""
    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    tok_mean = data["text_tokens"].float().mean(dim=(0, 1), keepdim=True).to(device)  # [1, 1, D]
    pld_mean = data["text_pooled"].float().mean(dim=0, keepdim=True).to(device)      # [1, D]
    return tok_mean, pld_mean


@torch.no_grad()
def encode_prompt(prompt: str, tokenizer, qwen, tok_mean, pld_mean, device: str):
    enc = tokenizer(
        [prompt],
        padding="max_length",
        truncation=True,
        max_length=MAX_TEXT_LEN,
        return_tensors="pt",
    ).to(device)
    out = qwen(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        output_hidden_states=True,
    )
    hidden = out.hidden_states[-2].float()
    mask = enc["attention_mask"].bool()

    mask_f = mask.unsqueeze(-1).float()
    pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
    pooled = F.normalize(pooled, dim=-1)

    t_tok = (hidden - tok_mean).to(dtype=torch.bfloat16)
    t_pld = F.normalize(pooled - pld_mean, dim=-1).to(dtype=torch.bfloat16)
    return t_tok, mask, t_pld


def save_nearest_grid(imgs_tensor: torch.Tensor, save_path: Path, scale: int = 4):
    """把 [B, 3, 128, 128] 拼成 2x2 / 1xN 清晰 NEAREST 网格"""
    B, _, H, W = imgs_tensor.shape
    arr = ((imgs_tensor.float().clamp(-1, 1) + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    pils = [Image.fromarray(arr[i]).resize((W * scale, H * scale), Image.Resampling.NEAREST) for i in range(B)]

    cols = 2 if B >= 2 else 1
    rows = (B + cols - 1) // cols
    cw, ch = W * scale, H * scale
    grid = Image.new("RGB", (cols * cw, rows * ch), (18, 18, 18))
    for i, im in enumerate(pils):
        r, c = divmod(i, cols)
        grid.paste(im, (c * cw, r * ch))
    grid.save(save_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="", help="留空则进入交互式连续输入模式")
    parser.add_argument("--num", type=int, default=4, help="每次生成的张数")
    parser.add_argument("--seed", type=int, default=-1, help="-1 为随机种子")
    parser.add_argument("--cfg", type=float, default=1.0, help="无分类器引导强度（1.0 关闭，建议 1.2~2.0）")
    parser.add_argument("--scale", type=int, default=4, help="NEAREST 网格放大倍数")
    parser.add_argument("--ckpt", type=Path, default=None, help="模型权重路径（留空自动加载最新一次训练的 ckpt_latest.pt）")
    args = parser.parse_args()

    device = "cuda"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.ckpt if args.ckpt is not None else resolve_default_ckpt()
    print(f"[1/3] 加载 PixelDriftingDiT EMA 权重 ({ckpt_path})...")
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
        print("[2/3] 从 checkpoint 加载训练均值偏移...")
        tok_mean = ckpt["tok_mean"].float().to(device)
        pld_mean = ckpt["pld_mean"].float().to(device)
    else:
        print(f"[2/3] checkpoint 未包含均值统计，回退加载缓存 ({CACHE_PATH})...")
        tok_mean, pld_mean = load_centering_stats(CACHE_PATH, device)

    print(f"[3/3] 加载本地 Qwen3-0.6B ({QWEN_DIR})...")
    tokenizer = AutoTokenizer.from_pretrained(str(QWEN_DIR))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = AutoModel.from_pretrained(str(QWEN_DIR)).to(device, dtype=torch.bfloat16).eval()

    # 预编码空文本条件，供 CFG 推理使用
    u_tok, u_msk, u_pld = encode_prompt("", tokenizer, qwen, tok_mean, pld_mean, device)
    print(f"就绪！（已加载 step={ckpt['step']} 的 EMA 权重 | cfg={args.cfg:g}）\n")

    @torch.no_grad()
    def run_once(prompt: str, num: int, seed: int, cfg: float):
        t_tok, t_msk, t_pld = encode_prompt(prompt, tokenizer, qwen, tok_mean, pld_mean, device)
        t_tok = t_tok.expand(num, -1, -1)
        t_msk = t_msk.expand(num, -1)
        t_pld = t_pld.expand(num, -1)

        gen = torch.Generator(device=device)
        if seed >= 0:
            gen.manual_seed(seed)
        else:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen.manual_seed(seed)

        z = torch.randn(num, 3, meta["img_size"], meta["img_size"], device=device, generator=gen)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if cfg != 1.0:
                z_in = torch.cat([z, z], dim=0)
                tok_in = torch.cat([t_tok, u_tok.expand(num, -1, -1)], dim=0)
                msk_in = torch.cat([t_msk, u_msk.expand(num, -1)], dim=0)
                pld_in = torch.cat([t_pld, u_pld.expand(num, -1)], dim=0)
                out_cond, out_uncond = model(z_in, tok_in, msk_in, pld_in).chunk(2, dim=0)
                out_img = (out_uncond.float() + cfg * (out_cond.float() - out_uncond.float())).clamp(-1, 1)
            else:
                out_img = model(z, t_tok, t_msk, t_pld)  # 严格 1 步直出
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        stamp = time.strftime("%H%M%S")
        cfg_tag = f"_cfg{cfg:g}" if cfg != 1.0 else ""
        save_path = OUT_DIR / f"{stamp}_s{seed}{cfg_tag}.png"
        save_nearest_grid(out_img, save_path, scale=args.scale)
        print(f"单步生成 {num} 张完成！纯 DiT 耗时: {dt_ms:.1f} ms | 已保存 -> {save_path}")

    if args.prompt:
        run_once(args.prompt, args.num, args.seed, args.cfg)
        return

    print("进入交互模式：输入任意中文或英文 Prompt 回车即可出图（输入 q 退出）")
    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt or prompt.lower() in {"q", "quit", "exit"}:
            break
        run_once(prompt, args.num, args.seed, args.cfg)


if __name__ == "__main__":
    main()