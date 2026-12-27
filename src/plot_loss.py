r"""
读取训练指标 metrics.csv 并绘制漂移损失曲线。
用法：
  python src/plot_loss.py
  python src/plot_loss.py --csv outputs/runs/run_xxx/metrics.csv --smooth 20 --out outputs/runs/run_xxx/loss_curve.png
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT_DIR / "outputs" / "runs"

COLUMNS = [
    "step", "lr", "loss",
    # v0 ~ v4
    "l_rgb", "l_vis", "l_edge", "l_div", "l_div_clip", "l_noise",
    # v5a / v5b
    "l_drift_cls", "l_drift_patch", "l_pixel",
    # v5c / v6 / v7
    "l_drift_patch8", "l_drift_pool8", "l_drift_pool4", "l_clip_align",
    "grad_norm", "elapsed_sec",
]


def find_latest_csv() -> Path:
    candidates = sorted(
        RUNS_DIR.glob("*/metrics.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No metrics.csv found under {RUNS_DIR}")
    return candidates[0]


def read_metrics(path: Path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("step"):
                rows.append(row)
    if not rows:
        raise ValueError(f"Empty metrics file: {path}")

    data = {}
    for col in COLUMNS:
        if col in rows[0]:
            data[col] = np.array([float(r[col]) for r in rows], dtype=float)
    return data


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(y) <= 1:
        return y
    window = min(window, len(y))
    kernel = np.ones(window) / window
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(y, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def summarize(name: str, y: np.ndarray):
    first = y[0]
    last = y[-1]
    tail = y[-min(50, len(y)):].mean()
    drop = (first - tail) / first * 100.0 if first != 0 else float("nan")
    print(f"{name:<7} 起始={first:.6g}  结束={last:.6g}  末50步均值={tail:.6g}  降幅={drop:.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=None, help="metrics.csv 路径（留空自动选最新 run）")
    parser.add_argument("--out", type=Path, default=None, help="输出 PNG 路径（默认同目录 loss_curve.png）")
    parser.add_argument("--smooth", type=int, default=None, help="滑动平均窗口（默认 steps//25，最小 5）")
    parser.add_argument("--logy", action="store_true", help="总 loss 使用对数 y 轴")
    args = parser.parse_args()

    csv_path = args.csv if args.csv is not None else find_latest_csv()
    out_path = args.out if args.out is not None else csv_path.parent / "loss_curve.png"
    data = read_metrics(csv_path)

    steps = data["step"]
    n = len(steps)
    window = args.smooth if args.smooth is not None else max(5, n // 25)
    window = max(1, min(window, n))

    fig, (ax_loss, ax_parts) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    if "loss" in data:
        loss = data["loss"]
        ax_loss.plot(steps, loss, color="tab:blue", alpha=0.25, linewidth=0.9, label="loss (raw)")
        ax_loss.plot(steps, smooth(loss, window), color="tab:blue", linewidth=2.0, label=f"loss (MA {window})")
        if args.logy:
            ax_loss.set_yscale("log")
        summarize("loss", loss)
    ax_loss.set_ylabel("loss")
    ax_loss.set_title(f"PixelDrift training loss - {csv_path.parent.name} (steps={int(steps[-1])})")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(loc="upper right")

    part_styles = [
        # v0 ~ v4
        ("l_rgb", "tab:orange", "l_rgb"),
        ("l_vis", "tab:green", "l_vis"),
        ("l_div", "tab:purple", "l_div"),
        ("l_div_clip", "tab:pink", "l_div_clip"),
        ("l_noise", "tab:brown", "l_noise"),
        # v5 / v5c / v6 / v7
        ("l_drift_cls", "tab:green", "l_drift_cls"),
        ("l_drift_patch", "tab:purple", "l_drift_patch"),
        ("l_drift_patch8", "tab:purple", "l_drift_patch8"),
        ("l_drift_pool8", "tab:orange", "l_drift_pool8"),
        ("l_drift_pool4", "tab:olive", "l_drift_pool4"),
        ("l_pixel", "tab:orange", "l_pixel"),
        ("l_clip_align", "tab:cyan", "l_clip_align"),
        # shared
        ("l_edge", "tab:red", "l_edge"),
    ]
    disabled_cols = []
    for col, color, label in part_styles:
        if col not in data:
            continue
        y = data[col]
        if np.all(y == 0):
            disabled_cols.append(col)
            continue
        ax_parts.plot(steps, y, color=color, alpha=0.25, linewidth=0.9, label=f"{label} (raw)")
        ax_parts.plot(steps, smooth(y, window), color=color, linewidth=2.0, label=f"{label} (MA {window})")
        summarize(col, y)
    if disabled_cols:
        ax_parts.text(
            0.01, 0.94, f"disabled (=0): {', '.join(disabled_cols)}",
            transform=ax_parts.transAxes, ha="left", va="top", fontsize=9, color="0.4",
        )

    ax_parts.set_xlabel("step")
    ax_parts.set_ylabel("component loss")
    ax_parts.grid(alpha=0.3)
    ax_parts.legend(loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"曲线已保存 -> {out_path}")


if __name__ == "__main__":
    main()
