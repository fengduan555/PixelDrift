# PixelDrift

像素风「单步」文本到图像生成实验项目。基于 **DiT + Drifting Loss（漂移模型）**，探索在**一步前向**内直接从随机噪声生成 128×128 像素画，并系统性复现与消融了从 `v0` 到 `v7` 的多代漂移场训练方案。

> 完整的 22 组量化实验数据、视觉诊断与踩坑复盘请见 **[EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)**。

---

## 特性与演进

- **单步直出**：`PixelDriftingDiT`（`patch_size=4`、AdaLN 语义调制、Qwen3 Cross-Attention、Nearest + Replicate 卷积解码头），支持可选 `use_noise_cond`（style codebook + 粗噪声注入 AdaLN）。
- **多代 Drifting Loss 实现**：
  - `v0 ~ v4`（`drifting_loss.py`）：多尺度像素漂移 + DINOv2 全量特征库 / 负样本队列 + DINO/CLIP 多样性 hinge + 噪声重建头。
  - `v5a ~ v5b`（`drifting_loss_v5.py`）：per-group 独立条件漂移 + DINOv2 CLS & 8×8 Patch 双分支 + 自适应中位数带宽。
  - `v5c ~ v7`（`drifting_loss_v5c.py`）：原论文式特征尺度归一化、多温度对称亲和核、按温度归一化漂移力，及可选 Sobel 边缘与 CLIP 对齐项。
- **完整实验与评估闭环**：内置 `metrics.csv` / `drift_groups.csv` 动力学日志、`plot_loss.py` 曲线绘制，以及 `eval_metrics.py` / `eval_group.py`（KID、CLIPScore、组内/组间多样性）。

---

## 项目结构

```text
PixelDrift/
├── EXPERIMENT_REPORT.md              # v0 ~ v7 全量实验复盘与量化报告
├── README.md
├── solution.txt                      # 迭代实验记录笔记
├── src/
│   ├── dit.py                        # PixelDriftingDiT（含可选 use_noise_cond）
│   ├── train_utils.py                # 公共训练工具（LR、EMA、去均值、分组、预览、存档）
│   ├── cache_features.py             # 基础特征缓存（Qwen3-0.6B + DINOv2 CLS）
│   ├── cache_features_v5.py          # v5 特征缓存（新增 DINOv2 8×8 Patch 特征）
│   ├── drifting_loss.py              # v0 ~ v4 联合漂移损失
│   ├── drifting_loss_v5.py           # v5a/v5b 分组条件漂移损失
│   ├── drifting_loss_v5c.py          # v5c ~ v7 论文式归一化对称漂移损失
│   ├── train.py                      # v0 ~ v4 训练入口
│   ├── train_v5.py                   # v5a/v5b 训练入口
│   ├── train_v5c.py                  # v5c ~ v7 训练入口
│   ├── infer.py                      # 单步推理脚本（支持交互 / CLI / --cfg / --ckpt）
│   ├── process_anime_pixel_art.py    # anime-pixel-art-2 数据集清洗与 128px 裁剪
│   ├── build_group_dataset.py        # 6 角色多图分组实验集构建
│   ├── eval_metrics.py               # KID / CLIPScore / 多样性通用评估
│   ├── eval_group.py                 # 分组实验专用评估（对齐 group_val）
│   └── plot_loss.py                  # 训练 loss 曲线绘制（兼容 v0 ~ v7）
├── data/                             # （已忽略）原始数据与特征缓存
├── models/                           # （已忽略）本地 Qwen3-0.6B / CLIP 权重
└── outputs/                          # （已忽略）各次实验 runs / samples / checkpoints / infer
```

---

## 环境依赖

- Python 3.10+、NVIDIA GPU + CUDA 版 PyTorch（使用 `bfloat16` 混合精度）
- 依赖包：`torchvision`、`timm`、`transformers`、`Pillow`、`numpy`、`tqdm`、`pyarrow`、`matplotlib`

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install timm transformers Pillow numpy tqdm pyarrow matplotlib
```

---

## 快速开始

> `data/`、`models/`、`outputs/`、`logs/` 均在 `.gitignore` 中被忽略。本地需准备 `models/Qwen3-0.6B/`（如启用 CLIP 评估或对齐，还需 `models/clip-vit-base-patch32/`）。

### 1. 预处理与特征缓存
```bash
# 基础缓存（data/raw -> data/cache/dataset_128.pt）
python src/cache_features.py

# 分组实验 v5 缓存（含 DINOv2 CLS + 8×8 patch）
python src/cache_features_v5.py --raw-dir data/group_experiment/train_raw --cache-path data/group_experiment/dataset_v5.pt
```

### 2. 训练
```bash
# 基础训练（输出至 outputs/runs/<run_name>/）
python src/train.py --steps 5000 --run-name exp_base

# v5c ~ v7 论文式归一化漂移训练
python src/train_v5c.py --run-name exp_v5c --steps 2000 --use-noise-cond
```

### 3. 评估与可视化
```bash
# 绘制最新或指定实验的 loss 曲线
python src/plot_loss.py --csv outputs/runs/<run_name>/metrics.csv

# 分组实验量化评估（KID / CLIPScore / 组内与组间多样性）
python src/eval_group.py --ckpt outputs/runs/<run_name>/checkpoints/ckpt_latest.pt
```

### 4. 单步推理
```bash
# 交互模式（自动定位 outputs/runs/ 下最新权重）
python src/infer.py

# 命令行单次模式
python src/infer.py --prompt "pixel art, 1girl, solo, blue hair" --num 4 --seed 42 --cfg 1.0
```

---

## 许可证与致谢

- **代码**：采用 [MIT License](https://opensource.org/licenses/MIT)。
- **数据与权重**：训练图像与生成权重可能包含第三方角色 IP，**仅供个人学习与研究使用，不得商用或再分发**。
- **致谢**：[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)、[DINOv2](https://github.com/facebookresearch/dinov2) / [timm](https://github.com/huggingface/pytorch-image-models)、[CLIP](https://huggingface.co/openai/clip-vit-base-patch32)。
