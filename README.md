# PixelDrift

像素风「单步」文本到图像生成项目。基于 **DiT + Drifting Loss**，在**一步**内从随机噪声直接生成 128×128 像素图（而非多步去噪扩散），训练信号来自「漂移损失（Drifting Loss）」。

---

## 特性

- **单步直出**：无需多步采样，一次前向即出图，推理延迟低。
- **Qwen3 文本编码**：使用本地 Qwen3-0.6B 倒数第二层隐藏状态作为文本 token 特征，并额外提供归一化 pooled 向量。
- **DINOv2 视觉漂移**：冻结的 DINOv2-Small 提取真实图语义特征，作为特征空间漂移场。
- **多尺度像素损失**：在 pool 8/4/2/1 多个尺度上联合约束像素漂移。
- **EMA + CFG Dropout**：指数滑动平均稳定生成质量，训练时随机丢弃文本条件以支持无分类器引导。

---

## 项目结构

```
PixelDrift/
├── data/
│   ├── raw/                 # 原始数据：char_*.png 与同名 .txt（tag 描述）
│   └── cache/               # 预处理缓存 dataset_128.pt
├── models/
│   └── Qwen3-0.6B/          # 本地文本编码器
├── outputs/
│   ├── ckpt_latest.pt       # 最新训练权重（含 model / ema / meta）
│   ├── samples/             # 训练过程预览图
│   └── infer/               # 推理输出图
├── src/
│   ├── cache_features.py    # 离线预处理：图像缩放 + 文本/视觉特征提取
│   ├── dit.py               # PixelDriftingDiT 模型定义
│   ├── drifting_loss.py     # JointDriftingLoss 漂移损失
│   ├── train.py             # 训练脚本
│   └── infer.py             # 推理脚本（交互 / 命令行）
├── logs/
└── README.md
```

### 各脚本职责

| 文件 | 说明 |
| --- | --- |
| `src/cache_features.py` | 将 `data/raw` 中图像中心裁剪并缩放到 128×128（NEAREST），用 Qwen3 提取文本特征、用 DINOv2-Small 提取真实图视觉特征，缓存为 `data/cache/dataset_128.pt`。 |
| `src/dit.py` | `PixelDriftingDiT`：patch_size=4 的 DiT，AdaLN 语义调制 + 对文本 token 的 cross-attention，最近邻卷积上采样解码器。 |
| `src/drifting_loss.py` | `JointDriftingLoss`：多尺度像素漂移 + DINOv2 特征漂移，并按文本相似度加权。 |
| `src/train.py` | AdamW + warmup/cosine 学习率、CFG dropout、EMA、周期采样与存档。 |
| `src/infer.py` | 加载本地 Qwen3-0.6B 与训练好的 EMA 权重，交互式或命令行单步出图。 |

---

## 环境依赖

- Python 3.10+
- PyTorch（CUDA 版本，使用 `bfloat16` 混合精度）
- 其余依赖：`torchvision`、`timm`、`transformers`、`Pillow`、`numpy`、`tqdm`

安装示例：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install timm transformers Pillow numpy tqdm
```

> 需要 NVIDIA GPU。默认训练配置约 55M 参数，若显存不足（如 8GB 报 OOM），可调小 `train.py` 中的 `dim`（如改回 384）或减小 `PROMPTS_PER_BATCH`。

---

## 快速开始

> **版本控制说明**：`data/`、`models/`、`outputs/`、`logs/` 已被 `.gitignore` 忽略，不会上传仓库。克隆本项目后需按下方步骤自行准备数据与模型。

### 1. 准备数据

将图片与描述放入 `data/raw/`，要求按文件名一一对应：

```
data/raw/
├── char_10004763.png
├── char_10004763.txt   # 与图片同名的 tag 描述
├── char_10016312.png
├── char_10016312.txt
└── ...
```

- 描述为逗号分隔的 tag 文本（Danbooru 风格）。
- 预处理会自动去除旧 LoRA 触发词前缀 `px_style`。

### 2. 放置文本编码器

将 Qwen3-0.6B 权重放入 `models/Qwen3-0.6B/`（需包含 `config.json`、`tokenizer.json`、`model.safetensors` 等）。

### 3. 配置路径

⚠️ 当前脚本内路径写死为 Windows 绝对路径（`D:/PixelDrift/...`），请按实际部署位置修改以下文件顶部的常量：

- `src/cache_features.py`：`RAW_DIR`、`QWEN_DIR`、`CACHE_PATH`
- `src/train.py`：`CACHE_PATH`、`OUT_DIR`
- `src/infer.py`：`QWEN_DIR`、`CACHE_PATH`、`CKPT_PATH`、`OUT_DIR`

### 4. 预处理特征

```bash
python src/cache_features.py
```

生成 `data/cache/dataset_128.pt`（含图像、文本 token/mask/pooled、视觉特征及空文本条件）。

### 5. 训练

```bash
python src/train.py
```

训练中会周期性将预览图写入 `outputs/samples/`，并按间隔保存 `outputs/ckpt_latest.pt`。

### 6. 推理

交互模式（加载一次连续测多句）：

```bash
python src/infer.py
```

命令行单次模式：

```bash
python src/infer.py --prompt "1girl, solo, blue hair, night street" --num 4 --seed 42
```

生成结果以 NEAREST 放大网格保存到 `outputs/infer/`。

---

## 训练说明

`src/train.py` 中的主要超参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `PROMPTS_PER_BATCH` | 8 | 每步采样的不同 Prompt 数 |
| `NOISES_PER_PROMPT` | 2 | 每条 Prompt 配的独立噪声数，实际 batch = 16 |
| `STEPS` | 20000 | 训练总步数（小数据试跑可调小至 5000） |
| `WARMUP_STEPS` | 500 | 学习率 warmup 步数 |
| `LR` / `MIN_LR` | 2e-4 / 2e-5 | 余弦退火学习率上下界 |
| `CFG_DROP_PROB` | 0.1 | 文本条件丢弃概率 |
| `EMA_DECAY` | 0.995 | EMA 衰减系数 |
| `SAMPLE_EVERY` | 500 | 采样预览间隔 |
| `SAVE_EVERY` | 1000 | 存档间隔 |

模型容量（`MODEL_CFG`）：`patch_size=4, dim=512, depth=10, num_heads=8`（约 55M 参数）。

`outputs/samples/` 中预览图上下两排为同一组 Prompt 搭配两份不同噪声，用于直观检查生成多样性。

---

## 输出产物

| 路径 | 内容 |
| --- | --- |
| `outputs/ckpt_latest.pt` | 最新 checkpoint：`model`、`ema`、`meta`、`model_cfg` 及文本均值偏移统计 |
| `outputs/samples/` | 训练过程采样预览 |
| `outputs/infer/` | 推理生成图 |

---

## 许可证

- **代码**：本项目代码采用 [MIT License](https://opensource.org/licenses/MIT)。
- **数据与权重**：`data/raw/` 下的训练图像、`outputs/` 中的模型权重与生成图可能包含第三方角色 IP，**仅供个人学习与研究使用，不得商用或再分发**。它们不在 MIT 许可证覆盖范围内。

---

## 致谢

- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)（Apache-2.0）— 文本编码
- [DINOv2](https://github.com/facebookresearch/dinov2) / [timm](https://github.com/huggingface/pytorch-image-models)（Apache-2.0）— 视觉特征
