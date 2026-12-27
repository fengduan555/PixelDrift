r"""
处理 nullHawk/anime-pixel-art-2 数据集：
  - 保留所有内容分级（不按 rating 过滤）
  - 清理 caption 中的分级前缀/重复 tag
  - 过滤包含 watermark / signature / blurry 等明显缺陷 tag 的样本
  - 精确去重
  - 统一中心裁剪/最近邻缩放到 128x128
  - 生成 group_tag（最后一个内容 tag，通常为角色名）
  - 按确定性 hash 划分 train / val（95% / 5%）

输出：
  data/anime_pixel_art_2_128/
    train.parquet
    val.parquet
    stats.json
    README.md
"""

import argparse
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT_DIR / "data" / "anime_pixel_art_2" / "data"
DEFAULT_OUT = ROOT_DIR / "data" / "anime_pixel_art_2_128"

RATING_TOKENS = {"general", "sensitive", "questionable", "explicit"}
DROP_TAGS = {
    "watermark",
    "sample watermark",
    "signature",
    "character signature",
    "artist logo",
    "instagram logo",
    "patreon logo",
    "twitter logo",
    "english text",
    "korean text",
    "chinese text",
    "twitter username",
    "instagram username",
    "patreon username",
    "blurry",
    "motion blur",
}

IMAGE_SCHEMA = pa.struct([
    pa.field("bytes", pa.binary()),
    pa.field("path", pa.string()),
])
SCHEMA = pa.schema([
    pa.field("id", pa.string()),
    pa.field("image", IMAGE_SCHEMA),
    pa.field("tags", pa.string()),
    pa.field("tag_list", pa.list_(pa.string())),
    pa.field("rating", pa.string()),
    pa.field("group_tag", pa.string()),
    pa.field("width", pa.int32()),
    pa.field("height", pa.int32()),
    pa.field("source_row", pa.int64()),
])


def clean_tags(raw_tags: str):
    """返回 (rating, tag_list)。"""
    tokens = [t.strip() for t in raw_tags.split(",") if t.strip()]
    rating = "unknown"
    if tokens and tokens[0].lower() in RATING_TOKENS:
        rating = tokens[0].lower()
        tokens = tokens[1:]
    tags = []
    seen = set()
    for t in tokens:
        t = t.strip().lower()
        t = t.replace("\\(", "(").replace("\\)", ")")
        t = re.sub(r"\s+", " ", t)
        if not t or t in RATING_TOKENS or t in seen:
            continue
        seen.add(t)
        tags.append(t)
    return rating, tags


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--val-mod", type=int, default=20, help="1/N 样本进入验证集（默认 20 => 5%）")
    parser.add_argument("--no-quality-filter", action="store_true", help="不过滤 watermark/signature/blurry 等 tag")
    args = parser.parse_args()

    files = sorted(args.input.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)

    stats = {
        "input_files": len(files),
        "total_rows": 0,
        "dropped_noise": 0,
        "dropped_duplicate": 0,
        "dropped_empty_tags": 0,
        "kept": 0,
        "train": 0,
        "val": 0,
        "rating_counts": Counter(),
        "noise_tag_counts": Counter(),
        "group_counts": Counter(),
        "tag_counts": Counter(),
        "avg_tags": 0.0,
        "size": args.size,
        "val_mod": args.val_mod,
        "quality_filter": not args.no_quality_filter,
    }

    train_writer = pq.ParquetWriter(args.output / "train.parquet", SCHEMA)
    val_writer = pq.ParquetWriter(args.output / "val.parquet", SCHEMA)
    seen_hashes = set()
    seen_ids = set()
    batch = {"train": [], "val": []}
    total_tags = 0
    source_row = 0

    def flush(split):
        if not batch[split]:
            return
        rows = batch[split]
        arrays = {
            "id": [r["id"] for r in rows],
            "image": [{"bytes": r["bytes"], "path": r["path"]} for r in rows],
            "tags": [r["tags"] for r in rows],
            "tag_list": [r["tag_list"] for r in rows],
            "rating": [r["rating"] for r in rows],
            "group_tag": [r["group_tag"] for r in rows],
            "width": [r["width"] for r in rows],
            "height": [r["height"] for r in rows],
            "source_row": [r["source_row"] for r in rows],
        }
        table = pa.table(arrays, schema=SCHEMA)
        (train_writer if split == "train" else val_writer).write_table(table)
        batch[split] = []

    for fi, path in enumerate(files):
        print(f"[{fi + 1}/{len(files)}] {path.name}")
        pf = pq.ParquetFile(path)
        # 分块读取，避免一次性把整个分片的图片载入内存
        for rb in pf.iter_batches(batch_size=512, columns=["image", "tags"]):
            images = rb.column(0).to_pylist()
            tags_col = rb.column(1).to_pylist()
            for img_struct, raw_tags in zip(images, tags_col):
                stats["total_rows"] += 1
                image_bytes = img_struct["bytes"] if isinstance(img_struct, dict) else img_struct
                sha = hashlib.sha256(image_bytes).hexdigest()
                if sha in seen_hashes:
                    stats["dropped_duplicate"] += 1
                    source_row += 1
                    continue

                rating, tags = clean_tags(raw_tags or "")
                stats["rating_counts"][rating] += 1

                if not tags:
                    stats["dropped_empty_tags"] += 1
                    source_row += 1
                    continue

                if not args.no_quality_filter:
                    bad = [t for t in tags if t in DROP_TAGS]
                    if bad:
                        stats["dropped_noise"] += 1
                        for t in bad:
                            stats["noise_tag_counts"][t] += 1
                        source_row += 1
                        continue

                img = Image.open(io.BytesIO(image_bytes))
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img = center_crop_square(img)
                img = img.resize((args.size, args.size), Image.Resampling.NEAREST)
                png = to_png_bytes(img)

                sample_id = f"apa2_{source_row:06d}"
                if sample_id in seen_ids:
                    source_row += 1
                    continue
                seen_hashes.add(sha)
                seen_ids.add(sample_id)

                split = "val" if (source_row % args.val_mod == 0) else "train"
                tags_str = ", ".join(tags)
                group_tag = tags[-1]
                record = {
                    "id": sample_id,
                    "bytes": png,
                    "path": f"{split}/{sample_id}.png",
                    "tags": tags_str,
                    "tag_list": tags,
                    "rating": rating,
                    "group_tag": group_tag,
                    "width": args.size,
                    "height": args.size,
                    "source_row": source_row,
                }
                batch[split].append(record)
                stats[split] += 1
                stats["kept"] += 1
                stats["group_counts"][group_tag] += 1
                stats["tag_counts"].update(tags)
                total_tags += len(tags)
                if len(batch[split]) >= 512:
                    flush(split)
                source_row += 1

    flush("train")
    flush("val")
    train_writer.close()
    val_writer.close()

    stats["avg_tags"] = total_tags / max(1, stats["kept"])
    stats["unique_groups"] = len(stats["group_counts"])
    stats["top_groups"] = stats["group_counts"].most_common(30)
    stats["top_tags"] = stats["tag_counts"].most_common(40)
    stats["rating_counts"] = dict(stats["rating_counts"])
    stats["noise_tag_counts"] = dict(stats["noise_tag_counts"])
    stats["group_counts"] = dict(stats["group_counts"])
    stats["tag_counts"] = dict(stats["tag_counts"])

    (args.output / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = f"""# anime-pixel-art-2 processed (128x128)

由 `nullHawk/anime-pixel-art-2` 处理得到，保留全部内容分级。

## 处理规则
- 图片统一中心裁剪 + 最近邻缩放到 {args.size}x{args.size} RGB
- caption 去除重复 tag、空白，以及 rating 前缀 token（general/sensitive/questionable/explicit）
- rating 第一 token 单独保存在 `rating` 字段
- 过滤缺陷 tag（watermark/signature/text/blurry 等）：{not args.no_quality_filter}
- 按原始图片 bytes sha256 精确去重
- train/val 划分：source_row % {args.val_mod} == 0 进入 val

## 字段
- id: 样本 id
- image: struct<bytes: png, path: 逻辑路径>
- tags: 清理后的 comma-separated caption
- tag_list: tag 列表
- rating: 原始内容分级
- group_tag: 最后一个内容 tag（通常为角色名，用于同角色/同 prompt 组）
- width / height: {args.size}
- source_row: 原始全局行号

## 统计
- 输入行数: {stats['total_rows']}
- 保留: {stats['kept']}（train {stats['train']} / val {stats['val']}）
- 去重: {stats['dropped_duplicate']}
- 质量 tag 过滤: {stats['dropped_noise']}
- 平均 tag 数: {stats['avg_tags']:.2f}
- 不同 group_tag 数: {stats['unique_groups']}
"""
    (args.output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("group_counts", "tag_counts", "top_groups", "top_tags")}, ensure_ascii=False, indent=2))
    print("Top groups:", stats["top_groups"][:15])
    print("Saved ->", args.output)


if __name__ == "__main__":
    main()
