r"""
从处理后的 anime_pixel_art_2_128 中按 group_tag 构建多图角色小组实验数据。

输出：
  data/group_experiment/
    train_raw/char_XXXXXX.png + .txt   # 供 cache_features.py 使用
    group_train.parquet
    group_val.parquet
    group_prompts.json
    stats.json
"""

import argparse
import io
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT_DIR / "data" / "anime_pixel_art_2_128"
DEFAULT_OUT = ROOT_DIR / "data" / "group_experiment"

DEFAULT_GROUPS = [
    "souryuu asuka langley",
    "makima (chainsaw man)",
    "reze (chainsaw man)",
    "frieren",
    "ayanami rei",
    "2b (nier:automata)",
]

IMAGE_SCHEMA = pa.struct([
    pa.field("bytes", pa.binary()),
    pa.field("path", pa.string()),
])
SCHEMA = pa.schema([
    pa.field("id", pa.string()),
    pa.field("image", IMAGE_SCHEMA),
    pa.field("tags", pa.string()),
    pa.field("original_tags", pa.string()),
    pa.field("group_tag", pa.string()),
    pa.field("rating", pa.string()),
    pa.field("width", pa.int32()),
    pa.field("height", pa.int32()),
    pa.field("source_row", pa.int64()),
])


def build_prompt(group_tag: str, records, threshold: float = 0.6, max_tags: int = 12):
    n = len(records)
    freq = Counter()
    for r in records:
        freq.update(r["tag_list"])
    shared = [(t, c) for t, c in freq.items() if t != group_tag and c / max(1, n) >= threshold]
    shared.sort(key=lambda x: (-x[1], x[0]))
    shared_tags = [t for t, _ in shared[:max_tags]]
    parts = ["pixel art"] + shared_tags + [group_tag]
    return ", ".join(parts)


def write_parquet(rows, path: Path):
    arrays = {
        "id": [r["id"] for r in rows],
        "image": [{"bytes": r["image"]["bytes"], "path": r["image"]["path"]} for r in rows],
        "tags": [r["tags"] for r in rows],
        "original_tags": [r["original_tags"] for r in rows],
        "group_tag": [r["group_tag"] for r in rows],
        "rating": [r["rating"] for r in rows],
        "width": [128] * len(rows),
        "height": [128] * len(rows),
        "source_row": [r["source_row"] for r in rows],
    }
    pq.write_table(pa.table(arrays, schema=SCHEMA), path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_IN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--groups", nargs="*", default=DEFAULT_GROUPS)
    parser.add_argument("--train-per-group", type=int, default=150)
    parser.add_argument("--val-per-group", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()

    out = args.output_dir
    raw_dir = out / "train_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_table = pq.read_table(args.input_dir / "train.parquet").to_pylist()
    val_table = pq.read_table(args.input_dir / "val.parquet").to_pylist()
    train_by_group = {}
    val_by_group = {}
    for r in train_table:
        train_by_group.setdefault(r["group_tag"], []).append(r)
    for r in val_table:
        val_by_group.setdefault(r["group_tag"], []).append(r)

    rng = random.Random(args.seed)
    selected_train, selected_val = [], []
    group_info = {}
    for gi, group_tag in enumerate(args.groups):
        tr_all = train_by_group.get(group_tag, [])
        va_all = val_by_group.get(group_tag, [])
        if not tr_all:
            print(f"[skip] no train images for group: {group_tag}")
            continue
        prompt = build_prompt(group_tag, tr_all, threshold=args.threshold)
        tr = rng.sample(tr_all, min(args.train_per_group, len(tr_all)))
        va = rng.sample(va_all, min(args.val_per_group, len(va_all)))
        add_val = args.val_per_group - len(va)
        if add_val > 0 and len(tr_all) > len(tr):
            # 如果 val 不够，从 train 组剩余图片里补
            used = {r["id"] for r in tr}
            rest = [r for r in tr_all if r["id"] not in used]
            va_extra = rng.sample(rest, min(add_val, len(rest)))
            va += va_extra
        group_info[group_tag] = {
            "prompt": prompt,
            "train_count": len(tr),
            "val_count": len(va),
            "total_train_pool": len(tr_all),
            "total_val_pool": len(va_all),
        }
        print(f"[{group_tag}] train={len(tr)} val={len(va)} prompt={prompt}")
        for r in tr:
            r["tags"] = prompt
            r["original_tags"] = ", ".join(r["tag_list"])
            selected_train.append(r)
        for r in va:
            r["tags"] = prompt
            r["original_tags"] = ", ".join(r["tag_list"])
            selected_val.append(r)

    # 写 train_raw（给 cache_features.py 用）并生成新的 id
    new_train = []
    for i, r in enumerate(selected_train):
        sid = f"char_{i:06d}"
        img_bytes = r["image"]["bytes"]
        (raw_dir / f"{sid}.png").write_bytes(img_bytes)
        (raw_dir / f"{sid}.txt").write_text(r["tags"], encoding="utf-8")
        rr = dict(r)
        rr["id"] = sid
        rr["image"] = {"bytes": img_bytes, "path": f"train_raw/{sid}.png"}
        new_train.append(rr)

    for i, r in enumerate(selected_val):
        r["id"] = f"gval_{i:05d}"
        r["image"] = {"bytes": r["image"]["bytes"], "path": f"val/{r['id']}.png"}

    write_parquet(new_train, out / "group_train.parquet")
    write_parquet(selected_val, out / "group_val.parquet")
    (out / "group_prompts.json").write_text(
        json.dumps(group_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stats = {
        "groups": len(group_info),
        "train_images": len(new_train),
        "val_images": len(selected_val),
        "seed": args.seed,
        "threshold": args.threshold,
        "group_info": group_info,
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved group dataset -> {out} | train={len(new_train)} val={len(selected_val)}")


if __name__ == "__main__":
    main()
