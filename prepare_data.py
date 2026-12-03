"""Download (or read) raw data, clean it and write the four splits."""
import argparse
import hashlib
import json
from pathlib import Path

from sqlft.data import clean, read_jsonl, split_of, write_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="b-mc2/sql-create-context")
    p.add_argument("--input", help="local JSONL file to use instead of downloading")
    p.add_argument("--out", default="data")
    args = p.parse_args()

    if args.input:
        rows = read_jsonl(args.input)
    else:
        from datasets import load_dataset
        rows = load_dataset(args.dataset, split="train")

    kept, stats = clean(rows)
    splits = {name: [] for name in ("sft_train", "dpo_pool", "val", "test")}
    for row in kept:
        splits[split_of(row["context"])].append(row)
    for name, items in splits.items():
        # Stable shuffle, so taking the first N rows is a fair random sample.
        items.sort(key=lambda r: hashlib.sha256(
            (r["question"] + r["context"]).encode()).hexdigest())
        write_jsonl(Path(args.out) / f"{name}.jsonl", items)
        stats[f"split_{name}"] = len(items)
    Path(args.out, "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
