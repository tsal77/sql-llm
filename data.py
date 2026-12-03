"""Cleaning, de-duplication and leak-free splitting."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .sql import is_valid, normalize

SYSTEM = "You write SQLite queries. Reply with one SQL query and nothing else."


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def clean(rows):
    """Drop empty, duplicate, contradictory and non-compiling examples.

    Expects dicts with 'question', 'context' (schema) and 'answer' (SQL).
    Returns (kept_rows, drop_counts).
    """
    stats = Counter(input=0)
    groups = {}
    for row in rows:
        stats["input"] += 1
        item = {
            "question": _squash(row.get("question")),
            "context": (row.get("context") or "").strip(),
            "answer": (row.get("answer") or "").strip(),
        }
        if not all(item.values()):
            stats["dropped_empty"] += 1
            continue
        key = (item["question"].lower(), normalize(item["context"]))
        groups.setdefault(key, []).append(item)

    kept = []
    for items in groups.values():
        if len({normalize(i["answer"]) for i in items}) > 1:
            stats["dropped_contradictory"] += len(items)
            continue
        stats["dropped_duplicate"] += len(items) - 1
        if not is_valid(items[0]["answer"], items[0]["context"]):
            stats["dropped_invalid_sql"] += 1
            continue
        kept.append(items[0])
    stats["kept"] = len(kept)
    return kept, dict(stats)


def split_of(schema: str) -> str:
    """Assign by schema hash, so one schema never appears in two splits."""
    bucket = int(hashlib.sha256(normalize(schema).encode()).hexdigest(), 16) % 100
    if bucket < 70:
        return "sft_train"
    if bucket < 85:
        return "dpo_pool"
    if bucket < 90:
        return "val"
    return "test"


def to_prompt(row):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"},
    ]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
