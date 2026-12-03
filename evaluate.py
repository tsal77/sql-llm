"""Score one model on the held-out test split."""
import argparse
import json
from pathlib import Path

from sqlft.data import read_jsonl, to_prompt
from sqlft.model import BASE_MODEL, generate, load_model, load_tokenizer
from sqlft.sql import execution_match, extract_sql, is_valid, normalize


def score(rows, replies):
    records = []
    for row, text in zip(rows, replies):
        pred = extract_sql(text)
        records.append({
            "question": row["question"], "context": row["context"],
            "gold": row["answer"], "raw": text, "pred": pred,
            "valid_sql": is_valid(pred, row["context"]),
            "exact_match": normalize(pred) == normalize(row["answer"]),
            "execution_match": execution_match(pred, row["answer"], row["context"]),
        })
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True, help="label, e.g. base, sft, dpo")
    p.add_argument("--model", default=BASE_MODEL, help="model name or merged model folder")
    p.add_argument("--adapter")
    p.add_argument("--data", default="data")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    rows = read_jsonl(f"{args.data}/test.jsonl")[:args.limit]
    if not rows:
        raise SystemExit("The test split is empty.")
    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, adapter=args.adapter)
    replies = generate(model, tokenizer, [to_prompt(r) for r in rows], args.batch_size)
    records = score(rows, replies)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.out, f"{args.name}.json").write_text(json.dumps(records, indent=1))
    for key in ("valid_sql", "exact_match", "execution_match"):
        print(f"{key:16s} {sum(r[key] for r in records) / len(records):.1%}")


if __name__ == "__main__":
    main()
