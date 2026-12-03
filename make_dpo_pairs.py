"""Build preference pairs from the SFT model's own mistakes.

chosen = the reference query, rejected = a wrong query the model actually wrote.
"""
import argparse

from sqlft.data import read_jsonl, to_prompt, write_jsonl
from sqlft.model import BASE_MODEL, generate, load_model, load_tokenizer
from sqlft.sql import execution_match, extract_sql, is_valid, normalize


def build_pairs(rows, replies):
    pairs = []
    for row, reply in zip(rows, replies):
        pred = extract_sql(reply)
        if not pred or normalize(pred) == normalize(row["answer"]):
            continue
        if execution_match(pred, row["answer"], row["context"]):
            continue  # differently written but apparently correct: not a mistake
        pairs.append({"question": row["question"], "context": row["context"],
                      "chosen": row["answer"], "rejected": pred,
                      "error": "wrong_result" if is_valid(pred, row["context"]) else "invalid_sql"})
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--adapter", default="outputs/sft")
    p.add_argument("--data", default="data")
    p.add_argument("--limit", type=int, default=4000, help="prompts to attempt")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    rows = read_jsonl(f"{args.data}/dpo_pool.jsonl")[:args.limit]
    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, adapter=args.adapter)
    replies = generate(model, tokenizer, [to_prompt(r) for r in rows], args.batch_size)
    pairs = build_pairs(rows, replies)
    write_jsonl(f"{args.data}/dpo_pairs.jsonl", pairs)
    invalid = sum(x["error"] == "invalid_sql" for x in pairs)
    print(f"{len(pairs)} pairs from {len(rows)} prompts "
          f"({invalid} invalid SQL, {len(pairs) - invalid} wrong result)")


if __name__ == "__main__":
    main()
