"""Direct Preference Optimization, starting from the SFT model."""
import argparse
import json
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

from sqlft.data import read_jsonl, to_prompt
from sqlft.model import BASE_MODEL, load_model, load_tokenizer, precision


def reply(text):
    return [{"role": "assistant", "content": text}]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--adapter", default="outputs/sft")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="outputs/dpo")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max-length", type=int, default=640)
    args = p.parse_args()

    rows = read_jsonl(f"{args.data}/dpo_pairs.jsonl")
    if len(rows) < 2:
        raise SystemExit("Too few pairs. Run make_dpo_pairs.py with a larger --limit.")
    train = Dataset.from_list([{"prompt": to_prompt(r), "chosen": reply(r["chosen"]),
                                "rejected": reply(r["rejected"])} for r in rows])

    tokenizer = load_tokenizer(args.model)
    # The SFT weights are merged in, then a fresh LoRA adapter is trained on top.
    model = load_model(args.model, adapter=args.adapter)
    config = DPOConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        learning_rate=args.lr,
        beta=args.beta,
        max_length=args.max_length,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=42,
        **precision(),
    )
    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=config, train_dataset=train,
                         processing_class=tokenizer, peft_config=lora)
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    Path(args.out, "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    # DPO adapter sits on top of SFT, so also save a standalone merged model.
    trainer.model.merge_and_unload().save_pretrained(f"{args.out}/merged")
    tokenizer.save_pretrained(f"{args.out}/merged")


if __name__ == "__main__":
    main()
