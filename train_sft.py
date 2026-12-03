"""Supervised fine-tuning with LoRA (add --load-4bit for QLoRA on an NVIDIA GPU)."""
import argparse

from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

from sqlft.data import read_jsonl, to_prompt
from sqlft.model import BASE_MODEL, load_model, load_tokenizer, precision


def as_dataset(path, limit):
    rows = read_jsonl(path)[:limit]
    if not rows:
        raise SystemExit(f"No examples in {path}")
    return Dataset.from_list([
        {"prompt": to_prompt(r),
         "completion": [{"role": "assistant", "content": r["answer"]}]} for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="outputs/sft")
    p.add_argument("--limit", type=int, default=8000, help="training examples")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--load-4bit", action="store_true")
    args = p.parse_args()

    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, load_4bit=args.load_4bit)
    if args.load_4bit:
        model = prepare_model_for_kbit_training(model)

    train = as_dataset(f"{args.data}/sft_train.jsonl", args.limit)
    val = as_dataset(f"{args.data}/val.jsonl", 500)
    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        max_length=args.max_length,
        completion_only_loss=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=42,
        **precision(),
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=config, train_dataset=train, eval_dataset=val,
                         processing_class=tokenizer, peft_config=lora)
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    save_log(trainer, args.out)


def save_log(trainer, out):
    import json
    from pathlib import Path
    Path(out, "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))


if __name__ == "__main__":
    main()
