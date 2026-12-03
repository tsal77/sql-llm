# Teaching a small language model to write SQL

Fine-tunes [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
(Apache-2.0) to turn a question plus a table schema into a SQLite query, then measures
whether each training stage actually helped. Designed to run on a free Colab T4.

```
raw data -> clean + split -> baseline eval -> LoRA SFT -> eval
                                                  |
                            mine its mistakes -> DPO -> eval -> report
```

## Results

_Not run yet. Paste the table from `results/REPORT.md` here after training._

## What is in here

| Part | File | Idea |
|---|---|---|
| Data pipeline | `sqlft/data.py` | Removes empty, duplicate, contradictory and non-compiling examples; splits by schema to prevent leakage |
| Fine-tuning | `scripts/train_sft.py` | LoRA adapters, loss on the answer only; optional 4-bit QLoRA |
| Preference data | `scripts/make_dpo_pairs.py` | Rejected answers are real mistakes of the fine-tuned model |
| Preference tuning | `scripts/train_dpo.py` | DPO on top of the merged SFT model |
| Evaluation | `scripts/evaluate.py`, `scripts/report.py` | Valid SQL, exact match, execution match, bootstrap intervals |

## Run it

**Colab (recommended):** upload `notebooks/colab.ipynb`, choose a T4 GPU, run the cells in order.

**Locally (tests and data work run fine on CPU or Mac):**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
pip install -e . --no-deps
pytest -q
python scripts/prepare_data.py
python scripts/train_sft.py --model HuggingFaceTB/SmolLM2-135M-Instruct --limit 64 --epochs 1 --out outputs/check
```

## Data

[b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context)
(CC-BY-4.0), which builds on WikiSQL and Spider. Splits: 70% SFT, 15% preference pool,
5% validation, 10% test, assigned by schema hash.

## Limitations

- Execution match compares results on randomly filled tables, so two different queries can
  occasionally agree by chance.
- Most queries in this dataset are simple. Scores do not carry over to large real databases.
- The schema-level split does not remove near-identical schemas that differ in small ways.
- DPO is not guaranteed to help. The report says when a change is within noise.
