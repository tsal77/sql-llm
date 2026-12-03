"""Turn results/*.json into a Markdown report."""
import argparse
import json
from pathlib import Path

from sqlft.stats import bootstrap_ci

METRICS = ("valid_sql", "exact_match", "execution_match")


def build_report(results):
    """results: {name: records}, in the order they should be compared."""
    names = list(results)
    first = [(r["question"], r["context"]) for r in results[names[0]]]
    for name in names:
        if [(r["question"], r["context"]) for r in results[name]] != first:
            raise SystemExit(f"{name} was scored on different examples. Use the same --limit.")
    lines = [f"# Results ({len(first)} held-out examples)", "",
             "| Model | Valid SQL | Exact match | Execution match |", "|---|---|---|---|"]
    for name in names:
        cells = []
        for m in METRICS:
            values = [int(r[m]) for r in results[name]]
            low, high = bootstrap_ci(values)
            cells.append(f"{sum(values) / len(values):.1%} ({low:.1%} to {high:.1%})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Brackets are 95% bootstrap intervals.", "", "## Step-by-step change in execution match", ""]
    for before, after in zip(names, names[1:]):
        diff = [int(b["execution_match"]) - int(a["execution_match"])
                for a, b in zip(results[before], results[after])]
        low, high = bootstrap_ci(diff)
        verdict = "clear" if low > 0 or high < 0 else "not distinguishable from noise"
        lines.append(f"- {before} to {after}: {100 * sum(diff) / len(diff):+.1f} points "
                     f"(95% interval {100 * low:+.1f} to {100 * high:+.1f}; {verdict})")
    lines += ["", f"## Sample failures ({names[-1]})", ""]
    for r in [r for r in results[names[-1]] if not r["execution_match"]][:5]:
        lines += [f"**{r['question']}**", "", "```sql", f"-- expected\n{r['gold']}",
                  f"-- got\n{r['pred']}", "```", ""]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--names", nargs="+", default=["base", "sft", "dpo"])
    args = p.parse_args()
    results = {n: json.loads(Path(args.results, f"{n}.json").read_text()) for n in args.names}
    report = build_report(results)
    Path(args.results, "REPORT.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
