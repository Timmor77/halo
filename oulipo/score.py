"""Score completions against their tasks and aggregate the results; no model, no API, no randomness.

``strict``: every constraint passes exactly and the text passes every guard. ``soft``: the mean partial score of
the constraints, zero when a guard fails. ``reward`` mixes the two for RL. ``python -m oulipo.score samples.jsonl``
prints the table per language and constraint set.
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict

from oulipo.constraints import constraint_from_dict, guard_failure, min_words_for


def score_text(task: dict, text: str) -> dict:
    checks = {}
    for data in task["constraints"]:
        check = constraint_from_dict(data).check(text)
        checks[data["kind"]] = {"ok": check.ok, "score": round(check.score, 4), "detail": check.detail}
    guard = guard_failure(text, task["lang"], min_words_for([c["kind"] for c in task["constraints"]]))
    all_ok = all(c["ok"] for c in checks.values())
    soft = 0.0 if guard else statistics.fmean(c["score"] for c in checks.values())
    strict = guard is None and all_ok
    return {
        "strict": strict,
        "soft": round(soft, 4),
        "reward": round(0.5 * soft + 0.5 * float(strict), 4),
        "constraints_ok": all_ok,
        "guard": guard,
        "checks": checks,
    }


def summarize(rows: list[dict]) -> dict:
    """Mean strict pass rate, soft score and guard failure rate, overall and per (lang, combo)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[f"{row['lang']}|{row['combo']}"].append(row)
        groups[f"{row['lang']}|*"].append(row)
    summary = {}
    for name, members in sorted(groups.items()):
        scores = [m["score"] for m in members]
        summary[name] = {
            "n": len(members),
            "strict": round(statistics.fmean(s["strict"] for s in scores), 4),
            "soft": round(statistics.fmean(s["soft"] for s in scores), 4),
            "constraints_ok": round(statistics.fmean(s["constraints_ok"] for s in scores), 4),
            "guard_fail": round(statistics.fmean(s["guard"] is not None for s in scores), 4),
        }
    return summary


def format_summary(summary: dict) -> str:
    header = f"{'group':<44} {'n':>5} {'strict':>7} {'soft':>6} {'c_ok':>6} {'guard':>6}"
    lines = [header, "-" * len(header)]
    for name, s in summary.items():
        lines.append(
            f"{name:<44} {s['n']:>5} {s['strict']:>7.3f} {s['soft']:>6.3f} {s['constraints_ok']:>6.3f} "
            f"{s['guard_fail']:>6.3f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", help="JSONL rows holding a task's fields and a 'completion'")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args()
    rows = []
    with open(args.samples, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            row["score"] = score_text(row, row["completion"])
            rows.append(row)
    summary = summarize(rows)
    sys.stdout.write((json.dumps(summary, indent=2) if args.json else format_summary(summary)) + "\n")


if __name__ == "__main__":
    main()
