"""Eval tasks asked in other words: did a model learn the constraints, or our prompt template?

Every variant keeps the tasks and constraints of the standard eval (``build_tasks("eval", n, seed)``) and changes
only the request. ``canonical`` is the standard prompt. ``reworded`` keeps the system prompt and states the same
rules in held-out wordings (``oulipo.phrasing.HELD_OUT``, never trained on), order and layout. ``user_only`` has no
system prompt: one prose request in those wordings that also asks for the text alone.

    python -m oulipo.robustness tasks --n 400 --seeds 0 1 2 --out robust/tasks.jsonl
    python -m oulipo.sample_vllm --model M --tasks robust/tasks.jsonl --temperature 0.7 --out robust/M.jsonl
    python -m oulipo.robustness report robust/base.jsonl robust/final.jsonl --out robust/report.json
"""

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from oulipo.phrasing import HELD_OUT, render
from oulipo.score import score_text
from oulipo.tasks import build_tasks

VARIANTS = ("canonical", "reworded", "user_only")


def build_variant_tasks(n: int, seeds: list[int], variants: tuple[str, ...] = VARIANTS) -> list[dict]:
    rows = []
    for seed in seeds:
        for task in build_tasks("eval", n, seed):
            for variant in variants:
                rng = random.Random(f"robust:{variant}:{task['id']}")
                row = {**task, "id": f"{variant}-{task['id']}", "variant": variant, "seed": seed}
                if variant != "canonical":
                    row["messages"] = render(task, HELD_OUT, rng, system=variant == "reworded")
                rows.append(row)
    return rows


def _group_key(row: dict) -> list[str]:
    size = f"{row['combo'].count('+') + 1}-constraint"
    return ["all", size, f"{row['lang']}|*"]


def report(paths: list[Path]) -> dict:
    """Strict pass rate per model, variant and group: mean and population std over seeds, plus guard failures."""
    out = {}
    for path in paths:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        cells: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
        for row in rows:
            row["score"] = score_text(row, row["completion"])
            for group in _group_key(row):
                cells[(row["variant"], group, row["seed"])].append(row["score"])
        table: dict[str, dict] = defaultdict(dict)
        for variant, group in sorted({(v, g) for v, g, _ in cells}):
            seeds = sorted(s for v, g, s in cells if (v, g) == (variant, group))
            strict = [statistics.fmean(x["strict"] for x in cells[(variant, group, s)]) for s in seeds]
            guard = [statistics.fmean(x["guard"] is not None for x in cells[(variant, group, s)]) for s in seeds]
            table[variant][group] = {
                "n": sum(len(cells[(variant, group, s)]) for s in seeds),
                "strict_mean": round(100 * statistics.fmean(strict), 2),
                "strict_std": round(100 * statistics.pstdev(strict), 2),
                "guard_fail": round(100 * statistics.fmean(guard), 2),
            }
        out[path.stem] = table
    return out


def format_report(result: dict) -> str:
    groups = ("all", "1-constraint", "2-constraint", "3-constraint", "fr|*", "en|*")
    lines = []
    for model, table in result.items():
        lines.append(f"\n{model}  (strict %, mean ± std over seeds; guard failures %)")
        lines.append(f"{'variant':<12}" + "".join(f"{g:>16}" for g in groups) + f"{'guard':>8}")
        for variant in VARIANTS:
            if variant not in table:
                continue
            cells = [table[variant].get(g) for g in groups]
            text = "".join(f"{c['strict_mean']:>9.2f} ± {c['strict_std']:<4.2f}" if c else f"{'-':>16}" for c in cells)
            lines.append(f"{variant:<12}{text}{table[variant]['all']['guard_fail']:>8.2f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    tasks = commands.add_parser("tasks", help="write the variant tasks as JSONL")
    tasks.add_argument("--n", type=int, default=400, help="eval tasks per seed")
    tasks.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    tasks.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    tasks.add_argument("--out", required=True)
    scored = commands.add_parser("report", help="score sample files (one per model) per variant")
    scored.add_argument("samples", nargs="+", type=Path)
    scored.add_argument("--out", type=Path, help="JSON report")
    args = parser.parse_args()

    if args.command == "tasks":
        rows = build_variant_tasks(args.n, args.seeds, tuple(args.variants))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        sys.stdout.write(f"{len(rows)} tasks -> {args.out}\n")
        return
    result = report(args.samples)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    sys.stdout.write(format_report(result) + "\n")


if __name__ == "__main__":
    main()
