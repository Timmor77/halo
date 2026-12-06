"""Build the SFT set from scored samples: keep strict passes, deduplicate, cap per task, render as chat rows.

    python -m oulipo.build_sft runs/data/*.jsonl --out data/sft.jsonl --per_task 2

Each kept row is ``{"messages": [system, user, assistant], "id", "lang", "combo", "source"}``, the format Halo's
SFT reads with ``conversation_field: messages``. Prints the kept counts per language and constraint set.
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from oulipo.score import score_text
from oulipo.text import words


def _normalized(text: str) -> str:
    return " ".join(w.lower() for w in words(text))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", nargs="+", help="JSONL files written by oulipo.sample_vllm")
    parser.add_argument("--out", required=True)
    parser.add_argument("--per_task", type=int, default=2, help="most passing samples kept per task")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    by_task: dict[str, list[dict]] = defaultdict(list)
    seen_texts: set[str] = set()
    for path in args.samples:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError(f"{path} holds a {row['split']} row; SFT data comes from train tasks only")
            if not score_text(row, row["completion"])["strict"]:  # re-scored: the checker is the source of truth
                continue
            key = _normalized(row["completion"])
            if key in seen_texts:
                continue
            seen_texts.add(key)
            by_task[row["id"]].append(row)

    kept = []
    for rows in by_task.values():
        rng.shuffle(rows)
        kept.extend(rows[: args.per_task])
    rng.shuffle(kept)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        for row in kept:
            record = {
                "messages": row["messages"] + [{"role": "assistant", "content": row["completion"]}],
                "id": row["id"],
                "lang": row["lang"],
                "combo": row["combo"],
                "source": row["mode"],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    counts = Counter((row["lang"], row["combo"], row["mode"]) for row in kept)
    for (lang, combo, mode), count in sorted(counts.items()):
        sys.stdout.write(f"{lang:<3} {combo:<34} {mode:<7} {count:>6}" + "\n")
    sys.stdout.write(f"{len(kept)} rows from {len(by_task)} tasks -> {args.out}" + "\n")


if __name__ == "__main__":
    main()
