"""Build the SFT set from scored samples: re-check, relabel word counts, keep the cleanest passes per task.

    python -m oulipo.build_sft runs/data/*.jsonl --out data/sft.jsonl --per_task 2

Every sample is re-scored with the current checker. A sample that fails only its word count is relabeled: the
task asks for the count the text has (hindsight relabeling), when that count stays in the generator's range. Kept
samples pass every constraint and guard, carry no markdown, and know at least ``--min_known`` of their words.
Each row is ``{"messages": [system, user, assistant], "id", "lang", "combo", "source", "relabeled"}``.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from oulipo.constraints import WordCount, constraint_from_dict, constraint_to_dict
from oulipo.lexicon import known_ratio
from oulipo.score import score_text
from oulipo.tasks import build_prompt
from oulipo.text import word_parts, words

MARKUP_RE = re.compile(r"[*_#`]|^\s*[-•]\s", re.MULTILINE)
WORD_COUNT_RANGE = (10, 90)


def _normalized(text: str) -> str:
    return " ".join(w.lower() for w in words(text))


def relabel_word_count(row: dict) -> dict | None:
    """The row with its word count set to the text's own, if that alone fails and the count is in range."""
    kinds = [c["kind"] for c in row["constraints"]]
    if "word_count" not in kinds:
        return None
    scored = score_text(row, row["completion"])
    others_ok = all(check["ok"] for kind, check in scored["checks"].items() if kind != "word_count")
    count = len(words(row["completion"]))
    if scored["guard"] or not others_ok or not WORD_COUNT_RANGE[0] <= count <= WORD_COUNT_RANGE[1]:
        return None
    constraints = [
        WordCount(count) if c["kind"] == "word_count" else constraint_from_dict(c) for c in row["constraints"]
    ]
    return {
        **row,
        "constraints": [constraint_to_dict(c) for c in constraints],
        "messages": build_prompt(row["lang"], row["topic"], constraints),
        "relabeled": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", nargs="+", help="JSONL files written by oulipo.sample_vllm")
    parser.add_argument("--out", required=True)
    parser.add_argument("--per_task", type=int, default=2, help="most passing samples kept per task")
    parser.add_argument("--min_known", type=float, default=0.97, help="least share of known words in a kept text")
    parser.add_argument("--no_relabel", action="store_true", help="drop word-count misses instead of relabeling")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    by_task: dict[str, list[tuple[float, dict]]] = defaultdict(list)
    seen_texts: set[str] = set()
    rejected = Counter()
    for path in args.samples:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = {**json.loads(line), "relabeled": False}
            if row["split"] != "train":
                raise ValueError(f"{path} holds a {row['split']} row; SFT data comes from train tasks only")
            text = row["completion"]
            if MARKUP_RE.search(text):
                rejected["markup"] += 1
                continue
            if not score_text(row, text)["strict"]:
                relabeled = None if args.no_relabel else relabel_word_count(row)
                if relabeled is None:
                    rejected["not strict"] += 1
                    continue
                row = relabeled
            known = known_ratio(word_parts(text), row["lang"])
            if known < args.min_known:
                rejected["unknown words"] += 1
                continue
            key = _normalized(text)
            if key in seen_texts:
                rejected["duplicate"] += 1
                continue
            seen_texts.add(key)
            by_task[row["id"]].append((known + rng.random() * 1e-3, row))

    kept = []
    for candidates in by_task.values():
        candidates.sort(key=lambda pair: pair[0], reverse=True)  # cleanest texts first
        kept.extend(row for _, row in candidates[: args.per_task])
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
                "relabeled": row["relabeled"],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    counts = Counter((row["lang"], row["combo"], row["mode"], row["relabeled"]) for row in kept)
    for (lang, combo, mode, relabeled), count in sorted(counts.items()):
        sys.stdout.write(f"{lang:<3} {combo:<34} {mode:<7} {'relabeled' if relabeled else '':<10} {count:>6}\n")
    sys.stdout.write(f"rejected: {dict(rejected)}\n{len(kept)} rows from {len(by_task)} tasks -> {args.out}\n")


if __name__ == "__main__":
    main()
