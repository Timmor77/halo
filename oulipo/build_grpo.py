"""Build offline GRPO groups from k samples per task: score each with the checker, drop groups with no signal.

    python -m oulipo.build_grpo runs/rollouts/*.jsonl --out data/grpo.jsonl --max_groups 1200

Each row is one group in Halo's offline GRPO format: ``{"prompt", "completions", "rewards"}``. The reward is the
scorer's: half the mean partial score of the constraints (zero when a guard fails), half the strict pass, so a
lipogram with two stray letters already beats one with ten. Groups whose rewards barely differ teach nothing and
are dropped; the rest are shared across languages and constraint sets in proportion to ``--weights`` (1 each by
default), a set that runs out leaving the rest to the others.

    python -m oulipo.build_grpo rollouts/*.jsonl --out data/grpo-v2.jsonl --weights acrostic=0.5 lipogram=1.5

``--by_task`` pools a task's samples across files (one task file sampled at several temperatures). ``--guides``
takes masked samples of the same tasks (``oulipo.sample_vllm --mode masked``): a group none of whose own samples
passes gets up to ``--max_guides`` masked ones that pass, a worked example where the policy has none.

``--judge`` takes ``oulipo.judge`` scores of every sample and guide file and scales each reward by the writing
quality: whole from ``--quality_floor`` + 1 up, zero at the floor and below, linear between. A degenerate text that
satisfies the constraints, or earns partial credit, then teaches nothing good.

``--hindsight K`` relabels a word-count group with no pass and no guide (hindsight relabeling): the request asks
instead for the length of its closest sample that meets every other constraint and guard (and, with ``--judge``,
reads well), if that length is at most K words off. The group then holds a pass written by the policy itself.
"""

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from oulipo.score import score_text
from oulipo.text import words

MIN_REWARD_STD = 0.02


def _weight(text: str) -> tuple[str, float]:
    combo, _, value = text.partition("=")
    return combo, float(value)


def _read(path: str) -> list[dict]:
    """Rows of a sample file, each tagged with its file name and line number as ``oulipo.judge`` records them."""
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        if row["split"] != "train":
            raise ValueError(f"{path} holds a {row['split']} row; RL data comes from train tasks only")
        row["_source"] = (Path(path).name, line_no)
        rows.append(row)
    return rows


def _read_quality(paths: list[str]) -> dict[tuple[str, int], tuple[str, int, float]]:
    quality = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if math.isnan(row["judge"]):
                raise ValueError(f"{path}: no digit rating for {row['file']} line {row['line']}")
            quality[(Path(row["file"]).name, row["line"])] = (row["id"], row["sample"], row["judge"])
    return quality


def _relabel_count(rows: list[dict], scores: list[dict], max_shift: int, usable) -> list[dict] | None:
    """The group's rows asking for the word count of its closest usable sample, or None if none is that near."""
    task = rows[0]
    index = next((i for i, c in enumerate(task["constraints"]) if c["kind"] == "word_count"), None)
    if index is None:
        return None
    n = task["constraints"][index]["n"]
    shifts = [
        len(words(row["completion"])) - n
        for row, score in zip(rows, scores, strict=True)
        if score["guard"] is None
        and usable(row)
        and all(check["ok"] for kind, check in score["checks"].items() if kind != "word_count")
    ]
    if not shifts or abs(shift := min(shifts, key=abs)) > max_shift:
        return None
    number = re.compile(rf"(?<!\d){n}(?!\d)")
    messages, hits = [], 0
    for message in task["messages"]:
        content, count = number.subn(str(n + shift), message["content"])
        messages.append({**message, "content": content})
        hits += count
    if hits != 1:
        raise ValueError(f"task {task['id']}: the word count {n} appears {hits} times in the request, not once")
    constraints = [dict(c, n=n + shift) if i == index else c for i, c in enumerate(task["constraints"])]
    return [{**row, "messages": messages, "constraints": constraints} for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", nargs="+", help="JSONL files written by oulipo.sample_vllm (k > 1)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max_groups", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--weights", nargs="+", type=_weight, default=[], help="constraint set weights, e.g. lipogram=1.5"
    )
    parser.add_argument("--by_task", action="store_true", help="one group per task across the sample files")
    parser.add_argument("--guides", nargs="+", default=[], help="masked samples of the same tasks")
    parser.add_argument("--max_guides", type=int, default=1, help="masked samples added to a group with no pass")
    parser.add_argument("--judge", nargs="+", default=[], help="oulipo.judge scores of the sample and guide files")
    parser.add_argument("--quality_floor", type=float, default=2.0, help="judge score at which a reward is zeroed")
    parser.add_argument(
        "--hindsight", type=int, default=0, help="relabel a word-count group with no pass, at most this many words off"
    )
    args = parser.parse_args()
    args.weights = dict(args.weights)
    quality = _read_quality(args.judge)

    def quality_factor(row: dict) -> float:
        if not quality:
            return 1.0
        if row["_source"] not in quality:
            raise ValueError(f"no judge score for {row['_source'][0]} line {row['_source'][1]}")
        task, sample, judge = quality[row["_source"]]
        if (task, sample) != (row["id"], row.get("sample", 0)):
            raise ValueError(f"judge score of {row['_source']} is for {task} sample {sample}, not {row['id']}")
        return min(1.0, max(0.0, judge - args.quality_floor))

    def reward(row: dict) -> float:
        return score_text(row, row["completion"])["reward"] * quality_factor(row)

    groups: dict[str, list[dict]] = defaultdict(list)
    for path in args.samples:
        for row in _read(path):
            groups[row["id"] if args.by_task else f"{path}:{row['id']}"].append(row)
    guides: dict[str, list[dict]] = defaultdict(list)
    for path in args.guides:
        for row in _read(path):
            if score_text(row, row["completion"])["strict"]:
                guides[row["id"]].append(row)

    by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)
    dropped = 0
    for rows in groups.values():
        if any(r["messages"] != rows[0]["messages"] for r in rows):
            raise ValueError(f"task {rows[0]['id']}: samples of one group have different prompts")
        scores = [score_text(r, r["completion"]) for r in rows]
        extra, relabeled = [], None
        if not any(s["strict"] for s in scores):
            extra = [g for g in guides[rows[0]["id"]] if g["messages"] == rows[0]["messages"]][: args.max_guides]
            if not extra and args.hindsight:
                relabeled = _relabel_count(rows, scores, args.hindsight, lambda r: quality_factor(r) == 1.0)
        rows = (relabeled or rows) + extra
        rewards = [reward(r) for r in rows]
        if len(rows) < 2 or statistics.pstdev(rewards) < MIN_REWARD_STD:
            dropped += 1
            continue
        first = rows[0]
        by_stratum[(first["lang"], first["combo"])].append(
            {
                "prompt": first["messages"],
                "completions": [[{"role": "assistant", "content": r["completion"]}] for r in rows],
                "rewards": rewards,
                "_mean": statistics.fmean(rewards),
                "_guided": bool(extra),
                "_relabeled": relabeled is not None,
            }
        )

    rng = random.Random(args.seed)
    for members in by_stratum.values():
        rng.shuffle(members)
    weights = {stratum: args.weights.get(stratum[1], 1.0) for stratum in by_stratum}
    strata = [s for s in by_stratum if weights[s] > 0]
    kept, credit = [], dict.fromkeys(strata, 0.0)
    while len(kept) < args.max_groups and any(by_stratum[s] for s in strata):
        for stratum in strata:  # weighted round robin: each round a set earns its weight in groups
            credit[stratum] += weights[stratum]
            while credit[stratum] >= 1 and by_stratum[stratum] and len(kept) < args.max_groups:
                kept.append((stratum, by_stratum[stratum].pop()))
                credit[stratum] -= 1
    rng.shuffle(kept)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        for _, group in kept:
            handle.write(
                json.dumps({k: v for k, v in group.items() if not k.startswith("_")}, ensure_ascii=False) + "\n"
            )

    counts = Counter(stratum for stratum, _ in kept)
    means = defaultdict(list)
    for stratum, group in kept:
        means[stratum].append(group["_mean"])
    for (lang, combo), count in sorted(counts.items()):
        mean = statistics.fmean(means[(lang, combo)])
        sys.stdout.write(f"{lang:<3} {combo:<34} {count:>5} groups, mean reward {mean:.3f}\n")
    guided = sum(group["_guided"] for _, group in kept)
    sys.stdout.write(f"dropped {dropped} groups with no reward spread; {len(kept)} groups -> {args.out}\n")
    sys.stdout.write(f"{guided} kept groups hold a masked guide\n")
    if args.hindsight:
        relabeled_kept = sum(group["_relabeled"] for _, group in kept)
        sys.stdout.write(f"{relabeled_kept} kept groups ask for the word count of their closest sample\n")


if __name__ == "__main__":
    main()
