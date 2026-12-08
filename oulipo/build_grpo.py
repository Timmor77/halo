"""Build offline GRPO groups from k samples per task: score each with the checker, drop groups with no signal.

    python -m oulipo.build_grpo runs/rollouts/*.jsonl --out data/grpo.jsonl --max_groups 1200

Each row is one group in Halo's offline GRPO format: ``{"prompt", "completions", "rewards"}``. The reward is the
scorer's: half the mean partial score of the constraints (zero when a guard fails), half the strict pass, so a
lipogram with two stray letters already beats one with ten. Groups whose rewards barely differ teach nothing and
are dropped; the rest are shared across languages and constraint sets in proportion to ``--weights`` (1 each by
default), a set that runs out leaving the rest to the others.

    python -m oulipo.build_grpo rollouts/*.jsonl --out data/grpo-v2.jsonl --weights acrostic=0.5 lipogram=1.5
"""

import argparse
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from oulipo.score import score_text

MIN_REWARD_STD = 0.02


def _weight(text: str) -> tuple[str, float]:
    combo, _, value = text.partition("=")
    return combo, float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", nargs="+", help="JSONL files written by oulipo.sample_vllm (k > 1)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max_groups", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--weights", nargs="+", type=_weight, default=[], help="constraint set weights, e.g. lipogram=1.5"
    )
    args = parser.parse_args()
    args.weights = dict(args.weights)

    groups: dict[str, list[dict]] = defaultdict(list)
    for path in args.samples:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError(f"{path} holds a {row['split']} row; RL data comes from train tasks only")
            groups[f"{path}:{row['id']}"].append(row)

    by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)
    dropped = 0
    for rows in groups.values():
        rewards = [score_text(r, r["completion"])["reward"] for r in rows]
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
    sys.stdout.write(f"dropped {dropped} groups with no reward spread; {len(kept)} groups -> {args.out}\n")


if __name__ == "__main__":
    main()
