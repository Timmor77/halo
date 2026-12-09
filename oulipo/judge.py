"""Rate the writing quality of completions with a larger open model, the constraints left aside.

The checker says whether a text keeps its constraints; it cannot say whether the text reads well. This judge rates
each text from 1 (gibberish) to 5 (fluent and meaningful) as French or English writing on its topic, told to ignore
the constraints. The score is the expected digit under the judge's next-token probabilities, so it is graded
rather than a hard 1-5. A quality check, not part of the reward or the eval command.

    python -m oulipo.judge samples/*.jsonl --model Qwen/Qwen3-32B-AWQ --out judge/scores.jsonl
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

LANGUAGE = {"fr": "French", "en": "English"}
DIGITS = frozenset("12345")

PROMPT = """You are a demanding literary editor. Below is a short {language} text on the topic "{topic}", written \
under formal constraints (for example never using a given letter, or starting every line or every word with given \
letters). Do not check the constraints. Rate only the quality of the text as {language} writing:
- real words, correct spelling and grammar;
- sentences that mean something, not a list of words;
- coherence, and relevance to the topic;
- no pointless repetition.

Scale:
1 = gibberish or a list of unrelated words
2 = mostly ungrammatical or meaningless
3 = understandable but clumsy, partly nonsensical or repetitive
4 = correct and coherent, slightly awkward
5 = fluent, natural and meaningful

Text:
<<<
{text}
>>>

Answer with a single digit from 1 to 5."""


def keep(row: dict, which: str) -> bool:
    score = row["score"]
    if which == "strict":
        return score["strict"]
    if which == "guard_ok":
        return score["guard"] is None
    return True


def expected_digit(top_logprobs: dict) -> tuple[float, str]:
    """Mean digit under the renormalised probabilities of the digit tokens, and the likeliest digit."""
    probs = {}
    for logprob in top_logprobs.values():
        token = (logprob.decoded_token or "").strip()
        if token in DIGITS and token not in probs:
            probs[token] = math.exp(logprob.logprob)
    if not probs:
        return float("nan"), ""
    total = sum(probs.values())
    return sum(int(d) * p for d, p in probs.items()) / total, max(probs, key=probs.get)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", nargs="+", help="JSONL rows with lang, topic, completion and score")
    parser.add_argument("--model", required=True)
    parser.add_argument("--which", choices=("all", "guard_ok", "strict"), default="all")
    parser.add_argument("--shard", default="0/1", help="i/n: rate every n-th selected row from the i-th")
    parser.add_argument("--max_model_len", type=int, default=2048)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))

    items = []
    for path in args.samples:
        for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
            row = json.loads(line)
            if keep(row, args.which):
                items.append((path, line_no, row))
    items = items[shard::shards]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [
        tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": PROMPT.format(
                        language=LANGUAGE[row["lang"]], topic=row["topic"], text=row["completion"].strip()
                    ),
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        for _, _, row in items
    ]
    llm = LLM(
        model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization, seed=0
    )
    params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    started = time.time()
    outputs = llm.generate(prompts, params, use_tqdm=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        for (path, line_no, row), out in zip(items, outputs, strict=True):
            mean, top = expected_digit(out.outputs[0].logprobs[0])
            handle.write(
                json.dumps(
                    {
                        "file": path,
                        "line": line_no,
                        "id": row["id"],
                        "sample": row.get("sample", 0),
                        "lang": row["lang"],
                        "combo": row["combo"],
                        "strict": row["score"]["strict"],
                        "guard": row["score"]["guard"],
                        "judge": round(mean, 4),
                        "judge_top": top,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    sys.stdout.write(f"{len(items)} texts rated in {time.time() - started:.0f} s -> {args.out}\n")


if __name__ == "__main__":
    main()
