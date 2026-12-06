"""Sample completions for Oulipo tasks with vLLM, freely or under constrained decoding, and score each one.

``free``: plain sampling, for baselines and for rejection sampling from a trained model.
``masked``: the decoder cannot break the constraint. Lipograms and tautograms restrict the vocabulary (no token
holding the letter; no token starting a word with another letter), and acrostics force each line's first letter.
Masked outputs that also pass the guards become SFT data: the model learns to do without the mask.

    python -m oulipo.sample_vllm --model M --split train --n 2000 --seed 0 --k 8 --mode masked --out out.jsonl
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest

from oulipo.score import format_summary, score_text, summarize
from oulipo.tasks import build_tasks
from oulipo.text import fold, fold_char

_WORD_START_RE = re.compile(r"^\s+([^\W\d_])")


def _token_pieces(tokenizer) -> list[str]:
    return tokenizer.batch_decode([[i] for i in range(len(tokenizer))], skip_special_tokens=False)


def build_allowed_ids(pieces: list[str], tokenizer, letters: frozenset[str], tautogram: str | None) -> list[int]:
    """Token ids the decoder may use: none holds a banned letter or starts a word with a letter other than the
    tautogram's; partial UTF-8 byte tokens and special tokens except EOS are dropped."""
    special = set(tokenizer.all_special_ids)
    allowed = []
    for token_id, piece in enumerate(pieces):
        if token_id in special:
            if token_id == tokenizer.eos_token_id:
                allowed.append(token_id)
            continue
        if not piece or "�" in piece:
            continue
        if letters and any(letter in fold(piece) for letter in letters):
            continue
        if tautogram:
            start = _WORD_START_RE.match(piece)
            if start and fold_char(start.group(1))[:1] != tautogram:
                continue
        allowed.append(token_id)
    return allowed


def _mask_key(task: dict) -> tuple[frozenset[str], str | None]:
    letters = frozenset(c["letter"] for c in task["constraints"] if c["kind"] == "lipogram")
    tautogram = next((c["letter"] for c in task["constraints"] if c["kind"] == "tautogram"), None)
    return letters, tautogram


def _prompt_ids(tokenizer, messages: list[dict], prefix: str = "") -> list[int]:
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if hasattr(ids, "input_ids"):  # some tokenizers return a BatchEncoding
        ids = ids["input_ids"]
    if prefix:
        ids = list(ids) + tokenizer.encode(prefix, add_special_tokens=False)
    return list(ids)


def _sampling(args, n: int, allowed: list[int] | None, stop: list[str] | None = None, max_tokens=None, min_tokens=0):
    return SamplingParams(
        n=n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=max_tokens or args.max_tokens,
        min_tokens=min_tokens,
        allowed_token_ids=allowed,
        stop=stop,
    )


def sample_free_or_masked(llm, tokenizer, tasks, args, allowed_cache, lora) -> list[list[str]]:
    """Every task but masked acrostics: one request of ``k`` samples per task."""
    prompts, params = [], []
    for task in tasks:
        prefix = ""
        allowed = None
        if args.mode == "masked":
            key = _mask_key(task)
            allowed = allowed_cache[key] if (key[0] or key[1]) else None
            if key[1]:
                prefix = key[1].upper()  # the first word starts with the tautogram letter
        prompts.append(TokensPrompt(prompt_token_ids=_prompt_ids(tokenizer, task["messages"], prefix)))
        params.append(_sampling(args, args.k, allowed))
        task["_prefix"] = prefix
    outputs = llm.generate(prompts, params, lora_request=lora, use_tqdm=True)
    return [[task["_prefix"] + o.text for o in out.outputs] for task, out in zip(tasks, outputs, strict=True)]


def sample_masked_acrostics(llm, tokenizer, tasks, args, allowed_cache, lora) -> list[list[str]]:
    """Masked acrostics: line by line, each line forced to start with the next letter of the word."""
    states = [[""] * args.k for _ in tasks]
    longest = max(len(next(c["word"] for c in t["constraints"] if c["kind"] == "acrostic")) for t in tasks)
    for line_index in range(longest):
        prompts, params, slots = [], [], []
        for t_index, task in enumerate(tasks):
            word = next(c["word"] for c in task["constraints"] if c["kind"] == "acrostic")
            if line_index >= len(word):
                continue
            key = _mask_key(task)
            allowed = allowed_cache[key] if (key[0] or key[1]) else None
            for s_index in range(args.k):
                prefix = states[t_index][s_index] + word[line_index]
                prompts.append(TokensPrompt(prompt_token_ids=_prompt_ids(tokenizer, task["messages"], prefix)))
                params.append(_sampling(args, 1, allowed, stop=["\n"], max_tokens=args.max_line_tokens, min_tokens=4))
                slots.append((t_index, s_index, word[line_index]))
        outputs = llm.generate(prompts, params, lora_request=lora, use_tqdm=True)
        for (t_index, s_index, letter), out in zip(slots, outputs, strict=True):
            line = (letter + out.outputs[0].text).strip()
            states[t_index][s_index] += line + "\n"
    return [[text.strip() for text in samples] for samples in states]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora", help="path of a PEFT adapter to apply")
    parser.add_argument("--tasks", help="JSONL of tasks; otherwise generated from --split/--n/--seed")
    parser.add_argument("--split", choices=("train", "eval"))
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--langs", nargs="+", default=["fr", "en"])
    parser.add_argument("--combos", nargs="+", help="constraint sets to draw, e.g. lipogram lipogram+acrostic")
    parser.add_argument("--k", type=int, default=1, help="samples per task")
    parser.add_argument("--mode", choices=("free", "masked"), default="free")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=400)
    parser.add_argument("--max_line_tokens", type=int, default=48)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.tasks:
        tasks = [json.loads(line) for line in Path(args.tasks).read_text(encoding="utf-8").splitlines() if line]
    else:
        tasks = build_tasks(args.split, args.n, args.seed, tuple(args.langs), tuple(args.combos or ()) or None)

    config = AutoConfig.from_pretrained(args.model)
    extra = {"limit_mm_per_prompt": {"image": 0}} if hasattr(config, "vision_config") else {}
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        seed=args.seed,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_lora=bool(args.lora),
        max_lora_rank=64,
        **extra,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    lora = LoRARequest("oulipo", 1, args.lora) if args.lora else None

    allowed_cache = {}
    if args.mode == "masked":
        pieces = _token_pieces(tokenizer)
        for task in tasks:
            key = _mask_key(task)
            if (key[0] or key[1]) and key not in allowed_cache:
                allowed_cache[key] = build_allowed_ids(pieces, tokenizer, *key)

    started = time.time()
    has_acrostic = [any(c["kind"] == "acrostic" for c in t["constraints"]) for t in tasks]
    line_tasks = [t for t, a in zip(tasks, has_acrostic, strict=True) if a and args.mode == "masked"]
    block_tasks = [t for t, a in zip(tasks, has_acrostic, strict=True) if not (a and args.mode == "masked")]
    samples = {}
    if block_tasks:
        for task, texts in zip(
            block_tasks, sample_free_or_masked(llm, tokenizer, block_tasks, args, allowed_cache, lora), strict=True
        ):
            samples[task["id"]] = texts
    if line_tasks:
        for task, texts in zip(
            line_tasks, sample_masked_acrostics(llm, tokenizer, line_tasks, args, allowed_cache, lora), strict=True
        ):
            samples[task["id"]] = texts

    rows = []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        for task in tasks:
            task.pop("_prefix", None)
            for index, text in enumerate(samples[task["id"]]):
                row = {
                    **task,
                    "sample": index,
                    "mode": args.mode,
                    "model": args.model,
                    "lora": args.lora,
                    "completion": text,
                }
                row["score"] = score_text(row, text)
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize(rows)
    Path(args.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(format_summary(summary) + "\n")
    sys.stdout.write(f"{len(rows)} samples in {time.time() - started:.0f} s -> {args.out}" + "\n")


if __name__ == "__main__":
    main()
