"""General-capability regression check with lm-evaluation-harness: IFEval, GSM8K and MMLU, chat template applied.

Ministral 3 is a vision-language composite that ``AutoModelForCausalLM`` refuses, so the model is loaded with its
own class and handed to lm-eval as an instance; text inputs never reach the vision tower.

    python -m oulipo.regression --model <dir or Hub id> --out results/regression-<name>.json
"""

import argparse
import json
from pathlib import Path

import lm_eval
import torch
from lm_eval.models.huggingface import HFLM
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

TASKS = ["ifeval", "gsm8k", "mmlu"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--limit", type=float, help="items per task (or share), for a quick check")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = AutoConfig.from_pretrained(args.model)
    model_class = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    model = model_class.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size="auto", max_length=4096)
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=args.tasks,
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        limit=args.limit,
        random_seed=0,
        numpy_random_seed=0,
        torch_random_seed=0,
        fewshot_random_seed=0,
        log_samples=False,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": args.model, "tasks": args.tasks, "limit": args.limit, "results": results["results"]}
    Path(args.out).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    for task, metrics in results["results"].items():
        if task in args.tasks:
            shown = {k: v for k, v in metrics.items() if isinstance(v, int | float) and "stderr" not in k}
            print(task, json.dumps(shown))  # noqa: T201 - a CLI report


if __name__ == "__main__":
    main()
