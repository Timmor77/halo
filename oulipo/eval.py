"""One command that scores a model on fresh Oulipo eval items, over several seeds, with no API and no judge.

Each seed draws new eval tasks (held-out topics and acrostic words, and three-constraint sets never trained on),
samples one answer per task and checks it with code. ``--backend hf`` runs inside the public Halo training image
(transformers); ``--backend vllm`` uses vLLM where it is installed.

    python -m oulipo.eval --model mistralai/Ministral-3-3B-Instruct-2512-BF16 --out results/base
    python -m oulipo.eval --model mistralai/Ministral-3-3B-Instruct-2512-BF16 --adapter <adapter> --out results/oulipo
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from oulipo.score import format_summary, score_text, summarize
from oulipo.tasks import build_tasks


def _load_hf(model_name: str, adapter: str | None):
    config = AutoConfig.from_pretrained(model_name)
    model_class = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    model = model_class.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel  # noqa: PLC0415 - only needed with an adapter

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate_hf(model, tokenizer, tasks: list[dict], args, seed: int) -> list[str]:
    torch.manual_seed(seed)
    texts = []
    for start in range(0, len(tasks), args.batch_size):
        batch = tasks[start : start + args.batch_size]
        rendered = [
            tokenizer.apply_chat_template(t["messages"], add_generation_prompt=True, tokenize=False) for t in batch
        ]
        inputs = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        texts.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        sys.stderr.write(f"  {min(start + args.batch_size, len(tasks))}/{len(tasks)}" + "\n")
    return texts


def run_seed_vllm(args, seed: int, out_path: Path) -> list[dict]:
    command = [
        sys.executable,
        "-m",
        "oulipo.sample_vllm",
        "--model",
        args.model,
        "--split",
        "eval",
        "--n",
        str(args.n),
        "--seed",
        str(seed),
        "--k",
        "1",
        "--mode",
        "free",
        "--temperature",
        str(args.temperature),
        "--top_p",
        str(args.top_p),
        "--max_tokens",
        str(args.max_tokens),
        "--out",
        str(out_path),
    ]
    if args.adapter:
        command += ["--lora", args.adapter]
    subprocess.run(command, check=True)
    return [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]


def _size(combo: str) -> str:
    return f"{combo.count('+') + 1}-constraint"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", help="PEFT adapter (local path or Hub id)")
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n", type=int, default=300, help="eval tasks per seed")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out", required=True, help="directory for samples and the summary")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = tokenizer = None
    if args.backend == "hf":
        model, tokenizer = _load_hf(args.model, args.adapter)

    per_seed = {}
    for seed in args.seeds:
        path = out_dir / f"samples-seed{seed}.jsonl"
        if args.backend == "vllm":
            rows = run_seed_vllm(args, seed, path)
        else:
            tasks = build_tasks("eval", args.n, seed)
            texts = generate_hf(model, tokenizer, tasks, args, seed)
            rows = [
                {**t, "completion": text, "model": args.model, "adapter": args.adapter}
                for t, text in zip(tasks, texts, strict=True)
            ]
            with open(path, "w", encoding="utf-8") as handle:
                for row in rows:
                    row["score"] = score_text(row, row["completion"])
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        for row in rows:
            row["score"] = score_text(row, row["completion"])
            row["size"] = _size(row["combo"])
        summary = summarize(rows)
        for size in sorted({r["size"] for r in rows}):
            members = [r for r in rows if r["size"] == size]
            summary[size] = {
                "n": len(members),
                "strict": round(statistics.fmean(r["score"]["strict"] for r in members), 4),
                "soft": round(statistics.fmean(r["score"]["soft"] for r in members), 4),
                "constraints_ok": round(statistics.fmean(r["score"]["constraints_ok"] for r in members), 4),
                "guard_fail": round(statistics.fmean(r["score"]["guard"] is not None for r in members), 4),
            }
        per_seed[seed] = summary
        sys.stdout.write(f"seed {seed}\n{format_summary(summary)}\n" + "\n")

    headline = {}
    for group in per_seed[args.seeds[0]]:
        values = [per_seed[s][group]["strict"] for s in args.seeds if group in per_seed[s]]
        headline[group] = {
            "strict_mean": round(statistics.fmean(values), 4),
            "strict_std": round(statistics.pstdev(values), 4) if len(values) > 1 else 0.0,
        }
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "backend": args.backend,
        "seeds": args.seeds,
        "n_per_seed": args.n,
        "headline": headline,
        "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for group in ("all", "1-constraint", "2-constraint", "3-constraint", "fr|*", "en|*"):
        if group in headline:
            h = headline[group]
            sys.stdout.write(f"{group:<14} strict {h['strict_mean']:.3f} ± {h['strict_std']:.3f}" + "\n")


if __name__ == "__main__":
    main()
