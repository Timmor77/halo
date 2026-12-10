"""Merge LoRA adapters into a model in order, each update scaled by its own factor (above 1 it extrapolates).

Scaling multiplies an adapter's ``lora_alpha``, so the merged weights are ``W + s * B @ A * alpha / r``.

    python -m oulipo.merge --base <model> --adapters <adapter>@1.5 --out <dir>
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

EXTRA_FILES = ("chat_template.jinja", "processor_config.json", "generation_config.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapters", nargs="+", required=True, help="adapter paths, each with an optional @scale")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = AutoConfig.from_pretrained(args.base)
    model_class = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    model = model_class.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda")
    with tempfile.TemporaryDirectory() as scratch:
        for index, spec in enumerate(args.adapters):
            path, _, scale = spec.partition("@")
            scaled = Path(scratch) / str(index)
            shutil.copytree(path, scaled)
            adapter_config = json.loads((scaled / "adapter_config.json").read_text())
            adapter_config["lora_alpha"] *= float(scale or 1)
            (scaled / "adapter_config.json").write_text(json.dumps(adapter_config))
            model = PeftModel.from_pretrained(model, scaled).merge_and_unload()
            sys.stdout.write(f"merged {path} x {scale or 1} (lora_alpha {adapter_config['lora_alpha']})\n")
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    source = (
        Path(args.base)
        if Path(args.base).is_dir()
        else Path(snapshot_download(args.base, allow_patterns=list(EXTRA_FILES)))
    )
    for name in EXTRA_FILES:
        if (source / name).exists():
            shutil.copy(source / name, Path(args.out) / name)


if __name__ == "__main__":
    main()
