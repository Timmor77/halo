"""Train an Oulipo stage with Halo, or score a model with the one-command eval, on one Modal GPU in Halo's image.

    modal run oulipo/modal_train.py::main --method sft --config oulipo/configs/sft-ministral3-3b-lora.yaml \\
        --data data/sft.jsonl --remote-data /data/oulipo/sft.jsonl
    modal run oulipo/modal_train.py::main --method grpo/offline --config oulipo/configs/grpo-offline-ministral3-3b-lora.yaml \\
        --data data/grpo.jsonl --remote-data /data/oulipo/grpo.jsonl \\
        --adapter adapters/sft-v1 --merged oulipo-sft-v1-merged
    modal volume get halo-runs checkpoints/<output_dir name> ./adapters/
    modal run oulipo/modal_train.py::score --model mistralai/Ministral-3-3B-Instruct-2512-BF16 --name base
    modal run oulipo/modal_train.py::score --model oulipo-grpo-v1-merged --name final \
        --base /mnt/halo/models/oulipo-sft-v1-merged --adapter /mnt/halo/checkpoints/oulipo-grpo-v1/checkpoint-147

With ``--adapter``, the adapter is merged into the base release once and saved as /mnt/halo/models/<merged>, the
``model_name_or_path`` the stage's config names. ``score`` runs ``python -m oulipo.eval`` exactly as written in the
submission, after merging ``--adapter`` onto ``--base`` when given, and reports its wall time. The base model is
public, so no Hugging Face token is needed.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # H100 / H200
BASE_MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
ROOT = Path(__file__).resolve().parent.parent
MERGE_SCRIPT = """
import shutil, sys
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer
base, adapter, out = sys.argv[1:4]
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
extras = ["chat_template.jinja", "processor_config.json", "generation_config.json"]
source = Path(base) if Path(base).is_dir() else Path(snapshot_download(base, allow_patterns=extras))
for name in extras:
    if (source / name).exists():
        shutil.copy(source / name, Path(out) / name)
print("merged", adapter, "into", base, "->", out)
"""

app = modal.App("halo-oulipo-train")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(ROOT / "oulipo", "/workspace/oulipo", ignore=["**/__pycache__", "tests", "results"])
)


def _prepare() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "models", "eval"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi"], check=False)


def _merge_once(base: str, adapter: str, merged: str) -> str:
    target = Path("/mnt/halo/models") / merged
    if not (target / "config.json").exists():
        subprocess.run([sys.executable, "-c", MERGE_SCRIPT, base, adapter, str(target)], check=True)
        volume.commit()
    return str(target)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def train(method: str, config: str, adapter_name: str = "", merged: str = "") -> int:
    _prepare()
    if adapter_name:
        _merge_once(BASE_MODEL, f"/mnt/halo/adapters/{adapter_name}", merged)
    result = subprocess.run(
        ["halo", "launch", method, f"/workspace/{config}", "-n", "1"], cwd="/workspace", check=False
    )
    volume.commit()
    return result.returncode


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def evaluate(model: str, name: str, base: str = "", adapter: str = "", n: int = 400) -> str:
    _prepare()
    if adapter:
        model = _merge_once(base or BASE_MODEL, adapter, model)
    out = f"/mnt/halo/eval/{name}"
    start = time.monotonic()
    subprocess.run(
        [sys.executable, "-m", "oulipo.eval", "--model", model, "--n", str(n), "--out", out],
        cwd="/workspace",
        check=True,
    )
    minutes = (time.monotonic() - start) / 60
    volume.commit()
    summary = json.loads(Path(out, "summary.json").read_text(encoding="utf-8"))
    return json.dumps({**summary, "gpu": "H100", "eval_minutes": round(minutes, 1)}, indent=2)


@app.local_entrypoint()
def score(model: str, name: str, base: str = "", adapter: str = "", n: int = 400, save: str = "") -> None:
    report = evaluate.remote(model, name, base, adapter, n)
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        Path(save).write_text(report + "\n", encoding="utf-8")
    parsed = json.loads(report)
    headline = parsed["headline"]["all"]
    sys.stdout.write(
        f"{name}: strict {headline['strict_mean']:.4f} ± {headline['strict_std']:.4f}, "
        f"{parsed['eval_minutes']} min on H100\n"
    )


@app.local_entrypoint()
def main(method: str, config: str, data: str, remote_data: str, adapter: str = "", merged: str = "") -> None:
    adapter_name = Path(adapter).name if adapter else ""
    with volume.batch_upload(force=True) as batch:
        batch.put_file(data, remote_data)
        if adapter:
            batch.put_directory(adapter, f"/adapters/{adapter_name}")
    rc = train.remote(method, config, adapter_name, merged)
    sys.stdout.write(f"halo {method} exit code: {rc}\n")
    if rc != 0:
        raise SystemExit(rc)
