"""Train an Oulipo stage with Halo on one Modal GPU: upload the data (and a base adapter to merge), then launch.

    modal run oulipo/modal_train.py --method sft --config oulipo/configs/sft-ministral3-3b-lora.yaml \\
        --data data/sft.jsonl --remote-data /data/oulipo/sft.jsonl
    modal run oulipo/modal_train.py --method grpo/offline --config oulipo/configs/grpo-offline-ministral3-3b-lora.yaml \\
        --data data/grpo.jsonl --remote-data /data/oulipo/grpo.jsonl \\
        --adapter adapters/sft-v1 --merged oulipo-sft-v1-merged
    modal volume get halo-runs checkpoints/<output_dir name> ./adapters/

With ``--adapter``, the adapter is merged into the base release once and saved as /mnt/halo/models/<merged>, the
``model_name_or_path`` the stage's config names. The base model is public, so no Hugging Face token is needed.
"""

import subprocess
import sys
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
source = Path(snapshot_download(base, allow_patterns=["chat_template.jinja", "processor_config.json", "generation_config.json"]))
for name in ("chat_template.jinja", "processor_config.json", "generation_config.json"):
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
    .add_local_dir(ROOT / "oulipo", "/workspace/oulipo", ignore=["**/__pycache__", "data/*.txt", "tests"])
)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def train(method: str, config: str, adapter_name: str = "", merged: str = "") -> int:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "models"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi"], check=False)
    if adapter_name:
        target = Path("/mnt/halo/models") / merged
        if not (target / "config.json").exists():
            adapter = f"/mnt/halo/adapters/{adapter_name}"
            subprocess.run([sys.executable, "-c", MERGE_SCRIPT, BASE_MODEL, adapter, str(target)], check=True)
            volume.commit()
    result = subprocess.run(
        ["halo", "launch", method, f"/workspace/{config}", "-n", "1"], cwd="/workspace", check=False
    )
    volume.commit()
    return result.returncode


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
