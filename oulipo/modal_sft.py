"""Train the Oulipo LoRA with Halo on one Modal GPU, then copy the adapter back.

    modal secret create huggingface-secret HF_TOKEN=hf_...      # once
    modal run oulipo/modal_sft.py --data data/sft.jsonl          # upload, train, keep the run in the volume
    modal volume get halo-runs checkpoints/oulipo-ministral3-3b-lora ./adapters/

The config is oulipo/configs/sft-ministral3-3b-lora.yaml; it reads the data at /mnt/halo/data/oulipo/sft.jsonl.
"""

import subprocess
import sys
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # H100 / H200
CONFIG = "oulipo/configs/sft-ministral3-3b-lora.yaml"
REMOTE_DATA = "/data/oulipo/sft.jsonl"
ROOT = Path(__file__).resolve().parent.parent

app = modal.App("halo-oulipo-sft")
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


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def train() -> int:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi"], check=False)
    result = subprocess.run(["halo", "launch", "sft", f"/workspace/{CONFIG}", "-n", "1"], cwd="/workspace", check=False)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(data: str) -> None:
    with volume.batch_upload(force=True) as batch:
        batch.put_file(data, REMOTE_DATA)
    rc = train.remote()
    sys.stdout.write(f"halo sft exit code: {rc}\n")
    if rc != 0:
        raise SystemExit(rc)
