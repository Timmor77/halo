#!/usr/bin/env bash
# Retrain the submitted model from the published data, stage by stage, on one GPU in Halo's image, then score it.
#
#   bash oulipo/reproduce.sh [ROOT]                               # ROOT: large scratch space, /mnt/halo by default
#   REPRODUCE_SMOKE_STEPS=2 bash oulipo/reproduce.sh /tmp/smoke   # every stage for 2 steps, then 8 eval tasks
#
# Each stage runs its config from oulipo/configs/ unchanged but for the root of its paths (/mnt/halo becomes ROOT).
# Between stages the adapter is merged into the model the next stage starts from (oulipo.merge). Round 2 keeps
# checkpoint-100: our run stopped at step 103 of 147, and round 3 built on that checkpoint. A stage whose merged
# model already exists is skipped. The training data comes from the Hub unless ROOT/data/oulipo already holds it.
set -Eeuo pipefail
ROOT="$(mkdir -p "${1:-/mnt/halo}" && cd "${1:-/mnt/halo}" && pwd)"
DATASET=Timmor/oulipo-bot-data
BASE=mistralai/Ministral-3-3B-Instruct-2512-BF16
SMOKE="${REPRODUCE_SMOKE_STEPS:-}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" HALO_DATA_ROOT="$ROOT"
mkdir -p "$ROOT/data/oulipo" "$ROOT/models" "$ROOT/configs"

python - "$ROOT/data/oulipo" "$DATASET" <<'PY'
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

data, repo = Path(sys.argv[1]), sys.argv[2]
files = {"sft/train.jsonl": "sft.jsonl", "grpo/round1.jsonl": "grpo.jsonl", "grpo/round2.jsonl": "grpo-v2.jsonl",
         "grpo/round3.jsonl": "grpo-v3h.jsonl"}
if not all((data / name).exists() for name in files.values()):
    hub = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=list(files)))
    for source, name in files.items():
        shutil.copy(hub / source, data / name)
print("training data:", ", ".join(f"{name} ({sum(1 for _ in open(data / name))} rows)" for name in files.values()))
PY

stage() {  # stage <method> <config> <step kept> <model to merge into> <merged model name>
  local method=$1 config=$2 step=$3 base=$4 merged=$5 out
  if [ -f "$ROOT/models/$merged/config.json" ]; then echo "skip: $merged exists"; return; fi
  sed "s#/mnt/halo#$ROOT#g" "oulipo/configs/$config" > "$ROOT/configs/$config"
  out=$(awk '/^output_dir:/ {print $2}' "$ROOT/configs/$config")
  if [ -n "$SMOKE" ]; then
    step=$SMOKE
    halo launch "$method" "$ROOT/configs/$config" -n 1 --max_steps="$SMOKE" --save_steps="$SMOKE"
  else
    halo launch "$method" "$ROOT/configs/$config" -n 1
  fi
  python -m oulipo.merge --base "$base" --adapters "$out/checkpoint-$step" --out "$ROOT/models/$merged"
}

stage sft sft-ministral3-3b-lora.yaml 434 "$BASE" oulipo-sft-v1-merged
stage grpo/offline grpo-offline-ministral3-3b-lora.yaml 147 "$ROOT/models/oulipo-sft-v1-merged" oulipo-grpo-v1-merged
stage grpo/offline grpo-offline-v2-ministral3-3b-lora.yaml 100 "$ROOT/models/oulipo-grpo-v1-merged" oulipo-grpo-v2-merged
stage grpo/offline grpo-offline-v3h-ministral3-3b-lora.yaml 148 "$ROOT/models/oulipo-grpo-v2-merged" \
  oulipo-grpo-v3h-merged
python -m oulipo.eval --model "$ROOT/models/oulipo-grpo-v3h-merged" --n "$([ -n "$SMOKE" ] && echo 8 || echo 400)" \
  --out "$ROOT/eval/retrained"
