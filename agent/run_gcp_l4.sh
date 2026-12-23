#!/usr/bin/env bash
# Commercial-ToS-clean ephemeral GCP L4 runner (Spot or Standard g2-standard-4) for ghost-agent.
# Spins up one isolated VM per training run (~$0.30/hr Spot, ~$0.85/hr Standard), trains BF16 LoRA,
# exports Q4_K_M + Q8_0 GGUFs, runs the 40-case heldout eval, downloads artifacts via `gcloud scp`,
# and deletes the VM + boot disk automatically on exit (zero idle cost, zero residual user data).
#
# Usage:
#   GCP_PROJECT=<project-id> bash run_gcp_l4.sh [base_model] [slug] [quants]
# Optional env:
#   GCP_ZONE=us-central1-a  GCP_MODEL=SPOT|STANDARD  DATA_DIR=./data
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"
SLUG="${2:-ghost-agent-4b}"
QUANTS="${3:-Q4_K_M,Q8_0}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
OUT="$SCRIPT_DIR/out/gcp"

GCP_PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
GCP_ZONE="${GCP_ZONE:-us-central1-a}"
GCP_PROVISIONING="${GCP_MODEL:-SPOT}"
GCP_IMAGE_FAMILY="${GCP_IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2404-nvidia-580}"
VM_NAME="ghost-agent-$(date -u +%Y%m%d%H%M%S)"

[[ -n "$GCP_PROJECT" ]] || { echo "Set GCP_PROJECT=<your-gcp-project>" >&2; exit 2; }
[[ -s "$DATA_DIR/train.jsonl" && -s "$DATA_DIR/val.jsonl" ]] || {
  echo "Missing $DATA_DIR/train.jsonl or val.jsonl. Run: python3 author_neon_dataset.py build" >&2
  exit 1
}

mkdir -p "$OUT"

cleanup() {
  echo "=== [trap] Deleting ephemeral GCP VM $VM_NAME (and boot disk) ==="
  gcloud compute instances delete "$VM_NAME" \
    --project="$GCP_PROJECT" \
    --zone="$GCP_ZONE" \
    --delete-disks=all \
    --quiet >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "=== 1. Packing training & held-out eval bundle ==="
BUNDLE="$OUT/train_bundle.tar.gz"
tar -czf "$BUNDLE" \
  -C "$SCRIPT_DIR" schema.py tool_guard.py heldout_eval.py train.py \
  -C "$DATA_DIR" train.jsonl val.jsonl
ls -lh "$BUNDLE"

echo "=== 2. Creating ephemeral GCP L4 VM ($VM_NAME, $GCP_PROVISIONING in $GCP_ZONE) ==="
CREATE_ARGS=(
  compute instances create "$VM_NAME"
  --project="$GCP_PROJECT"
  --zone="$GCP_ZONE"
  --machine-type=g2-standard-4
  "--accelerator=type=nvidia-l4,count=1"
  --maintenance-policy=TERMINATE
  --image-family="$GCP_IMAGE_FAMILY"
  --image-project=deeplearning-platform-release
  --boot-disk-size=100GB
  --boot-disk-type=pd-balanced
  --boot-disk-auto-delete
  --metadata=install-nvidia-driver=True
)
if [[ "$GCP_PROVISIONING" == "SPOT" ]]; then
  CREATE_ARGS+=(--provisioning-model=SPOT --instance-termination-action=DELETE)
fi
gcloud "${CREATE_ARGS[@]}"

echo "=== 3. Waiting for SSH + GPU readiness ==="
for _ in $(seq 1 30); do
  if gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --command="nvidia-smi --query-gpu=name --format=csv,noheader" >/dev/null 2>&1; then
    break
  fi
  sleep 10
done

echo "=== 4. Uploading bundle & running train.py ==="
gcloud compute scp "$BUNDLE" "$VM_NAME:/tmp/train_bundle.tar.gz" --project="$GCP_PROJECT" --zone="$GCP_ZONE"

SKIP_FLAG=""
[[ "${SKIP_BASELINE_EVAL:-0}" == "1" ]] && SKIP_FLAG="--skip-baseline-eval"

gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --command="bash -s" <<EOF
set -euo pipefail
mkdir -p ~/ghost_agent/data ~/ghost_agent/out ~/ghost_agent/work
tar -xzf /tmp/train_bundle.tar.gz -C ~/ghost_agent
mv ~/ghost_agent/train.jsonl ~/ghost_agent/val.jsonl ~/ghost_agent/data/
command -v cmake >/dev/null 2>&1 || (sudo apt-get update -qq && sudo apt-get install -y -qq cmake build-essential)
PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q --upgrade 'transformers>=4.52' peft accelerate safetensors sentencepiece gguf huggingface-hub tokenizers
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u ~/ghost_agent/train.py \
  --base-model "$BASE_MODEL" \
  --slug "$SLUG" \
  --work-dir ~/ghost_agent/work \
  --data-dir ~/ghost_agent/data \
  --out-dir ~/ghost_agent/out \
  --quants "$QUANTS" $SKIP_FLAG
EOF

echo "=== 5. Downloading reports, LoRA backup, and quantized GGUFs ==="
gcloud compute scp \
  "$VM_NAME:~/ghost_agent/out/training_report.json" \
  "$VM_NAME:~/ghost_agent/out/${SLUG}_lora.tar.gz" \
  "$OUT/" \
  --project="$GCP_PROJECT" --zone="$GCP_ZONE"

IFS=',' read -r -a Q_ARR <<< "$QUANTS"
for q in "${Q_ARR[@]}"; do
  gcloud compute scp "$VM_NAME:~/ghost_agent/out/eval40_${SLUG}_${q}.json" "$OUT/" --project="$GCP_PROJECT" --zone="$GCP_ZONE" || true
  gcloud compute scp "$VM_NAME:~/ghost_agent/out/eval_compiler_${SLUG}_${q}.json" "$OUT/" --project="$GCP_PROJECT" --zone="$GCP_ZONE" || true
  gcloud compute scp "$VM_NAME:~/ghost_agent/out/${SLUG}-${q}.gguf" "$OUT/" --project="$GCP_PROJECT" --zone="$GCP_ZONE"
done

ls -lh "$OUT"
echo "=== DONE! Ephemeral VM + disk will now be deleted via EXIT trap. ==="
