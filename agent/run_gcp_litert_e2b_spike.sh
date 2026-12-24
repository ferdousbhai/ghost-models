#!/usr/bin/env bash
# Ephemeral GCP L4 spike: train Gemma 4 E2B BF16 LoRA on Ghost's 3-tool contract,
# dual-export GGUF (`Q4_K_M`) + `.litertlm` (`litert-torch`, frozen PLE, minijinja override),
# and run side-by-side 40-case + compiler + episode tool-calling parity evals before deleting the VM.
#
# Usage:
#   GCP_PROJECT=<your-gcp-project> bash run_gcp_litert_e2b_spike.sh [base_model] [slug] [quant_recipe]
#
# After downloading the `.litertlm` artifact to a macOS 27+ Apple Silicon Mac, verify real ANE parity:
#   python3 export_litertlm.py eval \
#     --litertlm out/gcp_litert_e2b/<slug>.litertlm \
#     --model-slug ghost-agent-e2b \
#     --backend npu \
#     --reference-eval out/gcp_litert_e2b/eval40_ghost-agent-e2b_Q4_K_M.json
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_MODEL="${1:-google/gemma-4-E2B-it}"
SLUG="${2:-ghost-agent-e2b}"
QUANT_RECIPE="${3:-dynamic_wi4_afp32}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
OUT="${OUT_DIR:-$SCRIPT_DIR/out/gcp_litert_e2b}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-7e-5}"
LITERT_BACKEND="${LITERT_BACKEND:-gpu}"

GCP_PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
GCP_ZONE="${GCP_ZONE:-}"
GCP_ZONES="${GCP_ZONES:-asia-southeast1-c,asia-southeast1-b,asia-southeast1-a,asia-northeast1-a,asia-northeast1-c,us-west1-a,us-east1-c,us-central1-b}"
GCP_PROVISIONING="${GCP_MODEL:-SPOT}"
GCP_MACHINE_TYPE="${GCP_MACHINE_TYPE:-g2-standard-12}"
GCP_IMAGE_FAMILY="${GCP_IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2404-nvidia-580}"
VM_NAME="ghost-litert-$(date -u +%Y%m%d%H%M%S)"
ACTIVE_ZONE=""

SSH_FLAGS=(
  --ssh-flag="-o IPQoS=none"
  --ssh-flag="-o ServerAliveInterval=15"
  --ssh-flag="-o ServerAliveCountMax=4"
  --ssh-flag="-o ConnectTimeout=20"
)
SCP_FLAGS=(
  --scp-flag="-o IPQoS=none"
  --scp-flag="-o ServerAliveInterval=15"
  --scp-flag="-o ServerAliveCountMax=4"
  --scp-flag="-o ConnectTimeout=20"
)

if [[ -z "$GCP_PROJECT" ]]; then
  echo "error: set GCP_PROJECT or run 'gcloud config set project <id>'" >&2
  exit 1
fi
if [[ ! -f "$DATA_DIR/train.jsonl" || ! -f "$DATA_DIR/val.jsonl" ]]; then
  echo "error: missing $DATA_DIR/train.jsonl or val.jsonl — run 'python3 author_neon_dataset.py build' first" >&2
  exit 1
fi

mkdir -p "$OUT"

# shellcheck disable=SC2329
cleanup() {
  if [[ -n "$ACTIVE_ZONE" ]]; then
    echo "==> Deleting ephemeral VM $VM_NAME ($ACTIVE_ZONE)..."
    gcloud compute instances delete "$VM_NAME" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" --quiet >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

BUNDLE="$OUT/litert_spike_bundle.tar.gz"
tar -C "$SCRIPT_DIR" -czf "$BUNDLE" \
  schema.py tool_guard.py train.py heldout_eval.py episode_eval.py export_litertlm.py \
  -C "$DATA_DIR" train.jsonl val.jsonl

echo "==> Creating ephemeral GCP L4 VM ($VM_NAME, $GCP_MACHINE_TYPE, $GCP_PROVISIONING)..."
IFS=',' read -r -a ZONES <<< "${GCP_ZONE:-$GCP_ZONES}"
CREATED=0
for z in "${ZONES[@]}"; do
  CREATE_ARGS=(
    compute instances create "$VM_NAME"
    --project="$GCP_PROJECT"
    --zone="$z"
    --machine-type="$GCP_MACHINE_TYPE"
    --accelerator="type=nvidia-l4,count=1"
    --maintenance-policy=TERMINATE
    --image-family="$GCP_IMAGE_FAMILY"
    --image-project=deeplearning-platform-release
    --boot-disk-size=160GB
    --boot-disk-type=pd-balanced
    --metadata="install-nvidia-driver=True"
  )
  if [[ "$GCP_PROVISIONING" == "SPOT" ]]; then
    CREATE_ARGS+=(--provisioning-model=SPOT --instance-termination-action=DELETE)
  fi
  if gcloud "${CREATE_ARGS[@]}" >/dev/null 2>&1; then
    ACTIVE_ZONE="$z"
    CREATED=1
    break
  fi
  echo "    zone $z unavailable, trying next..."
done
if [[ "$CREATED" != "1" ]]; then
  echo "error: could not provision L4 VM in any zone" >&2
  exit 1
fi

echo "==> Waiting for SSH + NVIDIA driver on $VM_NAME ($ACTIVE_ZONE)..."
for _ in $(seq 1 40); do
  if gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "${SSH_FLAGS[@]}" --command="nvidia-smi -L" >/dev/null 2>&1; then
    break
  fi
  sleep 6
done

gcloud compute scp "$BUNDLE" "${VM_NAME}:/tmp/litert_spike_bundle.tar.gz" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "${SCP_FLAGS[@]}"

REMOTE_RUNNER="$(cat <<EOF
set -euo pipefail
mkdir -p ~/spike/data ~/spike/work ~/spike/out ~/spike/litert_out
tar -xzf /tmp/litert_spike_bundle.tar.gz -C ~/spike
mv -f ~/spike/train.jsonl ~/spike/val.jsonl ~/spike/data/

export PIP_BREAK_SYSTEM_PACKAGES=1
python3 -m pip install -q --upgrade "transformers>=5.17" "peft>=0.14" "accelerate>=1.2" "huggingface_hub>=0.29" "jinja2>=3.1.6" safetensors sentencepiece
python3 -m pip install -q --pre litert-torch-nightly ai-edge-litert litert-lm

cd ~/spike
python3 train.py \
  --base-model "$BASE_MODEL" \
  --slug "$SLUG" \
  --work-dir ~/spike/work \
  --data-dir ~/spike/data \
  --out-dir ~/spike/out \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --skip-gguf

python3 train.py \
  --base-model "$BASE_MODEL" \
  --slug "$SLUG" \
  --work-dir ~/spike/work \
  --data-dir ~/spike/data \
  --out-dir ~/spike/out \
  --quants Q4_K_M \
  --export-only

python3 export_litertlm.py export \
  --model ~/spike/work/merged_hf \
  --base-model "$BASE_MODEL" \
  --output-dir ~/spike/litert_out \
  --quantization-recipe "$QUANT_RECIPE"

LITERTLM_FILE=\$(ls -1 ~/spike/litert_out/*.litertlm | head -n 1)
python3 export_litertlm.py eval \
  --litertlm "\$LITERTLM_FILE" \
  --model-slug "$SLUG" \
  --backend "$LITERT_BACKEND" \
  --out-dir ~/spike/out \
  --reference-eval "~/spike/out/eval40_${SLUG}_Q4_K_M.json"
EOF
)"

echo "==> Running detached Gemma 4 E2B train + GGUF/.litertlm dual-export + parity eval..."
gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "${SSH_FLAGS[@]}" --command="
cat <<'EOS' > /tmp/run_litert_spike.sh
$REMOTE_RUNNER
EOS
chmod +x /tmp/run_litert_spike.sh
nohup bash -c '/tmp/run_litert_spike.sh > /tmp/litert_spike.log 2>&1; echo \$? > /tmp/litert_spike.rc' >/dev/null 2>&1 &
"

while true; do
  RC="$(gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "${SSH_FLAGS[@]}" --command="cat /tmp/litert_spike.rc 2>/dev/null || true" 2>/dev/null || true)"
  if [[ -n "$RC" ]]; then
    gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "${SSH_FLAGS[@]}" --command="tail -n 60 /tmp/litert_spike.log" || true
    break
  fi
  gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "${SSH_FLAGS[@]}" --command="tail -n 5 /tmp/litert_spike.log 2>/dev/null || true" 2>/dev/null || true
  sleep 30
done

echo "==> Downloading parity reports and .litertlm / GGUF artifacts to $OUT..."
gcloud compute scp "${VM_NAME}:~/spike/out/*" "$OUT/" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "${SCP_FLAGS[@]}" || true
gcloud compute scp "${VM_NAME}:~/spike/litert_out/*" "$OUT/" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "${SCP_FLAGS[@]}" || true

exit "${RC:-1}"
