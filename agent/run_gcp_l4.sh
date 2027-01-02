#!/usr/bin/env bash
# Commercial-ToS-clean ephemeral GCP L4 runner (Spot or Standard g2-standard-8) for ghost-agent.
# Spins up one isolated VM per training run (~$0.38/hr Spot, ~$0.85/hr Standard), runs BF16 LoRA
# detached (`nohup` + `EXIT_CODE` polling so SSH blips never kill training), exports GGUFs,
# runs core40 + compiler held-out evals, downloads artifacts via retryable `gcloud scp`,
# and deletes the VM + boot disk automatically on exit (zero idle cost, zero residual user data).
#
# Usage:
#   ALLOW_PAID_GCP_VM=1 GCP_PROJECT=<project-id> bash run_gcp_l4.sh [base_model] [slug] [quants]
#   RESUME_VM=<name> GCP_ZONE=<zone> GCP_PROJECT=<project-id> bash run_gcp_l4.sh [base_model] [slug] [quants]
# Optional env:
#   GCP_ZONE=...  GCP_ZONES=...  GCP_MODEL=SPOT|STANDARD  GCP_MACHINE_TYPE=g2-standard-12
#   SKIP_BASELINE_EVAL=0|1  DATA_DIR=./data
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_MODEL="${1:-google/gemma-4-E2B-it}"
SLUG="${2:-ghost-agent-e2b}"
QUANTS="${3:-Q4_K_M}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
OUT="${OUT_DIR:-$SCRIPT_DIR/out/gcp}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-7e-5}"
EXPORT_MMPROJ="${EXPORT_MMPROJ:-1}"
MMPROJ_OUTTYPE="${MMPROJ_OUTTYPE:-f16}"
case "$MMPROJ_OUTTYPE" in
  f16|bf16|f32|q8_0) ;;
  *) echo "Invalid MMPROJ_OUTTYPE: $MMPROJ_OUTTYPE (expected f16|bf16|f32|q8_0)" >&2; exit 2 ;;
esac

RESUME_VM="${RESUME_VM:-}"
if [[ -z "$RESUME_VM" && "${ALLOW_PAID_GCP_VM:-0}" != "1" ]]; then
  cat >&2 <<'EOF'
Refusing to create a paid Postpay Compute Engine VM without ALLOW_PAID_GCP_VM=1.
Compute Engine is billed postpay and is not covered by Google Cloud hard spend caps.
Use free Colab Ultra instead: bash run_colab_l4.sh [base_model] [slug] [quants]
To override intentionally: ALLOW_PAID_GCP_VM=1 GCP_PROJECT=<project-id> bash run_gcp_l4.sh [base_model] [slug] [quants]
To rejoin/clean up an existing VM: RESUME_VM=<name> GCP_ZONE=<zone> GCP_PROJECT=<project-id> bash run_gcp_l4.sh
EOF
  exit 2
fi

GCP_PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
GCP_ZONE="${GCP_ZONE:-}"
GCP_ZONES="${GCP_ZONES:-asia-southeast1-c,asia-southeast1-b,asia-southeast1-a,asia-northeast1-a,asia-northeast1-c,us-west1-a,us-east1-c,us-central1-b}"
GCP_PROVISIONING="${GCP_MODEL:-SPOT}"
GCP_MACHINE_TYPE="${GCP_MACHINE_TYPE:-g2-standard-12}"
GCP_IMAGE_FAMILY="${GCP_IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2404-nvidia-580}"
VM_NAME="${RESUME_VM:-ghost-agent-$(date -u +%Y%m%d%H%M%S)}"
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

[[ -n "$GCP_PROJECT" ]] || { echo "Set GCP_PROJECT=<your-gcp-project>" >&2; exit 2; }
if [[ -z "$RESUME_VM" ]]; then
  [[ -s "$DATA_DIR/train.jsonl" && -s "$DATA_DIR/val.jsonl" ]] || {
    echo "Missing $DATA_DIR/train.jsonl or val.jsonl. Run: python3 author_neon_dataset.py build" >&2
    exit 1
  }
fi

mkdir -p "$OUT"

cleanup() {
  if [[ -n "$ACTIVE_ZONE" ]]; then
    echo "=== [trap] Deleting ephemeral GCP VM $VM_NAME in $ACTIVE_ZONE (and boot disk) ==="
    for try in 1 2 3 4 5; do
      if gcloud --quiet compute instances delete "$VM_NAME" \
        --project="$GCP_PROJECT" \
        --zone="$ACTIVE_ZONE" \
        --delete-disks=all >/dev/null 2>&1; then
        return 0
      fi
      sleep 5
    done
    echo "WARNING: failed to delete $VM_NAME in $ACTIVE_ZONE after 5 retries — clean up manually!" >&2
  fi
}
trap cleanup EXIT

gcp_ssh() {
  gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" "${SSH_FLAGS[@]}" "$@"
}

gcp_scp_retry() {
  local src="$1" dst="$2"
  for try in 1 2 3 4; do
    if gcloud compute scp "${SCP_FLAGS[@]}" --project="$GCP_PROJECT" --zone="$GCP_ZONE" "$src" "$dst"; then
      return 0
    fi
    echo "[scp retry $try/4] failed: $src -> $dst" >&2
    sleep 5
  done
  return 1
}

if [[ -n "$RESUME_VM" ]]; then
[[ -n "$GCP_ZONE" ]] || { echo "RESUME_VM needs GCP_ZONE" >&2; exit 2; }
ACTIVE_ZONE="$GCP_ZONE"
echo "=== Rejoining $VM_NAME in $GCP_ZONE ==="
else
echo "=== 1. Packing training & held-out eval bundle ==="
BUNDLE="$OUT/train_bundle.tar.gz"
tar -czf "$BUNDLE" \
  -C "$SCRIPT_DIR" schema.py tool_guard.py heldout_eval.py episode_eval.py train.py \
  -C "$DATA_DIR" train.jsonl val.jsonl
ls -lh "$BUNDLE"

ZONE_CANDIDATES=()
if [[ -n "$GCP_ZONE" ]]; then
  ZONE_CANDIDATES=("$GCP_ZONE")
else
  IFS=',' read -r -a ZONE_CANDIDATES <<< "$GCP_ZONES"
fi

PROV_CANDIDATES=("$GCP_PROVISIONING")
if [[ "$GCP_PROVISIONING" == "SPOT" && "${GCP_ALLOW_STANDARD_FALLBACK:-1}" == "1" ]]; then
  PROV_CANDIDATES+=("STANDARD")
fi

CREATED=0
for prov in "${PROV_CANDIDATES[@]}"; do
  for z in "${ZONE_CANDIDATES[@]}"; do
    echo "=== 2. Trying ephemeral GCP L4 VM ($VM_NAME, $GCP_MACHINE_TYPE, $prov in $z) ==="
    CREATE_ARGS=(
      compute instances create "$VM_NAME"
      --project="$GCP_PROJECT"
      --zone="$z"
      --machine-type="$GCP_MACHINE_TYPE"
      "--accelerator=type=nvidia-l4,count=1"
      --maintenance-policy=TERMINATE
      --image-family="$GCP_IMAGE_FAMILY"
      --image-project=deeplearning-platform-release
      --boot-disk-size=120GB
      --boot-disk-type=pd-balanced
      --boot-disk-auto-delete
      --metadata=install-nvidia-driver=True
      # Google deletes the VM itself if this machine is offline when the run ends.
      --max-run-duration=4h
      --instance-termination-action=DELETE
    )
    if [[ "$prov" == "SPOT" ]]; then
      CREATE_ARGS+=(--provisioning-model=SPOT)
    fi
    if gcloud "${CREATE_ARGS[@]}"; then
      ACTIVE_ZONE="$z"
      GCP_ZONE="$z"
      CREATED=1
      break 2
    fi
  done
done
(( CREATED )) || { echo "Failed to allocate an L4 VM across zones [${ZONE_CANDIDATES[*]}]" >&2; exit 1; }

echo "=== 3. Waiting for SSH + GPU readiness ($GCP_ZONE) ==="
READY=0
for _ in $(seq 1 36); do
  if gcp_ssh --command="nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 8
done
(( READY )) || { echo "VM SSH/GPU did not become ready in time" >&2; exit 1; }

echo "=== 4. Uploading bundle & launching detached train.py ==="
gcp_scp_retry "$BUNDLE" "$VM_NAME:/tmp/train_bundle.tar.gz"

SKIP_FLAG=""
[[ "${SKIP_BASELINE_EVAL:-0}" == "1" ]] && SKIP_FLAG="--skip-baseline-eval"
MMPROJ_FLAG=""
[[ "$EXPORT_MMPROJ" == "1" ]] && MMPROJ_FLAG="--export-mmproj --mmproj-outtype $MMPROJ_OUTTYPE"

gcp_ssh --command="bash -s" <<EOF
set -euo pipefail
mkdir -p ~/ghost_agent/data ~/ghost_agent/out ~/ghost_agent/work
tar -xzf /tmp/train_bundle.tar.gz -C ~/ghost_agent
mv ~/ghost_agent/train.jsonl ~/ghost_agent/val.jsonl ~/ghost_agent/data/
cat > ~/run_train.sh <<'RUNNER'
#!/usr/bin/env bash
set -uo pipefail
LOG="\$HOME/ghost_agent/out/train.log"
exec > "\$LOG" 2>&1
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
command -v cmake >/dev/null 2>&1 || (sudo apt-get update -qq && sudo apt-get install -y -qq cmake build-essential)
PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q --upgrade 'transformers>=5.5' 'jinja2>=3.1.6' peft accelerate safetensors sentencepiece gguf huggingface-hub tokenizers
PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u "\$HOME/ghost_agent/train.py" \
  --base-model "$BASE_MODEL" \
  --slug "$SLUG" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --work-dir "\$HOME/ghost_agent/work" \
  --data-dir "\$HOME/ghost_agent/data" \
  --out-dir "\$HOME/ghost_agent/out" \
  --quants "$QUANTS" --skip-gguf $SKIP_FLAG
# Fresh Python process releases 100% of PyTorch/glibc heap before 15+ GiB GGUF conversion!
python3 -u "\$HOME/ghost_agent/train.py" \
  --base-model "$BASE_MODEL" \
  --slug "$SLUG" \
  --work-dir "\$HOME/ghost_agent/work" \
  --data-dir "\$HOME/ghost_agent/data" \
  --out-dir "\$HOME/ghost_agent/out" \
  --quants "$QUANTS" $MMPROJ_FLAG --export-only
ls -lh "\$HOME/ghost_agent/out/"
RUNNER
chmod +x ~/run_train.sh
rm -f ~/ghost_agent/out/EXIT_CODE
nohup bash -c '~/run_train.sh; echo \$? > ~/ghost_agent/out/EXIT_CODE' </dev/null >/dev/null 2>&1 &
echo "DETACHED_PID=\$!"
EOF
fi

echo "=== 5. Monitoring detached GCP L4 job ==="
LAST_LINES=0
CONSEC_ERR=0
DEADLINE=$(( $(date +%s) + 10800 ))
DONE=0
while (( $(date +%s) < DEADLINE )); do
  if OUT_CHUNK="$(gcp_ssh --command="tail -n +$((LAST_LINES + 1)) ~/ghost_agent/out/train.log 2>/dev/null || true" 2>/dev/null)"; then
    CONSEC_ERR=0
    if [[ -n "$OUT_CHUNK" ]]; then
      printf '%s\n' "$OUT_CHUNK"
      ADDED="$(printf '%s\n' "$OUT_CHUNK" | wc -l)"
      LAST_LINES=$(( LAST_LINES + ADDED ))
    fi
    if RC="$(gcp_ssh --command="cat ~/ghost_agent/out/EXIT_CODE 2>/dev/null" 2>/dev/null)" && [[ "$RC" =~ ^[0-9]+$ ]]; then
      if TAIL_CHUNK="$(gcp_ssh --command="tail -n +$((LAST_LINES + 1)) ~/ghost_agent/out/train.log 2>/dev/null || true" 2>/dev/null)" && [[ -n "$TAIL_CHUNK" ]]; then
        printf '%s\n' "$TAIL_CHUNK"
      fi
      echo "=== Detached GCP L4 job finished with EXIT_CODE=$RC ==="
      (( RC == 0 )) || exit "$RC"
      DONE=1
      break
    fi
  else
    CONSEC_ERR=$(( CONSEC_ERR + 1 ))
    echo "[monitor warn #$CONSEC_ERR] transient SSH poll failure" >&2
    (( CONSEC_ERR < 30 )) || { echo "Too many consecutive SSH poll failures" >&2; exit 1; }
  fi
  sleep 20
done
(( DONE )) || { echo "Timed out waiting for detached GCP L4 job" >&2; exit 1; }

echo "=== 6. Downloading reports, LoRA backup, and quantized GGUFs ==="
# These evals may be missing: an earlier run's are cleared first, so they never pass for this one's.
rm -f "$OUT/eval_compiler_${SLUG}_"*.json "$OUT/eval_episodes_${SLUG}_"*.json
gcp_scp_retry "$VM_NAME:~/ghost_agent/out/training_report.json" "$OUT/training_report.json"
gcp_scp_retry "$VM_NAME:~/ghost_agent/out/${SLUG}_lora.tar.gz" "$OUT/${SLUG}_lora.tar.gz"
gcp_scp_retry "$VM_NAME:~/ghost_agent/out/eval40_baseline_Q4_K_M.json" "$OUT/eval40_baseline_Q4_K_M.json" || true

MMPROJ_UP="$(echo "$MMPROJ_OUTTYPE" | tr '[:lower:]' '[:upper:]')"
if [[ "$EXPORT_MMPROJ" == "1" ]]; then
  gcp_scp_retry "$VM_NAME:~/ghost_agent/out/mmproj-${SLUG}-${MMPROJ_UP}.gguf" "$OUT/mmproj-${SLUG}-${MMPROJ_UP}.gguf" || true
fi

IFS=',' read -r -a Q_ARR <<< "$QUANTS"
for q in "${Q_ARR[@]}"; do
  gcp_scp_retry "$VM_NAME:~/ghost_agent/out/eval40_${SLUG}_${q}.json" "$OUT/eval40_${SLUG}_${q}.json"
  gcp_scp_retry "$VM_NAME:~/ghost_agent/out/eval_compiler_${SLUG}_${q}.json" "$OUT/eval_compiler_${SLUG}_${q}.json" || true
  gcp_scp_retry "$VM_NAME:~/ghost_agent/out/eval_episodes_${SLUG}_${q}.json" "$OUT/eval_episodes_${SLUG}_${q}.json" || true
  gcp_scp_retry "$VM_NAME:~/ghost_agent/out/${SLUG}-${q}.gguf" "$OUT/${SLUG}-${q}.gguf"
done

ls -lh "$OUT"
echo "=== DONE! Ephemeral VM + disk will now be deleted via EXIT trap. ==="
