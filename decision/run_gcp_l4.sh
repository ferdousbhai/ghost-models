#!/usr/bin/env bash
# Ephemeral GCP L4 runner (Spot -> Standard fallback) for `ghost-decision-0.8b`.
# Trains BF16 LoRA on `labqoat/qev-0.8b` (`data_v3`), calibrates temperatures, exports
# `Q8_0` GGUFs (`pplx-decider` + `nimble`), runs the full 200-case + 50-case `tool_veto`
# held-out evaluation on CPU `llama-server /v1/systemone`, downloads artifacts via retryable
# `gcloud scp`, and deletes the VM + boot disk automatically on exit.
#
# Usage:
#   ALLOW_PAID_GCP_VM=1 GCP_PROJECT=<project-id> bash run_gcp_l4.sh [data_dir]
#   RESUME_VM=<name> GCP_ZONE=<zone> GCP_PROJECT=<project-id> bash run_gcp_l4.sh   # rejoin/clean up
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${1:-$SCRIPT_DIR/data_v3}"
OUT="${OUT_DIR:-$SCRIPT_DIR/out/gcp}"
EPOCHS="${EPOCHS:-3}"

RESUME_VM="${RESUME_VM:-}"
if [[ -z "$RESUME_VM" && "${ALLOW_PAID_GCP_VM:-0}" != "1" ]]; then
  cat >&2 <<'EOF'
Refusing to create a paid Postpay Compute Engine VM without ALLOW_PAID_GCP_VM=1.
Compute Engine is billed postpay and is not covered by Google Cloud hard spend caps.
Use free Colab Ultra instead: bash run_colab_l4.sh [data_dir]
To override intentionally: ALLOW_PAID_GCP_VM=1 GCP_PROJECT=<project-id> bash run_gcp_l4.sh [data_dir]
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
VM_NAME="${RESUME_VM:-ghost-decision-$(date -u +%Y%m%d%H%M%S)}"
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
    echo "Missing $DATA_DIR/train.jsonl or val.jsonl. Run build_dataset.py + build_lanes_and_merge.py first." >&2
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
echo "=== 1. Packing unified training & 290-case eval bundle ==="
BUNDLE="$OUT/train_bundle.tar.gz"
tar -czf "$BUNDLE" \
  -C "$SCRIPT_DIR" train.py ghost_decision_eval.py lanes_eval.py tool_veto_eval.py dedup_eval.py immediate_eval.py probe_google_teacher.py ghost_systemone_eval.py ghost_triage_eval.py \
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
      --boot-disk-size=100GB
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

echo "=== 4. Uploading bundle & launching detached decision/train.py ==="
gcp_scp_retry "$BUNDLE" "$VM_NAME:/tmp/train_bundle.tar.gz"

gcp_ssh --command="bash -s" <<EOF
set -euo pipefail
mkdir -p ~/ghost_decision/data_v3 ~/ghost_decision/out
tar -xzf /tmp/train_bundle.tar.gz -C ~/ghost_decision
mv ~/ghost_decision/train.jsonl ~/ghost_decision/val.jsonl ~/ghost_decision/data_v3/
cat > ~/run_train.sh <<'RUNNER'
#!/usr/bin/env bash
set -uo pipefail
LOG="\$HOME/ghost_decision/out/train.log"
exec > "\$LOG" 2>&1
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sudo apt-get update -qq && sudo apt-get install -y -qq cmake ninja-build build-essential libcurl4-openssl-dev
PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q --upgrade 'transformers>=5.17' 'jinja2>=3.1.6' peft accelerate safetensors sentencepiece gguf huggingface-hub tokenizers
PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u "\$HOME/ghost_decision/train.py" \
  --work-dir "\$HOME/ghost_decision" \
  --data-dir "\$HOME/ghost_decision/data_v3" \
  --out-dir "\$HOME/ghost_decision/out" \
  --llama-dir "\$HOME/llama.cpp" \
  --epochs "$EPOCHS"
ls -lh "\$HOME/ghost_decision/out/"
RUNNER
chmod +x ~/run_train.sh
rm -f ~/ghost_decision/out/EXIT_CODE
nohup bash -c '~/run_train.sh; echo \$? > ~/ghost_decision/out/EXIT_CODE' </dev/null >/dev/null 2>&1 &
echo "DETACHED_PID=\$!"
EOF
fi

echo "=== 5. Monitoring detached GCP L4 job ==="
LAST_LINES=0
DEADLINE=$(( $(date +%s) + 10800 ))
DONE=0
while (( $(date +%s) < DEADLINE )); do
  if OUT_CHUNK="$(gcp_ssh --command="tail -n +$((LAST_LINES + 1)) ~/ghost_decision/out/train.log 2>/dev/null || true" 2>/dev/null)"; then
    if [[ -n "$OUT_CHUNK" ]]; then
      printf '%s\n' "$OUT_CHUNK"
      ADDED="$(printf '%s\n' "$OUT_CHUNK" | wc -l)"
      LAST_LINES=$(( LAST_LINES + ADDED ))
    fi
    if RC="$(gcp_ssh --command="cat ~/ghost_decision/out/EXIT_CODE 2>/dev/null" 2>/dev/null)" && [[ "$RC" =~ ^[0-9]+$ ]]; then
      if TAIL_CHUNK="$(gcp_ssh --command="tail -n +$((LAST_LINES + 1)) ~/ghost_decision/out/train.log 2>/dev/null || true" 2>/dev/null)" && [[ -n "$TAIL_CHUNK" ]]; then
        printf '%s\n' "$TAIL_CHUNK"
      fi
      echo "=== Detached GCP L4 job finished with EXIT_CODE=$RC ==="
      (( RC == 0 )) || exit "$RC"
      DONE=1
      break
    fi
  else
    # The job runs without us, so an outage here is waited out. Only a VM that Google says is gone ends the run.
    if STATE="$(gcloud compute instances list --project="$GCP_PROJECT" --filter="name=$VM_NAME" --format='value(status)' 2>/dev/null)" \
      && [[ "$STATE" != "RUNNING" ]]; then
      echo "VM $VM_NAME is ${STATE:-gone}" >&2
      exit 1
    fi
    echo "[monitor] can't reach $VM_NAME, trying again" >&2
  fi
  sleep 20
done
(( DONE )) || { echo "Timed out waiting for detached GCP L4 job" >&2; exit 1; }

echo "=== 6. Downloading reports, LoRA backup, templates, and Q8_0 GGUF ==="
MISSING=()
for fn in \
  training_report.json \
  systemone.jinja \
  systemone_vision.jinja \
  eval100_ghost_decision_0.8b_v3_q8.json \
  eval60_lanes_ghost_decision_0.8b_v3_q8.json \
  eval40_ghost_decision_0.8b_v3_q8.json \
  eval50_tool_veto_ghost_decision_0.8b_v3_q8.json \
  eval40_dedup_ghost_decision_0.8b_v3_q8.json \
  eval100_ghost_decision_0.8b_v3_text_q8.json \
  eval60_lanes_ghost_decision_0.8b_v3_text_q8.json \
  eval40_ghost_decision_0.8b_v3_text_q8.json \
  eval50_tool_veto_ghost_decision_0.8b_v3_text_q8.json \
  eval40_dedup_ghost_decision_0.8b_v3_text_q8.json \
  ghost_decision_lora.tar.gz \
  ghost-decision-0.8b-Q8_0.gguf
do
  # An earlier run's file must never pass for this one's.
  gcp_scp_retry "$VM_NAME:~/ghost_decision/out/$fn" "$OUT/$fn" || { rm -f "$OUT/$fn"; MISSING+=("$fn"); }
done

ls -lh "$OUT"
(( ${#MISSING[@]} == 0 )) || { echo "Failed to download: ${MISSING[*]}" >&2; exit 1; }
echo "=== DONE! Ephemeral VM + disk will now be deleted via EXIT trap. ==="
