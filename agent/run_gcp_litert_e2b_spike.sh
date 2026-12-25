#!/usr/bin/env bash
# Ephemeral GCP L4 spike: train Gemma 4 E2B BF16 LoRA on Ghost's 3-tool contract,
# dual-export GGUF (`Q4_K_M`) + `.litertlm` (`litert-torch`, frozen PLE, minijinja override),
# and run side-by-side 40-case + compiler + episode tool-calling parity evals before deleting the VM.
#
# Usage:
#   GCP_PROJECT=gen-lang-client-0701601401 bash run_gcp_litert_e2b_spike.sh [base_model] [slug] [quant_recipe]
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
QUANT_RECIPE="${3:-gemma4_mixed48_b32_octav}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
OUT="${OUT_DIR:-$SCRIPT_DIR/out/gcp_litert_e2b}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-7e-5}"
LITERT_BACKEND="${LITERT_BACKEND:-cpu}"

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

[[ -n "$GCP_PROJECT" ]] || { echo "error: set GCP_PROJECT or run 'gcloud config set project <id>'" >&2; exit 2; }
[[ -s "$DATA_DIR/train.jsonl" && -s "$DATA_DIR/val.jsonl" ]] || {
  echo "error: missing $DATA_DIR/train.jsonl or val.jsonl — run 'python3 author_neon_dataset.py build' first" >&2
  exit 1
}

mkdir -p "$OUT"

# shellcheck disable=SC2329
cleanup() {
  if [[ -n "$ACTIVE_ZONE" ]]; then
    echo "=== [trap] Deleting ephemeral VM $VM_NAME in $ACTIVE_ZONE (and boot disk) ==="
    for _ in 1 2 3 4 5; do
      if gcloud --quiet compute instances delete "$VM_NAME" \
        --project="$GCP_PROJECT" \
        --zone="$ACTIVE_ZONE" \
        --delete-disks=all >/dev/null 2>&1; then
        return 0
      fi
      sleep 5
    done
    echo "WARNING: failed to delete $VM_NAME in $ACTIVE_ZONE after 5 retries" >&2
  fi
}
trap cleanup EXIT

gcp_ssh() {
  gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "${SSH_FLAGS[@]}" "$@"
}

gcp_scp_retry() {
  local src="$1" dst="$2"
  for try in 1 2 3 4; do
    if gcloud compute scp "${SCP_FLAGS[@]}" --project="$GCP_PROJECT" --zone="$ACTIVE_ZONE" "$src" "$dst"; then
      return 0
    fi
    echo "[scp retry $try/4] failed: $src -> $dst" >&2
    sleep 5
  done
  return 1
}

echo "=== 1. Packing Gemma 4 E2B LiteRT spike bundle ==="
BUNDLE="$OUT/litert_spike_bundle.tar.gz"
tar -czf "$BUNDLE" \
  -C "$SCRIPT_DIR" schema.py tool_guard.py train.py heldout_eval.py episode_eval.py macos_eval.py export_litertlm.py \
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
      --quiet
      compute instances create "$VM_NAME"
      --project="$GCP_PROJECT"
      --zone="$z"
      --machine-type="$GCP_MACHINE_TYPE"
      "--accelerator=type=nvidia-l4,count=1"
      --maintenance-policy=TERMINATE
      --image-family="$GCP_IMAGE_FAMILY"
      --image-project=deeplearning-platform-release
      --boot-disk-size=160GB
      --boot-disk-type=pd-balanced
      --boot-disk-auto-delete
      --metadata=install-nvidia-driver=True
    )
    if [[ "$prov" == "SPOT" ]]; then
      CREATE_ARGS+=(--provisioning-model=SPOT --instance-termination-action=DELETE)
    fi
    if gcloud "${CREATE_ARGS[@]}"; then
      ACTIVE_ZONE="$z"
      CREATED=1
      break 2
    fi
  done
done
(( CREATED )) || { echo "error: could not provision L4 VM in any zone" >&2; exit 1; }

echo "=== 3. Waiting for SSH + GPU readiness ($ACTIVE_ZONE) ==="
READY=0
for _ in $(seq 1 40); do
  if gcp_ssh --command="nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 8
done
(( READY )) || { echo "error: VM SSH/GPU did not become ready in time" >&2; exit 1; }

echo "=== 4. Uploading bundle & launching detached train + GGUF/.litertlm dual-export ==="
gcp_scp_retry "$BUNDLE" "$VM_NAME:/tmp/litert_spike_bundle.tar.gz"

gcp_ssh --command="bash -s" <<EOF
set -euo pipefail
mkdir -p ~/spike/data ~/spike/work ~/spike/out ~/spike/litert_out
tar -xzf /tmp/litert_spike_bundle.tar.gz -C ~/spike
mv -f ~/spike/train.jsonl ~/spike/val.jsonl ~/spike/data/

cat > ~/run_litert_spike.sh <<'RUNNER'
#!/usr/bin/env bash
set -uo pipefail
LOG="\$HOME/spike/out/spike.log"
exec > "\$LOG" 2>&1
set -e

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 --version
command -v cmake >/dev/null 2>&1 || (sudo apt-get update -qq && sudo apt-get install -y -qq cmake build-essential python3-venv)

echo "=== Phase A: Install training deps & fine-tune Gemma 4 E2B ==="
PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q --upgrade \
  'transformers>=5.17' 'jinja2>=3.1.6' 'peft>=0.14' 'accelerate>=1.2' \
  safetensors sentencepiece gguf 'huggingface_hub>=0.29' tokenizers

cd "\$HOME/spike"
PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u train.py \
    --base-model "$BASE_MODEL" \
    --slug "$SLUG" \
    --work-dir "\$HOME/spike/work" \
    --data-dir "\$HOME/spike/data" \
    --out-dir "\$HOME/spike/out" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --quants Q4_K_M --skip-gguf --skip-baseline-eval

echo "=== Phase B: Export & eval GGUF reference (fresh process) ==="
python3 -u train.py \
  --base-model "$BASE_MODEL" \
  --slug "$SLUG" \
  --work-dir "\$HOME/spike/work" \
  --data-dir "\$HOME/spike/data" \
  --out-dir "\$HOME/spike/out" \
  --quants Q4_K_M --export-only

echo "=== Phase B2: Run 15-case macos_eval.py on GGUF reference ==="
"\$HOME/spike/work/llama.cpp/build/bin/llama-server" \
  -m "\$HOME/spike/out/${SLUG}-Q4_K_M.gguf" \
  --alias "$SLUG" --host 127.0.0.1 --port 19931 -c 8192 --jinja \
  >/dev/null 2>&1 &
LLAMA_PID=\$!
for _ in \$(seq 1 40); do
  curl -fsS http://127.0.0.1:19931/health >/dev/null 2>&1 && break
  sleep 1
done
python3 -u macos_eval.py \
  --base-url http://127.0.0.1:19931 \
  --model "$SLUG" \
  --guard \
  --out "\$HOME/spike/out/eval_macos_${SLUG}_Q4_K_M.json" || true
kill "\$LLAMA_PID" 2>/dev/null || true
wait "\$LLAMA_PID" 2>/dev/null || true

echo "=== Phase C: Export .litertlm in isolated venv (frozen PLE + minijinja override) ==="
python3 -m venv "\$HOME/litert_venv"
"\$HOME/litert_venv/bin/pip" install -q --upgrade pip
if ! "\$HOME/litert_venv/bin/pip" install -q --pre litert-torch-nightly ai-edge-litert litert-lm; then
  echo "[warn] nightly/combined pip install fell back; trying stable litert-torch + ai-edge-litert + litert-lm"
  "\$HOME/litert_venv/bin/pip" install -q litert-torch ai-edge-litert litert-lm
fi
"\$HOME/litert_venv/bin/python" -c "import litert_torch, ai_edge_litert; print('litert_torch:', getattr(litert_torch,'__version__','ok'))"

"\$HOME/litert_venv/bin/python" -u export_litertlm.py export \
  --model "\$HOME/spike/work/merged_hf" \
  --base-model "$BASE_MODEL" \
  --output-dir "\$HOME/spike/litert_out" \
  --quantization-recipe "$QUANT_RECIPE"

echo "=== Phase D: Evaluate .litertlm via loopback litert-lm serve vs GGUF reference ==="
LITERT_BIN="\$HOME/litert_venv/bin/litert-lm"
if [[ ! -x "\$LITERT_BIN" ]]; then
  LITERT_BIN="\$(command -v litert-lm || true)"
fi
LITERTLM_FILE="\$(ls -1 "\$HOME/spike/litert_out"/*.litertlm | head -n 1)"
echo "Exported artifact: \$LITERTLM_FILE (\$(stat -c%s "\$LITERTLM_FILE") bytes)"

if ! "\$HOME/litert_venv/bin/python" -u export_litertlm.py eval \
  --litertlm "\$LITERTLM_FILE" \
  --model-slug "$SLUG" \
  --backend "$LITERT_BACKEND" \
  --litert-bin "\$LITERT_BIN" \
  --out-dir "\$HOME/spike/out" \
  --reference-eval "\$HOME/spike/out/eval40_${SLUG}_Q4_K_M.json"; then
  if [[ "$LITERT_BACKEND" != "cpu" ]]; then
    echo "[warn] backend=$LITERT_BACKEND failed; retrying parity eval on backend=cpu"
    "\$HOME/litert_venv/bin/python" -u export_litertlm.py eval \
      --litertlm "\$LITERTLM_FILE" \
      --model-slug "$SLUG" \
      --backend cpu \
      --litert-bin "\$LITERT_BIN" \
      --out-dir "\$HOME/spike/out" \
      --reference-eval "\$HOME/spike/out/eval40_${SLUG}_Q4_K_M.json"
  else
    exit 1
  fi
fi

ls -lh "\$HOME/spike/out/" "\$HOME/spike/litert_out/"
RUNNER
chmod +x ~/run_litert_spike.sh
rm -f ~/spike/out/EXIT_CODE
nohup bash -c '~/run_litert_spike.sh; echo \$? > ~/spike/out/EXIT_CODE' </dev/null >/dev/null 2>&1 &
echo "DETACHED_PID=\$!"
EOF

echo "=== 5. Monitoring detached GCP L4 spike ==="
LAST_LINES=0
CONSEC_ERR=0
DEADLINE=$(( $(date +%s) + 10800 ))
RC=1
while (( $(date +%s) < DEADLINE )); do
  if OUT_CHUNK="$(gcp_ssh --command="tail -n +$((LAST_LINES + 1)) ~/spike/out/spike.log 2>/dev/null || true" 2>/dev/null)"; then
    CONSEC_ERR=0
    if [[ -n "$OUT_CHUNK" ]]; then
      printf '%s\n' "$OUT_CHUNK"
      ADDED="$(printf '%s\n' "$OUT_CHUNK" | wc -l)"
      LAST_LINES=$(( LAST_LINES + ADDED ))
    fi
    if GOT_RC="$(gcp_ssh --command="cat ~/spike/out/EXIT_CODE 2>/dev/null" 2>/dev/null)" && [[ "$GOT_RC" =~ ^[0-9]+$ ]]; then
      RC="$GOT_RC"
      echo "=== Detached GCP L4 spike finished with EXIT_CODE=$RC ==="
      break
    fi
  else
    CONSEC_ERR=$(( CONSEC_ERR + 1 ))
    echo "[monitor warn #$CONSEC_ERR] transient SSH poll failure" >&2
    (( CONSEC_ERR < 30 )) || { echo "Too many consecutive SSH poll failures" >&2; exit 1; }
  fi
  sleep 20
done

echo "=== 6. Downloading reports, GGUF, LoRA, and .litertlm artifacts to $OUT ==="
gcp_scp_retry "$VM_NAME:~/spike/out/*" "$OUT/" || true
gcp_scp_retry "$VM_NAME:~/spike/litert_out/*" "$OUT/" || true
ls -lh "$OUT/"

exit "$RC"
