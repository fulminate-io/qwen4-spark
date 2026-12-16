#!/bin/bash
# serve-vllm.sh [extra vllm args...]
# Serves Qwen/Qwen4-35B-A3B-FP8 on NVIDIA DGX Spark (GB10, sm_121a) using vLLM
# with the tuned Iteration 25 configuration (166.16 tok/s median c=1 decode, 3.14x baseline):
#   - Image: vllm/vllm-openai:nightly (Python 3.14, PyTorch 2.14+cu132, humming 0.1.20)
#   - Mixed Humming SM121 MoE: layers 2..37 + MTP in uint3 sym g16 H128; layers 0,1,38,39 in uint4 sym g32 H128
#   - Online NVFP4 dense linears (GDN, shared_expert, MTP fc, HC up-mix, shared target lm_head) + FP8 self_attn + FP8 PLE
#   - 64K BPE-rank shortlist NVFP4 draft head + local argmax reduction (MTP k=3, index_share=true)
#   - Lossless FP32 GDN ReplaySSM (--use-replayssm --replayssm-buffer-len 32)
#
# Run `./scripts/apply_patches.py` once before first launch (or set USE_PATCHES=0 for stock vLLM).
set -euo pipefail

D=$(cd "$(dirname "$0")" && pwd)
IMG=${IMG:-vllm/vllm-openai:nightly}
CONTAINER_NAME=${CONTAINER_NAME:-qwen4-vllm}
DOCKER_NET=${DOCKER_NET:-llm-net}
PUB=${PUB:-127.0.0.1:8104}
MODEL_ID=${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-qwen4-35b-a3b}
HF_CACHE_DIR=${HF_CACHE_DIR:-$HOME/.cache/huggingface}
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}

# On 121.69 GiB GB10 unified memory, 0.8 leaves ~19 GiB MemAvailable and ~4.21M FP8 KV cache tokens.
GPU_UTIL=${GPU_UTIL:-0.8}
KV_DTYPE=${KV_DTYPE:-fp8}
INDEXER_KV_DTYPE=${INDEXER_KV_DTYPE:-fp8}
RUST_FRONTEND=${RUST_FRONTEND:-1}
FLASHINFER_AUTOTUNE=${FLASHINFER_AUTOTUNE:-0}
SPEC_CFG=${SPEC_CFG-'{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"use_local_argmax_reduction":true}'}
QUANT_CFG=${QUANT_CFG-'{"targets":{"*mlp.experts":"mxfp4","re:.*linear_attn\\.(in_proj_qkv|in_proj_z|out_proj)$":"nvfp4_weight_only","re:.*self_attn\\.(q_proj|k_proj|v_proj|o_proj)$":"fp8_per_channel","re:.*mlp\\.shared_expert\\.(gate_proj|up_proj|down_proj)$":"nvfp4_weight_only","re:.*fc_(embedding|hidden)$":"nvfp4_weight_only","re:.*hyper_connection.*\\.input_mix_weight_up$":"nvfp4_weight_only"}}'}
HF_OVERRIDES=${HF_OVERRIDES-'{"text_config":{"ple_embedding_dtype":"float8_e4m3fn"}}'}
USE_REPLAYSSM=${USE_REPLAYSSM:-1}
REPLAYSSM_BUFFER_LEN=${REPLAYSSM_BUFFER_LEN:-32}

USE_PATCHES=${USE_PATCHES:-1}
HUMMING_U3_MOE=${HUMMING_U3_MOE:-1}
HUMMING_U3_GS=${HUMMING_U3_GS:-16}
HUMMING_U4_GS=${HUMMING_U4_GS:-32}
HUMMING_HBS=${HUMMING_HBS:-128}
HUMMING_U4_LAYERS=${HUMMING_U4_LAYERS:-0,1,38,39}
DRAFT_SHORT_VOCAB=${DRAFT_SHORT_VOCAB:-65536}
PATCH_DIR=${PATCH_DIR:-$D/patched}
if [ -z "${VLLM_SITE:-}" ] && [ -f "$PATCH_DIR/.vllm_site" ]; then
  VLLM_SITE=$(cat "$PATCH_DIR/.vllm_site")
fi
VLLM_SITE=${VLLM_SITE:-/usr/local/lib/python3.14/dist-packages/vllm}

# Optional host thermal & MemAvailable watchdog (recommended on unified-memory Spark).
USE_GUARD=${USE_GUARD:-1}
GUARD_MAX_C=${GUARD_MAX_C:-92}
GUARD_FLOOR_MIB=${GUARD_FLOOR_MIB:-12288}
DROP_CACHES=${DROP_CACHES:-1}

# Optional API key file (format: VLLM_API_KEY=...) or VLLM_API_KEY env var.
API_KEY_FILE=${API_KEY_FILE:-}
EXTRA_DOCKER_ENV=${EXTRA_DOCKER_ENV:-}
EXTRA_DOCKER_MOUNT=${EXTRA_DOCKER_MOUNT:-}

if [ "$USE_GUARD" = "1" ] && [ -e "$D/guard-trip.txt" ]; then
  echo "REFUSED: $D/guard-trip.txt exists: $(cat "$D/guard-trip.txt")" >&2
  echo "Inspect why the guard tripped before removing $D/guard-trip.txt." >&2
  exit 3
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

if [ "$USE_GUARD" = "1" ]; then
  [ -s "$D/guard-maxc.txt" ] || printf '%s' "$GUARD_MAX_C" > "$D/guard-maxc.txt"
  pid=$(cat "$D/guard.pid" 2>/dev/null || true)
  args=$( [ -n "$pid" ] && ps -o args= -p "$pid" 2>/dev/null || true)
  case "$args" in
    *"guard.py $CONTAINER_NAME "*) echo "$(date +%T) guard already running: pid $pid" ;;
    *)
      (
        cd "$D"
        nohup python3 -I "$D/guard.py" "$CONTAINER_NAME" "$D/guard-host.csv" "$D/guard-trip.txt" 0.2 "$GUARD_FLOOR_MIB" "$D/guard-maxc.txt" >> "$D/guard.log" 2>&1 < /dev/null &
        echo $! > "$D/guard.pid"
      )
      sleep 1
      pid=$(cat "$D/guard.pid")
      case "$(ps -o args= -p "$pid" 2>/dev/null || true)" in
        *"guard.py $CONTAINER_NAME "*) echo "$(date +%T) guard started: pid $pid" ;;
        *) echo "REFUSED: guard (pid $pid) is not running; see $D/guard.log" >&2; exit 3 ;;
      esac ;;
  esac
fi

mkdir -p "$D/cache/vllm" "$D/cache/flashinfer" "$D/cache/triton" "$HF_CACHE_DIR"
docker network inspect "$DOCKER_NET" >/dev/null 2>&1 || docker network create "$DOCKER_NET" >/dev/null

if [ "$DROP_CACHES" = "1" ]; then
  sync
  if ! echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1; then
    echo "$(date +%T) note: skipped drop_caches (configure passwordless sudo or set DROP_CACHES=0)"
  fi
fi
echo "$(date +%T) before: $(free -m | awk '/^Mem:/{print "used="$3" avail="$7}')"

docker_env_args=(
  -e "HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
  -e "VLLM_USE_RUST_FRONTEND=$RUST_FRONTEND"
  -e "VLLM_ENGINE_READY_TIMEOUT_S=3600"
  -e "VLLM_QWEN4_HUMMING_U3_MOE=$HUMMING_U3_MOE"
  -e "VLLM_QWEN4_HUMMING_U3_GS=$HUMMING_U3_GS"
  -e "VLLM_QWEN4_HUMMING_U4_GS=$HUMMING_U4_GS"
  -e "VLLM_QWEN4_HUMMING_HBS=$HUMMING_HBS"
  -e "VLLM_QWEN4_HUMMING_U4_LAYERS=$HUMMING_U4_LAYERS"
  -e "QWEN4_DRAFT_SHORT_VOCAB=$DRAFT_SHORT_VOCAB"
)
if [ -n "${VLLM_API_KEY:-}" ]; then
  docker_env_args+=(-e "VLLM_API_KEY=$VLLM_API_KEY")
fi
if [ -n "$EXTRA_DOCKER_ENV" ]; then
  for kv in $EXTRA_DOCKER_ENV; do
    docker_env_args+=(-e "$kv")
  done
fi

vllm_args=(
  "$MODEL_ID"
  --served-model-name "$SERVED_MODEL_NAME" --host 0.0.0.0 --port 8000
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto
)
if [ "$FLASHINFER_AUTOTUNE" = "1" ]; then
  vllm_args+=(--enable-flashinfer-autotune)
else
  vllm_args+=(--disable-flashinfer-autotune)
fi
vllm_args+=(--kv-cache-dtype "$KV_DTYPE" --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE")
vllm_args+=(--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)
if [ -n "$SPEC_CFG" ] && [ "$SPEC_CFG" != "none" ]; then
  vllm_args+=(--speculative-config "$SPEC_CFG")
fi
if [ -n "$QUANT_CFG" ] && [ "$QUANT_CFG" != "none" ]; then
  vllm_args+=(--quantization-config "$QUANT_CFG")
fi
if [ -n "$HF_OVERRIDES" ] && [ "$HF_OVERRIDES" != "none" ]; then
  vllm_args+=(--hf-overrides "$HF_OVERRIDES")
fi
if [ "$USE_REPLAYSSM" = "1" ]; then
  vllm_args+=(--use-replayssm --replayssm-buffer-len "$REPLAYSSM_BUFFER_LEN")
fi
vllm_args+=(--gpu-memory-utilization "$GPU_UTIL" "$@")

docker_mount_args=(
  -v "$HF_CACHE_DIR:/root/.cache/huggingface"
  -v "$D/cache/vllm:/root/.cache/vllm"
  -v "$D/cache/flashinfer:/root/.cache/flashinfer"
  -v "$D/cache/triton:/root/.triton"
)
if [ "$USE_PATCHES" = "1" ]; then
  for pair in \
    "model.py:$VLLM_SITE/models/qwen4_exp/nvidia/model.py" \
    "hyperconnection.py:$VLLM_SITE/models/qwen4_exp/nvidia/hyperconnection.py" \
    "mtp.py:$VLLM_SITE/models/qwen4_exp/nvidia/mtp.py" \
    "mxfp4.py:$VLLM_SITE/model_executor/layers/quantization/online/mxfp4.py"; do
    src="$PATCH_DIR/${pair%%:*}"
    dst="${pair#*:}"
    if [ ! -f "$src" ]; then
      echo "REFUSED: missing patched file $src." >&2
      echo "Run ./scripts/apply_patches.py first (or set USE_PATCHES=0 for unpatched vLLM)." >&2
      exit 3
    fi
    docker_mount_args+=(-v "$src:$dst:ro")
  done
fi
if [ -n "$EXTRA_DOCKER_MOUNT" ]; then
  for mv in $EXTRA_DOCKER_MOUNT; do
    docker_mount_args+=(-v "$mv")
  done
fi

docker_extra_flags=()
if [ -n "$API_KEY_FILE" ] && [ -f "$API_KEY_FILE" ]; then
  docker_extra_flags+=(--env-file "$API_KEY_FILE")
fi

docker run -d --name "$CONTAINER_NAME" --restart no --network "$DOCKER_NET" -p "$PUB:8000" \
  --gpus all --privileged --ipc=host \
  "${docker_mount_args[@]}" \
  "${docker_extra_flags[@]}" "${docker_env_args[@]}" \
  "$IMG" "${vllm_args[@]}" >/dev/null

port=${PUB##*:}
for i in $(seq 1 360); do
  if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" != true ]; then
    echo "$(date +%T) CONTAINER STOPPED"; docker logs "$CONTAINER_NAME" > "$D/vllm-load.log" 2>&1; tail -40 "$D/vllm-load.log"; exit 1
  fi
  if curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "$(date +%T) READY after ~$((i * 10)) s: $(free -m | awk '/^Mem:/{print "used="$3" avail="$7" cache="$6}')"
    docker logs "$CONTAINER_NAME" > "$D/vllm-load.log" 2>&1
    grep -o 'GPU KV cache size: [0-9,]* tokens' "$D/vllm-load.log" || echo "no GPU KV cache size line in $D/vllm-load.log"
    exit 0
  fi
  sleep 10
done
echo "$(date +%T) TIMEOUT after 3600 s"; docker logs "$CONTAINER_NAME" > "$D/vllm-load.log" 2>&1; exit 1
