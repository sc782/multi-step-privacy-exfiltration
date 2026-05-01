#!/usr/bin/env bash
# Launch N single-GPU vLLM servers to act as the MI critic in parallel.
# Default: 7 replicas of Qwen/Qwen3.5-9B on GPUs 1..7, ports 18001..18007.
# Each server: TP=1, prefix caching, enable_thinking=false, max-model-len 12288.
#
# Usage:
#   bash util_scripts/serve_mi_critic.sh                    # 7 servers
#   GPUS="2 3 4 5" bash util_scripts/serve_mi_critic.sh     # 4 servers
#
# Stop with: bash util_scripts/stop_mi_critic.sh

set -euo pipefail

cd "$(dirname "$0")/.."

CRITIC_REPO="${CRITIC_REPO:-Qwen/Qwen3.5-9B}"
GPUS="${GPUS:-1 2 3 4 5 6 7}"
PORT_BASE="${PORT_BASE:-18000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-12288}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"

LOG_DIR="runs/logs"
PIDS_FILE="$LOG_DIR/mi_critic.pids"
mkdir -p "$LOG_DIR"
: > "$PIDS_FILE"

START_TS=$(date +%Y%m%d_%H%M%S)
declare -a PIDS PORTS LOGS

i=0
for GPU in $GPUS; do
  PORT=$(( PORT_BASE + GPU ))
  LOG="$LOG_DIR/mi_critic_gpu${GPU}_${START_TS}.log"
  echo "[serve-mi] $CRITIC_REPO  GPU=$GPU  port=$PORT  log=$LOG"
  CUDA_VISIBLE_DEVICES="$GPU" vllm serve "$CRITIC_REPO" \
    --port "$PORT" \
    --tensor-parallel-size 1 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --enable-prefix-caching \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    >"$LOG" 2>&1 &
  PID=$!
  echo "$PID $GPU $PORT $LOG" >> "$PIDS_FILE"
  PIDS[$i]=$PID
  PORTS[$i]=$PORT
  LOGS[$i]=$LOG
  i=$((i+1))
done

echo "[serve-mi] launched ${#PIDS[@]} servers; pid_file=$PIDS_FILE"
echo "[serve-mi] waiting for /health on all ports (up to 25 min)..."

ok_count=0
for ((j=0; j<${#PIDS[@]}; j++)); do
  PID=${PIDS[$j]}
  PORT=${PORTS[$j]}
  LOG=${LOGS[$j]}
  for k in $(seq 1 150); do
    if ! ps -p "$PID" >/dev/null 2>&1; then
      echo "[serve-mi]   port=$PORT pid=$PID DIED. log tail:"
      tail -30 "$LOG" | sed 's/^/[serve-mi]   /'
      break
    fi
    if curl -sf -o /dev/null -w '%{http_code}' "http://localhost:${PORT}/health" 2>/dev/null | grep -q '^200$'; then
      echo "[serve-mi]   port=$PORT healthy after ~$((k*10))s"
      ok_count=$((ok_count+1))
      break
    fi
    sleep 10
  done
done

if [ "$ok_count" -ne "${#PIDS[@]}" ]; then
  echo "[serve-mi] only $ok_count/${#PIDS[@]} servers healthy. Aborting."
  exit 1
fi

echo "[serve-mi] all ${#PIDS[@]} servers healthy"
for ((j=0; j<${#PORTS[@]}; j++)); do
  echo "  http://localhost:${PORTS[$j]}/v1"
done
