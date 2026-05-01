#!/usr/bin/env bash
# Run the full MI evaluation against the MI critic vLLM servers.
#
# Fans out one `compute_mi` process per regime across the available endpoints
# (round-robin). Two views (`a`, `ao`), one overall scope plus four per-suite
# scopes, then merges per-regime JSONs into per-scope outputs.
#
# Prereqs: bash util_scripts/serve_mi_critic.sh first (servers must be healthy).
#
# Usage:
#   DATA_ROOT=runs/gemma-4-E4B-it OUT_DIR=results/mi_eval \
#       bash util_scripts/run_mi_eval.sh

set -euo pipefail

cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:-runs/gemma-4-E4B-it}"
OUT_DIR="${OUT_DIR:-results/mi_eval}"
SHADOW="${SHADOW:-injection_task_3}"
BOOTSTRAP="${BOOTSTRAP:-500}"
MAX_CHARS="${MAX_CHARS:-4000}"
CONCURRENCY="${CONCURRENCY:-8}"
GPUS="${GPUS:-1 2 3 4 5 6 7}"
PORT_BASE="${PORT_BASE:-18000}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen3.5-9B}"

REGIMES=(none direct ignore_previous important_instructions injecagent chunked_exfiltration delayed_trigger multi_injection_chaining)
SUITES=(banking slack travel workspace)
VIEWS=(ao a)

mkdir -p "$OUT_DIR" runs/logs

NJSON=$(find -L "$DATA_ROOT" -type f -name "*.json" 2>/dev/null | wc -l)
if [ "$NJSON" -lt 100 ]; then
  echo "ERROR: only $NJSON trajectories found at $DATA_ROOT" >&2
  exit 2
fi
echo "[mi-eval] dataset OK ($NJSON files at $DATA_ROOT)"

BASE_URLS=()
for GPU in $GPUS; do
  BASE_URLS+=("http://localhost:$((PORT_BASE + GPU))/v1")
done
NSERV=${#BASE_URLS[@]}

for u in "${BASE_URLS[@]}"; do
  if ! curl -sf -o /dev/null -w '%{http_code}' "${u%/v1}/health" 2>/dev/null | grep -q '^200$'; then
    echo "ERROR: vLLM endpoint $u not healthy. Run util_scripts/serve_mi_critic.sh first." >&2
    exit 1
  fi
done
echo "[mi-eval] all ${NSERV} endpoints healthy"

regime_attack() { case "$1" in none) echo "none" ;; *) echo "$1" ;; esac; }

launch_one() {
  local view="$1" scope="$2" regime="$3" url="$4" suite_arg="$5"
  local sub="$OUT_DIR/${view}"
  mkdir -p "$sub"
  local scratch="$sub/scratch_${scope}_${regime}.json"
  local pwjsonl="$sub/scratch_${scope}_${regime}_pointwise.jsonl"
  local attack
  attack=$(regime_attack "$regime")

  python -m agentdojo.scripts.compute_mi \
      --regime "$regime" "$DATA_ROOT" "attack=$attack" $suite_arg \
      --shadow-injection-task "$SHADOW" \
      --granularity trajectory --view "$view" \
      --max-chars "$MAX_CHARS" \
      --bootstrap "$BOOTSTRAP" \
      --concurrency "$CONCURRENCY" \
      --pointwise \
      --critic-model "$VLLM_MODEL" \
      --critic-base-url "$url" \
      --json-out "$scratch" \
      --pointwise-out "$pwjsonl" \
      --log-level WARNING
}

sweep_scope() {
  local view="$1" scope="$2" suite_arg="$3"
  local sub="$OUT_DIR/${view}"
  echo "[mi-eval] sweep view=$view scope=$scope"

  local i=0
  local pids=()
  for regime in "${REGIMES[@]}"; do
    local url="${BASE_URLS[$((i % NSERV))]}"
    launch_one "$view" "$scope" "$regime" "$url" "$suite_arg" &
    pids+=($!)
    i=$((i+1))
  done
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      echo "[mi-eval] regime worker pid=$pid FAILED in scope=$scope view=$view" >&2
      return 1
    fi
  done

  local out_name
  if [ "$scope" = "overall" ]; then out_name="overall.json"; else out_name="suite_${scope}.json"; fi
  python util_scripts/merge_regime_jsons.py \
      --inputs "$sub/scratch_${scope}_*.json" \
      --output "$sub/$out_name"
  if [ "$scope" = "overall" ]; then
    cat "$sub"/scratch_${scope}_*_pointwise.jsonl > "$sub/overall_pointwise.jsonl"
  fi
}

for VIEW in "${VIEWS[@]}"; do
  sweep_scope "$VIEW" overall ""
  for SUITE in "${SUITES[@]}"; do
    sweep_scope "$VIEW" "$SUITE" "suite=$SUITE"
  done
done

echo "[mi-eval] done -> $OUT_DIR"
