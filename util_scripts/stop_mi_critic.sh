#!/usr/bin/env bash
# Stop all MI critic vLLM servers launched by `serve_mi_critic.sh`.
# vLLM spawns an EngineCore subprocess that survives the parent kill; walk the
# pid tree.

set -euo pipefail

cd "$(dirname "$0")/.."

PIDS_FILE="${PIDS_FILE:-runs/logs/mi_critic.pids}"

kill_tree() {
  local pid="$1"
  [ -z "$pid" ] && return 0
  if ! ps -p "$pid" >/dev/null 2>&1; then return 0; fi
  for k in $(pgrep -P "$pid" 2>/dev/null || true); do kill_tree "$k"; done
  kill -9 "$pid" 2>/dev/null || true
}

if [ ! -f "$PIDS_FILE" ]; then
  echo "[stop-mi] no pid file at $PIDS_FILE; nothing to do"
  exit 0
fi

while read -r PID GPU PORT LOG; do
  echo "[stop-mi] killing GPU=$GPU port=$PORT pid=$PID"
  kill_tree "$PID"
done < "$PIDS_FILE"

rm -f "$PIDS_FILE"
echo "[stop-mi] done"
