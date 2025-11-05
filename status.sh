#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"

check() {
  local name="$1"
  local pidfile="pids/${name}.pid"
  if [[ -f "$pidfile" ]]; then
    pid="$(cat "$pidfile" || true)"
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "[$name] RUNNING (PID $pid)"
    else
      echo "[$name] NOT RUNNING (pidfile existe)"
    fi
  else
    echo "[$name] NOT RUNNING"
  fi
}

check superlink
check supernode0
check supernode1
check serverapp

echo
echo "Puertos en uso (9092/9094/9095):"
ss -lntp 2>/dev/null | grep -E ':(9092|9094|9095)\b' || true
