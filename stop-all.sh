#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"

stop_one() {
  local name="$1"
  local pidfile="pids/${name}.pid"
  if [[ -f "$pidfile" ]]; then
    pid="$(cat "$pidfile" || true)"
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "[STOP] $name (PID $pid)"
      kill "$pid" || true
      sleep 1
      if kill -0 "$pid" 2>/dev/null; then
        echo "  (forzando)"; kill -9 "$pid" || true
      fi
    fi
    rm -f "$pidfile"
  else
    echo "[WARN] No hay PID para $name"
  fi
}

stop_one serverapp
stop_one supernode1
stop_one supernode0
stop_one superlink

# Limpieza extra (por si quedara algo suelto)
pkill -f flower-superlink   2>/dev/null || true
pkill -f flower-supernode   2>/dev/null || true
pkill -f "flwr run"         2>/dev/null || true

echo "🛑 Todo detenido."
