#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"
mkdir -p logs
echo "Mostrando logs (Ctrl+C para salir)..."
tail -n +1 -F logs/superlink.log logs/supernode0.log logs/supernode1.log logs/serverapp.log
