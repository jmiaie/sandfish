#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
P=""; [ -n "${SF_VENV:-}" ] && P="$SF_VENV/bin/"
"${P}ruff" check .
echo "fast-check OK"
