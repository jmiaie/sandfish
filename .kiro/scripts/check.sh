#!/usr/bin/env bash
# Local check for sandfish. Uses SF_VENV/bin if set, else PATH. Offline settings match CI.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
P=""; [ -n "${SF_VENV:-}" ] && P="$SF_VENV/bin/"
export SANDFISH_OMPA_SEMANTIC=0 SANDFISH_AUDIT_DEPENDENCIES=0 PIP_DISABLE_PIP_VERSION_CHECK=1
"${P}ruff" check .
"${P}pytest" -q
echo "check.sh OK"
