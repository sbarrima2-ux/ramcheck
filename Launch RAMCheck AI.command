#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -x ".venv/bin/python" ]; then
  PYTHONPATH=src exec .venv/bin/python -m ramcheck.ui.app
else
  PYTHONPATH=src exec python3 -m ramcheck.ui.app
fi
