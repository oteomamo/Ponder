#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python -m pip install --upgrade pip
python -m pip install -r map/requirements.txt
python -m pip install -r map/requirements-optional.txt || echo "c2pa-python did not install; detect falls back to its byte scan for image markers."

echo
echo "Ponder map and detect are installed (no torch, judge off: PONDER_LLM=off)."
echo "Start the app with: bash .devcontainer/start.sh"
echo "Optional MCP server (CPU torch, large download): bash .devcontainer/install-ponder.sh"
