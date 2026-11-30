#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
ponder setup
ponder tools

echo
echo "The ponder MCP server is installed (CPU only)."
