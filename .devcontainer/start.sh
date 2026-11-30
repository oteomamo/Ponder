#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-site}"
PORT="${PORT:-8000}"
export PONDER_LLM="${PONDER_LLM:-off}"

usage() {
  cat <<EOF
Ponder in a Codespace (judge off: PONDER_LLM=$PONDER_LLM)

  bash .devcontainer/start.sh            site: live map at /ponder/, replay demo at /ponder/demo/ (port $PORT)
  bash .devcontainer/start.sh demo       replay demo only, at / (SCENARIO=demo)
  bash .devcontainer/start.sh live       live feeds only, at / (no resident reports, no admin)
  bash .devcontainer/start.sh detect     detect feed and POST /detect on port 8100

Open the PORTS tab and click the globe next to port $PORT, then add /ponder/ or /ponder/demo/
to the address in site mode. Ports are private to you unless you change their visibility.
EOF
}

case "$MODE" in
  site)
    cd "$ROOT/map"
    exec python -m uvicorn deploy.site:app --host 0.0.0.0 --port "$PORT"
    ;;
  demo)
    cd "$ROOT/map"
    exec env SCENARIO=demo HOST=0.0.0.0 PORT="$PORT" python -m danger_map
    ;;
  live)
    cd "$ROOT/map"
    exec env -u SCENARIO HOST=0.0.0.0 PORT="$PORT" python -m danger_map
    ;;
  detect)
    cd "$ROOT"
    exec python -m detect.pipeline serve --host 0.0.0.0 --port 8100
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    usage
    exit 2
    ;;
esac
