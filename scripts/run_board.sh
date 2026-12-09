#!/usr/bin/env bash
# Work 3 progress board: a read-only local web service (research briefing, research roadmap, GPU strip).
#   bash scripts/run_board.sh            -> http://127.0.0.1:8766/
# It reads research/STATE.json and the other files under research/; there are no run cards.
# Env: BOARD_PYTHON (python), BOARD_HOST (127.0.0.1), BOARD_PORT (8766).
set -euo pipefail
cd "$(dirname "$0")/.."
py=${BOARD_PYTHON:-python}
if ! command -v "$py" >/dev/null 2>&1; then printf '%s\n' 'Python 不存在；请设置 BOARD_PYTHON。' >&2; exit 1; fi
exec "$py" -m work3.board --host "${BOARD_HOST:-127.0.0.1}" --port "${BOARD_PORT:-8766}" "$@"
