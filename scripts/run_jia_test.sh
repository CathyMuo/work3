#!/usr/bin/env bash
# Test experiment jia_test_v2 (G0 only): selftest, preflight, g0, diagnose, resume, status, unpack (g1 refused,
# chain runs G0 only).
# Guide: docs/factory/jia_test.md. Exit codes: 0 research verdict, 1 validity or feasibility not met (still a reading),
# 2 refused, 3 a stage stopped (partial bundle), 4 an input is missing; a crash (>= 70) of a run is resumed up to 3 times.
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0
PY="${MV_PYTHON:-python3}"
cd "$(dirname "$0")/.." || exit 2
"$PY" -m work3.jia_diag "$@"
code=$?
if [ "$code" -ge 70 ] && [ "${1:-}" != "chain" ]; then
  id=""
  prev=""
  for arg in "$@"; do
    if [ "$prev" = "--id" ]; then id="$arg"; fi
    prev="$arg"
  done
  if [ -n "$id" ]; then
    for attempt in 1 2 3; do
      echo "run_jia_test.sh: exit $code, resume attempt $attempt for $id" >&2
      "$PY" -m work3.jia_diag resume --id "$id"
      code=$?
      if [ "$code" -lt 70 ]; then break; fi
    done
  fi
fi
exit "$code"
