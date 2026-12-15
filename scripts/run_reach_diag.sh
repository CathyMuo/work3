#!/usr/bin/env bash
# reach_diag_v1 (hindsight query relabelling and evidence-gated reasoning): selftest, preflight, diag, probe, chain,
# describe, resume, status, unpack. Guide: docs/factory/reach_diag.md. Exit codes: 0 a research verdict or
# REACH_STAGE1_PASS, 1 INVALID*, 2 refused, 3 a stage stopped (partial bundle), 4 INFEASIBLE* (or the smoke test of the
# diagnosis failed in chain); a crash (>= 70) is resumed up to 3 times (chain: the same chain command again, which
# resumes the run that stopped).
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0
PY="${MV_PYTHON:-python3}"
cd "$(dirname "$0")/.." || exit 2
"$PY" -m work3.reach_diag "$@"
code=$?
if [ "$code" -ge 70 ]; then
  if [ "${1:-}" = "chain" ]; then
    for attempt in 1 2 3; do
      echo "run_reach_diag.sh: exit $code, chain attempt $attempt" >&2
      "$PY" -m work3.reach_diag "$@"
      code=$?
      if [ "$code" -lt 70 ]; then break; fi
    done
  else
    id=""
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "--id" ]; then id="$arg"; fi
      prev="$arg"
    done
    if [ -n "$id" ]; then
      for attempt in 1 2 3; do
        echo "run_reach_diag.sh: exit $code, resume attempt $attempt for $id" >&2
        "$PY" -m work3.reach_diag resume --id "$id"
        code=$?
        if [ "$code" -lt 70 ]; then break; fi
      done
    fi
  fi
fi
exit "$code"
