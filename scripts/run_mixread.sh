#!/usr/bin/env bash
# mixread_v1 (pair-isolation training for mixed retrieval packs): selftest, preflight, prep, cap, score, pilot, main,
# read, chain, resume, status, unpack. Guide: docs/factory/mixread.md. Exit codes: 0 a research verdict or
# MIX_UNTESTABLE (or a stage subcommand that stopped after its stage as asked), 1 INVALID, 2 refused (nothing written),
# 3 a stage stopped (INCOMPLETE: resume continues; failed and unfinished jobs are redone), 4 INFEASIBLE,
# 5 FULL_LOAD_FAIL, 6 waiting for an answer (main estimated above 96 hours). After exit 3 or a crash (>= 70) the same
# command runs again up to 3 times: on a run that exists it resumes (with the recorded arguments) up to the same stage.
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
PY="${MV_PYTHON:-python3}"
cd "$(dirname "$0")/.." || exit 2
"$PY" -m work3.mix_run "$@"
code=$?
if [ "$code" -eq 3 ] || [ "$code" -ge 70 ]; then
  id=""
  prev=""
  for arg in "$@"; do
    if [ "$prev" = "--id" ]; then id="$arg"; fi
    prev="$arg"
  done
  if [ -n "$id" ]; then
    for attempt in 1 2 3; do
      echo "run_mixread.sh: exit $code, attempt $attempt again for $id" >&2
      "$PY" -m work3.mix_run "$@"
      code=$?
      if [ "$code" -ne 3 ] && [ "$code" -lt 70 ]; then break; fi
    done
  fi
fi
exit "$code"
