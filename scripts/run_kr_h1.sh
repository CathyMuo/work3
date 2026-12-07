#!/usr/bin/env bash
# Knowledge-randomisation experiment (kr_h1_v2.2): G-H1-1 (inference only) and G-H1-2 (short training).
#   run       a new run (needs --id kr-h1-<name>), every stage in order
#   resume    continue an existing run (--id), finished stages are skipped
#   s0        the CPU inventory only (needs --id); no GPU is used
#   preflight S0, VOCAB and LENSCHECK on the real corpus (needs --id and the paths of `run`); CPU only, the GPUs may
#             stay busy; continue the same run afterwards with `resume`
#   status    print STATUS.txt of a run (--id)
#   selftest  every verdict branch on stand-in stages, CPU only
# Exit codes: 0 finished with a research decision, 1 a validity condition failed, 2 refused before the start,
# 3 a critical stage failed after its retries, 4 S0 failed. After an abnormal end of the orchestrator itself
# (exit code >= 70) the loop below resumes the same run, at most three times.
# Guide: docs/factory/kr_h1.md; frozen protocol: research/protocols/kr_h1_v2.2.md.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 WANDB_MODE=disabled
PY="${AP_PYTHON:-python3}"
command="${1:-}"
case "$command" in
  run|resume|s0|preflight|status|selftest) ;;
  *) echo "usage: bash scripts/run_kr_h1.sh run|resume|s0|preflight|status|selftest [--id kr-h1-NAME] [options]" >&2; exit 2 ;;
esac
shift
run_id=""
stop_after=()
if [ "$command" = "preflight" ]; then stop_after=(--stop-after LENSCHECK); fi
if [ "$command" = "s0" ]; then stop_after=(--stop-after S0); fi
previous=""
for argument in "$@"; do
  if [ "$previous" = "--id" ]; then run_id="$argument"; fi
  if [ "$previous" = "--stop-after" ]; then stop_after=(--stop-after "$argument"); fi
  previous="$argument"
done
"$PY" -m work3.kr_run "$command" "$@"
code=$?
if [ "$command" = "run" ] || [ "$command" = "resume" ] || [ "$command" = "s0" ] || [ "$command" = "preflight" ]; then
  restarts=0
  while [ "$code" -ge 70 ] && [ "$restarts" -lt 3 ] && [ -n "$run_id" ]; do
    restarts=$((restarts + 1))
    echo "orchestrator ended abnormally (exit $code); resuming $run_id (restart $restarts of 3)" >&2
    sleep 30
    "$PY" -m work3.kr_run resume --id "$run_id" "${stop_after[@]}"
    code=$?
  done
fi
exit "$code"
