#!/usr/bin/env bash
# DGR first batch, run B: G0-B continued-training baselines (protocol research/protocols/dgr_p1_v1_2.md, section 3).
#   bash scripts/dgr/run_g0b.sh   needs the selftest and run A (G0-R and the dry run) in the same output directory
#   --check-b0-fallback   read-only check of a normal B0 non-finite STOP
#   --resume-b0-fallback  section 3.4, one fallback configuration only (docs/factory/dgr_g0b_fallback.md)
# Guide: docs/factory/dgr_g0.md. Uses the four GPUs (keep-alive training paused, retrieval server running).
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled DO_NOT_TRACK=1
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1
unset INIT_GLOBAL_STEP  # the factory trainer would start counting steps from it
PY="${DGR_PYTHON:-/root/develop/persistent-miniconda3/envs/searchr1/bin/python3}"
exec "$PY" -B -m work3.dgr_run g0b --python "$PY" "$@"
