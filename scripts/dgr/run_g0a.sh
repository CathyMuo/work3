#!/usr/bin/env bash
# DGR first batch, run A (protocol research/protocols/dgr_p1_v1_2.md, section 8).
#   bash scripts/dgr/run_g0a.sh --selftest   checks before any reading (small runs of every path, F3 self-check)
#   bash scripts/dgr/run_g0a.sh              G0-R, the learning-rate-0 dry run, G0-C, then F3
# Guide: docs/factory/dgr_g0.md. Uses the four GPUs (keep-alive training paused, retrieval server running).
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled DO_NOT_TRACK=1
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1
unset INIT_GLOBAL_STEP  # the factory trainer would start counting steps from it
PY="${DGR_PYTHON:-/root/develop/persistent-miniconda3/envs/searchr1/bin/python3}"
exec "$PY" -B -m work3.dgr_run g0a --python "$PY" "$@"
