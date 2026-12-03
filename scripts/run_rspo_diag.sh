#!/usr/bin/env bash
# Retrieval-smoothing diagnostic (rspo_diag_v1): S0 inventory, S1 sampling, sigma_0 calibration, S2 rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
exec "${AP_PYTHON:-python3}" -m work3.rspo_diag "$@"
