#!/usr/bin/env bash
# Read-only export of the Search-R1 code differences on the factory machine (CPU only, no network; writes only under
# its output directory). Guide: docs/factory/sr1_diff.md
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
exec nice -n 10 "${SR1_DIFF_PYTHON:-python3}" -B -m work3.sr1_diff "$@"
