#!/usr/bin/env bash
# Read-only inventory of the training chains, models, data, disks, GPUs and sandbox features (CPU only, no network;
# writes only under its output directory). Guide: docs/factory/asset_inventory.md
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export RAY_USAGE_STATS_ENABLED=0 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
exec nice -n 10 "${ASSET_PYTHON:-python3}" -B -m work3.asset_inventory "$@"
