#!/usr/bin/env bash
# Plan B, second experiment (claim_cert_b1_v1): pilot (pre-audit run) and run (formal run), 4 GPUs.
# Guide: docs/factory/claim_cert_b1.md; protocol: research/protocols/claim_cert_b1.md
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
exec "${AP_PYTHON:-${AMP_PYTHON:-python3}}" -m work3.claim_cert_b1 "$@"
