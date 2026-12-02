#!/usr/bin/env bash
# Plan B, second experiment: post-hoc CPU diagnostics on the FEVER formal run (amendment 3, item 6; no verdict).
# Guide: docs/factory/claim_cert_b1_hover_inventory.md; protocol: research/protocols/claim_cert_b1.md
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
exec "${AP_PYTHON:-${AMP_PYTHON:-python3}}" -m work3.claim_cert_b1_posthoc "$@"
