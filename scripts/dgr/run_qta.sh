#!/usr/bin/env bash
# DGR-P1-v1.2 §6.1–6.7。独立输出，不启动续训或调整原检索服务。
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled DO_NOT_TRACK=1
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export WIKI_RSI_ROOT="${WIKI_RSI_ROOT:-$HOME/develop/workspace/work3/outputs/wiki_rsi}"
unset INIT_GLOBAL_STEP
PY="${DGR_PYTHON:-$HOME/develop/persistent-miniconda3/envs/searchr1/bin/python3}"
exec "$PY" -B -m work3.dgr_qta_run "$@"
