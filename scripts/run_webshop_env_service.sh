#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_SH="${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}"
WEBSHOP_ENV="${WEBSHOP_ENV:-agentenv-webshop}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8013}"
LOG_PATH="${LOG_PATH:-}"

if [[ -n "${LOG_PATH}" ]]; then
  mkdir -p "$(dirname "${LOG_PATH}")"
  exec >"${LOG_PATH}" 2>&1
fi

# When invoked from a SLURM sbatch wrapper that has already activated the
# right conda env, skip re-activation. Otherwise activate the legacy team
# defaults (override CONDA_SH / TRAIN_ENV / *_ENV via env to point elsewhere).
if [[ -z "${CONDA_DEFAULT_ENV:-}" && -f "${CONDA_SH:-}" ]]; then
  # shellcheck disable=SC1090
  source "${CONDA_SH}"
  set +u
  conda activate "${TRAIN_ENV:-${ALFWORLD_ENV:-${SCIWORLD_ENV:-${WEBSHOP_ENV:-${BABYAI_ENV:-agentgym-rl}}}}}"
  set -u
fi

# Some conda env activation scripts override HF cache to /tmp.
# Force caches back to /idfsdata to avoid writing to /tmp or /home.
if [[ -z "${HF_HOME:-}" || "${HF_HOME}" == /tmp/* || "${HF_HOME}" == /home/* ]]; then
  HF_HOME="${HF_HOME:-${ROOT}/.cache/hf}"
fi
if [[ -z "${TRANSFORMERS_CACHE:-}" || "${TRANSFORMERS_CACHE}" == /tmp/* || "${TRANSFORMERS_CACHE}" == /home/* ]]; then
  TRANSFORMERS_CACHE="${HF_HOME}/hub"
fi
mkdir -p "${HF_HOME}" "${TRANSFORMERS_CACHE}"
export HF_HOME TRANSFORMERS_CACHE

export WEBSHOP_DATASET_SIZE="${WEBSHOP_DATASET_SIZE:-all}"
export WEBSHOP_GOAL_SOURCE="${WEBSHOP_GOAL_SOURCE:-human}"
export WEBSHOP_HUMAN_GOAL_MODE="${WEBSHOP_HUMAN_GOAL_MODE:-official}"
export WEBSHOP_GOAL_SPLIT="${WEBSHOP_GOAL_SPLIT:-train}"
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="${no_proxy:-127.0.0.1,localhost}"

cd "${ROOT}"
exec env \
  -u http_proxy -u https_proxy -u all_proxy \
  -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  NO_PROXY="${NO_PROXY}" \
  no_proxy="${no_proxy}" \
  HF_HOME="${HF_HOME}" \
  TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}" \
  WEBSHOP_DATASET_SIZE="${WEBSHOP_DATASET_SIZE}" \
  WEBSHOP_GOAL_SOURCE="${WEBSHOP_GOAL_SOURCE}" \
  WEBSHOP_HUMAN_GOAL_MODE="${WEBSHOP_HUMAN_GOAL_MODE}" \
  WEBSHOP_GOAL_SPLIT="${WEBSHOP_GOAL_SPLIT}" \
  webshop --host "${HOST}" --port "${PORT}"
