#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_SH="${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}"
ALFWORLD_ENV="${ALFWORLD_ENV:-agentenv-alfworld}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-36001}"
LOG_PATH="${LOG_PATH:-}"
ALFWORLD_DATA="${ALFWORLD_DATA:-${HOME}/.cache/alfworld}"

TMPDIR="${TMPDIR:-${ROOT}/.cache/tmp}"
TMP="${TMP:-${TMPDIR}}"
TEMP="${TEMP:-${TMPDIR}}"
HF_HOME="${HF_HOME:-${ROOT}/.cache/hf}"
TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/hub}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ROOT}/.cache/xdg}"

mkdir -p "${ALFWORLD_DATA}" "${TMPDIR}" "${HF_HOME}" "${TRANSFORMERS_CACHE}" "${XDG_CACHE_HOME}"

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

export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="${no_proxy:-127.0.0.1,localhost}"

cd "${ROOT}"
exec env \
  -u http_proxy -u https_proxy -u all_proxy \
  -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  NO_PROXY="${NO_PROXY}" \
  no_proxy="${no_proxy}" \
  ALFWORLD_DATA="${ALFWORLD_DATA}" \
  TMPDIR="${TMPDIR}" \
  TMP="${TMP}" \
  TEMP="${TEMP}" \
  HF_HOME="${HF_HOME}" \
  TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}" \
  XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
  alfworld --host "${HOST}" --port "${PORT}"
