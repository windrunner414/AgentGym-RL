#!/usr/bin/env bash
# Shared helpers used by every cs321m sbatch wrapper.
# Sourced from inside the job; exits the calling script on failure.

set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# ---- Paths ----
export PYTHONUNBUFFERED=1
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="${no_proxy:-127.0.0.1,localhost}"
export HF_HOME="${HF_HOME:-${ROOT}/.cache/hf}"
mkdir -p "${HF_HOME}" "${ROOT}/runlogs"

# ---- Conda activation (override via CONDA_ROOT, TRAIN_ENV, ENV_SVC_ENV) ----
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
if [[ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
  echo "Cannot locate conda.sh at ${CONDA_ROOT}/etc/profile.d/conda.sh" >&2
  return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"

# ---- Wandb ----
# Auto-source the user's credentials from XDG config if present.
# The file should set WANDB_API_KEY and (optionally) WANDB_ENTITY. Live
# *outside* the repo (.gitignore guards in-repo paths anyway).
WANDB_CREDS_FILE="${WANDB_CREDS_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/wandb/empg.env}"
if [[ -f "${WANDB_CREDS_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${WANDB_CREDS_FILE}"
fi
# Online mode when we have an API key, else offline so the run never blocks.
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  export WANDB_MODE="${WANDB_MODE:-online}"
else
  export WANDB_MODE="${WANDB_MODE:-offline}"
fi

# ---- Service liveness helper ----
wait_for_http() {
  local url="$1"
  local timeout="${2:-300}"
  local start=$(date +%s)
  echo "[sbatch] waiting up to ${timeout}s for ${url}"
  until curl -sf -o /dev/null --max-time 5 "${url}"; do
    if (( $(date +%s) - start > timeout )); then
      echo "[sbatch] timed out waiting for ${url}" >&2
      return 1
    fi
    sleep 5
  done
  echo "[sbatch] ${url} is up"
}

# ---- Background-process bookkeeping ----
declare -a _BG_PIDS=()
register_bg() { _BG_PIDS+=("$1"); }
cleanup_bg() {
  for pid in "${_BG_PIDS[@]:-}"; do
    [[ -z "${pid}" ]] && continue
    if kill -0 "${pid}" 2>/dev/null; then
      echo "[sbatch] stopping bg pid ${pid}"
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup_bg EXIT
