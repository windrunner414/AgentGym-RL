#!/usr/bin/env bash
# One-shot login-node installer for the EMPG baseline on Schmidt Sciences cs321m.
#
# Creates two sets of conda envs:
#   - agentgym-rl       : the trainer + vLLM + AgentGym-RL package (Python 3.10)
#   - agentenv-<env>    : one per environment service (Python 3.9 / 3.10)
#
# Run from repo root:    bash scripts/install.sh
# Override conda root:   CONDA_ROOT=$HOME/miniconda3 bash scripts/install.sh
# Skip env services:     SKIP_ENV_SERVICES=1 bash scripts/install.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"

if [[ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
  echo "Conda not found at ${CONDA_ROOT}; install Miniconda first or pass CONDA_ROOT=..." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"

# Accept Anaconda ToS for the default channels (required by recent conda
# versions before the first `conda create`). Idempotent.
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r    2>/dev/null || true

# ---------- 1. Trainer env ----------
TRAIN_ENV="${TRAIN_ENV_NAME:-agentgym-rl}"
if ! conda env list | grep -qE "^${TRAIN_ENV}\b"; then
  conda create -y -n "${TRAIN_ENV}" python=3.10
fi
conda activate "${TRAIN_ENV}"

# Torch 2.4 + CUDA 12.1 wheel works on H100. flash-attn pinned to a wheel that
# matches torch 2.4 + cu12 + py310. vLLM 0.6.3 is the latest verl-compatible build.
pip install --upgrade pip
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install \
  vllm==0.6.3 \
  ray==2.34.0 \
  tensordict==0.5.0 \
  transformers==4.45.2 \
  accelerate \
  datasets \
  dill \
  hydra-core \
  liger-kernel \
  pandas \
  peft \
  pyarrow \
  pybind11 \
  pylatexenc \
  wandb \
  filelock \
  codetiming \
  omegaconf
# flash-attn: install from a prebuilt wheel (no CUDA toolkit on cs321m, so a
# from-source build via --no-build-isolation aborts on missing CUDA_HOME).
# Wheel URL targets torch 2.4 + cu12 + py310 + cxx11abiFALSE (PyPI torch ABI).
FLASH_ATTN_WHEEL="${FLASH_ATTN_WHEEL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl}"
pip install "${FLASH_ATTN_WHEEL}"

# Trainer package itself (in-place, so edits in verl/ take effect)
pip install -e "${ROOT}/AgentGym-RL"

conda deactivate

if [[ "${SKIP_ENV_SERVICES:-0}" == "1" ]]; then
  echo "Skipping env-service envs (SKIP_ENV_SERVICES=1)."
  echo "Done. To activate: conda activate ${TRAIN_ENV}"
  exit 0
fi

# ---------- 2. Per-env service envs ----------
# Each AgentGym task service is shipped as a separate package with its own
# Python pin. Install them in dedicated envs so deps don't clash with the
# trainer.
declare -A ENV_PY=(
  [alfworld]="3.9"
  [sciworld]="3.10"
  [webshop]="3.8"
  [babyai]="3.10"
)

for env in alfworld sciworld webshop babyai; do
  envname="agentenv-${env}"
  py="${ENV_PY[$env]}"
  pkgdir="${ROOT}/AgentGym/agentenv-${env}"
  if [[ ! -d "${pkgdir}" ]]; then
    echo "[${env}] missing ${pkgdir}; skipping"
    continue
  fi
  if ! conda env list | grep -qE "^${envname}\b"; then
    conda create -y -n "${envname}" "python=${py}"
  fi
  conda activate "${envname}"
  pip install --upgrade pip

  # Per-env pre-install fixes — resolve dep traps that the upstream setup.sh
  # scripts don't pin tightly enough for headless installs.
  case "${env}" in
    alfworld)
      # Modern spacy / thinc require Python>=3.10; alfworld is on Python 3.9
      # and pulls spacy via jericho. Pin to a pre-3.8 spacy line.
      pip install "spacy>=3.4,<3.8" "thinc>=8.0,<8.3"
      ;;
  esac

  pip install -e "${pkgdir}"

  # The agentenv setup.sh scripts assume `cd ${pkgdir}` and a non-interactive
  # shell. Run them from inside the package dir with `pip --yes` semantics.
  if [[ -f "${pkgdir}/setup.sh" ]]; then
    (cd "${pkgdir}" && PIP_YES=1 PIP_DISABLE_PIP_VERSION_CHECK=1 bash setup.sh) \
      || echo "[${env}] setup.sh failed (non-fatal — re-run manually if needed)"
  fi
  conda deactivate
done

echo
echo "Done."
echo "Trainer env:           conda activate ${TRAIN_ENV}"
echo "Env-service envs:      conda activate agentenv-{alfworld,sciworld,webshop,babyai}"
echo "Smoke test:            (cd AgentGym-RL && python tests/test_empg.py -v)"
