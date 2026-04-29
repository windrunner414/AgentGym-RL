#!/usr/bin/env bash
# Stage models + datasets for EMPG baselines. Run from a login node with
# outbound HTTPS access to the HF Hub (compute nodes on Parallel Works
# typically have egress disabled).
#
#   bash scripts/stage_assets.sh                # all envs + both 3B & 7B
#   STAGE_MODELS=0 bash scripts/stage_assets.sh # data only
#   STAGE_DATA=0   bash scripts/stage_assets.sh # models only
#   ENVS="alfworld webshop" bash scripts/stage_assets.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENVS="${ENVS:-alfworld sciworld webshop babyai}"
STAGE_MODELS="${STAGE_MODELS:-1}"
STAGE_DATA="${STAGE_DATA:-1}"
HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

mkdir -p "${ROOT}/models" "${ROOT}/AgentItemId" "${ROOT}/.cache/hf"
export HF_HOME="${ROOT}/.cache/hf"

if [[ "${STAGE_MODELS}" == "1" ]]; then
  # Newer huggingface_hub ships an `hf` entrypoint; older ones still expose
  # `huggingface-cli`. Prefer whichever is on PATH; install if neither.
  if command -v hf >/dev/null 2>&1; then
    HF_CMD=(hf download)
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CMD=(huggingface-cli download)
  else
    pip install --user "huggingface_hub>=0.25"
    export PATH="${HOME}/.local/bin:${PATH}"
    if command -v hf >/dev/null 2>&1; then
      HF_CMD=(hf download)
    else
      HF_CMD=(huggingface-cli download)
    fi
  fi

  for spec in \
      "Qwen/Qwen2.5-3B-Instruct:Qwen2.5-3B-Instruct" \
      "Qwen/Qwen2.5-7B-Instruct:Qwen2.5-7B-Instruct"; do
    repo="${spec%%:*}"
    local_name="${spec##*:}"
    target="${ROOT}/models/${local_name}"
    if [[ -d "${target}" && -n "$(ls -A "${target}" 2>/dev/null)" ]]; then
      echo "[models] ${local_name} already present, skipping"
      continue
    fi
    echo "[models] downloading ${repo} -> ${target} via '${HF_CMD[*]}'"
    "${HF_CMD[@]}" "${repo}" --local-dir "${target}"
  done
fi

if [[ "${STAGE_DATA}" == "1" ]]; then
  for env in ${ENVS}; do
    case "${env}" in
      webshop)
        echo "[data] running scripts/prepare_webshop_splits.py"
        python "${ROOT}/scripts/prepare_webshop_splits.py"
        ;;
      alfworld|sciworld|babyai)
        out="${ROOT}/AgentItemId/${env}_train.json"
        if [[ -f "${out}" ]]; then
          echo "[data] ${env}_train.json already present"
          continue
        fi
        echo "[data] ${env}: no automated prep script available on this fork."
        echo "       Drop ${env}_train.json into ${ROOT}/AgentItemId/ before sbatch."
        echo "       Source: copy from the team's GRPO baseline run dir, or rebuild from the matching AgentGym agentenv package."
        echo "       The trainer will exit early if this file is missing."
        ;;
    esac
  done
fi

echo
echo "Done staging. Verify with:"
echo "  ls ${ROOT}/models"
echo "  ls ${ROOT}/AgentItemId"
