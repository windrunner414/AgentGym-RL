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
  # Pull the canonical AgentGym-RL-Data-ID dataset (all envs, train+eval splits)
  # from the Hugging Face Hub. Files land under AgentItemId/train/ and
  # AgentItemId/eval/ which is what the run scripts expect.
  if [[ ! -d "${ROOT}/AgentItemId/train" ]]; then
    echo "[data] downloading AgentGym/AgentGym-RL-Data-ID from HF Hub"
    "${HF_CMD[@]:-hf download}" \
      AgentGym/AgentGym-RL-Data-ID \
      --repo-type dataset \
      --local-dir "${ROOT}/AgentItemId"
  else
    echo "[data] AgentItemId/train already present, skipping HF download"
  fi

  # The scripts reference both AgentItemId/<env>_train.json (alfworld, sciworld)
  # and AgentItemId/train/<env>_train.json (webshop). The HF dataset provides
  # the latter; mirror to the former for the envs that need it.
  for env in ${ENVS}; do
    src="${ROOT}/AgentItemId/train/${env}_train.json"
    dst="${ROOT}/AgentItemId/${env}_train.json"
    if [[ -f "${src}" && ! -f "${dst}" ]]; then
      ln -sf "train/${env}_train.json" "${dst}"
      echo "[data] linked ${dst} -> train/${env}_train.json"
    fi
  done

  # Webshop uses official human goals split builder — overwrite the HF copy
  # with the deterministic official 12087-goal split the team uses.
  if [[ " ${ENVS} " == *" webshop "* ]]; then
    echo "[data] (re)building webshop official splits via prepare_webshop_splits.py"
    python "${ROOT}/scripts/prepare_webshop_splits.py"
  fi
fi

echo
echo "Done staging. Verify with:"
echo "  ls ${ROOT}/models"
echo "  ls ${ROOT}/AgentItemId"
