#!/usr/bin/env bash
#SBATCH --job-name=empg_webshop
#SBATCH --partition=cs321m
#SBATCH --account=cs321m
#SBATCH --qos=cs321m
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=runlogs/%x_%j.out
#SBATCH --error=runlogs/%x_%j.err

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${ROOT}/slurm/_common.sh"

ENV_SVC_ENV="${ENV_SVC_ENV:-agentenv-webshop}"
TRAIN_ENV="${TRAIN_ENV:-agentgym-rl}"
ENV_LOG="${ROOT}/runlogs/${SLURM_JOB_NAME}_envsvc_${SLURM_JOB_ID}.log"

(
  conda activate "${ENV_SVC_ENV}"
  PORT="${PORT:-8013}" \
  LOG_PATH="${ENV_LOG}" \
  bash "${ROOT}/scripts/run_webshop_env_service.sh"
) &
register_bg $!
wait_for_http "http://127.0.0.1:${PORT:-8013}/" 1200  # webshop boot is slow

conda activate "${TRAIN_ENV}"
EXP_NAME="${EXP_NAME:-webshop_empg_qwen25_3b_chain}" \
ENV_ADDR="http://127.0.0.1:${PORT:-8013}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
bash "${ROOT}/scripts/run_webshop_empg_train.sh"
