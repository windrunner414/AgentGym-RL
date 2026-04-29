#!/usr/bin/env bash
#SBATCH --job-name=empg_sciworld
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

ENV_SVC_ENV="${ENV_SVC_ENV:-agentenv-sciworld}"
TRAIN_ENV="${TRAIN_ENV:-agentgym-rl}"
ENV_LOG="${ROOT}/runlogs/${SLURM_JOB_NAME}_envsvc_${SLURM_JOB_ID}.log"

(
  conda activate "${ENV_SVC_ENV}"
  PORT="${PORT:-36005}" \
  LOG_PATH="${ENV_LOG}" \
  bash "${ROOT}/scripts/run_sciworld_env_service.sh"
) &
register_bg $!
wait_for_http "http://127.0.0.1:${PORT:-36005}/" 600

conda activate "${TRAIN_ENV}"
EXP_NAME="${EXP_NAME:-sciworld_empg_qwen25_3b_chain}" \
ENV_ADDR="http://127.0.0.1:${PORT:-36005}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
bash "${ROOT}/scripts/run_sciworld_empg_train.sh"
