#!/usr/bin/env bash
#SBATCH --job-name=empg_alfworld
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

# Override these on `sbatch --export=ALL,EXP_NAME=...` to keep `EXP_NAME` stable
# across chained jobs (so `trainer.resume_mode=auto` finds the previous ckpt).
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${ROOT}/slurm/_common.sh"

ENV_SVC_ENV="${ENV_SVC_ENV:-agentenv-alfworld}"
TRAIN_ENV="${TRAIN_ENV:-agentgym-rl}"
ENV_LOG="${ROOT}/runlogs/${SLURM_JOB_NAME}_envsvc_${SLURM_JOB_ID}.log"

# 1. Launch env service in the background under its own conda env.
(
  conda activate "${ENV_SVC_ENV}"
  PORT="${PORT:-36001}" \
  LOG_PATH="${ENV_LOG}" \
  bash "${ROOT}/scripts/run_alfworld_env_service.sh"
) &
register_bg $!
wait_for_http "http://127.0.0.1:${PORT:-36001}/" 600

# 2. Run training in the foreground under the trainer env.
conda activate "${TRAIN_ENV}"
EXP_NAME="${EXP_NAME:-alfworld_empg_qwen25_7b_chain}" \
ENV_ADDR="http://127.0.0.1:${PORT:-36001}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
bash "${ROOT}/scripts/run_alfworld_empg_train.sh"
