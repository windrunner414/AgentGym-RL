#!/usr/bin/env bash
#SBATCH --job-name=eval_sciworld
#SBATCH --partition=cs321m
#SBATCH --account=cs321m
#SBATCH --qos=cs321m
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=runlogs/%x_%j.out
#SBATCH --error=runlogs/%x_%j.err

# Override on the sbatch line:
#   sbatch --export=ALL,CKPT_ROOT=$ROOT/checkpoints/<EXP>,CKPT_STEPS="50 100" \
#          slurm/eval_sciworld.sbatch

ROOT="${ROOT:-${HOME}/AgentGym-RL-EMPG}"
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
ENV_ADDR="http://127.0.0.1:${PORT:-36005}" \
CKPT_ROOT="${CKPT_ROOT:?set CKPT_ROOT to checkpoints/<EXP_NAME>}" \
CKPT_STEPS="${CKPT_STEPS:-}" \
RESULTS_FILE="${RESULTS_FILE:-${ROOT}/runlogs/eval_sciworld_${SLURM_JOB_ID}.jsonl}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
bash "${ROOT}/scripts/eval_sciworld.sh"
