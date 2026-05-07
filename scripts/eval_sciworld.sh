#!/usr/bin/env bash
# Evaluate SciWorld checkpoints from an EMPG run.
# Mirrors scripts/eval_alfworld.sh — same eval pipeline (verl.agent_trainer.
# main_generation + checkpoint loop + FSDP→HF auto-merge + OOM-fallback
# ladder + JSONL results) but with sciworld-specific knobs from upstream
# examples/eval/sciworld_eval.sh.
#
# Usage:
#   CKPT_ROOT=$ROOT/checkpoints/<EXP_NAME> \
#   CKPT_STEPS="50 100" \
#       bash scripts/eval_sciworld.sh
#
# Env vars:
#   CKPT_ROOT        parent dir holding global_step_*/ subdirs (required)
#   CKPT_STEPS       space-separated step numbers to eval, e.g. "50 100"
#                    default: every global_step_* under CKPT_ROOT
#   RESULTS_FILE     where to append JSONL summary lines
#                    default: $ROOT/runlogs/eval_sciworld.jsonl
#   ENV_ADDR         SciWorld env-service address (default 127.0.0.1:36005)
#   EVAL_TEST_FILE   JSON list of {item_id} prompts inside EVAL_DATA_DIR
#   EVAL_TEST_SOURCE Source JSON to copy into EVAL_TEST_FILE
#                    default: $ROOT/AgentItemId/eval/sciworld_test.json
#   N_SAMPLES        evals per item (default 1)
#   EVAL_BATCH_SIZE  preferred concurrency; auto-fallback on OOM (default 32)

set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${ROOT}/AgentGym-RL"

ENV_ADDR="${ENV_ADDR:-http://127.0.0.1:36005}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
RESULTS_FILE="${RESULTS_FILE:-${ROOT}/runlogs/eval_sciworld.jsonl}"
OVERWRITE_RESULTS="${OVERWRITE_RESULTS:-0}"
SKIP_DONE_MODELS="${SKIP_DONE_MODELS:-1}"

MAX_ROUND="${MAX_ROUND:-30}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8192}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_TOKENS_PER_TURN="${MAX_TOKENS_PER_TURN:-200}"
AGENT_TIMEOUT="${AGENT_TIMEOUT:-600}"
N_SAMPLES="${N_SAMPLES:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"

CKPT_ROOT="${CKPT_ROOT:?CKPT_ROOT must point at the run checkpoints/<EXP_NAME>/ dir}"
CKPT_STEPS="${CKPT_STEPS:-}"

EVAL_DATA_DIR="${EVAL_DATA_DIR:-${ROOT}/AgentEval/sciworld}"
EVAL_TEST_FILE="${EVAL_TEST_FILE:-${EVAL_DATA_DIR}/sciworld_test.json}"
EVAL_TEST_SOURCE="${EVAL_TEST_SOURCE:-${ROOT}/AgentItemId/eval/sciworld_test.json}"

TMPDIR="${TMPDIR:-${ROOT}/.cache/tmp}"
TMP="${TMP:-${TMPDIR}}"
TEMP="${TEMP:-${TMPDIR}}"
HF_HOME="${HF_HOME:-${ROOT}/.cache/hf}"
TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/hub}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ROOT}/.cache/xdg}"
WANDB_DIR="${WANDB_DIR:-${ROOT}/.cache/wandb}"
WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-${WANDB_DIR}/.cache}"
WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-${WANDB_DIR}/.config}"
RAY_TMPDIR="${RAY_TMPDIR:-${ROOT}/.cache/ray}"

mkdir -p \
  "${TMPDIR}" "${HF_HOME}" "${TRANSFORMERS_CACHE}" "${XDG_CACHE_HOME}" \
  "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${RAY_TMPDIR}" \
  "$(dirname "${RESULTS_FILE}")" "${EVAL_DATA_DIR}"

if [[ "${OVERWRITE_RESULTS}" == "1" ]]; then
  : > "${RESULTS_FILE}"
fi

# Stage test prompts from AgentItemId/eval/sciworld_test.json into EVAL_DATA_DIR
# (main_generation reads data.path as a directory containing the *_test.json).
if [[ ! -f "${EVAL_TEST_SOURCE}" ]]; then
  echo "Missing source test set: ${EVAL_TEST_SOURCE}" >&2
  exit 1
fi
cp -f "${EVAL_TEST_SOURCE}" "${EVAL_TEST_FILE}"
echo "Staged $(python3 -c "import json,sys; print(len(json.load(open('${EVAL_TEST_FILE}'))))") test ids to ${EVAL_TEST_FILE}"

# --- Conda activation (skip when sbatch wrapper already activated) -------
if [[ -z "${CONDA_DEFAULT_ENV:-}" ]]; then
  CONDA_SH="${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}"
  # shellcheck disable=SC1090
  source "${CONDA_SH}"
  set +u
  conda activate "${TRAIN_ENV:-agentgym-rl}"
  set -u
fi

export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="${no_proxy:-127.0.0.1,localhost}"

IFS=',' read -r -a GPU_ARRAY <<< "${CUDA_VISIBLE_DEVICES}"
NUM_GPUS="${#GPU_ARRAY[@]}"
if (( NUM_GPUS < 1 )); then
  echo "CUDA_VISIBLE_DEVICES is empty." >&2
  exit 1
fi

# --- Discover checkpoints -------------------------------------------------
declare -a CKPTS=()
if [[ -n "${CKPT_STEPS}" ]]; then
  for step in ${CKPT_STEPS}; do
    d="${CKPT_ROOT}/global_step_${step}"
    [[ -d "${d}" ]] && CKPTS+=("${d}") || echo "[eval] missing ${d}, skipping"
  done
else
  while IFS= read -r d; do CKPTS+=("${d}"); done < <(find "${CKPT_ROOT}" -maxdepth 1 -type d -name 'global_step_*' | sort -V)
fi

if (( ${#CKPTS[@]} == 0 )); then
  echo "No checkpoints to evaluate under ${CKPT_ROOT}" >&2
  exit 1
fi

# --- Helpers --------------------------------------------------------------
should_skip_model() {
  local model_label="$1"
  [[ "${SKIP_DONE_MODELS}" != "1" ]] && return 1
  [[ ! -s "${RESULTS_FILE}" ]] && return 1
  python3 - "${RESULTS_FILE}" "${model_label}" <<'PY'
import json, sys
path, target = sys.argv[1], sys.argv[2]
for raw in open(path, "r", encoding="utf-8"):
    line = raw.strip()
    if not line: continue
    try: row = json.loads(line)
    except Exception: continue
    if row.get("model_label") == target:
        print("1"); break
else:
    print("0")
PY
}

is_oom_log() {
  grep -Eiq "cuda out of memory|outofmemoryerror|no available memory for the cache blocks|oom|allocation failed|device out of memory" "$1"
}

has_hf_weights() {
  local p="$1"
  [[ -f "${p}/model.safetensors.index.json" || -f "${p}/model.safetensors" || -f "${p}/pytorch_model.bin" ]]
}

ensure_model_weights() {
  local label="$1" path="$2" merge_log="$3"
  has_hf_weights "${path}" && return 0
  local actor_dir
  actor_dir="$(dirname "${path}")"
  if ! compgen -G "${actor_dir}/model_world_size_*_rank_0.pt" > /dev/null; then
    echo "Missing model weights for ${label}: ${path}" | tee -a "${merge_log}"
    return 1
  fi
  echo "Auto-merging FSDP shards for ${label}" | tee -a "${merge_log}"
  if (cd "${CODE_DIR}" && python scripts/model_merger.py --local_dir "${actor_dir}") >> "${merge_log}" 2>&1; then
    has_hf_weights "${path}" && return 0
  fi
  echo "Auto-merge failed for ${label}" | tee -a "${merge_log}"
  return 1
}

run_one_model() {
  local label="$1" path="$2" log="$3" run_dir="$4"
  # 7B fallback ladder.
  local -a candidates=(
    "64:0.86:256:32768"
    "48:0.84:192:24576"
    "32:0.82:160:20480"
    "24:0.80:128:16384"
  )
  local ok=0 attempt=0
  for c in "${candidates[@]}"; do
    attempt=$((attempt + 1))
    IFS=':' read -r batch_size gpu_util max_num_seqs max_num_batched_tokens <<< "${c}"
    local attempt_log="${run_dir}/eval_attempt_${attempt}.log"
    {
      echo "===== ATTEMPT ${attempt} model=${label} ====="
      echo "batch_size=${batch_size} gpu_util=${gpu_util} max_num_seqs=${max_num_seqs} max_num_batched_tokens=${max_num_batched_tokens}"
    } | tee -a "${log}"
    if (
      cd "${CODE_DIR}"
      exec env \
        -u http_proxy -u https_proxy -u all_proxy \
        -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
        NO_PROXY="${NO_PROXY}" no_proxy="${no_proxy}" \
        TMPDIR="${TMPDIR}" TMP="${TMP}" TEMP="${TEMP}" \
        HF_HOME="${HF_HOME}" TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}" \
        XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
        WANDB_DIR="${WANDB_DIR}" WANDB_CACHE_DIR="${WANDB_CACHE_DIR}" WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR}" \
        RAY_TMPDIR="${RAY_TMPDIR}" \
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
        VLLM_USE_MODELSCOPE=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
        VLLM_ATTENTION_BACKEND=XFORMERS \
        HYDRA_FULL_ERROR=1 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python -m verl.agent_trainer.main_generation \
          data.path="${EVAL_DATA_DIR}" \
          data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
          data.max_response_length="${MAX_RESPONSE_LENGTH}" \
          data.n_samples="${N_SAMPLES}" \
          data.batch_size="${batch_size}" \
          agentgym.task_name=sciworld \
          agentgym.env_addr="${ENV_ADDR}" \
          agentgym.max_rounds="${MAX_ROUND}" \
          agentgym.timeout="${AGENT_TIMEOUT}" \
          model.path="${path}" \
          rollout.gpu_memory_utilization="${gpu_util}" \
          rollout.temperature=1 \
          rollout.max_model_len="${MAX_MODEL_LEN}" \
          rollout.max_tokens="${MAX_TOKENS_PER_TURN}" \
          rollout.max_num_seqs="${max_num_seqs}" \
          rollout.max_num_batched_tokens="${max_num_batched_tokens}" \
          rollout.tensor_model_parallel_size=1 \
          rollout.rollout_log_dir="${run_dir}/executer_logs" \
          trainer.nnodes=1 \
          trainer.n_gpus_per_node="${NUM_GPUS}"
    ) 2>&1 | tee "${attempt_log}" | tee -a "${log}"; then
      ok=1; break
    else
      if is_oom_log "${attempt_log}"; then
        echo "OOM on attempt ${attempt}, falling back" | tee -a "${log}"
        continue
      fi
      echo "Non-OOM failure on attempt ${attempt}; aborting ${label}" | tee -a "${log}"
      return 1
    fi
  done
  [[ "${ok}" == "1" ]] || return 1
  return 0
}

# --- Main loop ------------------------------------------------------------
for ckpt_dir in "${CKPTS[@]}"; do
  step_name="$(basename "${ckpt_dir}")"
  label="sciworld_empg_${step_name}"
  model_path="${ckpt_dir}/actor/huggingface"
  if [[ "$(should_skip_model "${label}")" == "1" ]]; then
    echo "===== EVAL SKIP model=${label} (already in ${RESULTS_FILE}) ====="; continue
  fi

  if ! ensure_model_weights "${label}" "${model_path}" "${ROOT}/runlogs/eval_sciworld_automerge.log"; then
    echo "Skip ${label}: weights unresolved"; continue
  fi

  run_name="eval_sciworld_${label}_$(date -u +%Y%m%d_%H%M%S)"
  run_dir="${ROOT}/runlogs/${run_name}"
  log="${run_dir}/eval.log"
  metrics_json="${run_dir}/metrics.json"
  mkdir -p "${run_dir}"

  echo "===== EVAL START model=${label} =====" | tee -a "${log}"
  run_one_model "${label}" "${model_path}" "${log}" "${run_dir}" || true

  python3 - "${log}" "${metrics_json}" <<'PY' || echo "WARN: METRICS_JSON not parseable from log"
import json, sys
log_path, out_path = sys.argv[1], sys.argv[2]
metrics_line = None
with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if "METRICS_JSON:" in line:
            metrics_line = line.split("METRICS_JSON:", 1)[1].strip()
if metrics_line is None:
    raise SystemExit(f"Failed to find METRICS_JSON in log: {log_path}")
metrics = json.loads(metrics_line)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=True, sort_keys=True)
PY

  if [[ -f "${metrics_json}" ]]; then
    read -r score succ <<<"$(python3 - "${metrics_json}" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], "r", encoding="utf-8")).get("overall", {})
print(f"{float(m.get('score', 0.0))} {float(m.get('succ', 0.0))}")
PY
)"
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '{"timestamp":"%s","task":"sciworld","split":"test","model_label":"%s","model_path":"%s","score":%s,"succ":%s,"log_path":"%s"}\n' \
      "${ts}" "${label}" "${model_path}" "${score}" "${succ}" "${log}" >> "${RESULTS_FILE}"
    echo "===== EVAL DONE model=${label} score=${score} succ=${succ} =====" | tee -a "${log}"
  fi
done

echo "All SciWorld evaluations completed."
echo "Results file: ${RESULTS_FILE}"
python3 - "${RESULTS_FILE}" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], "r", encoding="utf-8") if l.strip()]
print("===== SUMMARY =====")
for r in rows:
    print(f"{r.get('model_label','unknown'):>30} | Score={float(r.get('score',0.0)):.4f} | Succ={float(r.get('succ',0.0)):.4f}")
PY
