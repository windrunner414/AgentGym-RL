# Launching EMPG baselines on Schmidt Sciences cs321m

This directory contains sbatch wrappers and a chain-resubmit helper for the
8× H100 80GB partition. The training scripts in `scripts/run_<env>_empg_train.sh`
do the actual work; the sbatch wrappers just allocate the node, start the
AgentGym env service in the background, and run the trainer in the foreground.

## One-time setup (login node)

```bash
# 1. Clone & switch to the EMPG branch.
git clone -b EMPG --recurse-submodules <your-fork-url> AgentGym-RL-EMPG
cd AgentGym-RL-EMPG

# 2. Install conda envs (trainer + per-env services). ~20-30 minutes.
bash scripts/install.sh

# 3. Stage models and per-env training data.
bash scripts/stage_assets.sh           # all envs + 3B & 7B Qwen2.5-Instruct

# 4. (Optional) verify EMPG math sanity-checks pass.
conda activate agentgym-rl
python AgentGym-RL/tests/test_empg.py -v
```

`install.sh` makes envs at:
- `agentgym-rl`               — trainer + vLLM 0.6.3, torch 2.4 cu121
- `agentenv-{alfworld,sciworld,webshop,babyai}` — one per env service

`stage_assets.sh` writes models to `models/` and data to `AgentItemId/`. Both
are `.gitignore`d.

## wandb (your own account)

`slurm/_common.sh` auto-sources credentials from
`$XDG_CONFIG_HOME/wandb/empg.env` (default: `~/.config/wandb/empg.env`).
Live **outside** the repo — never commit credentials. The file should
contain:

```bash
export WANDB_API_KEY="<from https://wandb.ai/authorize>"
export WANDB_ENTITY="<your wandb entity, e.g. your username or team slug>"
```

Permissions: `chmod 600 ~/.config/wandb/empg.env`.

When `WANDB_API_KEY` is present, `_common.sh` automatically sets
`WANDB_MODE=online`; otherwise it falls back to `offline`. To force
offline (e.g. on a network-restricted node), set `WANDB_MODE=offline`
in the job environment.

**On a fresh cluster login node**, replicate the credentials file:

```bash
mkdir -p ~/.config/wandb
cat > ~/.config/wandb/empg.env <<'EOF'
export WANDB_API_KEY="..."
export WANDB_ENTITY="..."
EOF
chmod 600 ~/.config/wandb/empg.env
```

Or `scp` it from your laptop:

```bash
scp -i ~/works/wmc/wmc.pem ~/.config/wandb/empg.env <user>@<cluster>:~/.config/wandb/empg.env
ssh -i ~/works/wmc/wmc.pem <user>@<cluster> chmod 600 ~/.config/wandb/empg.env
```

`PROJECT_NAME` defaults per env (`EMPG_alfworld`, `EMPG_sciworld`,
`EMPG_webshop`, `EMPG_babyai`, set in the EMPG training scripts). Override
with `WANDB_PROJECT=...` or by editing the script.

**Offline + post-hoc sync** (only if cs321m blocks outbound HTTPS): leave
the credentials in place but set `WANDB_MODE=offline` per-job. The trainer
writes `wandb/offline-run-*`; sync from any machine with internet:

```bash
wandb sync runlogs/<run>/wandb/offline-run-*
```

## Submitting a single 8-hour run

```bash
sbatch slurm/empg_alfworld.sbatch
sbatch slurm/empg_sciworld.sbatch
sbatch slurm/empg_webshop.sbatch
sbatch slurm/empg_babyai.sbatch
```

Logs land at `runlogs/<jobname>_<jobid>.{out,err}` and the env service log
at `runlogs/<jobname>_envsvc_<jobid>.log`. Checkpoints at
`checkpoints/<EXP_NAME>/global_step_*/`.

## Chained jobs (training > 8h)

Each cs321m job is capped at 8h. To train past that, chain links via Slurm
dependencies. The helper locks `EXP_NAME` once so every link resumes from
the previous link's latest checkpoint (`trainer.resume_mode=auto`):

```bash
bash slurm/chain_resubmit.sh empg_alfworld 3   # 3 × 8h = 24h
```

The N-th link is submitted with `--dependency=afterany:JOBID(N-1)` so it
only starts after the previous link finishes (success, fail, or wall-time).

## Smoke run (~30 min, single 8 GPU job)

For a fast sanity check before kicking off a real run:

```bash
sbatch \
  --time=00:45:00 \
  --export=ALL,EXP_NAME=smoke_alfworld_$(date -u +%Y%m%d_%H%M%S),\
TOTAL_TRAINING_STEPS=2,ROLLOUT_N=2,TRAIN_BATCH_SIZE=8,PPO_MINI_BATCH_SIZE=2,SAVE_FREQ=1,MAX_RESPONSE_LENGTH=2048,MAX_MODEL_LEN=4096 \
  slurm/empg_alfworld.sbatch
```

It still spins up the env service (alfworld is the lightest), so the
smoke catches both the trainer plumbing and the env-service contract.

## Common knobs

All training-script knobs are env-var overridable on the sbatch line via
`--export=ALL,KEY=VALUE,...`. Highlights:

| variable                         | effect                                   |
|----------------------------------|------------------------------------------|
| `EMPG_K`, `EMPG_KF`, `EMPG_ZETA` | EMPG hyperparameters (paper defaults)    |
| `EMPG_ENABLE=0`                  | disable EMPG modulation (= GRPO)         |
| `KL_COEF`                        | KL loss + KL controller coefficient      |
| `MAX_ROUNDS`                     | max env interaction turns per episode    |
| `ROLLOUT_N`                      | trajectories per prompt for GRPO         |
| `SAVE_FREQ`                      | training-step interval between ckpts     |
| `MAX_LOCAL_CKPT_TO_KEEP`         | how many ckpts to retain on disk (default 2) |
| `TOTAL_TRAINING_STEPS`           | hard cap; useful for smoke tests         |
| `EXP_NAME`                       | run identity; lock this for resume across chained jobs |
| `WANDB_MODE`                     | `online` (with API key) / `offline`      |
| `WANDB_PROJECT`, `WANDB_ENTITY`  | wandb destination                        |

## Storage budget

Per job-link checkpoint sizes (rough):

- 3B model FSDP shard + optimizer + grads ≈ 35 GB / save
- 7B model FSDP shard + optimizer + grads ≈ 80 GB / save

With `max_local_ckpt_to_keep=2` you'll see ≤ 2× the above on disk per run.
