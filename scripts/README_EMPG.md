# EMPG baseline scripts

EMPG (Entropy-Modulated Policy Gradients, arXiv 2509.09265) is a **baseline**
in this repo, intended for head-to-head comparison against GRPO and against
WMC-ERC (the team's own method, lives on `Xuyan923r/AgentGym-RL@0424`).

All non-method-related hyperparameters here are copied verbatim from
`scripts/GRPO_HYPERPARAMS.md` so EMPG runs are directly comparable to the
GRPO baselines that doc describes. Only the advantage-modulation block
differs.

## Layout

```
scripts/
  GRPO_HYPERPARAMS.md             # authoritative shared hyperparameter doc
  run_<env>_grpo_train.sh         # GRPO baseline (verbatim ports of 0424)
  run_<env>_empg_train.sh         # EMPG baseline (this repo)
  run_<env>_env_service.sh        # AgentGym env service launcher
```

`<env>` ∈ `alfworld | sciworld | webshop | babyai`.

The 0424 fork's GRPO scripts pass `wmc_erc.*=...` and
`actor_rollout_ref.actor.world_model_coeff=...` overrides which are part of
the WMC-ERC method codebase. Those keys do not exist on this fork
(`windrunner414/AgentGym-RL@EMPG`) and have been stripped from the EMPG
variants. To run a GRPO baseline on **this** repo, use the shipped
`run_<env>_grpo_train.sh` (also stripped of WMC-ERC overrides).

## EMPG-specific overrides

The EMPG scripts add exactly these knobs on top of the shared GRPO config:

```
algorithm.empg.enable=True
algorithm.empg.k=1.0          # self-calibrating gradient scaling temperature
algorithm.empg.k_f=1.0        # future-clarity bonus temperature
algorithm.empg.zeta=0.1       # weight of the future-clarity bonus
algorithm.empg.assistant_prefix="<|im_start|>assistant\n"
algorithm.empg.assistant_suffix="<|im_end|>"
actor_rollout_ref.actor.store_old_entropy=True
```

Override any of these inline:

```
EMPG_K=0.5 EMPG_ZETA=0.05 ./scripts/run_alfworld_empg_train.sh
```

To run with EMPG disabled (sanity check that the post-processor is a
no-op when off), pass `EMPG_ENABLE=0`. The advantages should then match a
plain GRPO run modulo the extra entropy recompute.

## Per-env defaults (mirroring GRPO baselines)

| env       | model                  | bs | rollout_n | rounds | resp_len | gpus |
|-----------|------------------------|----|-----------|--------|----------|------|
| alfworld  | Qwen2.5-7B-Instruct    | 8  | 8         | 30     | 6000     | 4    |
| sciworld  | Qwen2.5-3B-Instruct    | 16 | 8         | 20     | 4096     | 4    |
| webshop   | Qwen2.5-3B-Instruct    | 16 | 8         | 15     | 8192     | 4    |
| babyai    | Qwen2.5-7B-Instruct    | 16 | 8         | 15     | 8192     | 4    |

These defaults come from `GRPO_HYPERPARAMS.md`. Raise them with env vars,
e.g. `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NUM_GPUS=8 …`.

## Paper hyperparameters (Tables 3 & 4 of arXiv 2509.09265)

Pulled from the arXiv HTML on 2026-04-28.

**Table 3 — WebShop / ALFWorld (Qwen2.5-1.5B & 7B):**

| Parameter             | Paper value             | Our default              |
|-----------------------|-------------------------|--------------------------|
| Actor learning rate   | 1e-6                    | 1e-6 ✔                   |
| KL loss coefficient   | **0.01**                | 0.001 (our GRPO baseline)|
| KL penalty            | low_var_kl              | low_var_kl ✔             |
| Entropy coefficient   | 0.001                   | 0.001 (yaml default) ✔   |
| Clip range (GRPO)     | 0.2                     | 0.2 (yaml default) ✔     |
| Clip range (DAPO)     | low 0.2 / high 0.28     | n/a — we run GRPO        |
| Batch size            | 16                      | 8 (alfworld) / 16 others |
| Training steps        | 150                     | derived from `total_epochs` |
| Rollout group size    | 8                       | 8 ✔                      |
| Rollout temperature   | 1.0                     | 1.0 ✔                    |
| **ζ (zeta)**          | **0.05**                | **0.05** ✔               |
| **k, k′ (k_f)**       | **1.0, 1.0**            | **1.0, 1.0** ✔           |
| Max actions ALFWorld  | 50                      | 30 (our GRPO baseline)   |
| Max actions WebShop   | 15                      | 15 ✔                     |
| History observation   | 2                       | (env-side, not exposed)  |
| GPUs                  | 4×A100 (1.5B), 8×A100 (7B) | mirrors per-env script |

**Table 4 — Deep Search (Qwen2.5-32B):**

| Parameter             | Paper value         |
|-----------------------|---------------------|
| Actor learning rate   | 1e-6                |
| KL loss coefficient   | 0.001               |
| KL penalty            | low_var_kl          |
| Entropy coefficient   | 0.0                 |
| Clip range            | low 0.2 / high 0.28 (DAPO only) |
| Batch size            | 64                  |
| Training steps        | 220                 |
| Rollout group size    | 16                  |
| Rollout temperature   | 1.0                 |
| ζ                     | 0.1                 |
| k, k′                 | 1.0, 1.0            |
| Max actions           | 15                  |
| GPUs                  | 32×A100             |

We are **not** running Deep Search — it requires a proprietary ByteDance
framework, Bing Search, and a 17k filtered dataset that was never released.

**Deliberate divergences from the paper, kept for baseline-parity with
the team's GRPO runs in `GRPO_HYPERPARAMS.md`:**

- `KL_COEF=0.001` (paper used 0.01 for WebShop/ALFWorld) — we hold this
  fixed across GRPO / EMPG / WMC-ERC for apples-to-apples comparison.
- `MAX_ROUNDS=30` for ALFWorld (paper used 50) — same reason.
- `TRAIN_BATCH_SIZE=8` for ALFWorld score-mode (paper used 16) — same.

If you want to reproduce the paper's *absolute* numbers (rather than
compare against our GRPO baseline), override the relevant env vars:

```
KL_COEF=0.01 MAX_ROUNDS=50 TRAIN_BATCH_SIZE=16 \
  ./scripts/run_alfworld_empg_train.sh
```
