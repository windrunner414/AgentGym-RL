# Copyright 2026
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""
Entropy-Modulated Policy Gradients (EMPG).

Implements the advantage modulation from
    "Harnessing Uncertainty: Entropy-Modulated Policy Gradients for
     Long-Horizon LLM Agents" (ByteDance Seed, arXiv 2509.09265).

EMPG is an *advantage post-processor*: given outcome-based advantages produced
by GRPO/RLOO/REINFORCE++/etc., it rescales them per ReAct step using the
agent's own step-level entropy and adds a future-clarity bonus.

Reference: Algorithm 2 (Appendix E) and equations 7-13 of the paper.

This module operates on the (bs, response_length) tensors used by the rest of
the PPO trainer and is independent of which base estimator produced them.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch


@dataclass
class EMPGConfig:
    """Hyperparameters for Entropy-Modulated Policy Gradients."""

    enable: bool = False
    # Self-calibrating gradient scaling g(H) = exp(-k * H_norm) / mean(...)
    k: float = 1.0
    # Future clarity bonus f(H) = exp(-k_f * H_norm)
    k_f: float = 1.0
    # Weight on the future clarity bonus
    zeta: float = 0.1
    # Tokens that bracket each ReAct step inside `responses`. For the Qwen
    # chat template these are "<|im_start|>assistant\n" and "<|im_end|>".
    assistant_prefix_ids: Tuple[int, ...] = ()
    assistant_suffix_ids: Tuple[int, ...] = ()


def _find_step_segments(
    response_ids: torch.Tensor,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
) -> List[Tuple[int, int]]:
    """Find non-overlapping `[start, end)` token spans of each assistant step.

    `start` is the index immediately after the matched prefix; `end` is the
    index of the first token of the matched suffix. The returned span covers
    the model's own ReAct output for one "reason-then-act" block, which is
    what we want to assign per-step entropy/advantage to.

    The scan is greedy and left-to-right; malformed responses (prefix without
    a matching suffix, or vice versa) yield fewer segments rather than raising.
    """
    if not prefix_ids or not suffix_ids:
        return []
    n = response_ids.shape[0]
    p_len = len(prefix_ids)
    s_len = len(suffix_ids)
    prefix_t = torch.as_tensor(prefix_ids, device=response_ids.device, dtype=response_ids.dtype)
    suffix_t = torch.as_tensor(suffix_ids, device=response_ids.device, dtype=response_ids.dtype)

    segments: List[Tuple[int, int]] = []
    i = 0
    while i + p_len <= n:
        if torch.equal(response_ids[i : i + p_len], prefix_t):
            start = i + p_len
            j = start
            end = -1
            while j + s_len <= n:
                if torch.equal(response_ids[j : j + s_len], suffix_t):
                    end = j
                    break
                j += 1
            if end <= start:
                # Prefix with no matching suffix — happens when `max_response_length`
                # truncates a rollout mid-turn. Skip past this prefix and keep
                # scanning; earlier complete steps must still be modulated.
                i = start
                continue
            segments.append((start, end))
            i = end + s_len
        else:
            i += 1
    return segments


def apply_empg_modulation(
    advantages: torch.Tensor,
    responses: torch.Tensor,
    old_entropy: torch.Tensor,
    response_mask: torch.Tensor,
    cfg: EMPGConfig,
) -> torch.Tensor:
    """Re-calibrate per-token advantages via EMPG (Eqs. 8-13).

    Args:
        advantages: (bs, response_length) — outcome-based per-token advantage
            from the base estimator (GRPO/DAPO/RLOO). EMPG only uses the value
            broadcast across each step (Eq. 8 takes the trajectory-level
            advantage `A^(i)`); we therefore read the advantage at each step's
            first token, matching the paper's pseudocode.
        responses: (bs, response_length) — token IDs of the policy's responses,
            including chat-template control tokens.
        old_entropy: (bs, response_length) — per-token entropy under the
            rollout policy (`old`), as computed by the actor when recomputing
            log probabilities.
        response_mask: (bs, response_length) — used for sanity checking only.
        cfg: EMPGConfig.

    Returns:
        Modulated advantages of the same shape as `advantages`. Tokens outside
        identified assistant steps are left unchanged.
    """
    if not cfg.enable:
        return advantages
    if advantages.shape != responses.shape:
        raise ValueError(
            f"advantages {advantages.shape} and responses {responses.shape} must match"
        )
    if advantages.shape != old_entropy.shape:
        raise ValueError(
            f"advantages {advantages.shape} and old_entropy {old_entropy.shape} must match"
        )

    device = advantages.device
    dtype = advantages.dtype
    bsz = advantages.shape[0]

    # ---- Stage 1: collect step-level entropies and (sample, start, end) tuples
    step_entropy: List[float] = []
    segments: List[Tuple[int, int, int]] = []  # (sample_idx, start, end)
    for i in range(bsz):
        spans = _find_step_segments(
            responses[i], cfg.assistant_prefix_ids, cfg.assistant_suffix_ids
        )
        for (start, end) in spans:
            if end <= start:
                continue
            step_entropy.append(old_entropy[i, start:end].mean().item())
            segments.append((i, start, end))

    if not segments:
        # Rollout produced no detectable assistant steps; leave advantages alone.
        return advantages

    # ---- Stage 2: batch-level min-max normalization (Eq. 12) and g/f (Eqs. 10, 11)
    H = torch.tensor(step_entropy, device=device, dtype=torch.float32)
    H_min = H.min()
    H_max = H.max()
    H_norm = (H - H_min) / (H_max - H_min + 1e-8)

    g_unnorm = torch.exp(-cfg.k * H_norm)
    # Algorithm 2 (Appendix E) line 44 uses the *unweighted* mean over per-step
    # values; Eq. 10 in the body of the paper writes the same denominator as
    # 1/Σ T_j Σ_j Σ_t' exp(-k·H_norm), i.e. token-weighted. We follow the
    # pseudocode (unweighted), which is the form the authors actually trained
    # and released as the reference implementation. Same applies below to
    # the final mean-zero shift vs. Eq. 13.
    g_mean = g_unnorm.mean()
    g_H = g_unnorm / (g_mean + 1e-8)  # batch-mean(g_H) == 1 by construction (Eq. 9)
    f_H = torch.exp(-cfg.k_f * H_norm)

    g_H = g_H.to(dtype=dtype)
    f_H = f_H.to(dtype=dtype)

    # ---- Stage 3: per-segment scaling and future-clarity bonus (Eq. 8)
    out = advantages.clone()
    step_first_token: List[torch.Tensor] = []
    for s_idx, (i, start, end) in enumerate(segments):
        out[i, start:end] = out[i, start:end] * g_H[s_idx]
        # Future clarity bonus: only applies when the *next* segment is in the
        # same trajectory — matches the pseudocode in Appendix E (line 64).
        if s_idx + 1 < len(segments):
            next_i, _, _ = segments[s_idx + 1]
            if next_i == i:
                out[i, start:end] = out[i, start:end] + cfg.zeta * f_H[s_idx + 1]
        step_first_token.append(out[i, start])

    # ---- Stage 4: final mean-zero normalization across step values (Eq. 13)
    step_first = torch.stack(step_first_token)
    out = out - step_first.mean()

    # Sanity: outside of any assistant step or outside response_mask, the
    # mean-zero subtraction shifts those positions too. The downstream policy
    # loss multiplies by response_mask anyway, so non-action tokens never
    # contribute. We deliberately do not zero them here — that's the behavior
    # of the published pseudocode (a global subtraction).
    _ = response_mask  # kept in signature for future masking variants
    return out


def empg_config_from_omega(algorithm_cfg, tokenizer) -> EMPGConfig:
    """Build an EMPGConfig from an OmegaConf algorithm config + a tokenizer.

    Looks up `algorithm.empg.{enable,k,k_f,zeta}` and tokenizes the chat-
    template assistant boundary strings against the policy tokenizer so the
    rest of the EMPG code can do pure tensor comparisons.
    """
    empg_cfg = algorithm_cfg.get("empg", None) if algorithm_cfg is not None else None
    if empg_cfg is None or not empg_cfg.get("enable", False):
        return EMPGConfig(enable=False)

    prefix_str = empg_cfg.get("assistant_prefix", "<|im_start|>assistant\n")
    suffix_str = empg_cfg.get("assistant_suffix", "<|im_end|>")
    prefix_ids = tuple(tokenizer.encode(prefix_str, add_special_tokens=False))
    suffix_ids = tuple(tokenizer.encode(suffix_str, add_special_tokens=False))
    if not prefix_ids or not suffix_ids:
        raise ValueError(
            "EMPG could not tokenize assistant boundary strings; check that the "
            "tokenizer recognises the chat template tokens "
            f"(prefix={prefix_str!r}, suffix={suffix_str!r})."
        )
    return EMPGConfig(
        enable=True,
        k=float(empg_cfg.get("k", 1.0)),
        k_f=float(empg_cfg.get("k_f", 1.0)),
        zeta=float(empg_cfg.get("zeta", 0.1)),
        assistant_prefix_ids=prefix_ids,
        assistant_suffix_ids=suffix_ids,
    )
