"""Unit tests for EMPG advantage modulation (arXiv 2509.09265).

Run with `python -m pytest AgentGym-RL/tests/test_empg.py -q` from repo root,
or directly: `python AgentGym-RL/tests/test_empg.py`.

These tests are pure-tensor and do not require GPUs or any RL framework.
"""

import math
import os
import sys
import unittest

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# Load empg.py directly to avoid pulling in the full `verl` package (which
# requires pandas, ray, etc., none of which the EMPG math needs).
import importlib.util  # noqa: E402

_EMPG_PATH = os.path.abspath(
    os.path.join(THIS_DIR, "..", "verl", "agent_trainer", "ppo", "empg.py")
)
_spec = importlib.util.spec_from_file_location("empg_under_test", _EMPG_PATH)
_empg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_empg)
EMPGConfig = _empg.EMPGConfig
_find_step_segments = _empg._find_step_segments
apply_empg_modulation = _empg.apply_empg_modulation


# Synthetic chat template tokens. Real Qwen IDs differ, but the algorithm
# only requires that these are unique markers in the response.
PREFIX = (100, 101, 102)  # stands in for "<|im_start|>assistant\n"
SUFFIX = (200,)           # stands in for "<|im_end|>"
PAD = 0


def _build_response(steps_tokens):
    """Glue a list of per-step body token-lists into one response by
    prepending PREFIX and appending SUFFIX around each step.
    Returns (token_ids tensor, list of (start, end) token-index spans of bodies).
    """
    ids = []
    spans = []
    for body in steps_tokens:
        ids.extend(PREFIX)
        start = len(ids)
        ids.extend(body)
        end = len(ids)
        ids.extend(SUFFIX)
        spans.append((start, end))
    return torch.tensor(ids, dtype=torch.long), spans


class TestStepSegmentation(unittest.TestCase):
    def test_finds_all_segments(self):
        ids, expected = _build_response([[10, 11, 12], [20, 21], [30]])
        spans = _find_step_segments(ids, PREFIX, SUFFIX)
        self.assertEqual(spans, expected)

    def test_no_segments_when_markers_missing(self):
        ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
        self.assertEqual(_find_step_segments(ids, PREFIX, SUFFIX), [])

    def test_unmatched_prefix_skipped(self):
        # PREFIX present but no SUFFIX — the scanner should not return a span.
        ids = torch.tensor(list(PREFIX) + [10, 11, 12], dtype=torch.long)
        self.assertEqual(_find_step_segments(ids, PREFIX, SUFFIX), [])

    def test_truncated_tail_does_not_drop_earlier_steps(self):
        # Realistic case: max_response_length truncates the rollout in the middle
        # of the *last* assistant turn. Earlier complete turns must still be
        # returned — the scanner must not abandon them when it sees an
        # unmatched trailing prefix.
        head_ids, head_spans = _build_response([[10, 11], [20, 21, 22]])
        tail = torch.tensor(list(PREFIX) + [30, 31], dtype=torch.long)  # truncated mid-turn
        ids = torch.cat([head_ids, tail])
        spans = _find_step_segments(ids, PREFIX, SUFFIX)
        self.assertEqual(spans, head_spans)


class TestEMPGModulation(unittest.TestCase):
    def _make_batch(self, advantages_per_traj, step_bodies_per_traj, entropy_per_step_token):
        """Build a (responses, advantages, old_entropy, response_mask) tuple.

        advantages_per_traj: list of scalar trajectory advantages A^(i).
        step_bodies_per_traj: list of lists of token-id lists (one per step).
        entropy_per_step_token: list of lists of floats — flat per-step
            entropy values that get broadcast across the body of each step.
            Length must equal total number of steps across the batch.
        """
        bsz = len(advantages_per_traj)
        responses = []
        spans_per_traj = []
        max_len = 0
        for traj_steps in step_bodies_per_traj:
            ids, spans = _build_response(traj_steps)
            responses.append(ids)
            spans_per_traj.append(spans)
            max_len = max(max_len, ids.shape[0])

        # Pad to the same response length.
        padded = torch.full((bsz, max_len), PAD, dtype=torch.long)
        for i, ids in enumerate(responses):
            padded[i, : ids.shape[0]] = ids

        advantages = torch.zeros((bsz, max_len), dtype=torch.float32)
        old_entropy = torch.zeros((bsz, max_len), dtype=torch.float32)
        response_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
        step_idx = 0
        for i, spans in enumerate(spans_per_traj):
            for (s, e) in spans:
                advantages[i, s:e] = advantages_per_traj[i]
                old_entropy[i, s:e] = entropy_per_step_token[step_idx]
                response_mask[i, s:e] = 1.0
                step_idx += 1
        return padded, advantages, old_entropy, response_mask

    def test_disabled_passthrough(self):
        responses, advs, ent, mask = self._make_batch(
            advantages_per_traj=[1.0],
            step_bodies_per_traj=[[[10, 11], [20, 21, 22]]],
            entropy_per_step_token=[0.5, 1.5],
        )
        cfg = EMPGConfig(enable=False)
        out = apply_empg_modulation(advs, responses, ent, mask, cfg)
        self.assertTrue(torch.equal(out, advs))

    def test_g_mean_one_property(self):
        """Eq. 9: the batch-mean of g(H_t) is exactly 1 by construction.

        We exercise this indirectly: with `zeta=0` and identical trajectory
        advantages A=1 across all steps, before the final mean-zero shift
        the per-step modulated advantage equals g(H_t). Mean-zero shift
        therefore subtracts mean(g_H)=1 from every step token, leaving
        per-step values of `g_H[i] - 1`. We verify their average is ~0.
        """
        responses, advs, ent, mask = self._make_batch(
            advantages_per_traj=[1.0, 1.0],
            step_bodies_per_traj=[[[1, 2], [3, 4]], [[5, 6, 7], [8, 9]]],
            entropy_per_step_token=[0.1, 0.9, 0.5, 1.2],
        )
        cfg = EMPGConfig(
            enable=True, k=2.0, k_f=1.0, zeta=0.0,
            assistant_prefix_ids=PREFIX, assistant_suffix_ids=SUFFIX,
        )
        out = apply_empg_modulation(advs, responses, ent, mask, cfg)
        # Collect the value at the first token of each step.
        first_tokens = []
        for i in range(responses.shape[0]):
            spans = _find_step_segments(responses[i], PREFIX, SUFFIX)
            for (s, _) in spans:
                first_tokens.append(out[i, s].item())
        self.assertAlmostEqual(sum(first_tokens) / len(first_tokens), 0.0, places=5)

    def test_confident_step_amplified_uncertain_attenuated(self):
        """Lower-entropy step gets a larger |advantage| than higher-entropy."""
        responses, advs, ent, mask = self._make_batch(
            advantages_per_traj=[2.0],
            step_bodies_per_traj=[[[1, 2, 3], [4, 5, 6]]],
            entropy_per_step_token=[0.1, 1.5],  # step 0 confident, step 1 uncertain
        )
        cfg = EMPGConfig(
            enable=True, k=2.0, k_f=1.0, zeta=0.0,
            assistant_prefix_ids=PREFIX, assistant_suffix_ids=SUFFIX,
        )
        out = apply_empg_modulation(advs, responses, ent, mask, cfg)
        spans = _find_step_segments(responses[0], PREFIX, SUFFIX)
        v_low_ent = out[0, spans[0][0]].item()
        v_high_ent = out[0, spans[1][0]].item()
        # Both started at A=2; after modulation+mean-shift the low-entropy
        # step should be larger than the high-entropy step.
        self.assertGreater(v_low_ent, v_high_ent)

    def test_future_clarity_only_within_trajectory(self):
        """The bonus uses H_{t+1} — but only when t+1 is the *same* trajectory.

        We construct two single-step trajectories. Without the within-trajectory
        guard, EMPG would leak step-1's entropy into trajectory-0's bonus.
        """
        responses, advs, ent, mask = self._make_batch(
            advantages_per_traj=[1.0, 1.0],
            step_bodies_per_traj=[[[10, 11]], [[20, 21]]],
            entropy_per_step_token=[0.0, 1.0],
        )
        cfg = EMPGConfig(
            enable=True, k=1.0, k_f=1.0, zeta=10.0,  # large zeta to amplify bug
            assistant_prefix_ids=PREFIX, assistant_suffix_ids=SUFFIX,
        )
        out = apply_empg_modulation(advs, responses, ent, mask, cfg)
        # Trajectory 0 has only one step → no future clarity bonus possible.
        # Pre-shift: out[0, start0] == 1.0 * g_H[0]. Same for traj 1.
        # Post-shift: subtract mean of step-first values.
        # If the bonus had leaked, traj-0 would have been increased by zeta*f(H_1)
        # before mean subtraction. Test: the difference between the two step
        # values equals (g_H[0] - g_H[1]) — i.e., no zeta term.
        spans_0 = _find_step_segments(responses[0], PREFIX, SUFFIX)
        spans_1 = _find_step_segments(responses[1], PREFIX, SUFFIX)
        v0 = out[0, spans_0[0][0]].item()
        v1 = out[1, spans_1[0][0]].item()
        # H_norm = [0, 1]; g_unnorm = [exp(0), exp(-1)] = [1, 0.3679]
        # mean = (1+0.3679)/2 = 0.6839 → g_H = [1.4624, 0.5376]
        # values pre-shift: [1.4624, 0.5376]; mean = 1.0 → after shift [0.4624, -0.4624]
        self.assertAlmostEqual(v0, 0.46211716, places=4)
        self.assertAlmostEqual(v1, -0.46211716, places=4)

    def test_pseudocode_equivalence_three_steps(self):
        """Reproduce the exact pseudocode (Algorithm 2) on a tiny example
        and check our vectorized version agrees within fp32 tolerance.
        """
        # Two trajectories: traj 0 has 2 steps, traj 1 has 1 step.
        responses, advs, ent, mask = self._make_batch(
            advantages_per_traj=[1.0, -1.0],
            step_bodies_per_traj=[[[1, 2], [3, 4, 5]], [[6, 7]]],
            entropy_per_step_token=[0.2, 0.8, 0.5],
        )
        k, k_f, zeta = 1.5, 0.7, 0.2
        cfg = EMPGConfig(
            enable=True, k=k, k_f=k_f, zeta=zeta,
            assistant_prefix_ids=PREFIX, assistant_suffix_ids=SUFFIX,
        )
        actual = apply_empg_modulation(advs, responses, ent, mask, cfg)

        # ---- Reference: literal port of Algorithm 2 ----
        H = [0.2, 0.8, 0.5]
        H_min, H_max = min(H), max(H)
        H_norm = [(h - H_min) / (H_max - H_min + 1e-8) for h in H]
        g_unnorm = [math.exp(-k * h) for h in H_norm]
        mean_g = sum(g_unnorm) / len(g_unnorm)
        g = [v / (mean_g + 1e-8) for v in g_unnorm]
        f = [math.exp(-k_f * h) for h in H_norm]

        segments = []  # (sample_idx, start, end)
        for i in range(responses.shape[0]):
            for (s, e) in _find_step_segments(responses[i], PREFIX, SUFFIX):
                segments.append((i, s, e))
        ref = advs.clone()
        for s_idx, (i, start, end) in enumerate(segments):
            ref[i, start:end] = ref[i, start:end] * g[s_idx]
            if s_idx + 1 < len(segments):
                next_i, _, _ = segments[s_idx + 1]
                if next_i == i:
                    ref[i, start:end] = ref[i, start:end] + zeta * f[s_idx + 1]
        first_tokens = [ref[i, s].item() for (i, s, _) in segments]
        ref = ref - sum(first_tokens) / len(first_tokens)

        self.assertTrue(torch.allclose(actual, ref, atol=1e-5),
                        msg=f"actual={actual}\nref={ref}")


if __name__ == "__main__":
    unittest.main()
