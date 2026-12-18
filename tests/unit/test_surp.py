import math
from unittest import mock

import pytest

from src.methods.surp import SURPMethod


def make_single_lp_output(token_ids, token_log_probs):
    output = mock.MagicMock()
    output.prompt_token_ids = list(token_ids)
    prompt_logprobs = [None]
    for token_id, lp in zip(token_ids[1:], token_log_probs):
        entry = mock.MagicMock()
        entry.logprob = lp
        prompt_logprobs.append({token_id: entry})
    output.prompt_logprobs = prompt_logprobs
    return output


def make_topk_output(token_ids, position_candidates):
    """Build RequestOutput with top-K candidate dicts per position."""
    output = mock.MagicMock()
    output.prompt_token_ids = list(token_ids)
    prompt_logprobs = [None]
    for cand_dict in position_candidates:
        step = {}
        for tid, lp in cand_dict.items():
            entry = mock.MagicMock()
            entry.logprob = lp
            step[tid] = entry
        prompt_logprobs.append(step)
    output.prompt_logprobs = prompt_logprobs
    return output


class TestSURPInit:
    def test_defaults(self):
        method = SURPMethod()
        assert method.method_name == "surp"
        assert method.entropy_threshold == 2.0
        assert method.k == 20.0
        assert method.top_k == 20

    @pytest.mark.parametrize(
        "bad_params",
        [
            {"entropy_threshold": -0.1},
            {"k": 0.0},
            {"k": 105.0},
            {"top_k": 1},
        ],
    )
    def test_invalid_params_raise(self, bad_params):
        with pytest.raises(ValueError):
            SURPMethod(bad_params)

    def test_top_k_above_20_logs_warning(self, caplog):
        with caplog.at_level("WARNING"):
            method = SURPMethod({"top_k": 50})
        assert method.top_k == 50
        assert "exceeds vLLM's default max_logprobs=20" in caplog.text


class TestSURPEntropyLowerBound:
    def test_flat_distribution_uses_rank_constrained_tail_bound(self):
        # 20 equal top-K tokens each with p = 0.001 -> prob_sum = 0.02, R = 0.98, p_K = 0.001
        # Rank-constrained lower bound = -20*0.001*ln(0.001) - 0.98*ln(0.001) = -ln(0.001) ~= 6.9078
        step = {}
        for tid in range(20):
            entry = mock.MagicMock()
            entry.logprob = math.log(0.001)
            step[tid] = entry
        ent = SURPMethod._topk_shannon_entropy(step, top_k=20)
        assert ent == pytest.approx(-math.log(0.001))

    def test_small_residual_below_pk_uses_residual_bound(self):
        # Two top tokens p1=0.6, p2=0.35 -> R=0.05 < p_K=0.35 -> tail term is -R*ln(R)
        step = {}
        for tid, prob in ((1, 0.6), (2, 0.35)):
            entry = mock.MagicMock()
            entry.logprob = math.log(prob)
            step[tid] = entry
        expected = -(
            0.6 * math.log(0.6) + 0.35 * math.log(0.35) + 0.05 * math.log(0.05)
        )
        assert SURPMethod._topk_shannon_entropy(step, top_k=2) == pytest.approx(expected)

    def test_extra_actual_token_outside_topk_uses_kth_probability(self):
        # top_k=2 entries (0.2, 0.1) plus an outside actual token (1e-6) as 3rd entry:
        # p_K must be 0.1 (2nd largest), NOT 1e-6.
        probs = (0.2, 0.1, 1e-6)
        step = {}
        for tid, prob in enumerate(probs):
            entry = mock.MagicMock()
            entry.logprob = math.log(prob)
            step[tid] = entry
        residual = 1.0 - sum(probs)
        expected = -sum(p * math.log(p) for p in probs) - residual * math.log(0.1)
        assert SURPMethod._topk_shannon_entropy(step, top_k=2) == pytest.approx(expected)


class TestSURPScoring:
    def test_topk_mode_filters_out_high_entropy_positions(self):
        # Position 1: peaked distribution (low entropy), target token 10 matches peak
        peaked_member = {10: math.log(0.95), 20: math.log(0.05)}
        # Position 2: near-uniform distribution (high entropy), target token 11 has low prob
        ambiguous_pos = {
            11: math.log(0.10),
            21: math.log(0.30),
            22: math.log(0.30),
            23: math.log(0.30),
        }
        # Position 1 for nonmember: peaked distribution, but target token 99 is surprising!
        peaked_nonmember = {
            10: math.log(0.94),
            20: math.log(0.05),
            99: math.log(0.01),
        }

        member_out = make_topk_output([0, 10, 11], [peaked_member, ambiguous_pos])
        nonmember_out = make_topk_output([0, 99, 11], [peaked_nonmember, ambiguous_pos])

        method = SURPMethod({"entropy_threshold": 0.5, "k": 100.0})
        member_score = method.process_output(member_out)
        nonmember_score = method.process_output(nonmember_out)

        assert member_score == pytest.approx(math.log(0.95))
        assert nonmember_score == pytest.approx(math.log(0.01))
        assert member_score > nonmember_score

    def test_eq3_selects_tokens_below_lk_threshold(self):
        # All positions have low entropy; log_probs = [-0.1, -0.5, -2.0, -4.0]
        # min=-4.0, max=-0.1, k=50 -> L^k = -4.0 + 0.5 * 3.9 = -2.05 -> only -4.0 < L^k
        low_ent = [
            {1: -0.1, 2: -4.0},
            {1: -0.5, 2: -4.0},
            {1: -2.0, 2: -0.2},
            {1: -4.0, 2: -0.02},
        ]
        out = make_topk_output([0, 1, 1, 1, 1], low_ent)
        method = SURPMethod({"entropy_threshold": 2.5, "k": 50.0})
        assert method.process_output(out) == pytest.approx(-4.0)

    def test_run_upgrades_prompt_logprobs_when_below_top_k(self):
        from src.methods.base import BaseMethod

        BaseMethod.clear_cache()
        model = mock.MagicMock()
        model.model_config.model = "dummy-model"
        sampling_params = mock.MagicMock()
        sampling_params.prompt_logprobs = 0

        out = make_topk_output([0, 10, 11], [{10: -0.1, 20: -2.3}, {11: -1.5, 21: -0.3}])
        model.generate.return_value = [out]

        method = SURPMethod({"top_k": 20})
        scores = method.run(["hello world"], model, sampling_params)

        assert len(scores) == 1
        assert sampling_params.prompt_logprobs == 0
        passed_params = model.generate.call_args[0][1]
        assert passed_params.prompt_logprobs == 20

    def test_fallback_when_entropy_threshold_excludes_all_tokens(self):
        out = make_single_lp_output([0, 1, 2], [-1.0, -3.0])
        method = SURPMethod({"entropy_threshold": 0.0, "k": 50.0})
        # Falls back to all token_log_probs, then selects -3.0 (< -2.0)
        assert method.process_output(out) == pytest.approx(-3.0)

    def test_empty_output_returns_zero(self):
        out = make_single_lp_output([0], [])
        assert SURPMethod().process_output(out) == 0.0

    def test_benchmark_config_loads_cleanly(self):
        from pathlib import Path

        from src.config import Config
        from src.methods.factory import MethodFactory

        cfg_path = Path(__file__).resolve().parents[2] / "config" / "benchmark_surp.yaml"
        config = Config(cfg_path)
        methods = MethodFactory.create_methods(config.methods)
        assert any(isinstance(m, SURPMethod) for m in methods)

