from unittest import mock

import pytest

from src.methods.blind import BlindMethod
from src.utils import get_metrics


class TestBlindInit:
    def test_defaults(self):
        method = BlindMethod()
        assert method.method_name == "blind_tfidf"
        assert method.features == "tfidf"
        assert method.requires_labels is True
        assert method.requires_sampling_params is False

    @pytest.mark.parametrize(
        "bad_params",
        [
            {"features": "unknown"},
            {"features": "length"},
            {"n_splits": 1},
            {"max_features": 0},
            {"c": 0.0},
        ],
    )
    def test_invalid_params_raise(self, bad_params):
        with pytest.raises(ValueError):
            BlindMethod(bad_params)


class TestBlindScoring:
    def test_tfidf_detects_temporal_distribution_shift_with_zero_model_calls(self):
        texts = [
            "Archived encyclopedia entry published in 2019 about classical physics.",
            "Historical biography from 2018 describing early steam locomotives.",
            "Reference article written in 2019 covering medieval architecture.",
            "2018 encyclopedia summary of continental plate tectonics.",
            "Breaking report in 2025 announcing new post-cutoff election results.",
            "2025 match recap and updated tournament standings from March 2025.",
            "Recent 2025 software release notes and 2025 security advisories.",
            "2025 quarterly economic forecast published in February 2025.",
        ]
        labels = [1, 1, 1, 1, 0, 0, 0, 0]
        model = mock.MagicMock()

        method = BlindMethod({"features": "tfidf", "n_splits": 4, "seed": 42})
        scores = method.run(texts=texts, labels=labels, model=model)

        assert len(scores) == len(texts)
        model.generate.assert_not_called()
        auroc = get_metrics(scores, labels)[0]
        assert auroc > 0.9

    def test_process_output_raises_not_implemented(self):
        out = mock.MagicMock()
        out.prompt = "hello 12"

        with pytest.raises(NotImplementedError):
            BlindMethod({"features": "tfidf"}).process_output(out)

    def test_tfidf_missing_or_insufficient_labels_raises(self):
        method = BlindMethod({"features": "tfidf"})
        with pytest.raises(ValueError, match="requires 'labels'"):
            method.run(texts=["a", "b", "c", "d"], labels=None)

        with pytest.raises(ValueError, match="at least 2 samples"):
            method.run(texts=["a", "b"], labels=[1, 0])

    def test_empty_vocabulary_raises_value_error(self):
        method = BlindMethod({"features": "tfidf", "n_splits": 2})
        with pytest.raises(ValueError, match="empty vocabulary"):
            method.run(texts=["", "", "", ""], labels=[1, 1, 0, 0])

    def test_benchmark_config_loads_cleanly(self):
        from pathlib import Path

        from src.config import Config
        from src.methods.factory import MethodFactory

        cfg_path = Path(__file__).resolve().parents[2] / "config" / "benchmark_blind.yaml"
        config = Config(cfg_path)
        methods = MethodFactory.create_methods(config.methods)
        assert any(isinstance(m, BlindMethod) for m in methods)

