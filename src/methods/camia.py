# Copyright (c) 2026 Nikkei Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any

import numpy as np
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.outputs import RequestOutput

from .base import BaseMethod

_SUPPORTED_SIGNALS = (
    "combined",
    "calibrated_loss",
    "count_above",
    "cbm",
    "cbpm",
    "slope",
    "approx_entropy",
    "lz_complexity",
)
_SUPPORTED_AGGREGATIONS = ("edgington", "linear")
_COMBINED_COMPONENTS = (
    "calibrated_loss",
    "count_above",
    "cbm",
    "cbpm",
    "slope",
    "approx_entropy",
    "lz_complexity",
)
_COUNT_ABOVE_THRESHOLDS = (-1.0, -2.0, -3.0)
_LZ_BINS = (3, 4, 5)
_SIGNAL_CUTOFF = 200


def _empirical_cdf(values: np.ndarray) -> np.ndarray:
    """Compute tie-aware empirical CDF values in (0, 1] using average ranks."""
    n = values.size
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    diffs = np.concatenate(([True], sorted_vals[1:] != sorted_vals[:-1], [True]))
    boundaries = np.flatnonzero(diffs)
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
    return ranks / float(n)


def _approximate_entropy(
    values: np.ndarray, m: int = 2, r_factor: float = 0.2, cut_off: int = _SIGNAL_CUTOFF
) -> float:
    """Compute approximate entropy (ApEn) of a token log-prob sequence."""
    x = values[:cut_off]
    n = x.size
    if n <= m + 1:
        return 0.0
    std = float(np.std(x))
    if std == 0.0:
        return 0.0
    r = r_factor * std

    def _phi(m_len: int) -> float:
        x_re = np.lib.stride_tricks.sliding_window_view(x, m_len)
        count = n - m_len + 1
        dists = np.max(np.abs(x_re[:, None, :] - x_re[None, :, :]), axis=2)
        c = np.sum(dists <= r, axis=0) / float(count)
        return float(np.sum(np.log(c)) / float(count))

    return abs(_phi(m) - _phi(m + 1))


def _lempel_ziv_complexity(
    values: np.ndarray, num_bins: int, cut_off: int = _SIGNAL_CUTOFF
) -> float:
    """Compute normalized Lempel-Ziv complexity of binned token log-probs."""
    x = values[:cut_off]
    n = x.size
    if n == 0:
        return 0.0
    x_min = float(np.min(x))
    bins_edges = np.linspace(x_min, 0.0, 100)
    digitized = np.digitize(x, bins=bins_edges, right=True)
    d_min = float(np.min(digitized))
    d_max = float(np.max(digitized))
    if d_min == d_max:
        return 1.0 / float(n)
    bins = np.linspace(d_min, d_max, num_bins + 1)[1:]
    sequence = np.searchsorted(bins, digitized, side="left")

    sub_strings: set[tuple[int, ...]] = set()
    ind = 0
    inc = 1
    while ind + inc <= n:
        sub_str = tuple(int(v) for v in sequence[ind : ind + inc])
        if sub_str in sub_strings:
            inc += 1
        else:
            sub_strings.add(sub_str)
            ind += inc
            inc = 1
    return float(len(sub_strings)) / float(n)


class CAMIAMethod(BaseMethod):
    """Context-Aware Membership Inference Attack (CAMIA).

    Extracts inference-free sequence-level token log-probability signals
    (token-diversity-calibrated loss, fixed-threshold count above, count below
    mean, count below prefix mean, trajectory slope, approximate entropy, and
    Lempel-Ziv complexity) requiring zero additional model forward passes
    beyond standard prompt logprobs (Chang et al., 2025; arXiv:2409.13745).
    """

    def __init__(self, method_config: dict[str, Any] = None) -> None:
        """Initialize CAMIA method.

        Args:
            method_config: Method configuration
                - signal: Which signal to score ('combined', 'calibrated_loss',
                  'count_above', 'cbm', 'cbpm', 'slope', 'approx_entropy', or
                  'lz_complexity'; default 'combined')
                - aggregation: Signal combination rule when signal='combined'
                  ('edgington' or 'linear'; default 'edgington')
                - diversity_calibration: Divide mean log-prob by token diversity
                  ratio per Eq. 2 (default True)

        Raises:
            ValueError: If 'signal' or 'aggregation' is unsupported
        """
        config = dict(method_config) if method_config is not None else {}
        signal = str(config.get("signal", "combined"))
        aggregation = str(config.get("aggregation", "edgington"))
        if signal not in _SUPPORTED_SIGNALS:
            supported = ", ".join(_SUPPORTED_SIGNALS)
            raise ValueError(
                f"Unsupported CAMIA signal '{signal}'. Supported signals: {supported}"
            )
        if aggregation not in _SUPPORTED_AGGREGATIONS:
            supported = ", ".join(_SUPPORTED_AGGREGATIONS)
            raise ValueError(
                f"Unsupported CAMIA aggregation '{aggregation}'. "
                f"Supported aggregations: {supported}"
            )

        method_name = "camia" if signal == "combined" else f"camia_{signal}"
        super().__init__(method_name, config)
        self.signal = signal
        self.aggregation = aggregation
        self.diversity_calibration = bool(config.get("diversity_calibration", True))

    def _compute_diversity(self, output: RequestOutput, num_tokens: int) -> float:
        """Compute token diversity ratio in (0, 1] aligned to extracted logprobs."""
        if not self.diversity_calibration or num_tokens <= 0:
            return 1.0
        prompt_token_ids = getattr(output, "prompt_token_ids", None)
        if prompt_token_ids is None or len(prompt_token_ids) < num_tokens:
            return 1.0
        aligned_ids = np.asarray(prompt_token_ids[-num_tokens:])
        return float(np.unique(aligned_ids).size) / float(aligned_ids.size)

    def _extract_signals(self, output: RequestOutput) -> dict[str, float]:
        """Extract sequence-dynamics signals for a single prompt output."""
        token_log_probs = np.asarray(
            self._extract_token_log_probs(output), dtype=np.float64
        )
        if token_log_probs.size == 0:
            return dict.fromkeys(_COMBINED_COMPONENTS, 0.0)

        num_tokens = int(token_log_probs.size)
        diversity = self._compute_diversity(output, num_tokens)

        mean_lp = float(np.mean(token_log_probs))
        # Eq. 2: loss / diversity (since log-prob <= 0, dividing by a low
        # diversity ratio makes the score more negative for repetitive text).
        calibrated_loss = mean_lp / max(diversity, 1e-6)

        lp_cut = token_log_probs[:_SIGNAL_CUTOFF]
        count_above = float(
            np.mean([np.mean(lp_cut >= t) for t in _COUNT_ABOVE_THRESHOLDS])
        )
        cbm = float(np.mean(token_log_probs > mean_lp))

        if num_tokens >= 2:
            prefix_means = np.cumsum(token_log_probs[:-1]) / np.arange(
                1, num_tokens, dtype=np.float64
            )
            cbpm = float(np.mean(token_log_probs[1:] > prefix_means))

            positions = np.linspace(0.0, 1.0, num_tokens, dtype=np.float64) - 0.5
            denom = float(np.dot(positions, positions))
            # Positive log-prob slope (decreasing NLL) as default orientation;
            # may need flipping depending on the dataset.
            slope = (
                float(np.dot(positions, token_log_probs - mean_lp) / denom)
                if denom > 0.0
                else 0.0
            )
        else:
            cbpm = cbm
            slope = 0.0

        neg_approx_entropy = -_approximate_entropy(token_log_probs)
        neg_lz = -float(
            np.mean(
                [_lempel_ziv_complexity(token_log_probs, bins) for bins in _LZ_BINS]
            )
        )

        return {
            "calibrated_loss": calibrated_loss,
            "count_above": count_above,
            "cbm": cbm,
            "cbpm": cbpm,
            "slope": slope,
            "approx_entropy": neg_approx_entropy,
            "lz_complexity": neg_lz,
        }

    def process_output(self, output: RequestOutput) -> float:
        """Process a single model output and calculate its CAMIA score.

        Args:
            output: Model output

        Returns:
            CAMIA membership score (higher indicates more likely member)
        """
        signals = self._extract_signals(output)
        if self.signal != "combined":
            return signals[self.signal]
        # Single-sample fallback: sums raw signals without cross-batch CDF
        # normalization (components span different scales; prefer 'edgington').
        return float(sum(signals[comp] for comp in _COMBINED_COMPONENTS))

    def run(
        self,
        texts: list[str],
        model: LLM,
        sampling_params: SamplingParams,
        lora_request: LoRARequest = None,
        data_config: dict[str, Any] = None,
    ) -> list[float]:
        """Run CAMIA scoring over a list of texts.

        Args:
            texts: List of input texts
            model: LLM model
            sampling_params: Sampling parameters
            lora_request: Optional LoRA request
            data_config: Optional data configuration

        Returns:
            List of CAMIA membership scores
        """
        outputs = self.get_outputs(
            texts, model, sampling_params, lora_request, data_config
        )
        if not outputs:
            return []

        if (
            self.signal != "combined"
            or self.aggregation == "linear"
            or len(outputs) == 1
        ):
            return [self.process_output(output) for output in outputs]

        per_sample_signals = [self._extract_signals(output) for output in outputs]
        cdf_sum = np.zeros(len(outputs), dtype=np.float64)
        for comp in _COMBINED_COMPONENTS:
            comp_values = np.asarray(
                [sample[comp] for sample in per_sample_signals], dtype=np.float64
            )
            cdf_sum += _empirical_cdf(comp_values)

        return (cdf_sum / float(len(_COMBINED_COMPONENTS))).tolist()
