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

import copy
import logging
import math
from typing import Any

import numpy as np
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.outputs import RequestOutput

from .base import BaseMethod


class SURPMethod(BaseMethod):
    """SURP (Surprising Token Selection) membership inference method.

    Selects low-probability tokens specifically at low-uncertainty (low-entropy)
    positions, filtering out genuinely ambiguous positions where even training
    members incur low token probabilities (Zhang & Wu, 2024; arXiv:2407.21248).

    Estimates per-position Shannon entropy from vLLM's top-K ``prompt_logprobs``
    and automatically upgrades ``sampling_params.prompt_logprobs`` to ``top_k``
    when configured lower.
    """

    def __init__(self, method_config: dict[str, Any] = None) -> None:
        """Initialize SURP method.

        Args:
            method_config: Method configuration
                - entropy_threshold: Absolute upper bound (epsilon_e) on position
                  entropy (Eq. 2), >= 0.0 (default 2.0)
                - k: Percentage in (0.0, 100.0] between min and max log-prob
                  defining L^k (Eq. 3) (default 20.0)
                - top_k: Minimum number of top prompt_logprobs requested from
                  vLLM to estimate position entropy, >= 2 (default 20)

        Raises:
            ValueError: If parameters are out of range
        """
        config = dict(method_config) if method_config is not None else {}
        entropy_threshold = float(config.get("entropy_threshold", 2.0))
        k = float(config.get("k", 20.0))
        top_k = int(config.get("top_k", 20))

        if entropy_threshold < 0.0:
            raise ValueError("SURPMethod requires 'entropy_threshold' >= 0.0.")
        if not (0.0 < k <= 100.0):
            raise ValueError("SURPMethod requires 'k' in (0.0, 100.0].")
        if top_k < 2:
            raise ValueError("SURPMethod requires 'top_k' >= 2.")
        if top_k > 20:
            logging.warning(
                "SURPMethod 'top_k' (%d) exceeds vLLM's default max_logprobs=20; "
                "set 'model.max_logprobs' >= %d or vLLM will raise an error.",
                top_k,
                top_k,
            )

        config["entropy_threshold"] = entropy_threshold
        config["k"] = k
        config["top_k"] = top_k

        super().__init__("surp", config)
        self.entropy_threshold = entropy_threshold
        self.k = k
        self.top_k = top_k

    def _ensure_top_k_sampling_params(
        self, sampling_params: SamplingParams
    ) -> SamplingParams:
        """Ensure ``sampling_params.prompt_logprobs`` requests at least ``top_k``."""
        current = getattr(sampling_params, "prompt_logprobs", None)
        if (
            isinstance(current, int)
            and not isinstance(current, bool)
            and current >= self.top_k
        ):
            return sampling_params

        cloned = copy.copy(sampling_params)
        cloned.prompt_logprobs = self.top_k
        return cloned

    @staticmethod
    def _topk_shannon_entropy(
        prompt_logprob: dict[int, Any], top_k: int | None = None
    ) -> float:
        """Compute a rank-constrained lower bound on Shannon entropy from top-K logprobs.

        Every unobserved vocabulary token has probability at most ``p_K`` (the
        K-th largest observed probability). Grouping the remaining probability
        mass ``R = 1 - sum(p_obs)`` therefore yields the lower bound
        ``-R * ln(min(R, p_K))``, which is never smaller than the naive
        single-bucket bound ``-R * ln(R)`` and avoids collapsing toward 0 on
        flat/high-uncertainty distributions.
        """
        cand_log_probs = np.asarray(
            [entry.logprob for entry in prompt_logprob.values()], dtype=np.float64
        )
        probs = np.exp(np.clip(cand_log_probs, -100.0, 0.0))
        prob_sum = float(np.sum(probs))
        if prob_sum <= 0.0:
            return 0.0

        if prob_sum >= 1.0:
            norm_probs = probs / prob_sum
            return float(-np.sum(norm_probs * np.log(np.maximum(norm_probs, 1e-12))))

        entropy = float(-np.sum(probs * cand_log_probs))
        residual = 1.0 - prob_sum
        if residual > 1e-12:
            # When the actual prompt token falls outside top-K, vLLM includes it
            # as a (K + 1)-th entry whose probability may be far below p_K. Use
            # the K-th largest probability so the rank bound remains valid.
            if top_k is not None and probs.size > top_k:
                p_k = float(np.sort(probs)[-top_k])
            else:
                p_k = float(np.min(probs))
            tail_prob_cap = min(residual, p_k)
            entropy -= residual * math.log(max(tail_prob_cap, 1e-12))
        return max(0.0, entropy)

    def _extract_log_probs_and_entropies(
        self, output: RequestOutput
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract aligned token logprobs and per-position top-K entropy estimates."""
        token_log_probs: list[float] = []
        topk_entropies: list[float] = []

        for token_id, prompt_logprob in zip(
            output.prompt_token_ids, output.prompt_logprobs, strict=True
        ):
            if prompt_logprob is None:
                continue
            token_log_probs.append(prompt_logprob[token_id].logprob)
            topk_entropies.append(
                self._topk_shannon_entropy(prompt_logprob, top_k=self.top_k)
            )

        return (
            np.asarray(token_log_probs, dtype=np.float64),
            np.asarray(topk_entropies, dtype=np.float64),
        )

    def process_output(self, output: RequestOutput) -> float:
        """Process model output and calculate SURP score.

        Args:
            output: Model output

        Returns:
            SURP membership score (higher indicates more likely member)
        """
        token_log_probs, entropies = self._extract_log_probs_and_entropies(output)
        if token_log_probs.size == 0:
            return 0.0

        low_entropy_mask = entropies <= self.entropy_threshold
        candidate_log_probs = (
            token_log_probs[low_entropy_mask]
            if np.any(low_entropy_mask)
            else token_log_probs
        )

        min_lp = float(np.min(token_log_probs))
        max_lp = float(np.max(token_log_probs))
        l_k = min_lp + (self.k / 100.0) * (max_lp - min_lp)
        if self.k == 100.0:
            surprising = candidate_log_probs[candidate_log_probs <= l_k]
        else:
            surprising = candidate_log_probs[candidate_log_probs < l_k]
        if surprising.size == 0:
            surprising = candidate_log_probs
        return float(np.mean(surprising))

    def run(
        self,
        texts: list[str],
        model: LLM,
        sampling_params: SamplingParams,
        lora_request: LoRARequest = None,
        data_config: dict[str, Any] = None,
    ) -> list[float]:
        """Run SURP scoring with top-K prompt logprobs enabled."""
        upgraded_params = self._ensure_top_k_sampling_params(sampling_params)
        return super().run(
            texts,
            model,
            upgraded_params,
            lora_request,
            data_config,
        )
