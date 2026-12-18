# Copyright (c) 2025 Nikkei Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import hashlib
import logging
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any

from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel
from vllm.lora.request import LoRARequest
from vllm.outputs import RequestOutput

from ..accelerator import synchronize_and_empty_cache


class BaseMethod(ABC):
    """Base class for membership inference methods"""

    # Model output cache (shared by all methods) - uses OrderedDict to manage LRU
    _model_cache = OrderedDict()
    # Maximum cache size (number of entries)
    _max_cache_size = 1000
    # Cache statistics
    _cache_stats = {
        "model_hits": 0,
        "model_misses": 0,
    }

    # Method requirements (override in subclasses as needed)
    requires_labels: bool = False
    requires_tokenizer: bool = False
    requires_sampling_params: bool = True

    def __init__(self, method_name: str, method_config: dict[str, Any] = None) -> None:
        """Initialize membership inference method

        Args:
            method_name: Name of the method
            method_config: Method configuration
        """
        self.method_name = method_name
        self.method_config = method_config or {}

    @abstractmethod
    def process_output(self, output: RequestOutput) -> float:
        """Process model output and calculate score

        Args:
            output: Model output

        Returns:
            Score
        """
        pass

    @staticmethod
    def _extract_token_log_probs(output: RequestOutput) -> list[float]:
        """Extract token log probabilities from model output

        Args:
            output: Model output

        Returns:
            List of token log probabilities
        """
        # Look up each logprob by the actual prompt token ID: with
        # prompt_logprobs > 0 the dict also contains top-k candidates, so the
        # first entry is not guaranteed to be the prompt token itself.
        token_log_probs = []
        for token_id, prompt_logprob in zip(
            output.prompt_token_ids, output.prompt_logprobs, strict=True
        ):
            if prompt_logprob is None:
                continue
            token_log_probs.append(prompt_logprob[token_id].logprob)
        return token_log_probs

    # SamplingParams fields that affect model outputs and must be part of the
    # cache key. Omitting any of these would let two different sampling
    # configurations collide on the same cache entry.
    _CACHE_KEY_SAMPLING_FIELDS = (
        "max_tokens",
        "min_tokens",
        "temperature",
        "top_p",
        "top_k",
        "n",
        "seed",
        "logprobs",
        "prompt_logprobs",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
    )

    @staticmethod
    def _get_model_cache_key(
        texts: list[str],
        sampling_params: SamplingParams,
        model: LLM,
        lora_request: LoRARequest | None = None,
    ) -> str:
        """Generate model cache key

        Args:
            texts: List of texts
            sampling_params: Sampling parameters
            model: LLM model used for inference
            lora_request: LoRA request

        Returns:
            Cache key
        """
        # Hash each text
        text_hashes = [hashlib.md5(text.encode()).hexdigest() for text in texts]

        # Concatenate all text hashes and hash again
        texts_hash = hashlib.md5("|".join(text_hashes).encode()).hexdigest()

        # Convert sampling parameters to string
        params_str = "_".join(
            str(getattr(sampling_params, field, None))
            for field in BaseMethod._CACHE_KEY_SAMPLING_FIELDS
        )

        # If LoRA request exists, add its ID and name
        lora_str = ""
        if lora_request:
            lora_str = f"_{lora_request.lora_int_id}_{lora_request.lora_name}"

        model_id = BaseMethod._get_model_id(model)

        return f"{model_id}_{texts_hash}_{params_str}{lora_str}"

    @staticmethod
    def _get_model_id(model: LLM) -> str:
        """Extract model ID from a vLLM model if available.

        vLLM>=0.23 exposes ``model_config`` directly on ``LLM``; fall back to
        ``llm_engine`` for robustness.

        Args:
            model: LLM model

        Returns:
            Model ID, or an empty string if it cannot be determined
        """
        model_config = getattr(model, "model_config", None)
        if model_config is None:
            llm_engine = getattr(model, "llm_engine", None)
            model_config = getattr(llm_engine, "model_config", None)
        if model_config is None:
            return ""
        return getattr(model_config, "model", "")

    @classmethod
    def get_cache_stats(cls) -> dict[str, Any]:
        """Get cache statistics

        Returns:
            Cache statistics
        """
        stats = cls._cache_stats.copy()

        # Model cache hit rate
        model_total = stats["model_hits"] + stats["model_misses"]
        if model_total > 0:
            stats["model_hit_rate"] = f"{stats['model_hits'] / model_total:.2%}"
        else:
            stats["model_hit_rate"] = "0.00%"

        # Cache size
        stats["model_cache_size"] = len(cls._model_cache)

        return stats

    @classmethod
    def clear_cache(cls) -> None:
        """Clear cache and reset statistics"""
        cls._model_cache.clear()
        cls._cache_stats = {
            "model_hits": 0,
            "model_misses": 0,
        }
        logging.info("Cache cleared")

    @classmethod
    def set_max_cache_size(cls, size: int) -> None:
        """Set maximum cache size

        Args:
            size: Maximum cache size (number of entries)
        """
        cls._max_cache_size = size
        logging.info(f"Max cache size set to {size}")

        # Remove excess entries
        cls._trim_cache()

    @classmethod
    def _trim_cache(cls) -> None:
        """Remove old entries if cache size exceeds maximum"""
        # Clean up model cache
        while len(cls._model_cache) > cls._max_cache_size:
            cls._model_cache.popitem(last=False)  # Remove oldest item

    def get_outputs(
        self,
        texts: list[str],
        model: LLM,
        sampling_params: SamplingParams,
        lora_request: LoRARequest = None,
        data_config: dict[str, Any] = None,
    ) -> list[RequestOutput]:
        """Get model outputs for a list of texts

        Args:
            texts: List of texts
            model: LLM model
            sampling_params: Sampling parameters
            lora_request: LoRA request
            data_config: Data configuration

        Returns:
            List of model outputs
        """
        # If data_config is provided and space_delimited_language is False, remove spaces
        if data_config and not data_config.get("space_delimited_language", True):
            texts = [text.replace(" ", "") for text in texts]

        # Generate model cache key
        model_cache_key = self._get_model_cache_key(
            texts, sampling_params, model, lora_request
        )

        # If in model cache, return cached outputs
        if model_cache_key in BaseMethod._model_cache:
            BaseMethod._cache_stats["model_hits"] += 1
            logging.info(
                f"Model cache hit for method {self.method_name}: {BaseMethod.get_cache_stats()}"
            )
            # Update LRU order
            BaseMethod._model_cache.move_to_end(model_cache_key)
            return BaseMethod._model_cache[model_cache_key]

        # If not in model cache, generate with model
        BaseMethod._cache_stats["model_misses"] += 1
        logging.info(
            f"Model cache miss for method {self.method_name}: {BaseMethod.get_cache_stats()}"
        )

        outputs = model.generate(texts, sampling_params, lora_request=lora_request)

        # Save outputs to cache
        BaseMethod._model_cache[model_cache_key] = outputs
        # Check and adjust cache size
        self._trim_cache()

        return outputs

    @staticmethod
    def cleanup_model(model: LLM) -> None:
        """Release accelerator memory used by a vLLM model

        Args:
            model: LLM model to clean up
        """
        try:
            destroy_model_parallel()
        except Exception as exc:
            logging.warning(
                "destroy_model_parallel() failed during model cleanup "
                "(subsequent model loads may fail with OOM): %s",
                exc,
            )
        del model
        backend, device_cache_cleared = synchronize_and_empty_cache()
        if device_cache_cleared:
            logging.info(f"Released {backend.upper()} memory for model.")
        elif backend == "tpu":
            logging.info(
                "Ran Python garbage collection for model cleanup "
                "(no torch_xla TPU cache hook active)."
            )
        else:
            logging.info(
                f"Ran Python garbage collection for model cleanup (backend={backend.upper()})."
            )

    def run(
        self,
        texts: list[str],
        model: LLM,
        sampling_params: SamplingParams,
        lora_request: LoRARequest = None,
        data_config: dict[str, Any] = None,
    ) -> list[float]:
        """Run inference for a list of texts

        Args:
            texts: List of texts
            model: LLM model
            sampling_params: Sampling parameters
            lora_request: LoRA request
            data_config: Data configuration

        Returns:
            List of scores
        """
        # Get model outputs
        outputs = self.get_outputs(
            texts, model, sampling_params, lora_request, data_config
        )

        # Calculate scores from outputs
        scores = [self.process_output(output) for output in outputs]

        return scores
