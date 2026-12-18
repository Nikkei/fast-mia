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

import gc
import importlib
import importlib.util
import logging
import os
from pathlib import Path
from types import ModuleType

import torch

_TPU_DEVICE_PATHS = ("/dev/accel0", "/dev/vfio/0", "/dev/vfio/noiommu-0")


def _load_xla_model() -> ModuleType | None:
    """Import ``torch_xla.core.xla_model`` lazily when available."""
    try:
        return importlib.import_module("torch_xla.core.xla_model")
    except ModuleNotFoundError:
        return None
    except Exception as exc:
        logging.debug("Failed to import torch_xla.core.xla_model: %s", exc)
        return None


def is_cuda_available() -> bool:
    """Return True only when a real or explicitly mocked CUDA runtime is active."""
    cuda_mod = getattr(torch, "cuda", None)
    if cuda_mod is None:
        return False
    is_avail_fn = getattr(cuda_mod, "is_available", None)
    if not callable(is_avail_fn):
        return False
    try:
        return is_avail_fn() is True
    except Exception as exc:
        logging.debug("torch.cuda.is_available() failed: %s", exc)
        return False


def is_tpu_available() -> bool:
    """Return True when a Cloud TPU (PyTorch/XLA or JAX/libtpu) runtime is active."""
    xm = _load_xla_model()
    if xm is not None:
        get_supported = getattr(xm, "get_xla_supported_devices", None)
        if callable(get_supported):
            try:
                devices = get_supported("TPU")
                if isinstance(devices, list | tuple) and len(devices) > 0:
                    return True
            except Exception as exc:
                logging.debug("Failed to query XLA TPU devices: %s", exc)

    if os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
        return True

    if importlib.util.find_spec("libtpu") is not None and any(
        Path(p).exists() for p in _TPU_DEVICE_PATHS
    ):
        return True

    return False


def get_accelerator_type() -> str:
    """Detect active accelerator backend ('cuda', 'tpu', or 'cpu')."""
    if is_cuda_available():
        return "cuda"
    if is_tpu_available():
        return "tpu"
    return "cpu"


def get_torch_device() -> torch.device:
    """Return the appropriate ``torch.device`` for auxiliary PyTorch models.

    Returns ``cuda`` on NVIDIA GPUs, ``xla`` when ``torch_xla`` is active on
    TPU, or ``cpu`` otherwise (including JAX-based ``vllm-tpu`` environments
    without ``torch_xla``).
    """
    backend = get_accelerator_type()
    if backend == "cuda":
        return torch.device("cuda")
    if backend == "tpu":
        xm = _load_xla_model()
        if xm is not None and callable(getattr(xm, "xla_device", None)):
            try:
                return xm.xla_device()
            except Exception as exc:
                logging.warning(
                    "Falling back to CPU device after xm.xla_device() error: %s", exc
                )
    return torch.device("cpu")


def synchronize_and_empty_cache() -> tuple[str, bool]:
    """Flush pending accelerator work and release cached device memory.

    Returns:
        Tuple of ``(backend, device_cache_cleared)`` where ``backend`` is
        ``'cuda'``, ``'tpu'``, or ``'cpu'`` and ``device_cache_cleared`` is
        True only when a backend-specific synchronization or cache-release
        hook actually executed (False for CPU or JAX-only TPU runtimes
        without ``torch_xla``).
    """
    gc.collect()
    backend = get_accelerator_type()
    device_cache_cleared = False

    if backend == "cuda":
        cuda_mod = getattr(torch, "cuda", None)
        sync_fn = getattr(cuda_mod, "synchronize", None)
        if callable(sync_fn):
            try:
                sync_fn()
                device_cache_cleared = True
            except Exception as exc:
                logging.warning(
                    "torch.cuda.synchronize() failed during cache cleanup: %s", exc
                )
        empty_fn = getattr(cuda_mod, "empty_cache", None)
        if callable(empty_fn):
            try:
                empty_fn()
                device_cache_cleared = True
            except Exception as exc:
                logging.warning(
                    "torch.cuda.empty_cache() failed during cache cleanup: %s", exc
                )
    elif backend == "tpu":
        xm = _load_xla_model()
        if xm is not None:
            for hook_name in ("mark_step", "wait_device_ops"):
                hook = getattr(xm, hook_name, None)
                if callable(hook):
                    try:
                        hook()
                        device_cache_cleared = True
                    except Exception as exc:
                        logging.warning(
                            "torch_xla.%s() failed during cache cleanup: %s",
                            hook_name,
                            exc,
                        )

    return backend, device_cache_cleared


def seed_accelerator(seed: int) -> None:
    """Seed PyTorch and active accelerator RNGs safely across CUDA/TPU/CPU."""
    manual_seed_fn = getattr(torch, "manual_seed", None)
    if callable(manual_seed_fn):
        manual_seed_fn(seed)

    if is_cuda_available():
        seed_all_fn = getattr(getattr(torch, "cuda", None), "manual_seed_all", None)
        if callable(seed_all_fn):
            try:
                seed_all_fn(seed)
            except Exception as exc:
                logging.warning("torch.cuda.manual_seed_all() failed: %s", exc)
    elif is_tpu_available():
        xm = _load_xla_model()
        set_rng_fn = getattr(xm, "set_rng_state", None) if xm is not None else None
        if callable(set_rng_fn):
            try:
                set_rng_fn(seed)
            except Exception as exc:
                logging.warning("torch_xla.set_rng_state() failed: %s", exc)
