import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import accelerator


class TestAcceleratorDetection:
    def test_defaults_to_cpu_when_mocked_torch_is_not_explicit_true(self):
        # MockModule("torch") returns MagicMock for torch.cuda.is_available();
        # accelerator helpers must NOT treat MagicMock truthiness as CUDA.
        env = {k: v for k, v in os.environ.items() if k != "PJRT_DEVICE"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(accelerator, "_load_xla_model", return_value=None),
            mock.patch.object(accelerator.importlib.util, "find_spec", return_value=None),
        ):
            assert accelerator.is_cuda_available() is False
            assert accelerator.is_tpu_available() is False
            assert accelerator.get_accelerator_type() == "cpu"

    def test_detects_cuda_when_is_available_returns_true(self):
        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            manual_seed_all=mock.MagicMock(),
        )
        with (
            mock.patch.object(accelerator.torch, "cuda", fake_cuda, create=True),
            mock.patch.object(
                accelerator.torch,
                "device",
                side_effect=lambda name: SimpleNamespace(type=name),
            ),
        ):
            assert accelerator.is_cuda_available() is True
            assert accelerator.get_accelerator_type() == "cuda"
            assert accelerator.get_torch_device().type == "cuda"
            accelerator.seed_accelerator(99)
            fake_cuda.manual_seed_all.assert_called_once_with(99)

    def test_detects_tpu_via_xla_supported_devices(self):
        fake_xm = SimpleNamespace(
            get_xla_supported_devices=lambda kind: ["xla:0"] if kind == "TPU" else [],
            xla_device=lambda: SimpleNamespace(type="xla"),
            mark_step=mock.MagicMock(),
            wait_device_ops=mock.MagicMock(),
            set_rng_state=mock.MagicMock(),
        )
        fake_cuda = SimpleNamespace(is_available=lambda: False)
        with (
            mock.patch.object(accelerator.torch, "cuda", fake_cuda, create=True),
            mock.patch.object(accelerator, "_load_xla_model", return_value=fake_xm),
        ):
            assert accelerator.is_tpu_available() is True
            assert accelerator.get_accelerator_type() == "tpu"
            dev = accelerator.get_torch_device()
            assert dev.type == "xla"

            backend, device_cache_cleared = accelerator.synchronize_and_empty_cache()
            assert backend == "tpu"
            assert device_cache_cleared is True
            fake_xm.mark_step.assert_called_once()
            fake_xm.wait_device_ops.assert_called_once()

            accelerator.seed_accelerator(123)
            fake_xm.set_rng_state.assert_called_once_with(123)

    def test_detects_tpu_via_pjrt_env_when_xla_installed(self):
        fake_xm = SimpleNamespace(get_xla_supported_devices=lambda _kind: [])
        fake_cuda = SimpleNamespace(is_available=lambda: False)
        with (
            mock.patch.object(accelerator.torch, "cuda", fake_cuda, create=True),
            mock.patch.object(accelerator, "_load_xla_model", return_value=fake_xm),
            mock.patch.dict(os.environ, {"PJRT_DEVICE": "TPU"}),
        ):
            assert accelerator.is_tpu_available() is True
            assert accelerator.get_accelerator_type() == "tpu"

    def test_detects_tpu_via_pjrt_env_without_torch_xla(self):
        fake_cuda = SimpleNamespace(is_available=lambda: False)
        with (
            mock.patch.object(accelerator.torch, "cuda", fake_cuda, create=True),
            mock.patch.object(accelerator, "_load_xla_model", return_value=None),
            mock.patch.dict(os.environ, {"PJRT_DEVICE": "TPU"}),
            mock.patch.object(
                accelerator.torch,
                "device",
                side_effect=lambda name: SimpleNamespace(type=name),
            ),
        ):
            assert accelerator.is_tpu_available() is True
            assert accelerator.get_accelerator_type() == "tpu"
            assert accelerator.get_torch_device().type == "cpu"
            backend, device_cache_cleared = accelerator.synchronize_and_empty_cache()
            assert backend == "tpu"
            assert device_cache_cleared is False

    def test_detects_tpu_via_libtpu_and_device_node(self):
        env = {k: v for k, v in os.environ.items() if k != "PJRT_DEVICE"}
        fake_cuda = SimpleNamespace(is_available=lambda: False)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(accelerator.torch, "cuda", fake_cuda, create=True),
            mock.patch.object(accelerator, "_load_xla_model", return_value=None),
            mock.patch.object(
                accelerator.importlib.util,
                "find_spec",
                side_effect=lambda name: object() if name == "libtpu" else None,
            ),
            mock.patch.object(Path, "exists", return_value=True),
        ):
            assert accelerator.is_tpu_available() is True
            assert accelerator.get_accelerator_type() == "tpu"

    def test_synchronize_and_empty_cache_calls_cuda_hooks(self):
        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            synchronize=mock.MagicMock(),
            empty_cache=mock.MagicMock(),
        )
        with mock.patch.object(accelerator.torch, "cuda", fake_cuda, create=True):
            backend, device_cache_cleared = accelerator.synchronize_and_empty_cache()
            assert backend == "cuda"
            assert device_cache_cleared is True
            fake_cuda.synchronize.assert_called_once()
            fake_cuda.empty_cache.assert_called_once()

    def test_hook_failures_are_logged_as_warnings(self, caplog):
        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            synchronize=mock.MagicMock(side_effect=RuntimeError("sync boom")),
            empty_cache=mock.MagicMock(side_effect=RuntimeError("empty boom")),
            manual_seed_all=mock.MagicMock(side_effect=RuntimeError("seed boom")),
        )
        with (
            caplog.at_level("WARNING"),
            mock.patch.object(accelerator.torch, "cuda", fake_cuda, create=True),
        ):
            backend, device_cache_cleared = accelerator.synchronize_and_empty_cache()
            accelerator.seed_accelerator(7)
        assert backend == "cuda"
        assert device_cache_cleared is False
        assert "torch.cuda.synchronize() failed during cache cleanup" in caplog.text
        assert "torch.cuda.empty_cache() failed during cache cleanup" in caplog.text
        assert "torch.cuda.manual_seed_all() failed" in caplog.text
