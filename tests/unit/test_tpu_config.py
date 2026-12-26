import logging
import subprocess
from pathlib import Path

import pytest

from src.config import Config
from src.methods.factory import MethodFactory

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestCloudTpuAssets:
    def test_tpu_sample_config_is_valid_and_instantiates_methods(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        tpu_cfg_path = REPO_ROOT / "config" / "tpu-sample.yaml"
        with caplog.at_level(logging.WARNING):
            cfg = Config(tpu_cfg_path)
            cfg.validate()
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert cfg.model["dtype"] == "bfloat16"
        assert cfg.model["tensor_parallel_size"] == 1
        assert cfg.model["max_model_len"] == 512
        methods = MethodFactory.create_methods(cfg.methods)
        assert len(methods) == 4

    def test_tpu_shell_scripts_pass_bash_syntax_check(self) -> None:
        for script_name in ("submit_tpu_job.sh", "setup_tpu_instance.sh"):
            script_path = REPO_ROOT / "gcp" / script_name
            assert script_path.is_file(), f"Missing {script_path}"
            res = subprocess.run(
                ["bash", "-n", str(script_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, res.stderr

    @pytest.mark.parametrize(
        "args",
        [
            [],
            ["--config", "config/tpu-sample.yaml"],
            [
                "--config",
                "/tmp/does-not-exist.yaml",
                "--bucket",
                "gs://dummy-bucket/results",
            ],
            [
                "--config",
                "config/tpu-sample.yaml",
                "--bucket",
                "gs://dummy-bucket/results",
                "--spot",
            ],
        ],
    )
    def test_submit_tpu_job_preflight_errors_without_gcloud(
        self, args: list[str]
    ) -> None:
        script_path = REPO_ROOT / "gcp" / "submit_tpu_job.sh"
        res = subprocess.run(
            ["bash", str(script_path), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert "ERROR:" in res.stderr

    def test_submit_tpu_job_deletes_vm_on_job_failure_and_pins_spec(
        self, tmp_path: Path
    ) -> None:
        import os

        log_file = tmp_path / "gcloud.log"
        fake_gcloud = tmp_path / "gcloud"
        fake_gcloud.write_text(
            "#!/bin/bash\n"
            f'printf "%s\\n" "$*" >> "{log_file}"\n'
            'if [[ "$*" == *"tpu-vm describe"* ]]; then\n'
            '  echo "READY"\n'
            'elif [[ "$*" == *"job.done"* && "$*" == *"if [ -f"* ]]; then\n'
            '  echo "failed"\n'
            "fi\n"
            "exit 0\n"
        )
        fake_gcloud.chmod(0o755)
        fake_tar = tmp_path / "tar"
        fake_tar.write_text('#!/bin/bash\n: > "$2"\nexit 0\n')
        fake_tar.chmod(0o755)

        res = subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "gcp" / "submit_tpu_job.sh"),
                "--config",
                "config/tpu-sample.yaml",
                "--bucket",
                "gs://dummy-bucket/results",
                "--tpu-name",
                "test-tpu",
                "--spot",
                "--delete-after",
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        calls = log_file.read_text()
        assert "vllm-tpu==0.35.0" in calls
        assert "tpu-vm delete test-tpu" in calls
