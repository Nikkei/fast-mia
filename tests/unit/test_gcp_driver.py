"""Exercise the driver preflight without a GPU or any cloud operations."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("drivers", "query_status", "succeeds"),
    [
        ("580.65.06", 0, True),
        ("590.48.01\n590.48.01", 0, True),
        (" 580.126.20 ", 0, True),
        ("570.133.20", 0, False),
        ("580.65.06\n570.133.20", 0, False),
        ("N/A", 0, False),
        ("", 0, False),
        ("", 1, False),
    ],
)
def test_driver_preflight(tmp_path, drivers, query_status, succeeds):
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/bash\nprintf "%s\\n" "$TEST_DRIVERS"\nexit "$TEST_STATUS"\n')
    smi.chmod(0o755)
    script = Path(__file__).resolve().parents[2] / "gcp" / "check_driver.sh"
    result = subprocess.run(
        ["bash", str(script)],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "TEST_DRIVERS": drivers,
            "TEST_STATUS": str(query_status),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) is succeeds
    assert ("check passed" in result.stdout) is succeeds
    if not succeeds:
        assert "ERROR:" in result.stderr


def test_gcp_scripts_have_valid_bash_syntax():
    gcp_dir = Path(__file__).resolve().parents[2] / "gcp"
    for script_name in ("check_driver.sh", "setup_instance.sh", "submit_job.sh"):
        result = subprocess.run(
            ["bash", "-n", str(gcp_dir / script_name)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_submit_job_rejects_invalid_flashinfer_sampler_flag():
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "gcp" / "submit_job.sh"
    result = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            "config/sample.yaml",
            "--bucket",
            "gs://dummy-bucket/results",
        ],
        cwd=repo_root,
        env={**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "invalid"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "VLLM_USE_FLASHINFER_SAMPLER must be 0 or 1" in result.stderr


@pytest.mark.parametrize(
    ("env_override", "expected_value"),
    [
        (None, "0"),
        ("0", "0"),
        ("1", "1"),
    ],
)
def test_submit_job_exports_flashinfer_sampler_default_and_override(
    tmp_path, env_override, expected_value
):
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "gcp" / "submit_job.sh"
    gcloud_log = tmp_path / "gcloud_calls.log"

    fake_gcloud = tmp_path / "gcloud"
    fake_gcloud.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\n" "$*" >> "{gcloud_log}"\n'
        'if [[ "$*" == *"instances describe"* ]]; then\n'
        '  echo "RUNNING"\n'
        'elif [[ "$*" == *"job.done"* && "$*" == *"if [ -f"* ]]; then\n'
        '  echo "done"\n'
        "fi\n"
        "exit 0\n"
    )
    fake_gcloud.chmod(0o755)

    fake_tar = tmp_path / "tar"
    fake_tar.write_text(
        '#!/bin/bash\n: > "$2"\nexit 0\n'
    )
    fake_tar.chmod(0o755)

    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
    }
    if env_override is None:
        env.pop("VLLM_USE_FLASHINFER_SAMPLER", None)
    else:
        env["VLLM_USE_FLASHINFER_SAMPLER"] = env_override

    result = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            "config/sample.yaml",
            "--bucket",
            "gs://dummy-bucket/results",
            "--instance-name",
            "test-instance",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    logged = gcloud_log.read_text()
    assert f"VLLM_USE_FLASHINFER_SAMPLER={expected_value}" in logged

