"""Run TrainCheck's CUDA correctness smoke tests on one Modal L4."""

import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/traincheck-ci"

with (ROOT / "pyproject.toml").open("rb") as config:
    dependencies: list[str] = tomllib.load(config)["project"]["dependencies"]

image = (
    # Numba compiles CUDA kernels at runtime and needs the toolkit's NVVM.
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(*dependencies, "numba==0.63.1", "setuptools", "wheel")
    .workdir(REMOTE_ROOT)
    .add_local_dir(ROOT / "traincheck", f"{REMOTE_ROOT}/traincheck")
    .add_local_dir(ROOT / "tests", f"{REMOTE_ROOT}/tests")
)
app = modal.App("traincheck-cuda-ci", image=image)


@app.function(
    gpu="L4",
    cpu=2,
    memory=4096,
    timeout=600,
    scaledown_window=2,
    serialized=True,
    include_source=False,
)
def gpu_tests(
    pr_number: int = 0, head_sha: str = "", suite: str = "cuda-hashing"
) -> None:
    # Ship only the two mounted directories, not the CLI checkout or secrets.
    sys.path.insert(0, REMOTE_ROOT)

    import numba
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("TrainCheck CUDA CI requires a real CUDA device")

    print(
        f"GPU: {torch.cuda.get_device_name(0)}; "
        f"PyTorch: {torch.__version__}; CUDA: {torch.version.cuda}; "
        f"Numba: {numba.__version__}",
        flush=True,
    )
    if pr_number:
        if not re.fullmatch(r"[0-9a-f]{40}", head_sha):
            raise ValueError("PR CUDA testing requires a full, reviewed commit SHA")
        # Fetch and execute contributor code only inside the GPU container.
        # No GitHub or Modal credentials are supplied to this function.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            git = ["git", "-C", str(root)]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run(
                [
                    *git,
                    "fetch",
                    "--no-tags",
                    "--depth=1",
                    "https://github.com/OrderLab/TrainCheck.git",
                    f"refs/pull/{pr_number}/head",
                ],
                check=True,
                timeout=90,
            )
            fetched = subprocess.check_output(
                [*git, "rev-parse", "FETCH_HEAD"], text=True
            ).strip()
            if fetched != head_sha:
                raise RuntimeError(
                    f"PR #{pr_number} moved: expected {head_sha}, got {fetched}"
                )
            print(f"Testing PR #{pr_number} at {head_sha}", flush=True)
            subprocess.run(
                [*git, "-c", "advice.detachedHead=false", "checkout", "--detach", head_sha],
                check=True,
            )
            env = {**os.environ, "PYTHONPATH": str(root)}
            if suite == "sgd-momentum":
                probe = root / "tests/fixtures/sgd_momentum_probe.py"
                source = probe.read_text(encoding="utf-8")
                old = (
                    "    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)\n"
                    "    inputs = torch.randn(8, 4)\n"
                    "    targets = torch.randn(8, 1)"
                )
                new = (
                    '    model = model.to("cuda:0")\n'
                    '    inputs = torch.randn(8, 4, device="cuda:0")\n'
                    '    targets = torch.randn(8, 1, device="cuda:0")\n'
                    "    assert inputs.is_cuda and targets.is_cuda\n"
                    "    assert all(parameter.is_cuda for parameter in model.parameters())\n"
                    "    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)"
                )
                buffer_line = (
                    "        buffers.append(None if buffer is None else hex_values(buffer))"
                )
                if source.count(old) != 1 or source.count(buffer_line) != 1:
                    raise RuntimeError("SGD probe fixture changed; review its CUDA adaptation")
                probe.write_text(
                    source.replace(old, new).replace(
                        buffer_line, "        assert buffer is None or buffer.is_cuda\n" + buffer_line
                    ),
                    encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", "."],
                    cwd=root,
                    env=env,
                    check=True,
                    timeout=90,
                )
                tests = "tests.test_unproxy_list_writeback.CollectedTrainingMatchesPlainTraining"
            else:
                tests = "tests.test_cuda_hashing_contracts"
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys, unittest; "
                    "suite = unittest.defaultTestLoader.loadTestsFromName(sys.argv[1]); "
                    "result = unittest.TextTestRunner(verbosity=2).run(suite); "
                    "sys.exit(not (result.testsRun and result.wasSuccessful() and not result.skipped))",
                    tests,
                ],
                cwd=root,
                env=env,
                check=True,
            )
        return

    # Import only after the CUDA check: the module can skip GPU tests on CPU.
    from tests import test_cuda_hashing_contracts

    loader = unittest.defaultTestLoader
    gpu_suite = loader.loadTestsFromTestCase(
        test_cuda_hashing_contracts.CudaHashValueTests
    )
    if not gpu_suite.countTestCases():
        raise RuntimeError("No CUDA test cases were collected")
    suite = loader.loadTestsFromModule(test_cuda_hashing_contracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise RuntimeError(
            f"CUDA smoke suite did not pass without skips "
            f"({result.testsRun} tests, {len(result.skipped)} skipped)"
        )


@app.local_entrypoint()
def main(pr_number: int = 0, head_sha: str = "", suite: str = "cuda-hashing") -> None:
    if suite not in {"cuda-hashing", "sgd-momentum"}:
        raise ValueError("Unknown CUDA suite")
    if pr_number < 0 or bool(pr_number) != bool(head_sha):
        raise ValueError("Provide both a positive PR number and its reviewed head SHA")
    if head_sha and not re.fullmatch(r"[0-9a-f]{40}", head_sha):
        raise ValueError("Use a full, lowercase Git commit SHA")
    if not pr_number and suite != "cuda-hashing":
        raise ValueError("The SGD momentum suite requires a PR with its probe fixture")
    gpu_tests.remote(pr_number, head_sha, suite)
