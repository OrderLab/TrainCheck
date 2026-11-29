"""Run TrainCheck's CUDA correctness smoke tests on one Modal L4."""

import sys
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
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(*dependencies, "numba==0.63.1")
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
def gpu_tests() -> None:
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
def main() -> None:
    gpu_tests.remote()
