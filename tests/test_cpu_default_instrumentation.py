"""Regression tests for default CPU instrumentation on CUDA PyTorch builds."""

import logging
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class DefaultCpuInstrumentationTests(unittest.TestCase):
    def test_instrumentor_skips_lazy_cuda_instances_without_getattr(self) -> None:
        from traincheck.instrumentor import tracer

        class LazyDriverBomb:
            def __getattr__(self, name: str) -> object:
                raise RuntimeError("Found no NVIDIA driver on your system")

            def __repr__(self) -> str:
                raise RuntimeError("Found no NVIDIA driver on your system")

        fake_mod = types.ModuleType("fake_cuda_mod")
        setattr(fake_mod, "cufft_plan_cache", LazyDriverBomb())

        def sample_fn(x: int) -> int:
            return x + 1

        sample_fn.__module__ = "fake_cuda_mod"
        sample_fn.__qualname__ = "sample_fn"
        setattr(fake_mod, "sample_fn", sample_fn)

        isolated_logger = logging.getLogger("test_cpu_default_instrumentation")
        isolated_logger.handlers.clear()
        isolated_logger.addHandler(logging.NullHandler())
        isolated_logger.propagate = False

        with (
            patch.object(
                tracer,
                "get_instrumentation_logger_for_process",
                return_value=isolated_logger,
            ),
            patch.object(tracer, "modules_or_cls_id_instrumented", set()),
            patch.object(
                tracer,
                "METRIC_INSTRUMENTED_FUNC_LIST",
                {"dump": [], "no_dump": []},
            ),
        ):
            count = tracer.Instrumentor(
                fake_mod,
                scan_proxy_in_args=False,
                use_full_instr=False,
            ).instrument()
            self.assertGreater(count, 0)
            self.assertTrue(tracer.is_API_instrumented(fake_mod.sample_fn))
            with tracer.suppress_tracing():
                self.assertEqual(fake_mod.sample_fn(2), 3)

    def test_default_torch_instrumentation_does_not_call_cuda_lazy_init(self) -> None:
        code = """
import os
import tempfile
import torch

calls = []
def fail_lazy_init():
    calls.append("called")
    raise RuntimeError("Found no NVIDIA driver on your system")

torch.cuda._lazy_init = fail_lazy_init

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
    os.environ["TRAINCHECK_OUTPUT_DIR"] = tmp_dir
    from traincheck.instrumentor.tracer import Instrumentor
    count = Instrumentor(torch, scan_proxy_in_args=False, use_full_instr=False).instrument()

assert count > 0, f"expected instrumented functions, got {count}"
assert not calls, f"torch.cuda._lazy_init was called {len(calls)} times"
assert not torch.cuda.is_initialized(), "CUDA should remain uninitialized"
"""
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": str(ROOT)}
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_collect_trace_default_instrumentation_cpu_training(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            script = tmp_path / "cpu_train.py"
            report = tmp_path / "status.txt"
            script.write_text(
                f"""import pathlib
import torch

model = torch.nn.Linear(4, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(2):
    optimizer.zero_grad()
    loss = model(torch.ones(2, 4)).sum()
    loss.backward()
    optimizer.step()

pathlib.Path({str(report)!r}).write_text(
    "initialized=" + str(torch.cuda.is_initialized()),
    encoding="utf-8",
)
""",
                encoding="utf-8",
            )
            out_dir = tmp_path / "trace"
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "-1",
                "PYTHONPATH": str(ROOT),
            }
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "traincheck.collect_trace",
                    "--pyscript",
                    str(script),
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=tmp_path,
                env=env,
                text=True,
                capture_output=True,
                timeout=180,
                check=False,
            )
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, output[-4000:])
            self.assertTrue(report.exists(), output[-4000:])
            self.assertEqual(report.read_text(encoding="utf-8"), "initialized=False")
            trace_files = list(out_dir.glob("trace_API_*"))
            self.assertTrue(trace_files, f"no trace_API_* files in {out_dir}")
            self.assertTrue(any(f.stat().st_size > 0 for f in trace_files))

    def test_hash_module_import_does_not_compile_cuda_kernel_eagerly(self) -> None:
        code = """
import torch
from numba import cuda

def fail_lazy_init():
    raise AssertionError("_lazy_init should not be called on import")

def fail_jit(*args, **kwargs):
    raise AssertionError("cuda.jit should not run on import")

torch.cuda.is_available = lambda: True
torch.cuda._lazy_init = fail_lazy_init
cuda.jit = fail_jit

from traincheck.instrumentor.proxy_wrapper import hash as hash_mod

cpu_value = torch.tensor([1, 2, 3], dtype=torch.int64)
assert isinstance(hash_mod.tensor_hash(cpu_value, with_cuda=False), int)
"""
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
