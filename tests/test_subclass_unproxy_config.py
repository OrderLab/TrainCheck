"""Regression tests for observe_then_unproxy propagation in subclass mode."""

import ast
import copy
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import traincheck.instrumentor.proxy_wrapper.proxy_config as proxy_config
from traincheck.instrumentor.source_file import instrument_file

ROOT = Path(__file__).resolve().parent.parent

PROBE_SCRIPT = """import json
import os
import sys

import torch


def main() -> None:
    import traincheck.instrumentor.proxy_wrapper.proxy_config as proxy_config
    import traincheck.instrumentor.proxy_wrapper.proxy_observer as proxy_observer

    unproxy_calls = 0
    original_unproxy_func = proxy_observer.unproxy_func

    def counting_unproxy_func(*args, **kwargs):
        nonlocal unproxy_calls
        unproxy_calls += 1
        return original_unproxy_func(*args, **kwargs)

    proxy_observer.unproxy_func = counting_unproxy_func

    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    inputs = torch.randn(4, 4)
    targets = torch.randn(4, 2)

    for _ in range(2):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()

    has_momentum = all(
        (optimizer.state.get(parameter) or {}).get("momentum_buffer") is not None
        for parameter in model.parameters()
    )
    traincheck_mod = sys.modules.get("traincheck")
    report = {
        "observe_then_unproxy": proxy_config.auto_observer_config[
            "observe_then_unproxy"
        ],
        "unproxy_func_calls": unproxy_calls,
        "has_momentum": has_momentum,
        "traincheck_file": None if traincheck_mod is None else traincheck_mod.__file__,
    }
    with open(os.environ["TRAINCHECK_UNPROXY_PROBE_OUT"], "w", encoding="utf-8") as f:
        json.dump(report, f)


if __name__ == "__main__":
    main()
"""


def _extract_auto_observer_config(source: str) -> dict[str, object]:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or len(node.args) != 1:
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "update"
            and isinstance(func.value, ast.Name)
            and func.value.id == "auto_observer_config"
        ):
            value = ast.literal_eval(node.args[0])
            assert isinstance(value, dict)
            return value
    raise AssertionError("auto_observer_config.update call not found in generated code")


class SubclassUnproxyConfigTests(unittest.TestCase):
    def test_instrument_file_serializes_auto_observer_config_without_mutating_caller(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            script = directory / "train.py"
            script.write_text(
                "import torch\n"
                "model = torch.nn.Linear(2, 1)\n"
                "optimizer = torch.optim.SGD(model.parameters(), lr=0.1)\n",
                encoding="utf-8",
            )
            caller_auto = copy.deepcopy(proxy_config.auto_observer_config)
            self.assertIs(caller_auto["observe_then_unproxy"], True)
            self.assertIs(
                proxy_config.auto_observer_config["observe_then_unproxy"], True
            )

            previous_disable = logging.root.manager.disable
            logging.disable(logging.NOTSET)
            self.addCleanup(logging.disable, previous_disable)
            posix_output_dir = directory.as_posix()
            posix_log_dir = (directory / "proxy_log.json").as_posix()

            with self.assertLogs(
                "traincheck.instrumentor.source_file", level="DEBUG"
            ) as logs:
                subclass_source = instrument_file(
                    path=str(script),
                    modules_to_instr=["torch.nn", "torch.optim"],
                    scan_proxy_in_args=True,
                    use_full_instr=False,
                    funcs_to_instr=None,
                    models_to_track=["model"],
                    model_tracker_style="subclass",
                    adjusted_proxy_config=[
                        caller_auto,
                        {"proxy_log_dir": posix_log_dir},
                        {},
                    ],
                    API_dump_stack_trace=False,
                    output_dir=posix_output_dir,
                    instr_descriptors=False,
                    no_auto_var_instr=False,
                    use_torch_compile=False,
                )

            self.assertTrue(
                any(
                    "overriding observe_then_unproxy to False" in message
                    for message in logs.output
                ),
                logs.output,
            )
            self.assertIs(caller_auto["observe_then_unproxy"], True)
            self.assertIs(
                proxy_config.auto_observer_config["observe_then_unproxy"], True
            )
            self.assertIs(
                _extract_auto_observer_config(subclass_source)["observe_then_unproxy"],
                False,
            )

            proxy_source = instrument_file(
                path=str(script),
                modules_to_instr=["torch.nn", "torch.optim"],
                scan_proxy_in_args=True,
                use_full_instr=False,
                funcs_to_instr=None,
                models_to_track=["model"],
                model_tracker_style="proxy",
                adjusted_proxy_config=[
                    copy.deepcopy(proxy_config.auto_observer_config),
                    {"proxy_log_dir": posix_log_dir},
                    {},
                ],
                API_dump_stack_trace=False,
                output_dir=posix_output_dir,
                instr_descriptors=False,
                no_auto_var_instr=False,
                use_torch_compile=False,
            )
            self.assertIs(
                _extract_auto_observer_config(proxy_source)["observe_then_unproxy"],
                True,
            )

    def test_collector_subprocess_honors_observe_then_unproxy_by_style(self) -> None:
        pattern = re.compile(r'"dump_loc":\s*"torch\.optim\.sgd\.sgd"')
        for style, expected_unproxy in (("subclass", False), ("proxy", True)):
            with self.subTest(style=style), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                script = directory / "probe.py"
                script.write_text(PROBE_SCRIPT, encoding="utf-8")
                report_path = directory / "report.json"
                trace_dir = directory / "trace"
                env = {
                    **os.environ,
                    "PYTHONPATH": str(ROOT),
                    "TRAINCHECK_UNPROXY_PROBE_OUT": str(report_path),
                }
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "traincheck.collect_trace",
                        "--pyscript",
                        str(script),
                        "--output-dir",
                        str(trace_dir),
                        "--models-to-track",
                        "model",
                        "--model-tracker-style",
                        style,
                        "--modules-to-instr",
                        "torch.nn",
                        "torch.optim",
                        "--debug-mode",
                    ],
                    cwd=directory,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=600,
                    check=False,
                )
                output = result.stdout + result.stderr
                program_output = trace_dir / "program_output.txt"
                if program_output.exists():
                    output += program_output.read_text(
                        encoding="utf-8", errors="replace"
                    )
                self.assertEqual(result.returncode, 0, output[-4000:])
                self.assertTrue(report_path.exists(), output[-4000:])

                report = json.loads(report_path.read_text(encoding="utf-8"))
                traincheck_file = report["traincheck_file"]
                assert isinstance(traincheck_file, str)
                self.assertTrue(
                    Path(traincheck_file).resolve().is_relative_to(ROOT),
                    f"{traincheck_file} is not in {ROOT}; install this checkout",
                )
                sgd_count = sum(
                    len(
                        pattern.findall(p.read_text(encoding="utf-8", errors="replace"))
                    )
                    for p in trace_dir.iterdir()
                    if p.suffix in (".json", ".log")
                )
                self.assertGreater(sgd_count, 0)
                self.assertIs(report["observe_then_unproxy"], expected_unproxy)
                self.assertTrue(report["has_momentum"])

                if style == "subclass":
                    self.assertIn("overriding observe_then_unproxy to False", output)
                    self.assertEqual(report["unproxy_func_calls"], 0)
                else:
                    self.assertNotIn("overriding observe_then_unproxy to False", output)
                    self.assertGreater(report["unproxy_func_calls"], 0)


if __name__ == "__main__":
    unittest.main()
