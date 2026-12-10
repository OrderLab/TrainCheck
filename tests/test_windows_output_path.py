"""Regression tests for Windows output_dir serialization in generated scripts."""

import ast
import copy
import ntpath
import tempfile
import unittest
import warnings
from pathlib import Path

import traincheck.instrumentor.proxy_wrapper.proxy_config as proxy_config
from traincheck.instrumentor.source_file import instrument_file

WINDOWS_OUTPUT_PATHS = [
    ("escape_triggers", r"C:\Users\alice\new_dir\test_run\trace"),
    ("spaces", r"C:\Program Files\My App\trace output"),
    ("quotes", 'C:\\Users\\o\'reilly\\run "1"\\trace'),
    ("trailing_backslash", "C:\\Users\\alice\\trace\\"),
]


def _extract_env_output_dir(source: str) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Attribute)
            and isinstance(target.value.value, ast.Name)
            and target.value.value.id == "os"
            and target.value.attr == "environ"
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == "TRAINCHECK_OUTPUT_DIR"
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, str)
            return value
    raise AssertionError("TRAINCHECK_OUTPUT_DIR assignment not found in generated code")


def _extract_proxy_basic_config(source: str) -> dict[str, object]:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or len(node.args) != 1:
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "update"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "__dict__"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "proxy_config"
        ):
            value = ast.literal_eval(node.args[0])
            assert isinstance(value, dict)
            return value
    raise AssertionError(
        "proxy_config.__dict__.update call not found in generated code"
    )


class WindowsOutputPathTests(unittest.TestCase):
    def test_instrument_file_round_trips_windows_output_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            script = Path(temporary_directory) / "train.py"
            script.write_text(
                "import torch\n"
                "model = torch.nn.Linear(2, 1)\n"
                "optimizer = torch.optim.SGD(model.parameters(), lr=0.1)\n",
                encoding="utf-8",
            )

            for case_name, output_dir in WINDOWS_OUTPUT_PATHS:
                proxy_log_dir = ntpath.join(output_dir, "proxy_log.json")
                cases = [
                    (None, None, [{}, {}, {}]),
                    (
                        ["model"],
                        "subclass",
                        [
                            copy.deepcopy(proxy_config.auto_observer_config),
                            {"proxy_log_dir": proxy_log_dir},
                            {},
                        ],
                    ),
                ]
                for models_to_track, tracker_style, adjusted_config in cases:
                    with self.subTest(case=case_name, models_to_track=models_to_track):
                        generated = instrument_file(
                            path=str(script),
                            modules_to_instr=["torch.nn", "torch.optim"],
                            scan_proxy_in_args=bool(models_to_track),
                            use_full_instr=False,
                            funcs_to_instr=None,
                            models_to_track=models_to_track,
                            model_tracker_style=tracker_style,
                            adjusted_proxy_config=adjusted_config,
                            API_dump_stack_trace=False,
                            output_dir=output_dir,
                            instr_descriptors=False,
                            no_auto_var_instr=False,
                            use_torch_compile=False,
                        )
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", SyntaxWarning)
                            compile(generated, "<instrumented>", "exec")

                        self.assertEqual(_extract_env_output_dir(generated), output_dir)
                        if models_to_track is not None:
                            updated = _extract_proxy_basic_config(generated)
                            self.assertEqual(updated["proxy_log_dir"], proxy_log_dir)


if __name__ == "__main__":
    unittest.main()
