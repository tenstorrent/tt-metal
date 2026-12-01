"""pytest -p bu_swap_plugin: install the perf_experiments/big_units descriptor copy as the op's descriptor."""
import importlib.util
import sys
from pathlib import Path

_NAME = "ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor"
_root = Path(__file__).resolve().parents[7]
_path = _root / "ttnn/ttnn/operations/gen_conv2d/perf_experiments/big_units/gen_conv2d_program_descriptor.py"


def pytest_configure(config):
    import ttnn.operations.gen_conv2d.gen_conv2d  # noqa: F401

    spec = importlib.util.spec_from_file_location(_NAME, _path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_NAME] = mod
    spec.loader.exec_module(mod)
    print(f"bu_swap_plugin: {_NAME} -> {_path}")
