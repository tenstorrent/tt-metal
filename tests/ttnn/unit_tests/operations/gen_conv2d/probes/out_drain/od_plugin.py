"""pytest plugin: install the perf_experiments/out_drain descriptor copy as the op's descriptor (OD_VARIANT picks
the drain variant), so the op's own unit tests run against it."""
import importlib.util
import sys
from pathlib import Path


def pytest_configure(config):
    import ttnn  # noqa: F401
    import ttnn.operations.gen_conv2d.gen_conv2d  # noqa: F401

    name = "ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor"
    path = Path(__file__).resolve().parents[7] / (
        "ttnn/ttnn/operations/gen_conv2d/perf_experiments/out_drain/gen_conv2d_program_descriptor.py"
    )
    spec = importlib.util.spec_from_file_location(name + "_od", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name + "_od"] = mod
    spec.loader.exec_module(mod)
    sys.modules[name] = mod


def pytest_report_header(config):
    import os

    return (
        f"od_plugin: out_drain descriptor, OD_VARIANT={os.environ.get('OD_VARIANT')} OD_NOC={os.environ.get('OD_NOC')}"
    )
