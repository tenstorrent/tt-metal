# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone kern G1 on ONE device open (hosts where a second open after a clean process exit fails DRAM training: .32 / .44
need an audited reset before every open). One process, one ttnn.open_device, then in order (KERN_STEPS, default all):
  check  kv_window_modes_regress.main  (REGRESS_MODE=check against a REGRESS_DIR saved on the base build)
  unit   pytest.main on the fork's device tests (new KV_WINDOW_FP8 + the existing ROW_BFP4 / KV_WINDOW; H 32 deselected),
         --noconftest with a plugin whose `device` fixture is this process's device and whose `expect_error` is the repo's
  ps     kv_window_fp8_pshapes.main  (P shapes, vs ROW_BFP4, latency)
Prints KERN_G1_STEP <step> rc <rc> per step and KERN_G1_RESULT; exit 1 if any step failed. The device closes once."""

from __future__ import annotations

import contextlib
import re
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import ttnn

HERE = Path(__file__).resolve().parent
# (test_sparse_sdpa_high_precision.py is left out: its kernels' paths are untouched by KV_WINDOW_FP8, FP8-without-window
# bit-identity is kv_window_modes_regress's, and most of its cases are H = 32, which the image's SFPI 7.93.0 cannot compile:
# docs/sfpi_ice, [M .32 g1_base 05:28Z: the base build's H 32 ROW_BFP4 compute kernel ICEs in rvtt_synth_renumber])
UNIT = [
    "unit/test_sparse_sdpa_kv_window_fp8.py",
    "unit/test_sparse_sdpa_row_bfp4.py",
    "unit/test_sparse_sdpa_kv_window_bf16.py",
]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _DevicePlugin:
    """`device` = the runner's open device (session scope, never closed by pytest); `expect_error` as conftest.py's."""

    def __init__(self, device):
        self._device = device

    def pytest_collection_modifyitems(self, config, items):
        """Deselect the H = 32 parametrizations (the image's SFPI 7.93.0 ICEs on the H 32 compute kernel, docs/sfpi_ice);
        P runs H = 64. The H 32 refusal tests stay: they fail in validation, before any kernel build."""
        drop = [it for it in items if getattr(it, "callspec", None) is not None and it.callspec.params.get("H") == 32]
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = [it for it in items if it not in drop]
            print(f"KERN_G1 deselected {len(drop)} H=32 cases (SFPI ICE): {[it.nodeid.split('::')[-1] for it in drop]}")

    @pytest.fixture(scope="session")
    def device(self):
        yield self._device
        ttnn.synchronize_device(self._device)

    @pytest.fixture
    def expect_error(self):
        @contextlib.contextmanager
        def expect_error_(error, message):
            """The block must raise ``error`` with ``message`` (a regex) in its text, as conftest.py's fixture checks."""
            try:
                yield
            except error as e:
                assert re.search(message, str(e)), f"expected {error} matching {message!r}, got: {e}"
                return
            raise AssertionError(f"expected {error} matching {message!r}, nothing was raised")

        return expect_error_


def main():
    steps = os.environ.get("KERN_STEPS", "check unit ps").split()
    print(f"KERN_G1 ttnn {ttnn.__file__} steps {steps}", flush=True)
    device = ttnn.open_device(device_id=int(os.environ.get("KERN_DEVICE", "0")))
    rcs = {}
    try:
        for step in steps:
            try:
                if step == "check":
                    os.environ["REGRESS_MODE"] = "check"
                    rc = _load("kv_window_modes_regress").main(device)
                elif step == "unit":
                    rc = int(
                        pytest.main(
                            [
                                "--noconftest",
                                "-p",
                                "no:cacheprovider",
                                "-o",
                                "addopts=",
                                "--import-mode=importlib",
                                "-s",
                                "-q",
                                "--rootdir",
                                str(HERE),
                            ]
                            + [str(HERE / u) for u in UNIT],
                            plugins=[_DevicePlugin(device)],
                        )
                    )
                elif step == "ps":
                    rc = _load("kv_window_fp8_pshapes").main(device)
                else:
                    raise ValueError(step)
            except Exception as e:  # a step's crash is its failure; the next steps still run on the same open device
                print(f"KERN_G1_STEP {step} EXCEPTION {type(e).__name__}: {e}", flush=True)
                rc = 99
            rcs[step] = rc
            print(f"KERN_G1_STEP {step} rc {rc}", flush=True)
            ttnn.synchronize_device(device)
    finally:
        ttnn.close_device(device)
    print(f"KERN_G1_RESULT {rcs}", flush=True)
    return 1 if any(rcs.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
