# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: run the op's own test suites with the lenan5 E4m3 element swapped in (kdir_lenan5/: the op's reader /
writer unchanged, compute = kernels/nl_compute.cpp with E4M3_NL_IMPL = 1). Nothing in the op is edited.

The patch is applied after collection (every module object holding the op's descriptor module or its bound
create_program_descriptor is patched), and every descriptor built is asserted to come from kdir_lenan5; the terminal
summary reports how many were built (0 would mean the swap did not take effect).

usage: CHIP=N scripts/run_safe_pytest.sh <op test path> -p ttnn.operations.aten_typecast.perf_experiments.e4m3_nan_lean.kdir_plugin
"""

import sys
from pathlib import Path

_KDIR = Path(__file__).resolve().parent / "kdir_lenan5"
_count = {"programs": 0, "e4m3": 0, "patched": []}


def _patch():
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if name.endswith("aten_typecast_program_descriptor") and hasattr(mod, "KERNEL_DIR"):
            if getattr(mod, "_nl_patched", False):
                continue
            mod.KERNEL_DIR = _KDIR
            orig = mod.create_program_descriptor

            def wrapped(x, out, recipe, _orig=orig, _mod=mod):
                desc = _orig(x, out, recipe)
                _count["programs"] += 1
                if recipe == _mod.RECIPE_E4M3:
                    _count["e4m3"] += 1
                srcs = [str(k.kernel_source) for k in desc.kernels]
                assert all(s.startswith(str(_KDIR)) for s in srcs), srcs
                return desc

            mod.create_program_descriptor = wrapped
            mod._nl_patched = True
            _count["patched"].append(name)
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.endswith("aten_typecast.aten_typecast"):
            continue
        pd = sys.modules.get(name.rsplit(".", 1)[0] + ".aten_typecast_program_descriptor")
        if pd is not None and getattr(pd, "_nl_patched", False):
            if mod.create_program_descriptor is not pd.create_program_descriptor:
                mod.create_program_descriptor = pd.create_program_descriptor
                _count["patched"].append(name)


def pytest_collection_finish(session):
    _patch()


def pytest_runtest_setup(item):
    _patch()  # idempotent; catches a module imported lazily by a test


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(
        f"e4m3_nan_lean kdir_plugin: patched {_count['patched']}; {_count['programs']} programs built from {_KDIR}, "
        f"{_count['e4m3']} of them recipe e4m3"
    )
