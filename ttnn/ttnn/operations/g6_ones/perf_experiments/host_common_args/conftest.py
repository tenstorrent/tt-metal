# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""host_common_args experiment: route g6_ones through a variant descriptor (never edits the op).

HCA_VARIANT=baseline       the op's own descriptor (no patch)
HCA_VARIANT=derive         (default) dst_addr common arg, no per-core args, in-kernel work split
HCA_VARIANT=common_dst     dst_addr common arg, per-core vectors kept (5 words)
HCA_VARIANT=apply          apply/ (the clean files host_common_args.patch yields)
Applies to every test file in this directory (golden re-run, benches).
"""
import importlib
import os

import pytest

VARIANT = os.environ.get("HCA_VARIANT", "derive")

_op_mod = importlib.import_module("ttnn.operations.g6_ones.g6_ones")
_hca = importlib.import_module("ttnn.operations.g6_ones.perf_experiments.host_common_args.hca_program_descriptor")

if VARIANT == "apply":
    # The apply-ready files (apply/) that host_common_args.patch produces in the op.
    _apply = importlib.import_module(
        "ttnn.operations.g6_ones.perf_experiments.host_common_args.apply.g6_ones_program_descriptor"
    )
    _op_mod.get_program_descriptor = _apply.get_program_descriptor
elif VARIANT != "baseline" and not os.environ.get("HCA_NO_GLOBAL_PATCH"):
    assert VARIANT in ("derive", "common_dst"), VARIANT
    _hca.MODE = VARIANT
    _op_mod.get_program_descriptor = _hca.get_program_descriptor
print(f"\nHCA_VARIANT={VARIANT}", flush=True)


def pytest_configure(config):
    config.addinivalue_line("markers", "numerics: numerical-stability regression tests")


def pytest_collection_modifyitems(items):
    for item in items:
        item.add_marker(pytest.mark.use_module_device)
