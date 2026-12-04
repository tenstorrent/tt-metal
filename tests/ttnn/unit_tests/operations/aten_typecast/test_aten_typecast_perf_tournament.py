# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf tournament driver for aten_typecast (run under scripts/run_safe_pytest.sh --profile).

One op call per case, on exactly the golden suite's inputs (eval/golden_tests/aten_typecast/helpers.make_input):
every golden LOOSE_CASES cell of more than 32 tiles, plus the two prefill directions the golden suite does not pin
(test_perf_tournament), and the guard cells outside the golden list (test_perf_guard). Breakdown / A/B tooling:
ttnn/ttnn/operations/aten_typecast/perf_experiments/_coordinator/ (zones.py, compare.py, ab.py).
A cell's size is the tile count of x (last two dims rounded up to whole tiles). Correctness is asserted (exact) but the
--profile wrapper masks the exit code, so correctness is gated by the plain golden run.

Case ids are `<idx>-<shape>-<src>-<dst>`; select by node id, never by a spaced -k (the --profile wrapper re-splits it).
"""

import math
import os

import pytest

import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as pd
from eval.golden_tests.aten_typecast.feature_spec import LOOSE_CASES
from eval.golden_tests.aten_typecast.helpers import run_aten_typecast


@pytest.fixture(autouse=True)
def _ablate(monkeypatch):
    """Opt-in payload ablation: ATEN_TYPECAST_ABLATE="reads+writes+sfpu+compute" (any subset) -> pd.ABLATE. Ablated
    outputs are wrong by design, so run with --run-all and read only the device times."""
    monkeypatch.setattr(pd, "ABLATE", os.environ.get("ATEN_TYPECAST_ABLATE", ""))


def _tiles(shape):
    shape = list(shape)
    w = shape[-1] if len(shape) >= 1 else 1
    h = shape[-2] if len(shape) >= 2 else 1
    batch = math.prod(shape[:-2]) if len(shape) > 2 else 1
    return batch * math.ceil(h / 32) * math.ceil(w / 32)


_EXTRA = [
    ((1, 128, 3072), "float32", "bfloat16"),
    ((1, 128, 1024), "bfloat16", "float32"),
]
CASES = [(tuple(c["inputs"][0]), c["src"], c["dst"]) for c in LOOSE_CASES] + _EXTRA
CASES = [c for c in CASES if _tiles(c[0]) > 32]


@pytest.mark.parametrize(
    "shape,src,dst",
    CASES,
    ids=[f"{i:02d}-{'x'.join(map(str, s))}-{a}-{b}" for i, (s, a, b) in enumerate(CASES)],
)
def test_perf_tournament(device, shape, src, dst):
    import ttnn

    run_aten_typecast((shape,), src=src, dst=dst, layout=ttnn.TILE_LAYOUT, device=device)


# Guard cells outside the golden list: the trunc_wrap* chains, multi-block cores (4096 tiles, DRAM-column ranges),
# L1-interleaved output, and a non-aligned float8 cell.
GUARD = [
    ((2, 3, 64, 512), "float32", "int8", None),
    ((2, 3, 64, 512), "bfloat16", "uint8", None),
    ((1, 1, 2048, 2048), "float32", "bfloat16", None),
    ((1, 1, 2048, 2048), "bfloat16", "int32", None),
    ((1, 1, 2048, 2048), "float32", "float8_e4m3fn", None),
    ((1, 1, 2048, 2048), "int32", "bfloat16", None),
    ((1, 1, 2048, 2048), "bfloat16", "float32", None),
    ((1, 128, 3072), "float32", "bfloat16", "l1"),
    ((1, 128, 3072), "bfloat16", "float8_e4m3fn", "l1"),
    ((3, 50, 200), "bfloat16", "float8_e4m3fn", None),
]


@pytest.mark.parametrize(
    "shape,src,dst,out",
    GUARD,
    ids=[f"g{i:02d}-{'x'.join(map(str, s))}-{a}-{b}{'-' + o if o else ''}" for i, (s, a, b, o) in enumerate(GUARD)],
)
def test_perf_guard(device, shape, src, dst, out):
    import torch
    import ttnn
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )
    from ttnn.operations.aten_typecast import aten_typecast

    x = make_input(shape, src, dst, seed=0)
    expected = pytorch_aten_typecast(x, dst)
    tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
    out_tensor = aten_typecast(tx, src=src, dst=dst, memory_config=ttnn.L1_MEMORY_CONFIG if out == "l1" else None)
    check_exact(out_tensor, expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT)
