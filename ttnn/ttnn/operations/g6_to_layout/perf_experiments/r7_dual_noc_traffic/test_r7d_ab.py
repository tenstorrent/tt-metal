# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""r7_dual_noc_traffic A/B: R7 (same_bank_slot_writes) variants that spread a core's DRAM traffic over
both NoCs, against the op itself, in one process.

    D=ttnn/ttnn/operations/g6_to_layout/perf_experiments/r7_dual_noc_traffic
    R7_SHAPES=308 R7_VARIANTS=op,base,w1 TRACY_NO_WEB_SERVER=1 \
      scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_r7d_ab.py --rootdir $D
    python3 $D/ab_median.py <ops csv> <log>

Each variant: R7_LAUNCHES launches (default 4; the first is dropped by ab_median.py), the result of
launch 1 compared bit for bit with the input. Variant "op" is the real op; the others run this dir's
program descriptor copy (r7d_program_descriptor.py) and kernels (kernels/), with:
  base   no change (dedicated NoCs)               w1/w2  writes split by run parity / block parity
  dyn    DM_DYNAMIC_NOC, writer copies on trid 15  r1/r2  + reads split by tile parity / block parity
  r1w1, r2w1, r1w2 ...: both (dynamic)            dynw1  dynamic, writes split only
  r4 / w4: every fourth tile / run on the other NoC
  x<...>: dedicated NoCs, the reader's other-NoC reads on that NoC's cmd buf 2 (R7_RAW_OTHER_NOC), writer
          copies on trid 15; xbase = dedicated + copy trid only
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

from ttnn.operations.g6_to_layout import g6_to_layout, select_plan

HERE = Path(__file__).resolve().parent
op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
REAL = (op_mod.G6ToLayoutProgram, op_mod.compute_plan)


def _load_pd():
    spec = importlib.util.spec_from_file_location("g6_r7d_pd", HERE / "r7d_program_descriptor.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["g6_r7d_pd"] = module
    spec.loader.exec_module(module)
    return module


PD = _load_pd()

SHAPES = {
    "308": (1, 2048, 2048, 3),
    "286": (1, 1024, 1024, 3),
}
for extra in os.environ.get("R7_EXTRA_SHAPES", "").split(";"):
    if extra.strip():
        name, dims = extra.split("=")
        SHAPES[name] = tuple(int(d) for d in dims.split("x"))


def _variant(name):
    """(dynamic, defines) of a variant name; None for the real op."""
    if name == "op":
        return None
    if name == "base":
        return False, []
    raw = name.startswith("x")
    rest = name.replace("dyn", "").lstrip("x")
    dynamic = name.startswith("dyn") or ("r" in rest and not raw)
    defines = [("R7_RAW_OTHER_NOC", "1"), ("R7_COPY_TRID", "15")] if raw else []
    for key, macro in (("r", "R7_READ_SPLIT"), ("w", "R7_WRITE_SPLIT")):
        i = rest.find(key)
        if i >= 0:
            defines.append((macro, rest[i + 1]))
    if dynamic:
        defines.append(("R7_COPY_TRID", "15"))
    if name == "xbase":
        defines = [("R7_COPY_TRID", "15")]
    return dynamic, defines


@pytest.fixture(scope="module")
def device():
    dev = ttnn.open_device(device_id=0)
    yield dev
    ttnn.close_device(dev)


def _use(name):
    v = _variant(name)
    if v is None:
        op_mod.G6ToLayoutProgram, op_mod.compute_plan = REAL
    else:
        PD.R7_DYNAMIC_NOC, PD.R7_DEFINES = v
        op_mod.G6ToLayoutProgram, op_mod.compute_plan = PD.G6ToLayoutProgram, PD.compute_plan
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


@pytest.mark.parametrize("shape_id", [s for s in os.environ.get("R7_SHAPES", "308").split(",")])
def test_ab(device, shape_id):
    shape = SHAPES[shape_id]
    launches = int(os.environ.get("R7_LAUNCHES", "4"))
    names = os.environ.get("R7_VARIANTS", "op,base").split(",")
    gen = torch.Generator().manual_seed(sum(shape))
    bits = torch.randint(-0x8000, 0x8000, shape, generator=gen, dtype=torch.int32).to(torch.int16)
    x = bits.view(torch.bfloat16)
    tt_x = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    regime = select_plan(tt_x, ttnn.ROW_MAJOR_LAYOUT)["regime"]
    print(f"\nR7_SHAPE {shape_id} {shape} regime={regime}", flush=True)
    failures = []
    for name in names:
        _use(name)
        device.disable_and_clear_program_cache()
        device.enable_program_cache()
        print(f"AB_VARIANT {shape_id} {name} {_variant(name)}", flush=True)
        for k in range(launches):
            out = g6_to_layout(tt_x, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.synchronize_device(device)
            if k == 0:
                got = ttnn.to_torch(out).reshape(shape).view(torch.int16)
                bad = int((got != bits).sum())
                print(f"AB_CHECK {shape_id} {name} mismatches={bad}", flush=True)
                if bad:
                    failures.append((name, bad))
            ttnn.deallocate(out)
        if os.environ.get("R7_READ_PROFILER") == "1":
            ttnn.ReadDeviceProfiler(device)
    _use("op")
    assert not failures, failures
