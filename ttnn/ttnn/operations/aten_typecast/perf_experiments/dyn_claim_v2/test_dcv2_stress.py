# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""dyn_claim_v2 correctness stress: many launches of the dynamic program on an output prefilled with a sentinel, every
launch checked exact against torch. A miscompare is classified per bad tile: "unwritten" (the sentinel survived: no
writer stored the page — e.g. a lost claim) or "garbage" (the page was written with wrong data).

Env: DCV2_STRESS_CELLS (keys of test_dcv2_perf.CELLS), DCV2_STRESS_N launches per cell (default 40),
DCV2_STRESS_VARIANT (test_dcv2_perf variant spec, default dyn), DCV2_TAG.
Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "0")  # before test_dcv2_perf's setdefault: no profiler here

import ttnn
from loguru import logger

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
import dcv2_bench  # noqa: E402
from test_dcv2_perf import CELLS, _parse_variant  # noqa: E402

SENT_I = -1234567
SENT_F = -3.0e38


def test_dcv2_stress(device):
    import torch

    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )
    from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd

    cells = os.environ.get("DCV2_STRESS_CELLS", "i64_f8_2x3x64x512").split(",")
    n = int(os.environ.get("DCV2_STRESS_N", "40"))
    spec = os.environ.get("DCV2_STRESS_VARIANT", "dyn")
    kw = _parse_variant(spec)
    report = []
    for cell in cells:
        shape, src, dst, *_ = CELLS[cell]
        x = make_input(shape, src, dst, seed=0)
        expected = pytorch_aten_typecast(x, dst)
        tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
        holder = HOLDER[dst]
        recipe = op_pd.select_recipe(src, dst)
        bad_launches = []
        for i in range(n):
            if holder == ttnn.int32:
                fill = torch.full(tuple(shape), SENT_I, dtype=torch.int32)
            else:
                fill = torch.full(
                    tuple(shape), SENT_F, dtype=torch.float32 if holder == ttnn.float32 else torch.bfloat16
                )
            out = ttnn.from_torch(
                fill, dtype=holder, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            res = ttnn.generic_op([tx, out], dcv2_bench.create_program_descriptor(tx, out, recipe, **kw))
            got = ttnn.to_torch(res)
            ref = expected.to(got.dtype) if expected.dtype != got.dtype else expected
            # compare bit patterns of the holder (exactness)
            if got.dtype in (torch.float32,):
                g, r = got.view(torch.int32), ref.to(torch.float32).view(torch.int32)
            elif got.dtype == torch.bfloat16:
                g, r = got.view(torch.int16), ref.to(torch.bfloat16).view(torch.int16)
            else:
                g, r = got, ref.to(got.dtype)
            diff = g != r
            if bool(diff.any()):
                # tiles of the (padded) last-two-dims grid
                *lead, H, W = shape
                d = diff.reshape(-1, H, W)
                sent = got.reshape(-1, H, W) == (
                    SENT_I if holder == ttnn.int32 else torch.tensor(SENT_F, dtype=got.dtype)
                )
                tiles = []
                th, tw = -(-H // 32), -(-W // 32)
                for b in range(d.shape[0]):
                    for ty in range(th):
                        for tx_ in range(tw):
                            blk = d[b, ty * 32 : (ty + 1) * 32, tx_ * 32 : (tx_ + 1) * 32]
                            if bool(blk.any()):
                                s = sent[b, ty * 32 : (ty + 1) * 32, tx_ * 32 : (tx_ + 1) * 32]
                                kind = "unwritten" if bool(s[blk].all()) else "garbage"
                                tiles.append((b * th * tw + ty * tw + tx_, kind, int(blk.sum())))
                bad_launches.append(dict(launch=i, tiles=tiles))
                logger.warning(f"{cell} {spec} launch {i}: bad tiles {tiles}")
            ttnn.deallocate(out)
        ttnn.deallocate(tx)
        report.append(dict(cell=cell, variant=spec, launches=n, bad=bad_launches))
        logger.info(f"{cell} {spec}: {len(bad_launches)} / {n} launches inexact")
    tag = os.environ.get("DCV2_TAG", "stress")
    (_HERE / "results" / f"stress_{tag}.json").write_text(json.dumps(report, indent=1))
    lines = [
        f"{r['cell']} {r['variant']}: {len(r['bad'])}/{r['launches']} inexact {[b['tiles'] for b in r['bad']]}"
        for r in report
    ]
    print("\n" + "\n".join(lines))
    assert all(not r["bad"] for r in report), "\n".join(lines)
