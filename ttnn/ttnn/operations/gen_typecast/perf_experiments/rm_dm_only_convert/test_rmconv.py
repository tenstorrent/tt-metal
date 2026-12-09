# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""RC_ITEMS="case|variant;..." -- each item: bit-exact check on launch 1 (vs the CURRENT op's output on the same input;
case ALL additionally vs the LUT over all 65536 bf16 patterns), then 11 more launches (profiled).
case = F322 | F317 | ALL | SHAPE (e.g. 1x512x512x3); variant = op | stock | rmconv variant (see rmconv.py).
Env RC_RPB / RC_NBUF override the block knobs."""
import os
import sys

import numpy as np
import importlib as _importlib_t

torch = _importlib_t.import_module("torch")  # experiment bench, not ttnn package code
import ttnn

sys.path.insert(0, os.path.dirname(__file__))
from rmconv import LUT_FILE, rmconv  # noqa: E402
from ttnn.operations.gen_typecast import gen_typecast  # noqa: E402

LAUNCHES = int(os.environ.get("RC_LAUNCHES", "12"))
NAMED = {"F322": (1, 2048, 2048, 3), "F317": (1, 1024, 1024, 3), "ALL": (1, 21846, 3)}


def _make(device, case):
    shape = NAMED.get(case) or tuple(int(s) for s in case.split("x"))
    n = int(np.prod(shape))
    torch.manual_seed(7)
    if case == "ALL":
        x = torch.zeros(n, dtype=torch.int16)
        x[:65536] = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        x = x.view(torch.bfloat16)
    else:
        # golden-style data (helpers.py bf16->u8: rand*255) mixed with 1/8 random full bit patterns
        x = (torch.rand(n) * 255).to(torch.bfloat16)
        r = torch.randint(0, 65536, (n,), dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        sel = torch.rand(n) < 0.125
        x = torch.where(sel, r, x)
    x = x.reshape(shape)
    t = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return x, t


def _run(t, variant):
    if variant == "op":
        return gen_typecast(t, ttnn.uint8)
    if variant == "stock":
        return ttnn.typecast(t, ttnn.uint8)
    rpb = int(os.environ["RC_RPB"]) if os.environ.get("RC_RPB") else None
    nbuf = int(os.environ["RC_NBUF"]) if os.environ.get("RC_NBUF") else None
    return rmconv(t, ttnn.uint8, variant, rpb, nbuf)


def test_items(device):
    items = [i.split("|") for i in os.environ["RC_ITEMS"].split(";") if i]
    order = open(os.environ.get("RC_ORDER", "/tmp/rc_order.txt"), "w")
    lut = torch.from_numpy(np.fromfile(LUT_FILE, dtype=np.uint8).copy())
    made = {}
    for case, variant in items:
        if case not in made:
            x, t = _make(device, case)
            ref_t = gen_typecast(t, ttnn.uint8)
            ref = ttnn.to_torch(ref_t).to(torch.uint8).reshape(-1)
            ttnn.deallocate(ref_t)
            if case == "ALL":
                assert torch.equal(ref[:65536], lut), "current op differs from LUT file"
            made = {case: (x, t, ref)}  # keep one case resident
            order.write(f"REF {case}\n")
        x, t, ref = made[case]
        first = _run(t, variant)
        got = ttnn.to_torch(first).to(torch.uint8).reshape(-1)
        ok = torch.equal(got, ref)
        nbad = int((got != ref).sum())
        print(f"RC_CHECK {case} {variant} exact={ok} mismatches={nbad}", flush=True)
        if variant.endswith(":nop") or variant.endswith(":spin") or os.environ.get("RC_CONV_ONLY"):
            ok = True  # ablation: no conversion, output intentionally wrong
        if os.environ.get("RC_SOFT"):
            ok = True
        assert ok, f"{case} {variant} not bit-exact vs current op ({nbad} mismatches)"
        for i in range(LAUNCHES - 1):
            r = _run(t, variant)
            if i == LAUNCHES - 2 and not (
                variant.endswith(":nop") or variant.endswith(":spin") or os.environ.get("RC_CONV_ONLY")
            ):
                last = ttnn.to_torch(r).to(torch.uint8).reshape(-1)
                assert torch.equal(last, ref), f"{case} {variant}: last launch not bit-exact"
                print(f"RC_CHECK_LAST {case} {variant} exact=True", flush=True)
            ttnn.deallocate(r)
        ttnn.synchronize_device(device)
        ttnn.deallocate(first)
        order.write(f"{case} {variant}\n")
        order.flush()
    order.close()
