# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One-chip check of DSV41_HOSTLOOP_PREFEED's device program (tt/hostloop.prefeed_copy, draft_kernels/prefeed.cpp) against its torch
reference (tt/hostloop.prefeed_ref): random ctrl blocks / drafter packs / params at the served shapes (U = 1 / 2 / 4 / 8 / 16 users per
mesh row, n = 4 / 6, the pack of a full or a bucket runner, cut and zero draft counts), the ctrl read back must equal the reference byte for
byte, rows the program does not touch included; then the enqueue time of one call (program cache hit) and the device time of 100 calls.

    pytest models/demos/blackhole/deepseek_v41_flash/tests/test_hostloop_prefeed_one_chip.py   (mesh_device (1, 1))
"""

import random
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import hostloop as HLP

PARAMS = [pytest.param({"l1_small_size": 16384}, id="t")]


def _up(md, t):
    return ttnn.from_torch(
        t, device=md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]) if hasattr(ttnn, "get_device_tensors") else ttnn.to_torch(t)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_prefeed_copy_one_chip(mesh_device):
    md = mesh_device
    rng = random.Random(7)
    g = torch.Generator().manual_seed(7)
    cases = 0
    for U_dst in (1, 2, 4, 8, 16):
        for n in (4, 6):
            for U_src in sorted({U_dst, 16}):
                for conf in (True, False):
                    ctrl_h = torch.randint(
                        -(1 << 31), (1 << 31) - 1, (U_dst * n + 2, 32), generator=g, dtype=torch.int64
                    ).to(torch.int32)
                    pack_h = torch.randint(0, 129280, (1, (10 if conf else 5) * U_src), generator=g, dtype=torch.int32)
                    users = rng.sample(range(U_dst), rng.randrange(0, U_dst + 1))
                    src = [rng.randrange(U_src) for _ in users]
                    m = [rng.choice([0, 1, 2, n - 1, n - 1, 5]) for _ in users]
                    params_h = HLP.prefeed_params(src, users, m, U_src, U_dst)
                    ref = HLP.prefeed_ref(ctrl_h, pack_h, params_h, n, U_src)
                    ctrl, pack, params = _up(md, ctrl_h), _up(md, pack_h), _up(md, params_h)
                    assert HLP.prefeed_ok(ctrl, pack, params, U_dst, n, U_src)
                    HLP.prefeed_copy(ctrl, pack, params, U_dst, n, U_src)
                    got = _host(ctrl).reshape(ref.shape).to(torch.int32)
                    assert torch.equal(got, ref), (U_dst, n, U_src, conf)
                    cases += 1
    # timing at the served B=16 shape (U = 4, n = 6), program cache hit
    ctrl_h = torch.zeros(24, 32, dtype=torch.int32)
    pack_h = torch.randint(0, 129280, (1, 40), generator=g, dtype=torch.int32)
    params_h = HLP.prefeed_params(range(4), range(4), [5, 5, 5, 5], 4, 4)
    ctrl, pack, params = _up(md, ctrl_h), _up(md, pack_h), _up(md, params_h)
    HLP.prefeed_copy(ctrl, pack, params, 4, 6, 4)
    ttnn.synchronize_device(md)
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        HLP.prefeed_copy(ctrl, pack, params, 4, 6, 4)
        ts.append(time.perf_counter() - t0)
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    for _ in range(100):
        HLP.prefeed_copy(ctrl, pack, params, 4, 6, 4)
    ttnn.synchronize_device(md)
    dev = (time.perf_counter() - t0) / 100
    ts.sort()
    print(
        f"PREFEED_ONE_CHIP cases {cases} byte-exact; enqueue p50 {1e3 * ts[len(ts) // 2]:.3f} ms; back-to-back {1e3 * dev:.3f} ms per call"
    )
