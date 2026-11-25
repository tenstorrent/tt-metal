# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CDF tail-landing test of the in-trace sampler (Hy4 strays2 port, DSV41_SAMP_EXACT).

The inverse-CDF draw builds its prefix sums with fp32 triangular matmuls, which keep only ~11-12 mantissa bits on device: the CDF is off by up to ~3e-4 absolute (of a total of ~1..3), so a draw that falls
within that distance of a heavy token's right edge is assigned to a near-zero-probability token behind it in vocabulary order. DSV41_SAMP_EXACT=1 uses ttnn.cumsum instead.

Test: synthetic logits rows with heavy tokens planted at random vocabulary positions (the tokens right behind them have p ~ 1e-11). For every heavy token h the draw is u * total = CDF_incl[h] - delta (exact fp64), so the exact answer
is h; delta sweeps 2e-5 .. 1e-3 (absolute, in units of the unnormalised exp weights). We count device draws != h ("tail landings"). With DSV41_SAMP_EXACT=1 the count must be 0; with the flag off it is only reported
(expected > 0). Run on a 1x8 slot (rows = 1, B = T users):  DSV41_SAMP_EXACT=0|1 pytest tests/test_samp_exact_device.py -s
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import device_sampler as DS
from models.demos.blackhole.deepseek_v41_flash.tt.device_sampler import VOCAB, DSV41DeviceSampler
from models.demos.gpt_oss.config import mesh_4x8
from models.demos.gpt_oss.tt.ccl import CCLManager

DELTAS = [2e-5, 5e-5, 1e-4, 3e-4, 1e-3]
NHEAVY = int(os.environ.get("SAMP_NHEAVY", "12"))


def test_flag_default_off_cpu():
    """CPU: with no env the exact path is OFF (default behaviour unchanged)."""
    if "DSV41_SAMP_EXACT" not in os.environ:
        assert DS._SAMP_EXACT is False


def make_rows(B, seed):
    g = torch.Generator().manual_seed(seed)
    L = torch.randn(B, VOCAB, generator=g) * 0.5 - 25.0  # tail: p ~ 1e-11 .. 1e-10 of a heavy token
    heavy = []
    for b in range(B):
        pos = torch.randperm(VOCAB - 8, generator=g)[:NHEAVY].sort().values
        L[b, pos] = 5.0 + 3.0 * torch.rand(NHEAVY, generator=g)  # weights e^(s-M) spread over ~0.05..1
        heavy.append(pos)
    return L, heavy


@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": 16384, "fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 64 << 20}],
    indirect=True,
)
@torch.no_grad()
def test_samp_exact_tail_landing(mesh_device):
    md = mesh_device
    rows, cols = tuple(md.shape)
    T = int(os.environ.get("SAMP_T", "8"))
    B = rows * T
    mc, ccl = mesh_4x8(), CCLManager(md, num_links=1, topology=ttnn.Topology.Linear)
    smp = DSV41DeviceSampler(md, mc, ccl, T)
    prm = smp.alloc_params()
    L, heavy = make_rows(B, 11)
    logits = ttnn.from_torch(
        L.reshape(1, 1, B, VOCAB),
        device=md,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(2, 3), mesh_shape=(rows, cols)),
    )
    # exact fp64 CDF of the unnormalised weights exp(s - max)
    W = torch.exp((L - L.max(dim=1, keepdim=True).values).double())
    CDF = W.cumsum(1)
    TOT = CDF[:, -1]
    ones, zeros = torch.ones(B), torch.zeros(B)
    smp.set_params(ones, zeros, ones, torch.rand(B), zeros)  # invT=1, top_k off, top_p off, sampled
    land = mism = tot = 0
    per_delta = {d: 0 for d in DELTAS}
    for h in range(NHEAVY):
        for d in DELTAS:
            u = torch.empty(B)
            exp = []
            for b in range(B):
                p = int(heavy[b][h])
                edge = float(CDF[b, p])
                u[b] = (edge - d) / float(TOT[b])  # target strictly inside token p's interval (exact)
                e = int(
                    torch.searchsorted(
                        CDF[b], torch.tensor(float(u[b]) * float(TOT[b]), dtype=torch.float64), right=True
                    )
                )
                exp.append(e)
            smp.set_params(ones, zeros, ones, u, zeros)
            out = smp.forward(logits, prm)
            got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).reshape(-1).long()
            for b in range(B):
                tot += 1
                if int(got[b]) != exp[b]:
                    mism += 1
                    per_delta[d] += 1
                    land += float(W[b, int(got[b])]) < 1e-9  # a draw on a token the exact CDF gives ~0 mass
    print(
        f"SAMP_EXACT={int(DS._SAMP_EXACT)} draws {tot}: != exact {mism} ({100 * mism / tot:.2f}%), of which tail landings (p<1e-9) {land}; per delta {per_delta}",
        flush=True,
    )
    if DS._SAMP_EXACT:
        assert mism == 0
