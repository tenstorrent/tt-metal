# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic (Galaxy, ~1 min): does ttnn.sort order fp32 values exactly, or only to bf16 precision?

The device draw (tt/device_sampling.py DeviceSampler.sample) sorts each row's fp32 candidates with ttnn.sort and cuts
top-k / top-p by sorted POSITION. Task 148's Galaxy acceptance (2026-11-29) failed one user of 32: user (0, 1) of the
synthetic rows drew its last kept token (prob 1.06 %) never (chi-square p 3e-111, TV 0.012), the other 31 passed. That
row's last kept value and the two below it (24.0383, 24.0145, 24.0000) are one bf16 value (24.0): a sort that compares
in bf16 may put either neighbour at the last kept position. Host analysis: no fp32, TF32 or cumsum precision model
picks exactly that user; a bf16-keyed sort with an arbitrary order inside a tie does (8 of 32 rows cut inside a tie).

Printed per case (fails nothing: a diagnostic; the numbers decide the fix):
- SORT_EXACT fp32: rows of fp32 values with bf16 ties (spread like the candidates: N(20, 2.5)), ttnn.sort descending:
  how many rows' order differs from torch's (by value: equal values may swap), and whether every misorder lies inside
  a bf16 tie;
- SORT_EXACT uint32 / int32: the same rows as order-preserving integer keys (fp32 bits mapped monotonic), if ttnn.sort
  takes that dtype (else the error)."""

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy

ROWS, WIDTH = 16, 256  # a k = 3 verify row family's users per chip, the merged candidates per row (4 chips x 64)


def _order_keys(v):
    """fp32 -> int64 keys with the same order (non-negative for >= 0: bits; negative: -(magnitude bits))."""
    bits = v.float().contiguous().view(torch.int32).long()
    return torch.where(bits >= 0, bits, -(bits & 0x7FFFFFFF))


def _upload(mesh, x, dtype):
    return ttnn.from_torch(
        x.reshape(1, 1, ROWS, WIDTH),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _report(name, v, sorted_vals):
    want = v.sort(dim=-1, descending=True).values
    bad = [r for r in range(ROWS) if not torch.equal(sorted_vals[r], want[r])]
    wrong = sorted_vals != want  # positions holding another value than fp32 order puts there
    in_ties = bool((sorted_vals[wrong].bfloat16() == want[wrong].bfloat16()).all())
    print(f"SORT_EXACT {name}: {len(bad)} of {ROWS} rows out of fp32 order; every misplaced value bf16-equal to the "
          f"right one: {in_ties}")  # fmt: skip


@parametrize_galaxy()
def test_sort_precision_galaxy(mesh_device):
    g = torch.Generator().manual_seed(11)
    v = torch.randn(ROWS, WIDTH, generator=g) * 2.5 + 20  # bf16 ulp at 16..32 is 0.125: ties are common
    t = _upload(mesh_device, v, ttnn.float32)
    sorted_v, order = ttnn.sort(t, dim=-1, descending=True)
    chip0 = ttnn.get_device_tensors(sorted_v)[0]
    _report("fp32", v, ttnn.to_torch(chip0).reshape(ROWS, WIDTH).float())
    for x in (t, sorted_v, order):
        ttnn.deallocate(x)
    keys = _order_keys(v)
    for dtype, name in ((ttnn.uint32, "uint32"), (ttnn.int32, "int32")):
        try:
            host = keys - keys.min() if dtype == ttnn.uint32 else keys  # uint32: shifted to non-negative
            kt = _upload(mesh_device, host.to(torch.int32) if dtype == ttnn.int32 else host, dtype)
            sk, so = ttnn.sort(kt, dim=-1, descending=True)
            idx = ttnn.to_torch(ttnn.get_device_tensors(so)[0]).reshape(ROWS, WIDTH).long()
            _report(name, v, v.gather(-1, idx))
            for x in (kt, sk, so):
                ttnn.deallocate(x)
        except Exception as e:  # noqa: BLE001 - a diagnostic: report what the op refuses
            print(f"SORT_EXACT {name}: ttnn.sort refused: {str(e).splitlines()[0][:200]}")
