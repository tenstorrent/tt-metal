# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.grouped_matmul(concat_out=True) (deepseek_v41_flash_d_p P1.4): the output [1, 1, M, G N], group g at columns
g N .. (g + 1) N - 1, written by the writer; it must equal, byte for byte on every chip, ttnn.experimental.
nlp_concat_heads of the plain [1, G, M, N] output (what the model ran before P1.4).

On the bring-up mesh (BATCH_SHARED, the resident runner's held mesh), the model's wo_a shapes on the 8x4 (8 groups a
chip, [rows, 4096] @ [4096, 1024], bfloat8_b in and out, HiFi2 fp32 DEST, block_w 2) at 160 and 256 rows a chip, on the
matmul-capped grid (11 x 10 where the chip has more): the interleaved path (depth 4) and the bank path (band 10, one
kernel group, the model's WOA_BANK_KNOBS: WOA_BANK=on), each a miss and a hit, with and without the caller's output
buffer; smallest shape first. (A band-10 layout needs every core to own columns: G 2 x N 1024 = 8 column tiles a bank
over 10 cores is not a shape the model runs.)"""

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize
from ttnn.bringup.grouped_matmul_ttnn import bank

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)

CASES = [(8, 160, 4096, 1024), (8, 256, 4096, 1024)]  # (G, M, K, N), smallest first
BANK_KNOBS = {160: (4, 2, 1), 256: (4, 1, 1)}  # (depth, w_inflight, x_ahead): deepseek_v41_flash_d_p WOA_BANK_KNOBS


def _grid(mesh):
    g = mesh.compute_with_storage_grid_size()
    return ttnn.CoreCoord(min(g.x, 11), g.y)


def _ckc(mesh):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True
    )


def _dev(t, mesh, dtype):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _chips(t):
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def _equal(got, want, what):
    for i, (a, b) in enumerate(zip(_chips(got), _chips(want))):
        assert a.shape == b.shape, f"{what}: chip {i} shape {tuple(a.shape)} vs {tuple(b.shape)}"
        assert torch.equal(a, b), f"{what}: chip {i} differs, max |diff| {(a.float() - b.float()).abs().max().item()}"


@mesh_parametrize
@pytest.mark.parametrize("path", ["interleaved", "bank"])
@pytest.mark.parametrize("case", CASES, ids=[f"G{c[0]}-M{c[1]}-K{c[2]}-N{c[3]}" for c in CASES])
def test_concat_out_same_bytes(mesh_device, case, path):
    if mesh_device is None:
        pytest.skip("device test")
    mesh = mesh_device
    G, M, K, N = case
    g = torch.Generator().manual_seed(G + M + K + N)
    x = _dev(torch.randn(1, G, M, K, generator=g), mesh, ttnn.bfloat8_b)
    wt = torch.randn(1, G, K, N, generator=g) / K**0.5
    kw = dict(dtype=ttnn.bfloat8_b, compute_kernel_config=_ckc(mesh), max_grid=_grid(mesh), block_w=2, depth=4)
    if path == "bank":
        lay = bank.plan(mesh, G, K, N, 110, 10, shape="band", grid=_grid(mesh))
        if lay is None:
            pytest.skip(f"no band-10 bank layout for G {G} K {K} N {N} on this chip")
        w = bank.upload(wt, lay, mesh)
        d, wi, xa = BANK_KNOBS[M]
        kw.update(w_layout=lay, one_group=True, depth=d, w_inflight=wi, x_ahead=xa)
    else:
        w = _dev(wt, mesh, ttnn.bfloat8_b)
    plain = ttnn.grouped_matmul(x, w, **kw)
    assert tuple(plain.shape) == (1, G, M, N)
    _chips(plain)  # (the plain call's own read first: a fault is then the plain call's, not concat_out's)
    want = ttnn.experimental.nlp_concat_heads(plain, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for rep in range(2):  # a miss, then a hit
        got = ttnn.grouped_matmul(x, w, concat_out=True, **kw)
        assert tuple(got.shape) == (1, 1, M, G * N), tuple(got.shape)
        _equal(got, want, f"{path} rep {rep}")
        ttnn.deallocate(got)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, G * N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh)
    got = ttnn.grouped_matmul(x, w, concat_out=True, output_tensor=out, **kw)
    assert got.buffer_address() == out.buffer_address()
    _equal(out, want, f"{path} output_tensor")
    for t in (x, w, plain, want, out):
        ttnn.deallocate(t)
