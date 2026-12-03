# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.6d (OWNER 2026-12-01, agent rule 18: at most 110 cores of a chip run MATMUL; nothing else is capped): the
non-matmul ops P1.6d moves off the matmul grid, each on the matmul-capped grid (tt/cores.max_grid / mm_cores: 11 x 10
on the Galaxy) and on the whole grid (12 x 10), on the same inputs: the outputs must be bit-identical (data placement
only) and the time a call is printed for results/P1.6d_report.md.

Mesh only (0 model loads; the resident runner's open mesh). Ops and model shapes (8x4, chunk 8192: 1024 rows a chip
over TP 4 = 1280 hidden columns a chip, or OWN_ROWS' 256 whole rows of 5120):
- mhc_pre_xing collapse (coefficients_given: tt/collapse.py), fp32 and bf16 streams;
- mhc_pre_xing_pack (mix + sum of x^2: tt/mhc.py / tt/norm.py);
- plain mhc_post (no stats: tt/residual.py _fused, tt/engram_add.py);
- topk_large_indices (no matmul; DS41-286 said its results depend on its core count: checked here, not moved).
Inputs are replicated; chip 0 is compared (every chip runs the same rows).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \\
        "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_p16d_grids.py"
"""

from __future__ import annotations

import time

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True

N = 4  # hyper-connection streams
NG = N * (N + 2)  # the mixes' columns


def _put(mesh, x, dtype, layout):
    import ttnn

    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _host(t) -> torch.Tensor:
    import ttnn

    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _ms(mesh, call, reps: int = 8) -> float:
    """Wall ms a call over ``reps`` back-to-back calls between syncs (program cached, outputs freed after)."""
    import ttnn

    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    outs = [call() for _ in range(reps)]
    ttnn.synchronize_device(mesh)
    ms = (time.perf_counter() - t0) / reps * 1e3
    for o in outs:
        for t in o if isinstance(o, (tuple, list)) else (o,):
            if t is not None:
                ttnn.deallocate(t)
    return ms


def _first(o):
    return o[1] if isinstance(o, (tuple, list)) else o


@mesh_parametrize(timeout_s=1800)
def test_p16d_nonmm_grids(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.cores import init_caps, max_grid, mm_cores

    mesh = mesh_device
    init_caps(mesh)
    cap = max_grid(mesh)
    if cap is None:
        pytest.skip("no matmul cap on this box (not a Galaxy): nothing to compare")
    g = mesh.compute_with_storage_grid_size()
    full = ttnn.CoreCoord(g.x, g.y)
    print(f"P1.6d grids: capped {cap.x} x {cap.y}, full {full.x} x {full.y}")
    TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    fails = []

    def compare(name, call_of):
        """call_of(grid) -> a zero-argument call; outputs on the capped vs the full grid, and their ms."""
        a, b = call_of(cap)(), call_of(full)()
        ta, tb = _host(_first(a)), _host(_first(b))
        same = ta.shape == tb.shape and torch.equal(
            ta.contiguous().view(torch.uint8), tb.contiguous().view(torch.uint8)
        )
        for o in (a, b):
            for t in o if isinstance(o, (tuple, list)) else (o,):
                if t is not None:
                    ttnn.deallocate(t)
        ms_a, ms_b = _ms(mesh, call_of(cap)), _ms(mesh, call_of(full))
        print(f"P1.6d grids {name}: bit-identical {same}; ms a call capped {ms_a:.4f} -> full {ms_b:.4f}")
        if not same:
            fails.append(name)

    gen = torch.Generator().manual_seed(1606)
    for rows, c in ((1024, 1280), (256, 5120)):
        for sdt, sname in ((ttnn.float32, "fp32"), (ttnn.bfloat16, "bf16")):
            x = _put(mesh, torch.randn(1, 1, rows, N * c, generator=gen), sdt, TILE)
            pre = _put(mesh, torch.rand(1, 1, rows, NG, generator=gen), ttnn.float32, TILE)
            compare(
                f"mhc_pre_xing collapse r{rows} c{c} {sname}",
                lambda grid: lambda: ttnn.bringup.mhc_pre_xing(pre, x, n=N, coefficients_given=True, max_grid=grid),
            )
            mix = torch.randn(1, 1, rows, 32, generator=gen)
            mix[..., NG] = 0.0
            mixd = _put(mesh, mix, ttnn.float32, TILE)
            compare(
                f"mhc_pre_xing_pack r{rows} c{c} {sname}",
                lambda grid: lambda: ttnn.bringup.mhc_pre_xing_pack(mixd, x, n=N, max_grid=grid),
            )
            y = _put(mesh, torch.randn(1, 1, rows, c, generator=gen), sdt, TILE)
            post = _put(mesh, torch.rand(1, 1, rows, N, generator=gen), ttnn.float32, TILE)
            comb = _put(mesh, torch.rand(1, 1, rows, N * N, generator=gen), ttnn.float32, TILE)
            compare(
                f"mhc_post plain r{rows} c{c} {sname}",
                lambda grid: lambda: ttnn.bringup.mhc_post(y, x, post, comb, max_grid=grid),
            )
            for t in (x, pre, mixd, y, post, comb):
                ttnn.deallocate(t)

    # topk_large_indices (no matmul): mm_cores (110) vs the whole grid's cores, tied rows (DS41-286)
    full_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(full.x - 1, full.y - 1))})
    for rows, width, valid, k in (
        (256, 69632, 10240, 512),
        (160, 56320, None, 512),
        (256, 7040, None, 2048),
        (256, 262144, 139264, 512),
    ):
        xs = (torch.randn(rows, width, generator=gen) * 4).round().clamp(-8, 7)
        t = _put(mesh, xs.bfloat16().reshape(1, 1, rows, width), ttnn.bfloat16, RM)
        kw = {} if valid is None else {"valid_length": valid}

        def topk_call(grid, t=t, k=k, kw=kw):
            crs = mm_cores(t) if grid is cap else full_crs
            op = ttnn.bringup.ds41.topk_large_indices
            return lambda: op(t, k=k, sub_core_grids=crs, **kw)

        compare(f"topk_large_indices r{rows} w{width} v{valid} k{k} tied", topk_call)
        ttnn.deallocate(t)
    assert not fails, f"not bit-identical on the whole grid: {fails}"
