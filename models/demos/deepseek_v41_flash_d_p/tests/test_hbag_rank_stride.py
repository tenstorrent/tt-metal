# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""PF.2: ttnn.bringup.ds41.high_bw_all_gather's output_rank_stride on the model's mesh, mesh only (no model).

The model's history gathers (tt/history_gather._gather_full): 320 B uint8 records over the whole mesh (cluster_axis
None) and bf16 rows over the SP axis, into an output of owners x (R + 256) rows, with the rank stride R + 256
(SDPA_HIST_READ=history) and R (capacity: the old layout inside the larger buffer), each with and without a prefix
(gathered_dim_size), on the full grid and on the gather sub-device. Random inputs; every chip checked byte for byte
against the host: rank q's first `keep` rows at q x stride, and the rows the call must not write (between and after
the slots) keep their old bytes. Then one program for both strides: the second stride is a program-cache hit.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh \\
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_hbag_rank_stride.py"
"""

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_LAYERS = "executed"
SKEW = 256
ROWS = (1024, 2048)  # an owner's records (a slab's local rows)


@mesh_parametrize(timeout_s=900)
def test_hbag_rank_stride(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import ccl, cores
    from models.demos.deepseek_v41_flash_d_p.tt.gather_hide import Split

    mesh = mesh_device
    cores.init_caps(mesh)
    split = Split.of(mesh)
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    g = torch.Generator().manual_seed(2)
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    places = [False] + ([True] if split is not None else [])
    bad, checked = [], 0

    def run(x, out, axis, on_sub, **kw):
        s0, s1 = ccl._sems(mesh, axis)
        sub = split.sub if on_sub else {}

        def go():
            ttnn.bringup.ds41.high_bw_all_gather(
                x,
                2,
                out,
                cluster_axis=axis,
                num_links=ccl.AG_LINKS,
                ready_semaphore=s0,
                data_valid_semaphore=s1,
                **sub,
                **kw,
            )

        if not on_sub:
            return go()
        mesh.load_sub_device_manager(split.mgr)
        try:
            return go()
        finally:
            mesh.clear_loaded_sub_device_manager()

    for R in ROWS:
        for name, axis, dt, w in (("records", None, ttnn.uint8, 320), ("rows_sp", 0, ttnn.bfloat16, 512)):
            owners = n if axis is None else sp
            if dt == ttnn.uint8:
                src = torch.randint(0, 256, (1, 1, owners * R, w), dtype=torch.uint8, generator=g)
                old = torch.randint(0, 256, (1, 1, owners * (R + SKEW), w), dtype=torch.uint8, generator=g)
            else:
                src = torch.randn(1, 1, owners * R, w, generator=g).to(torch.bfloat16)
                old = torch.randn(1, 1, owners * (R + SKEW), w, generator=g).to(torch.bfloat16)
            mapper = (
                ttnn.ShardTensorToMesh(mesh, dim=2)
                if axis is None
                else ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(2, None))
            )
            x = ttnn.from_torch(
                src, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM, mesh_mapper=mapper
            )
            want_src = src.reshape(owners, R, w)
            for stride in (R + SKEW, R):
                for keep in (R, R // 2):
                    kw = dict(output_rank_stride=stride)
                    if keep != R:
                        kw["gathered_dim_size"] = owners * keep
                    for on_sub in places:
                        out = ttnn.from_torch(
                            old,
                            dtype=dt,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=mesh,
                            memory_config=DRAM,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                        )
                        run(x, out, axis, on_sub, **kw)
                        ttnn.synchronize_device(mesh)
                        want = old.reshape(owners * (R + SKEW), w).clone()
                        for q in range(owners):
                            want[q * stride : q * stride + keep] = want_src[q, :keep]
                        for c, d in enumerate(ttnn.get_device_tensors(out)):
                            got = ttnn.to_torch(d).reshape(owners * (R + SKEW), w)
                            checked += 1
                            if not torch.equal(got, want):
                                bad.append((name, R, stride, keep, on_sub, c))
                        ttnn.deallocate(out)
            ttnn.deallocate(x)
    print(
        f"[PF.2] hbag output_rank_stride: {checked} chip outputs checked, wrong (kind, R, stride, keep, sub, chip): "
        f"{bad[:8]} ({len(bad)})"
    )
    assert not bad
