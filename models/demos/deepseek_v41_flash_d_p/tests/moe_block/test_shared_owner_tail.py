# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MoEBlockConfig.shared_owner_tail (deepseek_v41_flash_d_p MX.1): moe_tail's owner-rows tail. With the head's
shared expert reduced by columns (shared_scatter_columns: y [S/SP, H/TP]), moe_tail(y_own, y, ...) returns each chip's
owner rows [S/N, H] = tilize(y_own) + the shared expert's values of those rows: the column blocks move to their owner
chips inside the tail (its ports, while the workers tilize y_own) instead of a separate TP all_to_all.

The check (`check_owner_tail`), at the model's chunk shapes on the model's mesh:
  * byte-equal to the path it replaces (tt/moe_block_v2_adapter._own_rows, MOE_SHARED_OWNER_MOVE=all_to_all):
    all_to_all_async_generic(y, in_dim=3, out_dim=2, cluster_axis=1) -> to_layout(y_own, TILE) -> ttnn.add, chip by
    chip, every byte;
  * the placement against the host: with y_own = 0 the output is the owner rows gathered from y's columns on the host,
    value for value - the move lands every block on the right chip, rows and columns;
  * deterministic and re-armed: three calls (the persistent arrival / ready / landed words count back to 0 after
    each), with the all_to_all path between the second and the third, all byte-equal.
y comes from the real moe_head (random weights and x), y_own is random bf16 rows (the combine's output stand-in).

Device: a mesh with TP >= 2 and 2D fabric (the model's mesh through its resident runner:
models/demos/deepseek_v41_flash_d_p/tests/test_moe_tail_owner_rows.py, BATCH_SHARED)."""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v41_flash_d_p.tests.moe_block.test_shared_scatter_columns import DS41, _mb, _weights


class OwnerTail:
    """One MoE head + tail (their own MoEBlockResources: columns scatter, shared_owner_tail) at `chunk` tokens."""

    def __init__(self, mesh, chunk: int, w, d=DS41):
        mb = _mb()
        self.mesh, self.chunk, self.d = mesh, chunk, d
        self.sp, self.tp = tuple(mesh.shape)
        self.dtypes = mb.MoEDtypes()
        self.dtypes.routed_weights = ttnn.bfloat4_b
        self.dtypes.shared_fidelity = ttnn.MathFidelity.LoFi
        cfg = mb.MoEBlockConfig(chunk_tokens=chunk, num_links=2, persist_l1_small=True)
        cfg.combine_snap = 2.0**-15
        cfg.shared_scatter_columns = True
        cfg.router_canonical_sum = True
        cfg.shared_owner_tail = True
        self.res = mb.MoEBlockResources(mesh, d.dims(), cfg, self.dtypes)
        try:
            plan = mb.moe_block_plan(
                self.res,
                dtypes=self.dtypes,
                accumulators=None,
                max_tokens_per_expert=max(chunk, 256),
                layout=mb.FlatLayoutOptions(weights_nk=True),
                combine=mb.CombineConfig(),
            )
            self.A = plan.accumulators
        except Exception as e:  # noqa: BLE001
            logger.info(f"no block plan ({str(e).splitlines()[0][:160]}): accumulators 11")
            self.A = 11
        fit = mb.plan_moe_head(self.res, self.dtypes, self.A, None)
        assert fit.ok, fit.reason
        assert int(fit.row_blocks) == 1, f"chunk {chunk}: {fit.row_blocks} head row blocks (the OWN_ROWS path runs 1)"
        f32 = lambda t: ttnn.from_torch(t, dtype=ttnn.float32)  # noqa: E731
        self.tw = mb.prepare_moe_head_weights(
            f32(w["gate"]),
            f32(w["up"]),
            f32(w["down"]),
            None,
            f32(w["router"]),
            f32(w["bias"]),
            resources=self.res,
            dtypes=self.dtypes,
            accumulators=self.A,
        )

    def columns(self, x_host: torch.Tensor):
        """x [chunk, H] bf16 -> the head's shared expert by columns, on device ([1, 1, S/SP, H/TP] a chip)."""
        x = ttnn.from_torch(
            x_host.reshape(1, 1, *x_host.shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.sp, self.tp), dims=(2, 3)),
        )
        out = _mb().moe_head(x, self.tw, resources=self.res, dtypes=self.dtypes, accumulators=self.A)
        ttnn.deallocate(x)
        y = out.shared_expert_output
        assert tuple(ttnn.get_device_tensors(y)[0].shape)[-1] == self.d.H // self.tp
        return y

    def close(self):
        self.res.release()


def _per_chip(t) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).reshape(-1, d.shape[-1]) for d in ttnn.get_device_tensors(t)]


def _bytes_equal(a: list[torch.Tensor], b: list[torch.Tensor]) -> tuple[int, float]:
    """(chips whose bytes differ, max abs difference)."""
    differ, worst = 0, 0.0
    for p, q in zip(a, b):
        if p.shape != q.shape or not torch.equal(p.view(torch.int16), q.view(torch.int16)):
            differ += 1
            worst = max(worst, float((p.float() - q.float()).abs().max()) if p.shape == q.shape else float("inf"))
    return differ, worst


def check_owner_tail(mesh, chunk: int, seed: int = 11) -> dict:
    """The owner-rows tail vs the all_to_all path and vs the host, three calls; returns the numbers."""
    mb, d = _mb(), DS41
    sp, tp = tuple(mesh.shape)
    S = chunk // (sp * tp)
    w = _weights(d, seed)
    g = torch.Generator().manual_seed(2000 + seed)
    x = torch.randn(chunk, d.H, generator=g).to(torch.bfloat16)
    y_own_host = torch.randn(sp, tp, S, d.H, generator=g).to(torch.bfloat16)
    tail = OwnerTail(mesh, chunk, w, d)
    try:
        se = tail.columns(x)
        y_own = ttnn.from_torch(
            y_own_host,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, 1)),
        )

        zeros = ttnn.from_torch(
            torch.zeros(sp, tp, S, d.H, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, 1)),
        )

        def fused(rows=None):
            out = mb.moe_tail(y_own if rows is None else rows, se, resources=tail.res, row_blocks=1)
            host = _per_chip(out)
            ttnn.deallocate(out)
            return host

        def all_to_all():  # (tt/moe_block_v2_adapter._own_rows, MOE_SHARED_OWNER_MOVE=all_to_all)
            se_own = ttnn.experimental.all_to_all_async_generic(
                se, in_dim=3, out_dim=2, num_links=2, memory_config=ttnn.DRAM_MEMORY_CONFIG, cluster_axis=1
            )
            yt = ttnn.to_layout(y_own, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out = ttnn.add(yt, se_own, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            host = _per_chip(out)
            for t in (se_own, yt, out):
                ttnn.deallocate(t)
            return host

        f1 = fused()
        f2 = fused()
        ref = all_to_all()
        f3 = fused()
        moved = fused(zeros)  # (y_own = 0: the shared expert's owner rows as moved, + 0 exactly)
        # the host's owner rows: chip (r, c) owns rows c S .. of SP row r; column block b comes from chip (r, b)
        cols = _per_chip(se)  # chip q = r tp + c: [S tp, H / tp]
        host = []
        for r in range(sp):
            for c in range(tp):
                host.append(torch.cat([cols[r * tp + b][c * S : (c + 1) * S] for b in range(tp)], dim=-1))
        ttnn.deallocate(y_own)
        ttnn.deallocate(zeros)
    finally:
        tail.close()
    vs_a2a = _bytes_equal(f1, ref)
    # (values, not bytes: -0 + 0 is +0)
    vs_host = (sum(int(not torch.equal(p.float(), q.float())) for p, q in zip(moved, host)), 0.0)
    det = _bytes_equal(f1, f2)
    rearm = _bytes_equal(f1, f3)
    out = {
        "chunk": chunk,
        "owned_rows": S,
        "vs_all_to_all_chips_differ": vs_a2a[0],
        "vs_all_to_all_max_abs": vs_a2a[1],
        "vs_host_chips_differ": vs_host[0],
        "vs_host_max_abs": vs_host[1],
        "determinism_chips_differ": det[0],
        "rearm_chips_differ": rearm[0],
        "se_changes_output": int(not torch.equal(f1[0], y_own_host[0, 0])),
    }
    logger.info(f"moe_tail owner rows chunk {chunk}: {out}")
    return out


def check_owner_tails(mesh, chunks=(8192, 5120)) -> list[dict]:
    """Every chunk shape the model runs on the mesh: byte-equal to the all_to_all path and the host, deterministic."""
    if tuple(mesh.shape)[1] < 2:
        pytest.skip("needs TP >= 2")
    results = []
    for chunk in chunks:
        r = check_owner_tail(mesh, chunk)
        results.append(r)
        assert r["vs_all_to_all_chips_differ"] == 0, f"chunk {chunk}: owner-rows tail != the all_to_all path: {r}"
        assert r["vs_host_chips_differ"] == 0, f"chunk {chunk}: owner-rows tail != the host's owner rows: {r}"
        assert r["determinism_chips_differ"] == 0, f"chunk {chunk}: not deterministic: {r}"
        assert r["rearm_chips_differ"] == 0, f"chunk {chunk}: a later call differs (re-arm): {r}"
        assert r["se_changes_output"] == 1, f"chunk {chunk}: the shared expert was not added: {r}"
    return results


@pytest.mark.timeout(1800)
def test_shared_owner_tail(mesh_device):
    check_owner_tails(mesh_device)
