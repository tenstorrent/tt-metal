# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""4x8 Blackhole Galaxy (SP=8) unit test suite for unified ring Sol-Attn (`ttnn.transformer.sol_ring_sdpa`).

Reuses `open_ring_joint_sdpa_runtime` / `MESH_CONFIG` from `test_ring_joint_sdpa.py` and verifies
numerical parity against the fp64 PyTorch reference of NVIDIA Sol-Attn Algorithm 1
(`sol_attn_algorithm1_ref`) and against dense `ring_joint_scaled_dot_product_attention`:
- bf16 / HiFi2 across full, mid-shard ragged, and empty-trailing-shard `logical_n` and `tau in {-1e4, 1.0, 50.0}`
- bf16 Q + bfloat8_b K/V / LoFi
- keep-all (`tau=-1e4`) vs dense `ring_joint_scaled_dot_product_attention`
- contiguous prefix sink, gapped `ref2va` `sink_ranges`, `dense_prefix_queries`, and `exact_block_mask`
- zero exact blocks on every shard (`tau=50.0, band=-1, sink_tokens=0`, no `force_first_block`)
- full `D x D` covariance threshold estimator (`thresh_type="exact"`, Eq. 5) on the ring
- dynamic `logical_n_tensor` with `ttnn.begin_trace_capture` / replay (`4096 -> 3200`)
- 5s production smoke check (`rows=4736, logical_n=37800, sink_tokens=453, H_local=14, D=128`) & traced timing.
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from tests.nightly.blackhole.sdpa.sol_attn_reference import (
    _pad32,
    make_coherent_qkv,
    make_structured_qkv,
    pcc_and_rel_rmse,
    sol_attn_algorithm1_ref,
)
from tests.nightly.blackhole.sdpa.test_ring_joint_sdpa import (
    MESH_CONFIG,
    call_sdpa,
    close_ring_joint_sdpa_runtime,
    fence_persistent_buffers,
    open_ring_joint_sdpa_runtime,
)

BLOCK_SIZE = 64
D = 128
PROD_HEADS_PER_DEVICE = 14  # MiniMax-H3 at TP=4 (56 total heads on 4x8 Galaxy)
UNIT_HEADS_PER_DEVICE = 4
TRACE_REGION_SIZE = 64 * 1024 * 1024

HIFI2_MIN_PCC = 0.9999
HIFI2_MAX_REL_RMSE = 0.01
LOFI_MIN_PCC = 0.998
LOFI_MAX_REL_RMSE = 0.05
KEEP_ALL_DENSE_MIN_PCC = 0.999

SLOW = pytest.mark.skipif(os.environ.get("CI") == "true", reason="production-size smoke - skip on CI")


@pytest.fixture(scope="module")
def runtime():
    rt = open_ring_joint_sdpa_runtime(MESH_CONFIG, trace_region_size=TRACE_REGION_SIZE)
    grid = rt.mesh_device.compute_with_storage_grid_size()
    full_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    # 2 semaphores per link x 2 pooled all-gathers (KC, VC) + 2 barrier semaphores (required for non-persistent
    # all_gather_async under trace), separate from the ring K/V gather semaphores.
    rt.pooled_ag_semaphores = [ttnn.create_global_semaphore(rt.mesh_device, full_crs, 0) for _ in range(6)]
    ttnn.synchronize_device(rt.mesh_device)
    yield rt
    close_ring_joint_sdpa_runtime(rt)


class SolRingCase:
    """Mesh-sharded inputs, persistent ring buffers, and helper wrappers for `sol_ring_sdpa`."""

    def __init__(
        self,
        rt,
        rows: int,
        logical_n: int,
        *,
        k_chunk: int = 256,
        kv_dtype=ttnn.bfloat16,
        lofi: bool = False,
        heads_per_device: int = UNIT_HEADS_PER_DEVICE,
    ):
        self.rt = rt
        self.rows = rows
        self.logical_n = logical_n
        self.k_chunk = k_chunk
        self.q_dtype = ttnn.bfloat16
        self.kv_dtype = kv_dtype
        self.lofi = lofi
        self.heads_per_device = heads_per_device
        self.S = MESH_CONFIG.sp_size
        self.TP = MESH_CONFIG.tp_size
        self.H = heads_per_device * self.TP
        self.total_seq = self.S * self.rows
        self.nb = (self.rows + BLOCK_SIZE - 1) // BLOCK_SIZE
        self.nb_pad = _pad32(self.nb)
        self.scale = D**-0.5

        dev = rt.mesh_device
        shape = tuple(dev.shape)

        def dims(sp, tp):
            d = [None, None]
            d[rt.sp_axis] = sp
            d[rt.tp_axis] = tp if self.TP > 1 else None
            return d

        self.dims = dims
        self.seq_dims = dims(2, 1)
        self.mapper = lambda d: ttnn.ShardTensor2dMesh(dev, mesh_shape=shape, dims=d)
        self.composer = ttnn.ConcatMesh2dToTensor(
            dev,
            mesh_shape=shape,
            dims=[x if x is not None else 0 for x in self.seq_dims],
        )

        self.buf_k = ttnn.from_torch(
            torch.zeros((1, self.H, self.total_seq, D)),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            mesh_mapper=self.mapper(dims(None, 1)),
        )
        self.buf_v = ttnn.from_torch(
            torch.zeros((1, self.H, self.total_seq, D)),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            mesh_mapper=self.mapper(dims(None, 1)),
        )
        fence_persistent_buffers(dev)

        self.program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=rt.sdpa_compute_grid,
            q_chunk_size=BLOCK_SIZE,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
            matmul_math_fidelity=ttnn.MathFidelity.LoFi if lofi else None,
        )
        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi if lofi else ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=not lofi,
            packer_l1_acc=False,
        )
        self.dense_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=rt.sdpa_compute_grid,
            q_chunk_size=256,
            k_chunk_size=512,
            exp_approx_mode=False,
        )

    def deallocate_buffers(self) -> None:
        ttnn.deallocate(self.buf_k)
        ttnn.deallocate(self.buf_v)

    def upload(self, x: torch.Tensor, d, *, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, on_device: bool = True):
        device = self.rt.mesh_device if on_device else None
        return ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, mesh_mapper=self.mapper(d))

    def length_tensor(self, n: int, *, on_device: bool = True):
        t = torch.tensor([int(n)], dtype=torch.int64).reshape(1, 1, 1, 1)
        return self.upload(
            t,
            self.dims(None, None),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            on_device=on_device,
        )

    def exact_block_mask_tensor(self, mask_per_shard: torch.Tensor):
        """Upload replicated ``[1, 1, 1, S * nb_pad]`` uint32 ROW_MAJOR exact_block_mask."""
        padded = torch.zeros((self.S, self.nb_pad), dtype=torch.int64)
        m = mask_per_shard.to(torch.int64)
        if m.ndim == 1 and m.numel() == self.S * self.nb:
            padded[:, : self.nb] = m.reshape(self.S, self.nb)
        elif m.ndim == 1 and m.numel() == self.S * self.nb_pad:
            padded.copy_(m.reshape(self.S, self.nb_pad))
        elif m.shape == (self.S, self.nb):
            padded[:, : self.nb] = m
        else:
            padded.copy_(m)
        return self.upload(
            padded.reshape(1, 1, 1, self.S * self.nb_pad),
            self.dims(None, None),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            on_device=True,
        )

    def checked_heads(self) -> list[int]:
        """Representative heads spanning every TP row."""
        return sorted({0, min(1, self.H - 1), self.H // 2, self.H - 1})

    def call(
        self,
        tq,
        tk,
        tv,
        *,
        logical_n: int | None = None,
        tau: float = 1.0,
        thresh_type: str = "diag",
        band: int = 1,
        sink_tokens: int = 0,
        sink_ranges=None,
        dense_prefix_queries: bool = False,
        exact_block_mask=None,
        logical_n_tensor=None,
        density_stats=None,
    ):
        rt = self.rt
        return ttnn.transformer.sol_ring_sdpa(
            tq,
            tk,
            tv,
            persistent_output_buffer_k=self.buf_k,
            persistent_output_buffer_v=self.buf_v,
            logical_n=self.logical_n if logical_n is None else logical_n,
            program_config=self.program_config,
            dim=2,
            multi_device_global_semaphore=rt.ccl_semaphore_handles,
            num_links=rt.num_links,
            cluster_axis=rt.sp_axis,
            mesh_device=rt.mesh_device,
            topology=rt.topology,
            ccl_core_grid_offset=(rt.ccl_column, 0),
            use_column_major_ccl=True,
            scale=self.scale,
            compute_kernel_config=self.compute_kernel_config,
            tau=tau,
            thresh_type=thresh_type,
            band=band,
            sink_tokens=sink_tokens,
            sink_ranges=sink_ranges,
            dense_prefix_queries=dense_prefix_queries,
            exact_block_mask=exact_block_mask,
            logical_n_tensor=logical_n_tensor,
            block_size=BLOCK_SIZE,
            pooled_ag_semaphores=rt.pooled_ag_semaphores,
            density_stats=density_stats,
        )

    def to_torch(self, tt_out, logical_n: int | None = None) -> torch.Tensor:
        n = self.logical_n if logical_n is None else logical_n
        return ttnn.to_torch(tt_out, mesh_composer=self.composer).float()[:, :, :n, :]


def _assert_accuracy(
    tag: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    min_pcc: float,
    max_rel_rmse: float,
) -> tuple[float, float]:
    assert torch.isfinite(actual).all(), f"[{tag}] non-finite values in device output"
    pcc, rel_rmse = pcc_and_rel_rmse(actual, expected)
    logger.info(f"[{tag}] PCC={pcc:.6f} (min {min_pcc}), RMSE/std={rel_rmse:.6f} (max {max_rel_rmse})")
    assert pcc >= min_pcc, f"[{tag}] PCC {pcc:.6f} < {min_pcc}"
    assert rel_rmse <= max_rel_rmse, f"[{tag}] RMSE/std {rel_rmse:.6f} > {max_rel_rmse}"
    return pcc, rel_rmse


def _logical_n_for_case(rows: int, cut: int) -> int:
    """Compute logical_n from tail cut; on SP=8 with rows=512, cuts (0, 196, 1096) give (4096, 3900, 3000)."""
    total = MESH_CONFIG.sp_size * rows
    return max(BLOCK_SIZE, total - cut)


@pytest.mark.parametrize("tau", [-1e4, 1.0, 50.0], ids=["keep_all", "tau1", "approx_band"])
@pytest.mark.parametrize(
    "cut",
    [0, 196, 1096],
    ids=["full_4096", "ragged_3900", "empty_trailing_3000"],
)
def test_sol_ring_sdpa_bf16_hifi2(runtime, cut, tau):
    """bf16 / HiFi2 on 4x8 ring (rows=512, total=4096) across full, mid-shard ragged, and empty-trailing-shard."""
    rows = 512
    logical_n = _logical_n_for_case(rows, cut)
    case = SolRingCase(runtime, rows, logical_n, kv_dtype=ttnn.bfloat16, lofi=False)
    try:
        q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(case.H, case.total_seq, D, seed=100 + cut))
        tq = case.upload(q, case.seq_dims, dtype=case.q_dtype)
        tk = case.upload(k, case.seq_dims, dtype=case.kv_dtype)
        tv = case.upload(v, case.seq_dims, dtype=case.kv_dtype)

        tt_out = case.call(tq, tk, tv, tau=tau, thresh_type="diag", band=1)
        out = case.to_torch(tt_out)
        ttnn.deallocate(tt_out)
        ttnn.deallocate(tq)
        ttnn.deallocate(tk)
        ttnn.deallocate(tv)

        ref = sol_attn_algorithm1_ref(
            q,
            k,
            v,
            tau=tau,
            thresh_type="diag",
            scale=case.scale,
            logical_n=logical_n,
            ring_size=case.S,
            block_size=BLOCK_SIZE,
            band=1,
            heads=case.checked_heads(),
        )
        _assert_accuracy(
            f"sol_ring bf16/HiFi2 ln={logical_n} tau={tau} rho={ref['density']:.3f}",
            out,
            ref["output"][:, :, :logical_n, :],
            min_pcc=HIFI2_MIN_PCC,
            max_rel_rmse=HIFI2_MAX_REL_RMSE,
        )
    finally:
        case.deallocate_buffers()


@pytest.mark.parametrize("tau", [-1e4, 1.0, 50.0], ids=["keep_all", "tau1", "approx_band"])
def test_sol_ring_sdpa_bf8_lofi(runtime, tau):
    """bf16 Q + bfloat8_b K/V with LoFi matmuls on 4x8 ring (rows=512, logical_n=3900)."""
    rows = 512
    logical_n = _logical_n_for_case(rows, 196)  # 3900 on SP=8
    case = SolRingCase(runtime, rows, logical_n, kv_dtype=ttnn.bfloat8_b, lofi=True)
    try:
        q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(case.H, case.total_seq, D, seed=201))
        tq = case.upload(q, case.seq_dims, dtype=case.q_dtype)
        tk = case.upload(k, case.seq_dims, dtype=case.kv_dtype)
        tv = case.upload(v, case.seq_dims, dtype=case.kv_dtype)

        tt_out = case.call(tq, tk, tv, tau=tau, thresh_type="diag", band=1)
        out = case.to_torch(tt_out)
        ttnn.deallocate(tt_out)
        ttnn.deallocate(tq)
        ttnn.deallocate(tk)
        ttnn.deallocate(tv)

        ref = sol_attn_algorithm1_ref(
            q,
            k,
            v,
            tau=tau,
            thresh_type="diag",
            scale=case.scale,
            logical_n=logical_n,
            ring_size=case.S,
            block_size=BLOCK_SIZE,
            band=1,
            heads=case.checked_heads(),
        )
        _assert_accuracy(
            f"sol_ring bf8/LoFi ln={logical_n} tau={tau} rho={ref['density']:.3f}",
            out,
            ref["output"][:, :, :logical_n, :],
            min_pcc=LOFI_MIN_PCC,
            max_rel_rmse=LOFI_MAX_REL_RMSE,
        )
    finally:
        case.deallocate_buffers()


@pytest.mark.parametrize("cut", [0, 196], ids=["full_4096", "ragged_3900"])
def test_sol_ring_sdpa_keep_all_vs_dense(runtime, cut):
    """Keep-all (`tau=-1e4`) matches dense `ring_joint_scaled_dot_product_attention` (PCC >= 0.999)."""
    rows = 512
    logical_n = _logical_n_for_case(rows, cut)
    case = SolRingCase(runtime, rows, logical_n, kv_dtype=ttnn.bfloat16, lofi=False)
    try:
        q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(case.H, case.total_seq, D, seed=301 + cut))
        tq = case.upload(q, case.seq_dims, dtype=case.q_dtype)
        tk = case.upload(k, case.seq_dims, dtype=case.kv_dtype)
        tv = case.upload(v, case.seq_dims, dtype=case.kv_dtype)

        tt_sol = case.call(tq, tk, tv, tau=-1e4, thresh_type="diag", band=1)
        sol_out = case.to_torch(tt_sol)
        ttnn.deallocate(tt_sol)

        rt = runtime
        tt_dense = call_sdpa(
            tq,
            tk,
            tv,
            logical_n,
            False,
            False,
            case.buf_k,
            case.buf_v,
            case.dense_config,
            rt.compute_kernel_config,
            rt.ccl_semaphore_handles,
            rt.num_links,
            rt.sp_axis,
            rt.mesh_device,
            rt.topology,
            rt.worker_sub_device_id,
            rt.ccl_column,
            scale=case.scale,
        )
        dense_out = case.to_torch(tt_dense)
        ttnn.deallocate(tt_dense)
        ttnn.deallocate(tq)
        ttnn.deallocate(tk)
        ttnn.deallocate(tv)

        pcc_dense, rel_rmse_dense = pcc_and_rel_rmse(sol_out, dense_out)
        logger.info(
            f"[sol_ring keep_all vs dense] ln={logical_n}: PCC={pcc_dense:.6f}, RMSE/std={rel_rmse_dense:.6f}"
        )
        assert torch.isfinite(sol_out).all()
        assert pcc_dense >= KEEP_ALL_DENSE_MIN_PCC, (
            f"sol_ring keep_all vs dense PCC {pcc_dense:.6f} < {KEEP_ALL_DENSE_MIN_PCC}"
        )
    finally:
        case.deallocate_buffers()


@pytest.mark.parametrize("dense_prefix_queries", [False, True], ids=["sparse_prefix_q", "dense_prefix_q"])
@pytest.mark.parametrize("mode", ["contiguous_sink", "ref2va_gapped_sinks", "exact_block_mask"])
def test_sol_ring_sdpa_sinks_and_dense_prefix(runtime, mode, dense_prefix_queries):
    """Contiguous prefix sink, gapped ref2va sink_ranges, dense_prefix_queries, and exact_block_mask on ring."""
    rows = 512
    logical_n = _logical_n_for_case(rows, 196)  # 3900 on SP=8
    case = SolRingCase(runtime, rows, logical_n, kv_dtype=ttnn.bfloat16, lofi=False)
    try:
        q, k, v = (x.bfloat16().float() for x in make_structured_qkv(case.H, case.total_seq, D, seed=401))

        sink_tokens = 192 if mode == "contiguous_sink" else 0
        sink_ranges = [(0, 192), (rows * 2, rows * 2 + 192)] if mode == "ref2va_gapped_sinks" else None
        ebm_host = None
        ebm_dev = None
        if mode == "exact_block_mask":
            ebm_host = torch.zeros((case.S, case.nb), dtype=torch.bool)
            ebm_host[0, 1] = True
            ebm_host[case.S // 2, 2] = True
            ebm_host[case.S - 1, 0] = True
            ebm_dev = case.exact_block_mask_tensor(ebm_host)

        tq = case.upload(q, case.seq_dims, dtype=case.q_dtype)
        tk = case.upload(k, case.seq_dims, dtype=case.kv_dtype)
        tv = case.upload(v, case.seq_dims, dtype=case.kv_dtype)

        tt_out = case.call(
            tq,
            tk,
            tv,
            tau=1.0,
            thresh_type="diag",
            band=1,
            sink_tokens=sink_tokens,
            sink_ranges=sink_ranges,
            dense_prefix_queries=dense_prefix_queries,
            exact_block_mask=ebm_dev,
        )
        out = case.to_torch(tt_out)
        ttnn.deallocate(tt_out)
        ttnn.deallocate(tq)
        ttnn.deallocate(tk)
        ttnn.deallocate(tv)
        if ebm_dev is not None:
            ttnn.deallocate(ebm_dev)

        ref = sol_attn_algorithm1_ref(
            q,
            k,
            v,
            tau=1.0,
            thresh_type="diag",
            scale=case.scale,
            logical_n=logical_n,
            ring_size=case.S,
            block_size=BLOCK_SIZE,
            band=1,
            sink_tokens=sink_tokens,
            sink_ranges=sink_ranges,
            dense_prefix_queries=dense_prefix_queries,
            exact_block_mask=ebm_host,
            heads=case.checked_heads(),
        )
        _assert_accuracy(
            f"sol_ring {mode} dense_prefix_q={dense_prefix_queries} rho={ref['density']:.3f}",
            out,
            ref["output"][:, :, :logical_n, :],
            min_pcc=HIFI2_MIN_PCC,
            max_rel_rmse=HIFI2_MAX_REL_RMSE,
        )
    finally:
        case.deallocate_buffers()


def test_sol_ring_sdpa_zero_exact_blocks(runtime):
    """Zero exact blocks on every shard (tau=50.0, band=-1, sink_tokens=0, no force_first_block)."""
    rows = 512
    logical_n = _logical_n_for_case(rows, 196)
    case = SolRingCase(runtime, rows, logical_n, kv_dtype=ttnn.bfloat16, lofi=False)
    try:
        q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(case.H, case.total_seq, D, seed=501))
        tq = case.upload(q, case.seq_dims, dtype=case.q_dtype)
        tk = case.upload(k, case.seq_dims, dtype=case.kv_dtype)
        tv = case.upload(v, case.seq_dims, dtype=case.kv_dtype)

        tt_out = case.call(tq, tk, tv, tau=50.0, thresh_type="diag", band=-1, sink_tokens=0)
        out = case.to_torch(tt_out)
        ttnn.deallocate(tt_out)
        ttnn.deallocate(tq)
        ttnn.deallocate(tk)
        ttnn.deallocate(tv)

        ref = sol_attn_algorithm1_ref(
            q,
            k,
            v,
            tau=50.0,
            thresh_type="diag",
            scale=case.scale,
            logical_n=logical_n,
            ring_size=case.S,
            block_size=BLOCK_SIZE,
            band=-1,
            sink_tokens=0,
            heads=case.checked_heads(),
        )
        assert ref["density"] == 0.0, f"Expected 0 exact blocks, got density={ref['density']}"
        _assert_accuracy(
            "sol_ring zero_exact_blocks",
            out,
            ref["output"][:, :, :logical_n, :],
            min_pcc=HIFI2_MIN_PCC,
            max_rel_rmse=HIFI2_MAX_REL_RMSE,
        )
    finally:
        case.deallocate_buffers()


def test_sol_ring_sdpa_exact_threshold(runtime):
    """Full D x D covariance threshold (`thresh_type='exact'`, Eq. 5) on 4x8 ring."""
    rows = 512
    logical_n = _logical_n_for_case(rows, 196)
    case = SolRingCase(runtime, rows, logical_n, kv_dtype=ttnn.bfloat16, lofi=False)
    try:
        q, k, v = (x.bfloat16().float() for x in make_structured_qkv(case.H, case.total_seq, D, seed=601))
        tq = case.upload(q, case.seq_dims, dtype=case.q_dtype)
        tk = case.upload(k, case.seq_dims, dtype=case.kv_dtype)
        tv = case.upload(v, case.seq_dims, dtype=case.kv_dtype)

        tt_out = case.call(tq, tk, tv, tau=1.0, thresh_type="exact", band=1)
        out = case.to_torch(tt_out)
        ttnn.deallocate(tt_out)
        ttnn.deallocate(tq)
        ttnn.deallocate(tk)
        ttnn.deallocate(tv)

        ref = sol_attn_algorithm1_ref(
            q,
            k,
            v,
            tau=1.0,
            thresh_type="exact",
            scale=case.scale,
            logical_n=logical_n,
            ring_size=case.S,
            block_size=BLOCK_SIZE,
            band=1,
            heads=case.checked_heads(),
        )
        _assert_accuracy(
            f"sol_ring exact threshold rho={ref['density']:.3f}",
            out,
            ref["output"][:, :, :logical_n, :],
            min_pcc=HIFI2_MIN_PCC,
            max_rel_rmse=HIFI2_MAX_REL_RMSE,
        )
    finally:
        case.deallocate_buffers()


def test_sol_ring_sdpa_dynamic_length_and_trace(runtime):
    """One captured trace replayed across dynamic logical_n_tensor updates (4096 -> 3200 on SP=8)."""
    rows = 512
    full_n = _logical_n_for_case(rows, 0)  # 4096 on SP=8
    short_n = _logical_n_for_case(rows, 896)  # 3200 on SP=8
    lengths = [full_n, short_n, full_n]
    mesh = runtime.mesh_device
    case = SolRingCase(runtime, rows, full_n, kv_dtype=ttnn.bfloat16, lofi=False)
    try:
        q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(case.H, case.total_seq, D, seed=701))
        tq = case.upload(q, case.seq_dims, dtype=case.q_dtype)
        tk = case.upload(k, case.seq_dims, dtype=case.kv_dtype)
        tv = case.upload(v, case.seq_dims, dtype=case.kv_dtype)
        t_len = case.length_tensor(full_n, on_device=True)

        def run_op():
            return case.call(tq, tk, tv, logical_n=full_n, logical_n_tensor=t_len, tau=1.0, band=1)

        # Warmup / compile outside trace.
        warm = run_op()
        ttnn.deallocate(warm)
        ttnn.synchronize_device(mesh)

        trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
        tt_out = run_op()
        ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh)

        try:
            for n in lengths:
                ttnn.copy_host_to_device_tensor(case.length_tensor(n, on_device=False), t_len)
                ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
                got = case.to_torch(tt_out, logical_n=n)
                ref = sol_attn_algorithm1_ref(
                    q,
                    k,
                    v,
                    tau=1.0,
                    thresh_type="diag",
                    scale=case.scale,
                    logical_n=n,
                    ring_size=case.S,
                    block_size=BLOCK_SIZE,
                    band=1,
                    heads=case.checked_heads(),
                )
                _assert_accuracy(
                    f"sol_ring trace replay ln={n} rho={ref['density']:.3f}",
                    got,
                    ref["output"][:, :, :n, :],
                    min_pcc=HIFI2_MIN_PCC,
                    max_rel_rmse=HIFI2_MAX_REL_RMSE,
                )
        finally:
            ttnn.release_trace(mesh, trace_id)
            ttnn.deallocate(tt_out)
            ttnn.deallocate(t_len)
            ttnn.deallocate(tq)
            ttnn.deallocate(tk)
            ttnn.deallocate(tv)
    finally:
        case.deallocate_buffers()


@SLOW
def test_sol_ring_sdpa_production_smoke(runtime):
    """5s MiniMax-H3 production smoke check (rows=4736, logical_n=37800, sink_tokens=453, H_local=14, D=128) + traced timing."""
    rows = 4736
    total_seq = MESH_CONFIG.sp_size * rows
    logical_n = 37800 if total_seq >= 37800 else total_seq - 88
    sink_tokens = 453
    mesh = runtime.mesh_device
    case = SolRingCase(
        runtime,
        rows,
        logical_n,
        k_chunk=256,
        kv_dtype=ttnn.bfloat16,
        lofi=False,
        heads_per_device=PROD_HEADS_PER_DEVICE,
    )
    try:
        q, k, v = (x.bfloat16().float() for x in make_structured_qkv(case.H, case.total_seq, D, seed=801))
        tq = case.upload(q, case.seq_dims, dtype=case.q_dtype)
        tk = case.upload(k, case.seq_dims, dtype=case.kv_dtype)
        tv = case.upload(v, case.seq_dims, dtype=case.kv_dtype)

        def run_op():
            return case.call(
                tq,
                tk,
                tv,
                logical_n=logical_n,
                tau=1.0,
                thresh_type="diag",
                band=1,
                sink_tokens=sink_tokens,
                dense_prefix_queries=True,
            )

        # Warmup + numerical check on first/last head and first/last shard (including ragged 37800 tail).
        tt_warm = run_op()
        out = case.to_torch(tt_warm)
        ttnn.deallocate(tt_warm)
        ttnn.synchronize_device(mesh)

        ref = sol_attn_algorithm1_ref(
            q,
            k,
            v,
            tau=1.0,
            thresh_type="diag",
            scale=case.scale,
            logical_n=logical_n,
            ring_size=case.S,
            block_size=BLOCK_SIZE,
            band=1,
            sink_tokens=sink_tokens,
            dense_prefix_queries=True,
            heads=[0, case.H - 1],
            shards=[0, case.S - 1],
        )
        _assert_accuracy(
            f"sol_ring 5s smoke (rows={rows}, ln={logical_n}, H={case.H}) rho={ref['density']:.3f}",
            out,
            ref["output"][:, :, :logical_n, :],
            min_pcc=HIFI2_MIN_PCC,
            max_rel_rmse=HIFI2_MAX_REL_RMSE,
        )

        # Traced timing.
        trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
        tt_traced = run_op()
        ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh)

        iters = 5
        try:
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)  # 1 warmup replay
            t0 = time.perf_counter()
            for _ in range(iters):
                ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
            logger.info(
                f"[sol_ring 5s traced timing] rows={rows}, logical_n={logical_n}, H_total={case.H}, "
                f"rho={ref['density']:.3f}, avg={avg_ms:.3f} ms ({iters} replays)"
            )
        finally:
            ttnn.release_trace(mesh, trace_id)
            ttnn.deallocate(tt_traced)
            ttnn.deallocate(tq)
            ttnn.deallocate(tk)
            ttnn.deallocate(tv)
    finally:
        case.deallocate_buffers()
