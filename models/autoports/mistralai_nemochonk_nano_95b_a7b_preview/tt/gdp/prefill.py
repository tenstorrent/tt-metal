"""GDP mixer prefill (per chip, ttnn ops), writing the state the decode stage reads.

gdp_prefill(w, h, state, slot, start_pos, n_valid=None) -> per-chip partial [1, 1, T, 3072] (before the all-reduce)

  h          [1, 1, T, 3072] bf16 replicated, T a multiple of 32; rows >= n_valid are padding.
  state      GdpState: conv [slots, 3, 4224] bf16 ROW_MAJOR, rec [slots, 6, 128, 64] fp32 TILE (decode layouts).
  slot       the sequence's state slot; start_pos 0 starts from zero state, > 0 continues from the slot.

Ops: fused projection (j-major, decode.projection_weight) -> qkv_causal_conv1d_silu (history from the slot) ->
chunk_gated_delta_rule over the 3T expanded Householder steps (flat raw q/k, in-kernel l2norm, chunk 32, exact fp32
state; g only on step 3t, q only on step 3t+2) -> o * silu(z) -> grouped RMSNorm * o_norm -> wo.
"""
from __future__ import annotations

import os

import torch
import ttnn

from .. import ckpt
from . import decode as gd
from . import rtcopy

H6, K, V = gd.H_LOCAL, gd.K, gd.V
QW, KW, VW = H6 * K, 3 * H6 * K, 3 * H6 * V  # 768, 2304, 1152


def _cfg(fid=ttnn.MathFidelity.HiFi4):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )


PROJ_FIDELITY = ttnn.MathFidelity.HiFi3  # bf16 x bf16: HiFi3 is exact (= HiFi4, 2.27 vs 2.64 ms at 8192); HiFi2 4.4e-3 (bench_gdp_proj)


# 2D-multicast program config of the input projection [T, 3072] x [3072, 4640] (bench_gdp_proj BENCH_RESERVED, with
# the decode L1 reservation of doc/DESIGN.md): the auto config shrinks its blocks once the top 320 KB are taken
# (2.26 -> 3.00 ms at 8192); this one: 0.615 -> 0.503 ms at 2048, 1.50 -> 0.99 at 4096, 3.00 -> 1.81 at 8192.
PROJ_2D_MIN_T = 1024


def proj_program_config(mesh, T: int):
    """None (auto) below PROJ_2D_MIN_T; else M over the grid rows, N (145 tiles) over the 11 columns (14 per core,
    the last column partial). per_core_M <= 7: one output block, N in two 7-tile blocks; larger: per_core_M rounded
    up to even, output blocks of 2 row tiles (the CBs scale with the block, not with per_core_M)."""
    if T < PROJ_2D_MIN_T:
        return None
    g = mesh.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    m = T // 32
    pm = -(-m // gy)
    pn = -(-(gd.PROJ_W // 32) // gx)
    if pm <= 7:
        obh, obw = pm, (pn // 2 if pn % 2 == 0 else pn)
    else:
        pm += pm % 2
        obh, obw = 2, pn
    sw = max(d for d in range(1, 5) if obw % d == 0)  # fp32 DST: out subblock h * w <= 4
    sh = max(d for d in range(1, 5) if obh % d == 0 and d * sw <= 4)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy), in0_block_w=8, out_subblock_h=sh, out_subblock_w=sw,
        per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None, out_block_h=obh, out_block_w=obw)


# output projection [T, 384] x [384, 3072] per chip: HiFi3 (bf16 x bf16 products exact: relerr 1.7e-3 against fp64,
# the bf16 output rounding; HiFi2 4.4e-3, 0.374 vs 0.352 ms auto at 8192, bench_gdp_proj BENCH_SHAPE=384,3072)
WO_FIDELITY = ttnn.MathFidelity.HiFi3


def wo_program_config(mesh, T: int):
    """None (auto) below PROJ_2D_MIN_T; else 2D multicast, M over the grid rows, N (96 tiles) over the columns, all of
    K (12 tiles) in one block; per_core_M > 7 rounded up to a multiple of 4 with 4-row output blocks (HiFi2, reserved
    L1: 0.115 -> 0.092 ms at 2048, 0.194 -> 0.167 at 4096, 0.352 -> 0.284 at 8192)."""
    if T < PROJ_2D_MIN_T:
        return None
    g = mesh.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    pm = -(-(-(-T // 32)) // gy)
    pn = -(-(3072 // 32) // gx)
    kw = {}
    if pm > 7:
        pm += (-pm) % 4
        kw = dict(out_block_h=4, out_block_w=pn)
    sw = max(d for d in range(1, 5) if pn % d == 0)
    sh = max(d for d in range(1, 5) if (kw.get("out_block_h", pm)) % d == 0 and d * sw <= 4)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy), in0_block_w=12, out_subblock_h=sh, out_subblock_w=sw,
        per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None, **kw)


GdpState = gd.GdpState


class GdpPrefillWeights:
    """Device weights of one GDP block for prefill (cached on disk under ckpt.CACHE/ttnn/gdp/b<idx>/)."""

    def __init__(self, mesh, block: ckpt.Block, wdtype=ttnn.bfloat16, host: gd.GdpWeights | None = None):
        from ..common import cached

        self.mesh = mesh
        TP = gd.nchips(mesh)
        hw = {"w": host}

        def W():
            if hw["w"] is None:
                hw["w"] = gd.GdpWeights(block)
            return hw["w"]

        sh = ttnn.ShardTensorToMesh(mesh, dim=0)
        tag = {ttnn.bfloat16: "bf16", ttnn.bfloat8_b: "bfp8"}[wdtype]
        sub = "" if TP == gd.TP else f"/c{TP}"
        name = lambda n: f"gdp/b{block.idx}{sub}/{n}"  # noqa: E731
        # fused input projection, j-major columns: [3072, 4640] per chip
        self.wp = cached(mesh, name(f"wp_{tag}"), lambda: torch.cat([gd.projection_weight(W(), c) for c in range(TP)]),
                         sh, wdtype)
        self.taps = [
            cached(mesh, name(f"tap{i}"), lambda i=i: torch.cat([gd.conv_taps(W(), c)[i].view(1, 1, -1) for c in range(TP)]),
                   sh, gd.BF16)
            for i in range(4)
        ]
        # wo rows of the chip's heads (p column 64h + d of local head h): [384, 3072] per chip
        self.wo = cached(mesh, name(f"wo_{tag}"),
                         lambda: torch.cat([W().wo[:, c * H6 * V : (c + 1) * H6 * V].T for c in range(TP)]), sh, wdtype)
        self.onorm = cached(mesh, name("onorm"),
                            lambda: torch.cat([W().o_norm[c * H6 * V : (c + 1) * H6 * V].view(1, -1) for c in range(TP)]),
                            sh, gd.FP32)

        def onorm_tiles():  # [12 * 32, 32] per chip: tile 2h + vt has every row = o_norm[64 h + 32 vt + c]
            on = W().o_norm[: TP * H6 * V].float().view(TP, H6 * 2, 1, 32)
            return on.expand(TP, H6 * 2, 32, 32).reshape(TP * H6 * 2 * 32, 32).contiguous()

        self.onorm_t = cached(mesh, name("onorm_tiles"), onorm_tiles, sh, gd.FP32)

        def gate_consts():
            dtb = torch.zeros(TP, 1, 32)
            nea = torch.zeros(TP, 1, 32)
            for c in range(TP):
                dtb[c, 0, :H6] = W().dt_bias[c * H6 : (c + 1) * H6]
                nea[c, 0, :H6] = -torch.exp(W().A_log[c * H6 : (c + 1) * H6].double()).float()
            return torch.cat([dtb, nea], 1)  # [TP, 2, 32]

        gc = cached(mesh, name("gate_consts"), gate_consts, sh, gd.FP32)
        self.dtb = ttnn.slice(gc, (0, 0, 0), (1, 1, 32))
        self.nea = ttnn.slice(gc, (0, 1, 0), (1, 2, 32))
        gsum = torch.block_diag(*[torch.ones(V, V)] * H6)  # [384, 384] group-of-64 sums
        self.gsum = gd._shard0(mesh, [gsum] * TP, gd.BF16)
        self.zero_hist = gd._shard0(mesh, [torch.zeros(1, 3, gd.QKV_W)] * TP, gd.BF16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.start0 = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.uint32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def hist_scratch(self):
        """[1, 3, 4224] bf16 RM, one per mesh (layers run in order): the slot's history for the conv op (RT_HIST)."""
        if id(self.mesh) not in _HIST_SCRATCH:
            _HIST_SCRATCH[id(self.mesh)] = gd._shard0(self.mesh, [torch.zeros(1, 3, gd.QKV_W)] * gd.nchips(self.mesh), gd.BF16,
                                                      layout=ttnn.ROW_MAJOR_LAYOUT)
        return _HIST_SCRATCH[id(self.mesh)]


_HIST_SCRATCH = {}


def prepare_gdp_weights(mesh, block: ckpt.Block) -> GdpPrefillWeights:
    return GdpPrefillWeights(mesh, block)


def _rowmask(mesh, T, n_valid):
    m = torch.zeros(1, 1, T, 1)
    m[..., :n_valid, :] = 1.0
    return ttnn.from_torch(m, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


KX_ROW_MAJOR_FROM = 4096  # T from which k's step expansion goes through ROW_MAJOR
# "chunked": the dedicated chunked kernel (chunked.py; token layout, no step expansion); "op": the in-tree
# chunk_gated_delta_rule on the 3T expanded steps. Chunked: layer 2.97 -> 2.45 ms at 2048, 11.31 -> 8.29 ms at 8192,
# y relerr 6.0e-3 -> 5.5e-3 (README "Chunked recurrence kernel").
RECURRENCE = "chunked"
_CHUNKED = {}


# NEMO_GDP_RT_HIST (default 1 after gdp_rt4, f166930: bit-exact vs legacy, 0 new programs at new n_valid / start /
# slot vs 7 on the legacy path): no program keyed on slot or n_valid (served prompts pad to
# fixed buckets; continuations land on any slot): the slot's conv history is gathered by a runtime-indexed copy
# (rtcopy.EntryCopy) into a fixed scratch, the new history is written from proj by rtcopy.ConvTail (slot, n_valid
# runtime; replaces the tail slice, which also untilized all of proj when n_valid % 32 != 0), and the chunked
# kernels zero g / beta of tokens >= n_valid themselves (replaces the host-built row mask and its multiplies).
RT_HIST = os.environ.get("NEMO_GDP_RT_HIST", "1") == "1"
# NEMO_GDP_CONV_CHUNK: channel_chunk_size of the prefill conv (qkv_causal_conv1d_silu; must divide 4224 = 132 tiles).
# Default 64 after gdp_convchunk2 (2ffc067): outputs bit-identical for every chunk; ms at 8192 / 2048: 384 0.563 / 0.171,
# 192 0.550 / 0.152, 128 0.527 / 0.147, 96 0.519 / 0.144, 64 0.483 / 0.135 (2112 does not fit L1)
CONV_CHUNK = int(os.environ.get("NEMO_GDP_CONV_CHUNK", "64"))


def _chunked(mesh):
    if id(mesh) not in _CHUNKED:
        from .chunked import ChunkedGdr

        _CHUNKED[id(mesh)] = ChunkedGdr(mesh)
    return _CHUNKED[id(mesh)]


def gdp_prefill(w: GdpPrefillWeights, h, state: GdpState, slot: int, start_pos: int, n_valid: int | None = None,
                timer=None, gdr_kwargs=None):
    mesh = w.mesh
    T = h.shape[-2]
    n_valid = T if n_valid is None else n_valid
    assert T % 32 == 0 and 1 <= n_valid <= T
    mark = timer or (lambda name: None)
    dram = ttnn.DRAM_MEMORY_CONFIG

    proj = ttnn.linear(h, w.wp, dtype=ttnn.bfloat16, compute_kernel_config=_cfg(PROJ_FIDELITY),
                       program_config=proj_program_config(mesh, T))
    mark("proj")
    proj3 = ttnn.reshape(proj, (1, T, gd.PROJ_W))
    chunked = gdr_kwargs is None or gdr_kwargs.get("recurrence", RECURRENCE) == "chunked"
    rt = RT_HIST and chunked
    if start_pos == 0:
        hist = w.zero_hist
    elif rt:
        hist = rtcopy.entry_copy(mesh)(state.conv, slot, w.hist_scratch(), 0)
    else:
        hist = ttnn.slice(state.conv, (slot, 0, 0), (slot + 1, 3, gd.QKV_W))
    q, k, v = ttnn.experimental.kda.qkv_causal_conv1d_silu(
        proj3, hist, *w.taps, QW, KW, VW,
        program_config=ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=CONV_CHUNK),
        actual_start=w.start0, predecessor_carry=hist, memory_config=dram,
    )
    mark("conv")
    # new conv history: the last 3 raw rows of [old history; the n_valid new rows]
    if rt:
        new_hist = (proj, hist)  # written by rtcopy.ConvTail in _finish
    else:
        r0 = max(0, n_valid - 32)
        tail = ttnn.slice(proj3, (0, r0, 0), (1, r0 + 32, gd.QKV_W))
        tail = ttnn.to_layout(tail, ttnn.ROW_MAJOR_LAYOUT)
        if n_valid >= 3:
            new_hist = ttnn.slice(tail, (0, n_valid - r0 - 3, 0), (1, n_valid - r0, gd.QKV_W))
        else:
            old = ttnn.slice(hist, (0, n_valid, 0), (1, 3, gd.QKV_W))
            new_hist = ttnn.concat([old, ttnn.slice(tail, (0, 0, 0), (1, n_valid, gd.QKV_W))], dim=1)

    # gates: g = -exp(A_log) softplus(dlog + dt_bias) (cols 0..5), beta = sigmoid (cols 8..25), fp32
    gates = ttnn.slice(proj, (0, 0, 0, gd.GATE_COL0), (1, 1, T, gd.PROJ_W))
    gates = ttnn.typecast(gates, ttnn.float32)
    g = ttnn.add(gates, w.dtb, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SOFTPLUS, 1.0, 20.0)])
    g = ttnn.multiply(g, w.nea)  # cols >= 6 -> 0
    beta = ttnn.sigmoid(gates)
    if n_valid < T and not rt:
        m = _rowmask(mesh, T, n_valid)
        g = ttnn.multiply(g, m)
        beta = ttnn.multiply(beta, m)
    gdr_kwargs = dict(gdr_kwargs or {})
    if gdr_kwargs.pop("recurrence", RECURRENCE) == "chunked":
        mark("gates")
        # the kernel's output stage also does the gate / RMSNorm (p in bf16, the wo input)
        p = _chunked(mesh)(q, k, v, g, beta, state, slot, start_pos, timer=mark, norm=(proj, w.onorm_t),
                           n_valid=n_valid if rt else None)
        return _finish(w, proj, p, new_hist, state, slot, T, mark, normed=True, n_valid=n_valid)
    g = ttnn.reshape(ttnn.slice(g, (0, 0, 0, 0), (1, 1, T, 18)), (1, 3 * T, H6))
    beta = ttnn.reshape(ttnn.slice(beta, (0, 0, 0, 8), (1, 1, T, 26)), (1, 3 * T, H6))
    mark("gates")
    # expanded steps: row 3t+j <- update j of token t
    # (tests/bench_gdp_expand.py: the TILE reshape of k grows ~T^1.7; through ROW_MAJOR it is 0.56 vs 0.92 ms at 8192,
    # 0.16 vs 0.08 ms at 2048)
    if T >= KX_ROW_MAJOR_FROM:
        kx = ttnn.to_layout(ttnn.reshape(ttnn.to_layout(k, ttnn.ROW_MAJOR_LAYOUT), (1, 3 * T, QW)), ttnn.TILE_LAYOUT)
    else:
        kx = ttnn.reshape(k, (1, 3 * T, QW))
    vx = ttnn.reshape(v, (1, 3 * T, H6 * V))
    mark("kv-expand")
    # q only matters on rows 3t+2 (the other rows' outputs are dropped): repeat each row 3x (0.45 vs 1.30 ms at 8192)
    qx = ttnn.repeat_interleave(q, 3, dim=1)
    mark("q-expand")
    if start_pos == 0:
        s0 = None
    else:
        s0 = ttnn.slice(state.rec, (slot, 0, 0, 0), (slot + 1, H6, K, V))
    o, s1 = ttnn.transformer.chunk_gated_delta_rule(
        qx, kx, vx, g, beta, scale=K**-0.5, initial_state=s0, output_final_state=True, chunk_size=32,
        num_key_heads=H6, **{"exact_state": True, **gdr_kwargs},
    )
    mark("recurrence")
    # o [1, 3T, 6, 64] fp32 ROW_MAJOR -> the q steps
    o = ttnn.reshape(o, (1, T, 3 * H6 * V))
    o = ttnn.slice(o, (0, 0, 2 * H6 * V), (1, T, 3 * H6 * V))
    o = ttnn.to_layout(ttnn.reshape(o, (1, 1, T, H6 * V)), ttnn.TILE_LAYOUT)
    mark("o-select")
    return _finish(w, proj, o, new_hist, state, slot, T, mark, s1)


def _finish(w, proj, o, new_hist, state, slot, T, mark, s1=None, normed=False, n_valid=None):
    """o [1, 1, T, 384] fp32 TILE -> o * silu(z) -> group RMSNorm * o_norm -> wo; state hand-off.
    normed: o is already p (bf16; the chunked kernel's output stage did the gate / norm)."""
    if normed:
        p = o
    else:
        z = ttnn.slice(proj, (0, 0, 0, gd.Z_COL0), (1, 1, T, gd.GATE_COL0))
        p = ttnn.multiply(o, ttnn.silu(ttnn.typecast(z, ttnn.float32)))
        ss = ttnn.matmul(ttnn.multiply(p, p), w.gsum, compute_kernel_config=_cfg())  # group sums of p^2
        rs = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / V), 1e-5))
        p = ttnn.typecast(ttnn.multiply(ttnn.multiply(p, rs), w.onorm), ttnn.bfloat16)
        mark("gate-norm")
    y = ttnn.linear(p, w.wo, dtype=ttnn.bfloat16, compute_kernel_config=_cfg(WO_FIDELITY),
                    program_config=wo_program_config(w.mesh, p.shape[-2]))
    mark("wo")
    # state hand-off (in place, decode layouts)
    if isinstance(new_hist, tuple):  # RT_HIST: (proj, old history)
        rtcopy.conv_tail(w.mesh)(new_hist[0], new_hist[1], state.conv, slot, n_valid)
    else:
        ttnn.experimental.slice_write(new_hist, state.conv, (slot, 0, 0), (slot + 1, 3, gd.QKV_W), (1, 1, 1))
    if s1 is not None:  # (the chunked kernel writes the final state in place itself)
        ttnn.experimental.slice_write(s1, state.rec, (slot, 0, 0, 0), (slot + 1, H6, K, V), (1, 1, 1, 1))
    mark("handoff")
    return y
