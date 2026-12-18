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

H6, K, V = gd.H_LOCAL, gd.K, gd.V
QW, KW, VW = H6 * K, 3 * H6 * K, 3 * H6 * V  # 768, 2304, 1152


def _cfg(fid=ttnn.MathFidelity.HiFi4):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )


PROJ_FIDELITY = ttnn.MathFidelity.HiFi4  # bf16 x bf16 at HiFi2 drops ~4e-3 relative vs the exact bf16 product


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

    proj = ttnn.linear(h, w.wp, dtype=ttnn.bfloat16, compute_kernel_config=_cfg(PROJ_FIDELITY))
    mark("proj")
    proj3 = ttnn.reshape(proj, (1, T, gd.PROJ_W))
    if start_pos == 0:
        hist = w.zero_hist
    else:
        hist = ttnn.slice(state.conv, (slot, 0, 0), (slot + 1, 3, gd.QKV_W))
    q, k, v = ttnn.experimental.kda.qkv_causal_conv1d_silu(
        proj3, hist, *w.taps, QW, KW, VW,
        program_config=ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=384),
        actual_start=w.start0, predecessor_carry=hist, memory_config=dram,
    )
    mark("conv")
    # new conv history: the last 3 raw rows of [old history; the n_valid new rows]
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
    if n_valid < T:
        m = _rowmask(mesh, T, n_valid)
        g = ttnn.multiply(g, m)
        beta = ttnn.multiply(beta, m)
    gdr_kwargs = dict(gdr_kwargs or {})
    if gdr_kwargs.pop("recurrence", RECURRENCE) == "chunked":
        mark("gates")
        dump = os.environ.get("GDP_CHUNK_DUMP")  # debug: inputs, chunked and op outputs of chip 0 -> torch file
        if dump:
            d0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
            rec = {nm: d0(t) for nm, t in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta))}
            rec["s0"] = d0(state.rec)[slot] if start_pos else None
            rec["T"], rec["start_pos"] = T, start_pos
        o = _chunked(mesh)(q, k, v, g, beta, state, slot, start_pos, timer=mark)
        if dump:
            rec["o"] = d0(o)
            rec["s1"] = d0(state.rec)[slot]
            n = len([f for f in os.listdir(dump) if f.endswith(".pt")])
            torch.save(rec, os.path.join(dump, f"call{n:02d}.pt"))
            print(f"[chunked] dumped call{n:02d} T={T} start {start_pos}", flush=True)
        return _finish(w, proj, o, new_hist, state, slot, T, mark)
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


def _finish(w, proj, o, new_hist, state, slot, T, mark, s1=None):
    """o [1, 1, T, 384] fp32 TILE -> o * silu(z) -> group RMSNorm * o_norm -> wo; state hand-off."""
    z = ttnn.slice(proj, (0, 0, 0, gd.Z_COL0), (1, 1, T, gd.GATE_COL0))
    p = ttnn.multiply(o, ttnn.silu(ttnn.typecast(z, ttnn.float32)))
    ss = ttnn.matmul(ttnn.multiply(p, p), w.gsum, compute_kernel_config=_cfg())  # group sums of p^2
    rs = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / V), 1e-5))
    p = ttnn.multiply(ttnn.multiply(p, rs), w.onorm)
    mark("gate-norm")
    y = ttnn.linear(ttnn.typecast(p, ttnn.bfloat16), w.wo, dtype=ttnn.bfloat16,
                    compute_kernel_config=_cfg(ttnn.MathFidelity.HiFi2))
    mark("wo")
    # state hand-off (in place, decode layouts)
    ttnn.experimental.slice_write(new_hist, state.conv, (slot, 0, 0), (slot + 1, 3, gd.QKV_W), (1, 1, 1))
    if s1 is not None:  # (the chunked kernel writes the final state in place itself)
        ttnn.experimental.slice_write(s1, state.rec, (slot, 0, 0, 0), (slot + 1, H6, K, V), (1, 1, 1, 1))
    mark("handoff")
    return y
