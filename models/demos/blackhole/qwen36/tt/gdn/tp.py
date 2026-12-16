# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel Gated DeltaNet for Qwen3.5.

Recurrence is per value-head (no cross-device comms inside); all-reduce after row-parallel out.
Reuses `recurrent_gated_delta_rule_decode_ttnn`; weights interleaved. GDN norm uses raw weight
(no +1) + SiLU(z) gate — distinct from QK/layer norms.
"""
import os

import torch

import ttnn
from models.demos.blackhole.qwen36.tt import e4c  # E4x precision switches (private checkout; defaults = stock)
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.gdn.fused_chunk import _FUSED_CHUNK_SIZE, mask_delta_inputs
from models.demos.blackhole.qwen36.tt.kv_cache_spec import GdnDims, pack_conv_taps
from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops import (
    fused_recurrent_gated_delta_rule_ttnn,
    recurrent_gated_delta_rule_decode_ttnn,
)
from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_seq import (
    chunk_gated_delta_rule_seq_adapter,
    create_chunk_masks_seq,
)
from models.experimental.gated_attention_gated_deltanet.tt.ttnn_gated_deltanet import _causal_conv1d_fir
from models.tt_transformers.tt.ccl import tt_all_gather, tt_all_reduce

# gdn_spec_step's speed options for a verify (T > 1): value_blocks=4 (up to 4 cores per (row, value head), clamped to the
# grid) and every kernel_opts bit the operation accepts (2 | 8 | 16 | 32 | 64 | 128 | 1024). Each is bit-identical to
# the minimal program, tested only at the TP=8 per-device geometry (Nv, Nk, Dk, Dv, conv kernel) below; the kernel config
# buffer fit depends on the shape, so any other geometry keeps the minimal program.
SPEC_STEP_FAST_OPTIONS = dict(value_blocks=4, kernel_opts=1274)
SPEC_STEP_FAST_GEOMETRY = (6, 2, 128, 128, 4)


def _replace(old, new):
    """Free ``old`` unless ``new`` is a view of it; returns ``new``."""
    if not tpc.aliases(new, old):
        ttnn.deallocate(old)
    return new


def _softplus_add(a, bias):
    """g-gate: softplus(a + bias) fused into one op (softplus as a post-activation on the add)."""
    return ttnn.add(a, bias, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SOFTPLUS, 1.0, 20.0)])


def _silu_mul(x, z, memory_config, dtype=None):
    """out-gate: x * silu(z). NOT fused into one op: fusing silu via input_tensor_b_activations
    overflows to NaN in the real layer for large-magnitude z (op-level PCC hid it — small inputs).
    dtype: optional output dtype (bf16 for the column-parallel prefill out-proj; default = x's)."""
    s = ttnn.silu(z, memory_config=memory_config)
    if dtype is None:
        return ttnn.multiply(x, s, memory_config=memory_config)
    return ttnn.multiply(x, s, memory_config=memory_config, dtype=dtype)


_EXACT_SELECT_CFG = None


def exact_select_cfg():
    """HiFi4 + fp32 accumulation compute config for the one-hot row-select matmuls (bf16 values x 0/1 -> the
    selected row is reproduced bit-exactly; lower fidelities may drop mantissa bits of the value operand)."""
    global _EXACT_SELECT_CFG
    if _EXACT_SELECT_CFG is None:
        _EXACT_SELECT_CFG = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
    return _EXACT_SELECT_CFG


def _e4x_silu_mul(x, z, memory_config, dtype):
    """E4x gated_norm out-gate: x * silu(z) as HF (silu(gate.float()) times the normed output in fp32), one rounding to
    dtype at the end (typecast, RNE, when dtype is bf16). Intermediates in DRAM. x and z are the caller's."""
    z32 = ttnn.typecast(z, ttnn.float32, memory_config=e4c.DRAM) if z.dtype != ttnn.float32 else z
    s32 = ttnn.silu(z32, memory_config=e4c.DRAM)
    if z32 is not z:
        ttnn.deallocate(z32)
    x32 = ttnn.typecast(x, ttnn.float32, memory_config=e4c.DRAM) if x.dtype != ttnn.float32 else x
    p32 = ttnn.multiply(x32, s32, dtype=ttnn.float32, memory_config=e4c.DRAM)
    ttnn.deallocate(s32)
    if x32 is not x:
        ttnn.deallocate(x32)
    if dtype == ttnn.float32:  # only the fp32 MMRS arm (its stock out-gate is DRAM too)
        return p32
    out = ttnn.typecast(p32, dtype, memory_config=memory_config)
    ttnn.deallocate(p32)
    return out


def kda_channel_chunk_size(channels, cap=512):
    """channel_chunk_size for qkv_causal_conv1d_silu: the largest tile-aligned divisor of `channels` not above
    `cap`. 512 at the 27B TP-4 width (2560 -> 5 blocks x 64 tile rows = 320 work items over the grid), the
    configuration the op was measured at."""
    for c in range(min(cap, channels) - min(cap, channels) % 32, 0, -32):
        if channels % c == 0:
            return c
    raise ValueError(f"no tile-aligned channel chunk divides {channels}")


def kda_conv_prefill(
    qkv,
    T,
    history,
    taps,
    widths,
    actual_start,
    emit_state=True,
    predecessor_fn=None,
    chunk_cap=512,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    """Depthwise causal conv (K=4) + SiLU + q/k/v split in ONE program (ttnn.experimental.kda.qkv_causal_conv1d_silu).

    qkv:          [1, T, C] bf16, TILE or ROW_MAJOR, T a multiple of 32. TILE is read in place by the op;
                  ROW_MAJOR is tilized inside the op first. The caller keeps ownership of qkv and frees it.
    history:      [1, 3, C] bf16, the three rows preceding this chunk (zeros from scratch). TILE or ROW_MAJOR;
                  the op reads ROW_MAJOR, so a TILE carry is converted here (three rows).
    taps:         four [1, 1, C] bf16 TILE tensors in kernel-position order, tap j multiplying row t-3+j
                  (tw["conv_taps"], exactly the op's tap0..tap3 contract).
    widths:       (q_width, k_width, v_width), tile-aligned, summing to C.
    actual_start: uint32 [1] device tensor holding 0, allocated once before any trace capture.
    Returns q [1,T,Q], k [1,T,K], v [1,T,V] bf16 TILE DRAM, and new_state [1, 3, C] bf16 TILE DRAM: the chunk's
    last three INPUT rows, i.e. the next chunk's history (the op does not emit it).
    emit_state=False skips new_state (returned as None), for callers that keep their own carry (the spec verify).
    predecessor_fn: sequence parallelism (sp.py): called with the conv input's last tile row, [1, 32, C] bf16
    ROW_MAJOR (its last three rows are handed over to the next mesh row), returns the [1, 3, C] row-major history of the
    preceding mesh row; `history` then only seeds the row holding the first token. None: local execution.
    chunk_cap: cap (channels) for the op's channel_chunk_size, see kda_channel_chunk_size (smaller = more cores).
    memory_config: placement of q, k, v.
    """
    C = qkv.shape[-1]
    n_hist = history.shape[1]  # K - 1 = 3 rows, the op's fixed history depth
    assert qkv.shape[1] == T, f"kda_conv_prefill: T={T} but qkv has {qkv.shape[1]} rows"
    _dram = ttnn.DRAM_MEMORY_CONFIG
    hist = history if history.layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.to_layout(history, ttnn.ROW_MAJOR_LAYOUT)
    # The next chunk's history and the sequence-parallel carry need the input's last three rows in ROW_MAJOR.
    tail = _kda_last_tile_row_rm(qkv, T, C) if emit_state or predecessor_fn is not None else None
    pred = None if predecessor_fn is None else predecessor_fn(tail)
    q, k, v = ttnn.experimental.kda.qkv_causal_conv1d_silu(
        qkv,
        hist,
        *taps,
        *widths,
        program_config=ttnn.QkvCausalConv1dSiluProgramConfig(
            channel_chunk_size=kda_channel_chunk_size(C, cap=chunk_cap)
        ),
        actual_start=actual_start,
        # On a 1xN mesh the op never reads predecessor_carry (it only validates it against history), so alias history
        # as its docstring says. On a 2D mesh the rows (axis 0, the op's default sequence_parallel_axis) are SP ranks
        # to the op and rows > 0 read predecessor_carry: aliasing the history gives every row the same zero-start conv
        # (rows are replicas without sequence parallelism; with it predecessor_fn supplies the real predecessor rows).
        predecessor_carry=hist if pred is None else pred,
        memory_config=memory_config,
        **({} if pred is None else {"sequence_parallel_axis": 0}),
    )
    if hist is not history:
        ttnn.deallocate(hist)
    if pred is not None:
        ttnn.deallocate(pred)
    if not emit_state:
        if tail is not None:
            ttnn.deallocate(tail)
        return q, k, v, None
    # The next chunk's history: the tail's last three rows, re-tiled because the layer keeps its carry in TILE.
    rows = tail.shape[1]
    new_state = ttnn.slice(tail, (0, rows - n_hist, 0), (1, rows, C), memory_config=_dram)
    ttnn.deallocate(tail)
    new_state = ttnn.to_layout(new_state, ttnn.TILE_LAYOUT, memory_config=_dram)
    return q, k, v, new_state


def _kda_last_tile_row_rm(qkv, T, C):
    """The conv input's last tile row as a new [1, 32, C] bf16 ROW_MAJOR DRAM tensor (the caller frees it).
    TILE input: a tile-aligned slice, then an untilize of those 32 rows alone. ROW_MAJOR input: a row slice."""
    rows = tpc.TILE_SIZE
    assert T % rows == 0, f"kda_conv_prefill: T={T} is not a multiple of {rows}"
    _dram = ttnn.DRAM_MEMORY_CONFIG
    if qkv.layout == ttnn.ROW_MAJOR_LAYOUT:
        if T == rows:
            return ttnn.clone(qkv, memory_config=_dram)
        return ttnn.slice(qkv, (0, T - rows, 0), (1, T, C), memory_config=_dram)
    last = qkv if T == rows else ttnn.slice(qkv, (0, T - rows, 0), (1, T, C), memory_config=_dram)
    tail = ttnn.to_layout(last, ttnn.ROW_MAJOR_LAYOUT, memory_config=_dram)
    if last is not qkv:
        ttnn.deallocate(last)
    return tail


def kda_pack_gather(n_users, T, kc, rows_padded):
    """One-hot bf16 [1, n_users*T, rows_padded] that picks token rows out of a packed KDA conv output.

    The packed input holds n_users windows end to end, each L = kc-1+T rows ([kc-1 carry ; T tokens]).
    Output row u*T + j selects packed row u*L + (kc-1) + j: user u's token j."""
    L = kc - 1 + T
    assert n_users * L <= rows_padded, f"{n_users} windows of {L} rows exceed {rows_padded}"
    g = torch.zeros(1, n_users * T, rows_padded, dtype=torch.bfloat16)
    r = torch.arange(n_users * T)
    g[0, r, r // T * L + kc - 1 + r % T] = 1.0
    return g


# --------------------------------------------------------------------------- #
# Batched (multi-user) spec-decode host helpers (pure torch)
# --------------------------------------------------------------------------- #
# A batched verify packs B users x T = K+1 candidate rows user-major into one 32-row decode tile
# (row r = u*T + j). With mi[u] the index of user u's last accepted row, the host commits by
# selection: the next replay reads user u's GDN state from the ring block mi[u] wrote and rebuilds
# its conv shift register from the window rows mi[u] wrote. These helpers build the selector
# tensors that carry mi into the trace.


def spec_state_blk_idx(mi, n_users, nv):
    """Ring block index per (user, value-head) for the fused recurrent op's deferred-select mode.

    The ring holds T*n_users*nv state blocks laid out (token slot, user, head)-major, so the state
    user u has after accepting through row mi[u] is block (mi[u]*n_users + u)*nv + h, which is
    entry u*nv + h of the result.

    mi: per-user last accepted row (len n_users, each in [0, T)). Returns torch.int32 [n_users*nv].
    """
    assert len(mi) == n_users, f"need one mi per user: got {len(mi)} for {n_users} users"
    blk = torch.as_tensor(mi, dtype=torch.int64) * n_users + torch.arange(n_users)
    return (blk[:, None] * nv + torch.arange(nv)).reshape(-1).to(torch.int32)


def spec_conv_sel(mi, n_users, T, kc):
    """One-hot row selector that rebuilds every user's conv window for the next verify.

    The verify concatenates the previous window with the new qkv rows:
        concat = cat([E_prev [n_users, kc-1+T, C], qkv_new [n_users, T, C]], dim=1)
    and left-multiplies it by this selector, so for user u:
        out row r        (r < kc-1) <- concat row mi[u] + 1 + r      (E_prev, post-commit window)
        out row kc-1 + j            <- concat row (kc-1+T) + j       (new qkv row j)
    i.e. the kc-1 conv taps that survive the commit, followed by the T new inputs.

    Returns torch.bfloat16 [n_users, kc-1+T, kc-1+2T] (one-hot, so the matmul is exact).
    """
    assert len(mi) == n_users, f"need one mi per user: got {len(mi)} for {n_users} users"
    m = torch.as_tensor(mi, dtype=torch.int64)
    assert bool(((m >= 0) & (m < T)).all()), f"mi={m.tolist()} out of range [0,{T})"
    sel = torch.zeros(n_users, kc - 1 + T, kc - 1 + 2 * T, dtype=torch.bfloat16)
    r, j = torch.arange(kc - 1), torch.arange(T)
    sel[torch.arange(n_users)[:, None], r, m[:, None] + 1 + r] = 1.0
    sel[:, kc - 1 + j, kc - 1 + T + j] = 1.0
    return sel


def load_gdn_weights_tp(mesh, sd, args, cache_dir=None):
    """Shard one GDN layer's linear_attn.* weights across the mesh."""
    tp = args.num_devices
    nk, dk, nv, dv = args.gdn_nk, args.gdn_dk, args.gdn_nv, args.gdn_dv
    key_dim, value_dim = args.gdn_key_dim, args.gdn_value_dim
    qkv_per = args.gdn_qkv_dim_tp
    z_per = args.gdn_z_dim_tp
    nv_per = args.gdn_nv_tp

    if cache_dir is not None:
        import os

        os.makedirs(cache_dir, exist_ok=True)

    def c(n):
        return str(cache_dir / n) if cache_dir is not None else None

    # State-dict keys vary by loader: optional linear_attn. prefix; conv1d may be fused or q/k/v split.
    P = "linear_attn." if any(k.startswith("linear_attn.") for k in sd) else ""

    def first_key(*names):
        for n in names:
            if (P + n) in sd:
                return sd[P + n]
        raise KeyError(f"none of {[P + n for n in names]} found in GDN state dict")

    # Fused QKV+Z (column-parallel)
    qkv_w = first_key("in_proj_qkv.weight", "qkv_proj.weight")
    if (P + "conv1d.weight") in sd:
        conv1d_w = sd[P + "conv1d.weight"]
    else:  # bf16 remap: reassemble fused conv1d from q/k/v streams
        conv1d_w = torch.cat([sd[P + "q_conv.weight"], sd[P + "k_conv.weight"], sd[P + "v_conv.weight"]], dim=0)
    qkv_re = tpc.prepare_gdn_qkv(qkv_w, key_dim, value_dim, nk, dk, nv, dv, tp)
    z_w = sd[P + "in_proj_z.weight"]
    a_w, b_w = sd[P + "in_proj_a.weight"], sd[P + "in_proj_b.weight"]
    tw = {}
    # Column-parallel qkvz (DRAM-sharded decode matmul when enabled); distinct .dramshard cache
    qkvz_sharded = getattr(args, "gdn_qkvz_weight_memcfg", None) is not None
    # Fold a/b into qkvz → one matmul outputs [qkv|z|a|b] (default when DRAM-sharded)
    fuse_ab = qkvz_sharded
    if fuse_ab:
        fused = torch.cat(
            [
                torch.cat(
                    [
                        qkv_re[d * qkv_per : (d + 1) * qkv_per],
                        z_w[d * z_per : (d + 1) * z_per],
                        a_w[d * nv_per : (d + 1) * nv_per],
                        b_w[d * nv_per : (d + 1) * nv_per],
                    ],
                    dim=0,
                )
                for d in range(tp)
            ],
            dim=0,
        )
        # proj_1d_decode: interleaved weight (fast small-grid 1D decode matmul; prefill AGMM verified
        # bit-identical on interleaved). Distinct cache suffix.
        _proj1d = getattr(args, "proj_1d_decode", False)
        tw["qkvz"] = tpc.shard_w(
            fused,
            mesh,
            dim=-1,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if _proj1d else args.gdn_qkvzab_weight_memcfg,
            cache_path=c("qkvzab" + (".il" if _proj1d else ".dramshard")),
            dtype=ttnn.bfloat8_b,
        )
    else:
        fused = torch.cat(
            [
                torch.cat([qkv_re[d * qkv_per : (d + 1) * qkv_per], z_w[d * z_per : (d + 1) * z_per]], dim=0)
                for d in range(tp)
            ],
            dim=0,
        )
        qkvz_mc = args.gdn_qkvz_weight_memcfg if qkvz_sharded else ttnn.DRAM_MEMORY_CONFIG
        tw["qkvz"] = tpc.shard_w(
            fused,
            mesh,
            dim=-1,
            memory_config=qkvz_mc,
            cache_path=c("qkvz" + (".dramshard" if qkvz_sharded else "")),
            dtype=ttnn.bfloat8_b,
        )
        # Separate A+B projection (column-parallel fallback)
        ab = torch.cat(
            [
                torch.cat([a_w[d * nv_per : (d + 1) * nv_per], b_w[d * nv_per : (d + 1) * nv_per]], dim=0)
                for d in range(tp)
            ],
            dim=0,
        )
        tw["ab"] = tpc.shard_w(
            ab, mesh, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG, cache_path=c("ab"), dtype=ttnn.bfloat8_b
        )
    # Row-parallel out projection: DRAM-width-sharded (like the in-proj) — decode tput win.
    _out_sharded = getattr(args, "gdn_out_weight_memcfg", None) is not None
    tw["out"] = tpc.shard_w(
        sd[P + "out_proj.weight"],
        mesh,
        dim=0,
        memory_config=args.gdn_out_weight_memcfg if _out_sharded else ttnn.DRAM_MEMORY_CONFIG,
        cache_path=c("out.dramshard" if _out_sharded else "out"),
        dtype=ttnn.bfloat8_b,
    )
    if getattr(args, "num_devices", 1) > 1:
        # COLUMN-parallel copy of the out-proj for prefill.
        # Decode keeps the row-sharded tw["out"] (matmul + all-reduce).
        tw["out_colpar"] = tpc.shard_w(
            sd[P + "out_proj.weight"],
            mesh,
            dim=-1,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_path=c("out.colpar"),
            dtype=ttnn.bfloat8_b,
        )
    # Per-head params
    tw["dt_bias"] = tpc.shard_small(sd[P + "dt_bias"].float(), mesh, c("dt_bias"))
    A_log = tpc.shard_small(sd[P + "A_log"].float(), mesh, c("A_log"))
    tw["neg_exp_A"] = ttnn.neg(ttnn.exp(A_log))
    if e4c.CFG.load_aux:
        # E4x gdn_gates: HF computes g = -A_log.float().exp() * softplus(a.float() + dt_bias) in fp32; keep -exp(A_log)
        # and dt_bias as fp32 values computed on the host (never rounded to bf16), sharded as the stock tensors.
        _shard = tpc.tp_shard_mapper(mesh, -1)
        tw["neg_exp_A32"] = e4c.as_tensor_fp32(-torch.exp(sd[P + "A_log"].float().reshape(1, 1, -1)), mesh, _shard)
        tw["dt_bias32"] = e4c.as_tensor_fp32(sd[P + "dt_bias"].float().reshape(1, 1, -1), mesh, _shard)
    tw["norm_w"] = tpc.replicate(sd[P + "norm.weight"].float(), mesh, c("norm_w"))
    # Conv taps (4), sharded per Q/K/V head grouping
    taps = tpc.prepare_conv_taps(conv1d_w, key_dim, nk, dk, nv, dv, args.gdn_conv_kernel_size, tp)
    tw["conv_taps"] = [tpc.shard_small(taps[j], mesh, c(f"tap{j}")) for j in range(args.gdn_conv_kernel_size)]
    dims = GdnDims(nk=nk // tp, nv=nv // tp, dk=dk, dv=dv, kconv=args.gdn_conv_kernel_size)
    if tp > 1 and not dims.decode_step_problems():
        tw.update(_decode_step_weights(mesh, sd, P, taps, dims, tp))
    return tw


def _decode_step_weights(mesh, sd, P, taps, dims, tp):
    """The constants gdn_decode_step reads (GDN decode on state in KV cache blocks): dt_bias and -exp(A_log) in
    float32 (tw["dt_bias"] / tw["neg_exp_A"] are bfloat16), the norm weight as a [Dv] bfloat16 tensor, and each
    device's conv taps packed into [Nv, 4, 32, 32] head tiles; gdn_spec_step reads the same taps as [1, 4, C] rows.
    Small, so they skip the weight cache."""

    def fp32_sharded(t):
        return ttnn.from_torch(
            t.float().reshape(1, 1, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=tpc.tp_shard_mapper(mesh, -1),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    C = dims.conv_dim
    packed = torch.cat(
        [pack_conv_taps([t[d * C : (d + 1) * C] for t in taps], dims) for d in range(tp)], dim=0
    )  # [tp * Nv, 4, 32, 32]
    return {
        "dt_bias_fp32": fp32_sharded(sd[P + "dt_bias"]),
        "neg_exp_A_fp32": fp32_sharded(-torch.exp(sd[P + "A_log"].float())),
        "norm_w_1d": ttnn.from_torch(
            sd[P + "norm.weight"].reshape(-1).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        ),
        "conv_taps_packed": ttnn.from_torch(
            packed.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=tpc.tp_shard_mapper(mesh, 0),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        ),
        "conv_taps_rows": ttnn.from_torch(
            torch.stack([t.reshape(-1) for t in taps])
            .unsqueeze(0)
            .to(torch.bfloat16),  # [1, 4, tp * C], tap j in row j
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=tpc.tp_shard_mapper(mesh, -1),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        ),
    }


# Rows of the identity update that rounds a prefill checkpoint: one chunk of chunk_gated_delta_rule.
IDENTITY_ROWS = _FUSED_CHUNK_SIZE


class PrefillCheckpoint:
    """Device constants with which every GDN layer of one prefill forward over T token rows also computes its state
    after the first ``length`` tokens (TPGatedDeltaNet.forward_prefill ``checkpoint``). One instance serves all layers
    of the forward; the caller frees it.

    ``length`` is a multiple of the delta-rule chunk (IDENTITY_ROWS, 32 tokens): the forward splits its
    chunk_gated_delta_rule call after ``length`` rows (TPGatedDeltaNet._delta_rule_split). It is fixed when the
    tensors are built, so a captured trace serves one checkpoint position.
    conv_select [1, K - 1, T] bfloat16 is one-hot on input rows length - K + 1 .. length - 1, the convolution history
    after ``length`` tokens.
    zero_rows [1, IDENTITY_ROWS, 1] float32 zeros: beta and g of the identity update rows times it.

    ``in_buffers`` (PrefillCheckpoint.buffers): the tensors are inputs of a captured trace, and each GDN layer copies its
    checkpoint into its own persistent buffers (TPGatedDeltaNet.alloc_prefill_trace_buffers) instead of keeping new
    tensors."""

    def __init__(self, mesh, T, length, kconv, in_buffers=False):
        if length <= 0 or length % IDENTITY_ROWS or not length + IDENTITY_ROWS <= T:
            raise ValueError(
                f"a prefill checkpoint after {length} of {T} token rows must be a positive multiple of {IDENTITY_ROWS} "
                f"rows with {IDENTITY_ROWS} rows after it"
            )
        sel = self.host_tensors(T, length, kconv)
        self.length = int(length)
        self.in_buffers = in_buffers
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.conv_select = ttnn.from_torch(
            sel, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
        )
        self.zero_rows = ttnn.from_torch(
            torch.zeros(1, IDENTITY_ROWS, 1, dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=rep,
        )

    @staticmethod
    def host_tensors(T, length, kconv):
        """conv_select [1, K - 1, T] bfloat16 of a checkpoint after ``length`` of T token rows, as a torch tensor."""
        if not kconv - 1 <= length < T:
            raise ValueError(f"a prefill checkpoint after {length} of {T} token rows needs {kconv - 1} <= length < {T}")
        taps = torch.arange(kconv - 1)
        sel = torch.zeros(1, kconv - 1, T, dtype=torch.bfloat16)
        sel[0, taps, length - (kconv - 1) + taps] = 1.0
        return sel

    @classmethod
    def buffers(cls, mesh, T, kconv, length):
        """The checkpoint after ``length`` tokens of a captured trace (see the class description)."""
        return cls(mesh, T, length, kconv, in_buffers=True)

    def free(self):
        ttnn.deallocate(self.conv_select)
        ttnn.deallocate(self.zero_rows)


class PrefillMasks:
    """Persistent device inputs with which a GDN prefill forward over T token rows treats the rows from ``valid_len`` on
    as padding (TPGatedDeltaNet.forward_prefill ``masks``). They hold what the masked-bucket forward builds on the host
    from valid_len, so the forward runs the same operations without a host write and can be a captured trace that
    serves every valid_len; ``host_tensors`` gives their values, which the caller stages before each replay.

    conv_select [1, K - 1, K - 1 + T] bfloat16: _causal_conv1d_fir's one-hot over [K - 1 history rows ; T input rows],
    the convolution history after valid_len tokens. gate_mask [1, T, 1] float32 and qkv_mask [1, T, 1] bfloat16: 1 for
    the first valid_len rows and 0 after them, chunk_gated_delta_rule_fused_adapter's masks of beta and g and of q, k
    and v."""

    def __init__(self, mesh, T, kconv):
        self.T = int(T)
        self.kconv = int(kconv)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        zeros = self.host_tensors(self.T, 0, self.kconv)
        self.conv_select, self.gate_mask, self.qkv_mask = (
            ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
            for t, dtype in zip(zeros, self.dtypes())
        )

    @staticmethod
    def dtypes():
        """ttnn dtypes of (conv_select, gate_mask, qkv_mask)."""
        return ttnn.bfloat16, ttnn.float32, ttnn.bfloat16

    @staticmethod
    def host_tensors(T, valid_len, kconv):
        """(conv_select, gate_mask, qkv_mask) for ``valid_len`` real rows of T, as torch tensors; valid_len 0 gives the
        zero tensors of an allocation."""
        if not 0 <= valid_len <= T:
            raise ValueError(f"{valid_len} real token rows do not fit {T}")
        conv_select = torch.zeros(1, kconv - 1, kconv - 1 + T, dtype=torch.float32)
        if valid_len:
            taps = torch.arange(kconv - 1)
            conv_select[0, taps, valid_len + taps] = 1.0
        gate = torch.zeros(1, T, 1, dtype=torch.float32)
        gate[:, :valid_len] = 1.0
        return conv_select, gate, gate.clone()

    def free(self):
        for t in (self.conv_select, self.gate_mask, self.qkv_mask):
            ttnn.deallocate(t)


class TPGatedDeltaNet:
    """Standalone TP GDN decode (per-device value-head recurrence + all-reduce)."""

    def __init__(self, mesh, args, tw, tt_ccl):
        self.mesh = mesh
        self.args = args
        self.tw = tw
        self.tt_ccl = tt_ccl
        # DRAM-shard the row-parallel out projection (decode tput win; matches loader gate).
        self._out_sharded = getattr(self.args, "gdn_out_weight_memcfg", None) is not None
        self.B = args.max_batch_size
        self.Nk = args.gdn_nk_tp
        self.Nv = args.gdn_nv_tp
        self.Dk = args.gdn_dk
        self.Dv = args.gdn_dv
        self.qkv_dim_tp = args.gdn_qkv_dim_tp
        self.qkvz_dim_tp = args.gdn_qkvz_dim_tp
        self.key_dim_tp = args.gdn_key_dim_tp
        self.value_dim_tp = args.gdn_value_dim_tp
        # Flat q/k/v into adapter (skips prefill head-split reshapes)
        self._gdn_flat_qkv = True
        # Fuse adapter output relayout with rms_norm + head-flatten
        self._gdn_fuse_out = True
        self.gdn_program_config = getattr(args, "gdn_program_config", None)
        # WY-inverse arithmetic (ttnn.ChunkGdnWyInverse); None = the op's AUTO (the forward-substitution solve on Blackhole).
        self.gdn_wy_inverse = getattr(args, "gdn_wy_inverse", None)
        self.K = args.gdn_conv_kernel_size
        self.scale = self.Dk**-0.5
        self.cfg = tpc.COMPUTE_HIFI2
        # prefill_options.gdn_l1: resumed-row prefill (forward_prefill_group) in-proj outputs, z and conv outputs in L1
        self._gdn_l1 = tpc.prefill_options(args).gdn_l1
        self._conv_out_mc = ttnn.L1_MEMORY_CONFIG if self._gdn_l1 else ttnn.DRAM_MEMORY_CONFIG
        _ncfg = tpc.norm_compute_cfg(args)
        self._norm_kw = {} if _ncfg is None else {"compute_kernel_config": _ncfg}
        # Must match load_gdn_weights_tp gates
        self._dram_sharded = getattr(args, "gdn_qkvz_weight_memcfg", None) is not None
        self._fuse_ab = self._dram_sharded
        # Fuse prefill norm-allgather + qkvzab in-proj into all_gather_minimal_matmul_async.
        # Requires the folded qkvzab weight; norm's post-AG is disabled in layer.py (GDN, prefill).
        self._fuse_agmm = self._fuse_ab
        # PREFILL out-proj fusion (matmul_reduce_scatter, (8,8) grid). Slight TTFT cost at small ISL
        # (~13k crossover from a fixed warmup/compile overhead) but a large win at long ISL (e.g.
        # 128k ~-2s); overlaps the fp32 GDN-out reduce-scatter with the matmul.
        self._fuse_out_mmrs_prefill = not self._out_sharded and args.num_devices > 1
        # PREFILL out-proj as column-parallel AG+matmul (takes precedence over the MMRS arm when the
        # col-sharded weight was loaded).
        self._out_colpar_prefill = "out_colpar" in tw
        # Pre-build chunk masks once (trace-safe; avoids from_torch inside captured trace)
        self.chunk_seq_masks = create_chunk_masks_seq(args.gdn_chunk_size, mesh)
        # Prefill fused-op constant tiles, owned by this layer (avoids process-lifetime C++ cache vs device lifetime).
        from models.demos.blackhole.qwen36.tt.gdn.fused_chunk import _FUSED_CHUNK_SIZE, build_fused_const_tiles

        self._fused_const_tiles = build_fused_const_tiles(mesh, _FUSED_CHUNK_SIZE)
        self.conv_states = None
        self.rec_state = None
        # Views of the vLLM KV cache blocks that hold the request state, bound by gdn_block_state.GdnBlockState. When
        # set, decode reads and writes the blocks and rec_state / conv_carry are only the batch-1 prefill workspace.
        self.state_blocks = None
        # ---- Batched (multi-user) spec-decode verify buffers, allocated by prepare_spec_verify. ----
        # (n_users, T) the spec buffers are sized for; None until prepare_spec_verify runs.
        self._spec_shape = None
        # Per-token recurrent-state ring, fp32 TILE [T*B*Nv, Dk, Dv]. The fused recurrent op reads each
        # (user, head)'s initial state from the block `state_blk_idx` names and writes every token's
        # state back in place, so a commit is just the host choosing the next iteration's index.
        self._spec_ring = None
        # E_prev: the conv window each verify consumes and rewrites, bf16 TILE [B, K-1+T, C].
        self._verify_win_buf = None
        # Zero rows [B, T-1, C] that seed_spec_state uses to fill _verify_win_buf's tail (never read:
        # the first replay runs with mi = 0).
        self._spec_win_pad = None
        # The durable shift register as one [B, K, qkv_dim_tp] tensor, mirroring conv_states[0..K-1]
        # with the user axis folded in (tap j of user u == _conv_win_buf[u, j, :]).
        self._conv_win_buf = None
        # One-hot matmul config: HiFi4 + fp32 accumulate keep a 0/1 selector matmul exact in bf16.
        self._cfg_onehot = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        # Which of the two conv mirrors is authoritative. The traced batched verify advances only the
        # window buffers (refilling the K conv_states taps in the trace would cost ~10 ms/iteration
        # over 48 layers, and nothing in the spec loop reads them), so after a spec loop
        # the taps are behind: _conv_taps_stale. Anything that writes the taps from outside (prefill
        # capture_state, reset, slot edits, decode's own shift register) leaves the window behind:
        # _conv_win_stale. At most one is set; each setter clears the other. sync_conv_taps()
        # (window -> taps) runs at every tap consumer; sync_conv_win() (taps -> window) runs lazily
        # in _ensure_conv_win, which only ever runs eagerly.
        self._conv_taps_stale = False
        self._conv_win_stale = False
        # Spec decode only (set by SpeculativeDecoder): run the ONE fused recurrent device op in
        # forward_decode instead of the composite, so decode and hybrid verify share GDN math.
        # Full-batch (B == self.B) only — it has no bucketed B<Bmax state slice/writeback.
        self.use_fused_recurrent_decode = False
        self.conv_carry = None  # cross-chunk prefill conv carry [1, K-1, qkv_dim_tp]
        # Which causal conv runs the single-sequence prefill when valid_len is None (masked buckets always
        # keep the MAC FIR, whose one-hot new_state selection they need):
        #   QWEN_GDN_CONV=kda  (default) ttnn.experimental.kda.qkv_causal_conv1d_silu: conv + SiLU + q/k/v
        #                      split + tilize in ONE program (kda_conv_prefill);
        #   QWEN_GDN_CONV=fir  the shifted multiply-accumulate FIR everywhere.
        self._conv_impl = os.environ.get("QWEN_GDN_CONV", "kda")
        if self._conv_impl not in {"kda", "fir"}:
            raise ValueError(f"QWEN_GDN_CONV must be 'kda' or 'fir', got {self._conv_impl!r}")
        # The KDA op is fixed at four taps.
        self._gdn_kda_conv = self._conv_impl == "kda" and self.K == 4
        # KDA conv constants, allocated once by _ensure_kda_consts (host writes, so before any trace capture):
        # the op's actual_start scalar and the row-major zero history of a from-scratch chunk.
        self._kda_actual_start = None
        self._kda_zero_history = None
        self._kda_gather = {}  # (n_users, T) -> constant one-hot row gather for _kda_conv_packed
        # Persistent zero sources for trace-safe reset_state_inplace (alloc before any trace)
        self._zero_conv0 = None
        self._zero_conv_carry = None
        self._zero_rec = None
        self._zero_rec_f32 = None  # batch-1 zero initial state for carry_state=False prefill (_ensure_zero_rec_f32)
        self._pending = []  # per-user (rec, conv) states collected during batched per-user prefill
        # (recurrent state, conv history) after PrefillCheckpoint.length tokens of the last forward_prefill that had a
        # checkpoint, until take_prefill_checkpoint hands them over.
        self.prefill_checkpoint = None
        # Persistent buffers of a captured prefill trace (alloc_prefill_trace_buffers): the (recurrent state, conv
        # carry) that the trace copies into the batch-1 workspace before its forward, and the (recurrent state, conv
        # history) it copies its checkpoint into. None until allocated.
        self.prefill_init = None
        self.prefill_checkpoint_buffers = None
        self._prefill_init_zero = True

    def take_prefill_checkpoint(self):
        """(recurrent state [1, Nv, Dk, Dv] float32, conv history [1, K - 1, qkv_dim_tp] bfloat16) that the last
        forward_prefill with a ``checkpoint`` computed. The caller hands them back to release_prefill_checkpoint."""
        ck = self.prefill_checkpoint
        if ck is None:
            raise ValueError(
                "this GDN layer holds no prefill checkpoint: no prefill forward computed one since the last take"
            )
        self.prefill_checkpoint = None
        return ck

    def release_prefill_checkpoint(self, rec, conv):
        """Free a checkpoint from take_prefill_checkpoint, unless it is the persistent buffers of a captured trace."""
        bufs = self.prefill_checkpoint_buffers
        if bufs is not None and rec is bufs[0]:
            return
        ttnn.deallocate(rec)
        ttnn.deallocate(conv)

    def _rows(self, t, start, count):
        """(rows [start, start + count) of a [1, T, D] tile tensor, True when it is a view of ``t``). A DRAM-interleaved
        tensor whose first such row tile lies in DRAM bank 0 gives a view (ttnn.narrow, no copy); any other a copy."""
        tiles = start // ttnn.TILE_SIZE * (t.padded_shape[-1] // ttnn.TILE_SIZE)
        mc = t.memory_config()
        if getattr(self, "_dram_bank_count", None) is None:
            grid = self.mesh.dram_grid_size()
            self._dram_bank_count = int(grid.x * grid.y)
        if (
            mc.buffer_type == ttnn.BufferType.DRAM
            and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            and tiles % self._dram_bank_count == 0
        ):
            return ttnn.narrow(t, 1, start, count), True
        end = (1, start + count, t.shape[-1])
        return ttnn.slice(t, (0, start, 0), end, memory_config=ttnn.DRAM_MEMORY_CONFIG), False

    def _delta_rule_split(self, delta_fn, call, qkvbg, init_state, checkpoint, valid_len, masks):
        """chunk_gated_delta_rule over all T rows as two calls split after checkpoint.length rows, and the prefill
        checkpoint. Returns (o, final state, checkpoint recurrent state).

        The op carries its state from chunk to chunk in float32 and returns that float32 state as its final state, and
        a chunk's outputs depend only on the chunk's inputs and the state entering it, so the two calls return the
        outputs and final state of one call over the same masked inputs. The checkpoint is the state after
        checkpoint.length rows passed through one chunk of identity updates (beta = g = 0) of the op, on the next
        chunk's rows: a checkpoint block holds the state that one call over all rows with beta and g zero past the
        checkpoint returns, and an identity chunk reads the state through the matmul's TF32 source registers and
        scales it by exp(0) = 1, so further identity chunks do not change it."""
        q, k, v, beta, g = qkvbg
        L, T, n = checkpoint.length, q.shape[1], IDENTITY_ROWS
        device_masks = None if masks is None else (masks.gate_mask, masks.qkv_mask)
        masked = mask_delta_inputs(q, k, v, beta, g, valid_len=valid_len, masks=device_masks, device=self.mesh)
        copies = [m for m, t in zip(masked, qkvbg) if m is not t]

        def rows(t, start, count):
            r, view = self._rows(t, start, count)
            if not view:
                copies.append(r)
            return r

        o_first, state = delta_fn(*(rows(t, 0, L) for t in masked), initial_state=init_state, **call)
        o_second, final_state = delta_fn(*(rows(t, L, T - L) for t in masked), initial_state=state, **call)
        o = ttnn.concat([o_first, o_second], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _dram = ttnn.DRAM_MEMORY_CONFIG
        id_beta = ttnn.multiply(rows(beta, L, n), checkpoint.zero_rows, memory_config=_dram)
        id_g = ttnn.multiply(rows(g, L, n), checkpoint.zero_rows, memory_config=_dram)
        id_o, ck_rec = delta_fn(rows(q, L, n), rows(k, L, n), rows(v, L, n), id_beta, id_g, initial_state=state, **call)
        for t in (o_first, o_second, state, id_o, id_beta, id_g, *copies):
            ttnn.deallocate(t)
        return o, final_state, ck_rec

    def _keep_prefill_checkpoint(self, rec, conv):
        if self.prefill_checkpoint is not None:
            self.release_prefill_checkpoint(*self.prefill_checkpoint)
        self.prefill_checkpoint = (rec, conv)

    def alloc_prefill_trace_buffers(self, checkpoint):
        """Allocate the persistent buffers of a captured prefill trace on the bound batch-1 workspace (zeros, the
        shapes and dtypes of rec_state and conv_carry): the trace's initial state, and with ``checkpoint`` the
        buffers its checkpoint goes into. Before any trace capture. Idempotent."""
        rep = ttnn.ReplicateTensorToMesh(self.mesh)

        def zeros_like(t):
            return ttnn.from_torch(
                torch.zeros(tuple(t.shape), dtype=torch.float32 if t.dtype == ttnn.float32 else torch.bfloat16),
                dtype=t.dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=rep,
            )

        if self.prefill_init is None:
            self.prefill_init = (zeros_like(self.rec_state), zeros_like(self.conv_carry))
            self._prefill_init_zero = True
        if checkpoint and self.prefill_checkpoint_buffers is None:
            self.prefill_checkpoint_buffers = (zeros_like(self.rec_state), zeros_like(self.conv_carry))

    def free_prefill_trace_buffers(self):
        if self.prefill_checkpoint is not None and self.prefill_checkpoint_buffers is not None:
            if self.prefill_checkpoint[0] is self.prefill_checkpoint_buffers[0]:
                self.prefill_checkpoint = None
        for bufs in (self.prefill_init, self.prefill_checkpoint_buffers):
            for t in bufs or ():
                ttnn.deallocate(t)
        self.prefill_init = None
        self.prefill_checkpoint_buffers = None

    def stage_prefill_init(self, carry):
        """Set the initial state of the next captured prefill replay: the batch-1 workspace (``carry``: a prefill that
        continues) or zero state. Zero state costs no copies while the buffers are still zero."""
        rec, conv = self.prefill_init
        if carry:
            ttnn.copy(self.rec_state, rec)
            ttnn.copy(self.conv_carry, conv)
        elif not self._prefill_init_zero:
            ttnn.copy(self._zero_rec, rec)
            ttnn.copy(self._zero_conv_carry, conv)
        self._prefill_init_zero = not carry

    def load_prefill_init(self):
        """Copy the initial state of a captured prefill (stage_prefill_init) into the workspace; part of the trace."""
        rec, conv = self.prefill_init
        ttnn.copy(rec, self.rec_state)
        ttnn.copy(conv, self.conv_carry)

    def note_traced_prefill(self, checkpoint):
        """After a captured prefill trace ran: the host-side state that its forward_prefill sets when it runs eagerly
        (the conv taps written by capture_state; with ``checkpoint`` the checkpoint in prefill_checkpoint_buffers)."""
        self._conv_taps_stale = False
        self._conv_win_stale = True
        if checkpoint:
            self._keep_prefill_checkpoint(*self.prefill_checkpoint_buffers)

    def _release_spec_bufs(self):
        """Free the batched spec-verify buffers and forget their shape (prepare_spec_verify reallocs)."""
        for name in ("_spec_ring", "_verify_win_buf", "_spec_win_pad"):
            buf = getattr(self, name, None)
            if buf is not None:
                ttnn.deallocate(buf)
            setattr(self, name, None)
        self._spec_shape = None

    def reset_state(self):
        def z(shape):
            return ttnn.from_torch(
                torch.zeros(*shape, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )

        self.conv_states = [z((1, self.B, self.qkv_dim_tp)) for _ in range(self.K)]
        # fp32 recurrent state by default (QWEN35_GDN_STATE_BF16=1 reverts)
        if os.environ.get("QWEN35_GDN_STATE_BF16") != "1":
            self.rec_state = ttnn.from_torch(
                torch.zeros(self.B, self.Nv, self.Dk, self.Dv, dtype=torch.float32),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        else:
            self.rec_state = z((self.B, self.Nv, self.Dk, self.Dv))
        # Cross-chunk conv carry + persistent zero sources (created before any trace)
        self.conv_carry = z((1, self.K - 1, self.qkv_dim_tp))
        self._zero_conv0 = z((1, self.B, self.qkv_dim_tp))
        self._zero_conv_carry = z((1, self.K - 1, self.qkv_dim_tp))
        self._zero_rec = z((self.B, self.Nv, self.Dk, self.Dv))
        if self._gdn_kda_conv:
            self._ensure_kda_consts()
        # Chunk-outer batched-prefill conv left-context (allocated lazily by forward_prefill_batched).
        if getattr(self, "_batched_conv_carry", None) is not None:
            ttnn.deallocate(self._batched_conv_carry)
        self._batched_conv_carry = None
        # rec_state/conv_states have new addresses, so the spec buffers seeded from the old ones are
        # stale; the next prepare_spec_verify reallocates them.
        self._release_spec_bufs()
        if self._conv_win_buf is not None:  # mirrors the now-stale conv_states; re-seeded at capture
            ttnn.deallocate(self._conv_win_buf)
            self._conv_win_buf = None
        # Fresh (zero) taps and no window: neither mirror is behind.
        self._conv_taps_stale = False
        self._conv_win_stale = False

    def _ensure_zero_rec_f32(self):
        """Batch-1 zero initial state the delta op reads when forward_prefill(carry_state=False), allocated once.

        The op never writes its initial state, so the buffer stays zero, and it spares the op building its own zeros
        (a host write). It survives reset_state, so a captured trace's address stays valid, and only models that
        take the no-carry path allocate it.
        """
        if self._zero_rec_f32 is not None:
            return
        bf16 = os.environ.get("QWEN35_GDN_STATE_BF16") == "1"
        self._zero_rec_f32 = ttnn.from_torch(
            torch.zeros(1, self.Nv, self.Dk, self.Dv, dtype=torch.bfloat16 if bf16 else torch.float32),
            dtype=ttnn.bfloat16 if bf16 else ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def reset_state_inplace(self):
        """Zero conv + recurrent state in place (preserves trace buffer addresses).

        Copies from preallocated _zero_* buffers only — never allocates during an active trace.
        """
        # Drop any chunk-outer batched-prefill conv left-context so the next sequence starts clean.
        if getattr(self, "_batched_conv_carry", None) is not None:
            ttnn.deallocate(self._batched_conv_carry)
            self._batched_conv_carry = None
        if self.conv_states is None:
            self.reset_state()
            return
        # Zero sources must exist (reset_state runs first; no lazy alloc during trace)
        assert (
            self._zero_conv0 is not None and self._zero_conv_carry is not None and self._zero_rec is not None
        ), "zero sources missing; reset_state must run before reset_state_inplace"
        for cs in self.conv_states:
            ttnn.copy(self._zero_conv0, cs)
        ttnn.copy(self._zero_rec, self.rec_state)
        # Zero cross-chunk conv carry for new sequence
        ttnn.copy(self._zero_conv_carry, self.conv_carry)
        # Taps are now the truth (zeros); the window mirror still holds the previous sequence's.
        self._conv_taps_stale = False
        self._conv_win_stale = True

    def _col_proj(self, x, weight, decode_progcfg, out_memory_config=ttnn.DRAM_MEMORY_CONFIG):
        """Column-parallel qkvz projection; DRAM-sharded decode matmul when enabled.
        out_memory_config: decode result placement (default DRAM; L1 keeps it resident)."""
        if not self._dram_sharded:
            return ttnn.linear(x, weight, compute_kernel_config=self.cfg, memory_config=out_memory_config)
        return tpc.sharded_decode_matmul(
            x,
            weight,
            self.cfg,
            decode_progcfg,
            self.args.act_shard_hidden,
            self.args.prefill_progcfg,
            self.args.dim,
            decode_out_memory_config=out_memory_config,
        )

    def _ensure_kda_consts(self):
        """Allocate the KDA conv path's constant tensors once. Host writes: reset_state calls this (the model
        runs it before capturing its traces); the lazy call in _kda_conv_prefill covers eager callers."""
        rep_map = ttnn.ReplicateTensorToMesh(self.mesh)
        if self._kda_actual_start is None:
            self._kda_actual_start = ttnn.from_torch(
                torch.tensor([0], dtype=torch.int64),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                mesh_mapper=rep_map,
            )
        if self._kda_zero_history is None:
            self._kda_zero_history = ttnn.from_torch(
                torch.zeros(1, self.K - 1, self.qkv_dim_tp, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                mesh_mapper=rep_map,
            )

    def _kda_conv_prefill(self, qkv, T, conv_state, emit_state=True, predecessor_fn=None):
        """kda_conv_prefill on this layer's taps and widths. conv_state: the previous chunk's carry
        [1, K-1, C] TILE, or None from scratch. Returns (q, k, v, new_state), see kda_conv_prefill
        (new_state is None when emit_state is False). predecessor_fn: sequence parallelism, see kda_conv_prefill."""
        self._ensure_kda_consts()
        history = conv_state if conv_state is not None else self._kda_zero_history
        kd, vd = self.key_dim_tp, self.value_dim_tp
        return kda_conv_prefill(
            qkv,
            T,
            history,
            self.tw["conv_taps"],
            (kd, kd, vd),
            self._kda_actual_start,
            emit_state=emit_state,
            predecessor_fn=predecessor_fn,
            chunk_cap=getattr(self.args, "kda_conv_chunk_cap", 512),
            memory_config=self._conv_out_mc,
        )

    def _kda_conv_packed(self, E, T):
        """KDA conv + SiLU + q/k/v split for B independent windows in one op call.

        E: [B, L, C] bf16 TILE, L = K-1+T rows per user ([K-1 carry rows ; T token rows]); read, not
        consumed. The KDA op is batch-1 only, so the B windows go end to end into one [1, B*L, C]
        sequence, zero-padded to a tile multiple, with a zero history. Output row u*L + (K-1) + j reads
        input rows u*L + j .. u*L + j + K-1, all inside user u's window, so every kept row is
        bit-identical to a per-user call. The rows at the carry positions straddle two users; the
        constant one-hot gather (HiFi4, fp32 acc: exact) drops them. The gather is built (host write)
        on the first call per (B, T), so that call must run before trace capture.
        Returns q [1, B*T, key_dim_tp], k [1, B*T, key_dim_tp], v [1, B*T, value_dim_tp], user-major.
        """
        B, L, C = E.shape[0], E.shape[1], self.qkv_dim_tp
        K = self.K
        assert L == K - 1 + T, f"window has {L} rows, expected K-1+T = {K - 1 + T}"
        Lp = -(-(B * L) // tpc.TILE_SIZE) * tpc.TILE_SIZE
        self._ensure_kda_consts()
        mc = ttnn.DRAM_MEMORY_CONFIG
        x = ttnn.to_layout(E, ttnn.ROW_MAJOR_LAYOUT, memory_config=mc)
        x = ttnn.reshape(x, (1, B * L, C))
        if Lp != B * L:
            xp = ttnn.pad(x, [(0, 0), (0, Lp - B * L), (0, 0)], 0.0)
            ttnn.deallocate(x)
            x = xp
        q, k, v, _ = kda_conv_prefill(
            x,
            Lp,
            self._kda_zero_history,
            self.tw["conv_taps"],
            (self.key_dim_tp, self.key_dim_tp, self.value_dim_tp),
            self._kda_actual_start,
            emit_state=False,
        )
        ttnn.deallocate(x)
        G = self._kda_gather.get((B, T))
        if G is None:
            G = ttnn.from_torch(
                kda_pack_gather(B, T, K, Lp),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=mc,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            self._kda_gather[(B, T)] = G
        outs = []
        for t in (q, k, v):
            outs.append(ttnn.matmul(G, t, compute_kernel_config=self._cfg_onehot, memory_config=mc))
            ttnn.deallocate(t)
        return tuple(outs)

    def _row_proj(self, x, weight):
        """Row-parallel out projection: DRAM-sharded decode/prefill matmul (K=gdn_value_dim_tp),
        matching the in-proj. Falls back to plain interleaved on single device (no sharded memcfg)."""
        if getattr(self.args, "proj_1d_decode", False) and x.shape[-2] <= tpc.TILE_SIZE:
            # Decode: tuned ~32-core 1D matmul (interleaved weight) -> DRAM for the reduce-scatter.
            return tpc.matmul_1d_decode(
                x, weight, self.args.gdn_out_decode_1d_progcfg, self.cfg, out_memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        if not self._out_sharded:
            if x.shape[-2] > tpc.TILE_SIZE:
                # Prefill non-fused arm (single device, or out-sharded): tuned 2D config vs ttnn-auto.
                # fp32 [seq,dim] output too big for L1 (42MB) -> DRAM out; separate tt_all_reduce does the RS.
                # max_cols = device width (11 on BH): wide grid (~10-wide), fp32-neutral.
                pc = tpc.create_prefill_mlp_matmul_program_config(
                    x.shape[-2],
                    weight.shape[-2],
                    weight.shape[-1],
                    max_cols=getattr(self.args, "decode_grid_w", 8),
                    tuning=getattr(self.args, "prefill_tuning", None),
                )
                return ttnn.linear(
                    x, weight, compute_kernel_config=self.cfg, program_config=pc, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
            return ttnn.linear(x, weight, compute_kernel_config=self.cfg, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return tpc.sharded_decode_matmul(
            x,
            weight,
            self.cfg,
            self.args.gdn_out_progcfg,
            self.args.act_shard_gdn_value,
            self.args.prefill_progcfg,
            self.args.gdn_value_dim_tp,
        )

    def _project_qkvzab(self, x, S, out_mc=None):
        """Project x → (qkv, z, a, b). Fused path: one [qkv|z|a|b] matmul then slice.
        out_mc: placement of the qkvzab matmul + slices. None → DRAM; prefill+decode now pass L1 to
        keep qkvzab + q/k/v/z/a/b resident (was DRAM to spare NoC traffic — re-measure if reverting)."""
        Nv, qz, az = self.Nv, self.qkv_dim_tp, self.qkvz_dim_tp
        _proj_mc = out_mc if out_mc is not None else ttnn.DRAM_MEMORY_CONFIG
        if self._fuse_ab:
            # Prefill: x is K-sharded (norm skipped its AG) -> fused all-gather + qkvzab matmul.
            if self._fuse_agmm and S > tpc.TILE_SIZE:
                if tpc.use_small_m(self.args, S) and getattr(self.args, "proj_1d_decode", False):
                    # Short S (args.prefill_small_m_max): the fused AGMM has a ~100 us floor, a separate all-gather +
                    # 1D-mcast matmul (as the decode in-proj; needs the interleaved weight = proj_1d_decode) is faster.
                    # x stays the caller's (as in the AGMM helper): only the bf8 cast and the gather are freed here.
                    x4 = ttnn.reshape(x, (1, 1, S, x.shape[-1]))
                    x8 = x4
                    if getattr(self.args, "prefill_agmm_bf8", False) and x4.dtype != ttnn.bfloat8_b:
                        x8 = ttnn.typecast(x4, ttnn.bfloat8_b, memory_config=x4.memory_config())
                    xg = tpc.tp_all_gather(
                        x8,
                        self.tt_ccl,
                        dim=3,
                        memory_config=tpc.prefill_act_mem(S, ttnn.L1_MEMORY_CONFIG),
                        topology=self.args.ccl_topology(),
                    )
                    if x8 is not x4:
                        ttnn.deallocate(x8)
                    qkvzab = tpc.small_m_matmul(
                        xg,
                        self.tw["qkvz"],
                        S,
                        self.args.dim,
                        self.tw["qkvz"].shape[-1],
                        num_cores=44,
                        compute_cfg=self.cfg,
                        grid_w=getattr(self.args, "decode_grid_w", 8),
                        memory_config=_proj_mc,
                    )
                    ttnn.deallocate(xg)
                else:
                    qkvzab = tpc.all_gather_matmul_prefill(
                        x,
                        self.tw["qkvz"],
                        self.tt_ccl,
                        self.cfg,
                        self.args.ccl_topology(),
                        out_memory_config=_proj_mc,
                        act_bf8=getattr(self.args, "prefill_agmm_bf8", False),
                        config_override=tpc.agmm_config_override(self.args, x.shape[-2], "gdn_in"),
                    )
                qkvzab = ttnn.reshape(qkvzab, (1, S, qkvzab.shape[-1]))
            elif getattr(self.args, "proj_1d_decode", False) and S <= tpc.TILE_SIZE:
                # Decode: small-grid 1D matmul on the interleaved fused weight (beats the DRAM-sharded grid).
                qkvzab = tpc.matmul_1d_decode(
                    x,
                    self.tw["qkvz"],
                    self.args.gdn_qkvz_decode_1d_progcfg,
                    self.cfg,
                    out_memory_config=ttnn.L1_MEMORY_CONFIG if out_mc is not None else ttnn.DRAM_MEMORY_CONFIG,
                )
            else:
                qkvzab = self._col_proj(x, self.tw["qkvz"], self.args.gdn_qkvzab_progcfg, out_memory_config=_proj_mc)
            qkv = ttnn.slice(qkvzab, (0, 0, 0), (1, S, qz), memory_config=out_mc)
            # z (output gate) lives across the chunk kernel (gated = out_f * silu(z)); L1 z (6MB@S=2048)
            # clashes with the scan kernel CBs -> keep DRAM in chunk-prefill; decode (small S) keeps out_mc.
            _z_mc = ttnn.DRAM_MEMORY_CONFIG if (self._fuse_agmm and S > tpc.TILE_SIZE and not self._gdn_l1) else out_mc
            z = ttnn.slice(qkvzab, (0, 0, qz), (1, S, az), memory_config=_z_mc)
            # a,b end mid-tile; slicing straight from qkvzab untilizes the full 4120-wide tensor.
            # Grab the enclosing tile-aligned block once (no untilize), then split a/b from it (test_gdn_slice_opt).
            _ab_end = min(az + -(-2 * Nv // tpc.TILE_SIZE) * tpc.TILE_SIZE, qkvzab.shape[-1])  # 2*Nv up to a tile
            ab = ttnn.slice(qkvzab, (0, 0, az), (1, S, _ab_end), memory_config=out_mc)
            ttnn.deallocate(qkvzab)
            a = ttnn.slice(ab, (0, 0, 0), (1, S, Nv), memory_config=out_mc)
            b = ttnn.slice(ab, (0, 0, Nv), (1, S, 2 * Nv), memory_config=out_mc)
            ttnn.deallocate(ab)
            return qkv, z, a, b
        qkvz = self._col_proj(x, self.tw["qkvz"], self.args.gdn_qkvz_progcfg)
        qkv = ttnn.slice(qkvz, (0, 0, 0), (1, S, qz))
        z = ttnn.slice(qkvz, (0, 0, qz), (1, S, az))
        ttnn.deallocate(qkvz)
        ab = ttnn.linear(x, self.tw["ab"], compute_kernel_config=self.cfg, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        a = ttnn.slice(ab, (0, 0, 0), (1, S, Nv))
        b = ttnn.slice(ab, (0, 0, Nv), (1, S, 2 * Nv))
        ttnn.deallocate(ab)
        return qkv, z, a, b

    def forward_prefill(
        self,
        x,
        chunk_size=128,
        valid_len=None,
        capture_state=False,
        return_state=False,
        carry_state=True,
        sp=None,
        checkpoint=None,
        masks=None,
    ):
        """Causal chunk-prefill from scratch. x [1,1,T,dim]: K-sharded (dim/tp per device) when the
        fused in-proj AG-matmul path is active (``_fuse_agmm`` and T>TILE — the norm skips its
        post-AG); replicated otherwise. Output reduce-scattered.

        valid_len: real token count (rest is padding). capture_state: save rec/conv state for decode.
        return_state: when True (per-user batched prefill), return
        ``(output, final_state, conv_new_state)`` for one user's from-scratch B=1
        pass and skip all self.* writeback; the caller stitches per-user states via
        assemble_batched_state(). Single-sequence behavior is unchanged when False.
        carry_state: False: start from a zero recurrent/conv state and do not write the final state back
        (prefill-only callers that never continue the sequence); incompatible with capture_state/return_state.
        sp: tt/sp.py SeqParallel: x holds this mesh row's T tokens of a sequence split over the rows. The conv takes its
        history from the previous row and the recurrence entry state is chained over the rows (from zero state, single
        pass: needs carry_state=False, valid_len=None and the kda-conv / head-major-out / flat-qkv paths).
        checkpoint: a PrefillCheckpoint; the forward also computes the state after its first checkpoint.length tokens
        into ``prefill_checkpoint`` (carried single-sequence prefill only): chunk_gated_delta_rule runs in two calls
        split there, and one identity update chunk gives the checkpoint (_delta_rule_split).
        masks: a PrefillMasks in place of valid_len (carried single-sequence prefill only): the same masking from
        persistent device inputs, so that the forward can be captured in a trace that serves every valid_len.
        """
        tw, Nk, Nv, Dk, Dv = self.tw, self.Nk, self.Nv, self.Dk, self.Dv
        if len(x.shape) == 4:
            x = ttnn.reshape(x, (1, x.shape[-2], x.shape[-1]))
        T = x.shape[1]
        if masks is not None and (
            masks.T != T or valid_len is not None or sp is not None or return_state or not carry_state
        ):
            raise ValueError(
                f"prefill masks for {masks.T} rows need a carried single-sequence prefill of {T} rows without "
                f"valid_len (got valid_len={valid_len}, sp={sp is not None}, return_state={return_state}, "
                f"carry_state={carry_state})"
            )
        if checkpoint is not None:
            real = T if valid_len is None else valid_len
            short = not 0 < checkpoint.length < real
            if sp is not None or return_state or not carry_state or short:
                raise ValueError(
                    f"a prefill checkpoint after {checkpoint.length} tokens needs a carried single-sequence prefill "
                    f"of more tokens (got {real} real tokens, sp={sp is not None}, return_state={return_state}, "
                    f"carry_state={carry_state})"
                )
            if checkpoint.in_buffers and self.prefill_checkpoint_buffers is None:
                raise ValueError("a prefill checkpoint in persistent buffers needs alloc_prefill_trace_buffers first")
        if sp is not None:
            assert not carry_state and valid_len is None, "sequence parallelism is a from-zero-state single pass"
            assert self._gdn_kda_conv and self._gdn_fuse_out and self._gdn_flat_qkv, "sp needs kda conv + flat-qkv"
        # Pass the RAW valid_len (may be None) to the conv-FIR / seq kernels below — NOT a
        # `valid_len or T` coercion. A full chunk (valid_len is None) must take the kernels'
        # valid_len-None path (a static last-(K-1) slice for the conv state), which is trace-safe;
        # the valid_len-set path builds a one-hot via ttnn.from_torch (a host write) that TT_FATALs
        # ("Writes are not supported during trace capture") inside the captured chunk-outer trace.
        # Masked buckets still pass a real valid_len (< T) so their exact masking is unchanged, and
        # for a full chunk the None slice and the valid_len==T one-hot select the identical rows.

        # Cross-chunk carry (chunk-outer prefill): the recurrent + conv state continue from the
        # persistent buffers (zeroed at sequence start by reset_state_inplace, so a from-scratch
        # single pass reads zeros == None).
        # Per-user prefill (return_state) is always from scratch: must not carry the shared
        # batched buffer (other users' state) as its initial recurrent/conv state.
        assert carry_state or not capture_state, "carry_state=False drops the final state capture_state would save"
        assert carry_state or not return_state, "carry_state=False drops the final state return_state would return"
        carry = (not return_state) and carry_state
        if carry and self.conv_carry is None:
            self.reset_state()
        if not carry_state and self._zero_rec_f32 is None:
            # One-time host writes, so only ever reached eagerly (warm-up).
            if self.conv_states is None:
                self.reset_state()
            self._ensure_zero_rec_f32()

        # Prefill qkvzab in L1 (DRAM above S=2048): keeps proj + q/k/v/z/a/b resident for conv+gate prep.
        _L1 = tpc.prefill_act_mem(T, ttnn.L1_MEMORY_CONFIG)
        qkv, z, a, b = self._project_qkvzab(x, T, out_mc=_L1)
        if checkpoint is not None:
            # Every checkpoint is at least K - 1 tokens into this forward, so its history rows are all in qkv.
            ck_conv = ttnn.matmul(
                checkpoint.conv_select,
                qkv,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self._cfg_onehot,
            )

        # Causal conv + SiLU; conv_state = previous chunk's last K-1 inputs (None/zero from scratch).
        # q/k/v/beta/g stay DRAM — alive across chunk kernel; L1 crashes it.
        _cstate = self.conv_carry if carry else None
        kd = self.key_dim_tp
        if self._gdn_kda_conv and valid_len is None and masks is None:
            # KDA op: conv + SiLU + q/k/v split in one program; its outputs are already the three
            # token-major tensors the flat-qkv path wants (masked buckets keep the MAC FIR below).
            q, k, v, conv_new_state = self._kda_conv_prefill(
                qkv, T, _cstate, emit_state=carry_state, predecessor_fn=None if sp is None else sp.conv_predecessor
            )
            ttnn.deallocate(qkv)
            if self._gdn_flat_qkv:
                _qkv_head_dims = (Nk, Dk, Nv, Dv)
            else:
                q = ttnn.reshape(q, (1, T, Nk, Dk))
                k = ttnn.reshape(k, (1, T, Nk, Dk))
                v = ttnn.reshape(v, (1, T, Nv, Dv))
                _qkv_head_dims = None
        else:
            # The MAC FIR: masked buckets (their one-hot new_state selection) and QWEN_GDN_CONV=fir.
            conv, conv_new_state = _causal_conv1d_fir(
                qkv,
                None,
                None,
                self.K,
                self.mesh,
                # Conv in L1 (output freed before chunk kernel; new_state lands in DRAM internally)
                memory_config=_L1,
                conv_state=_cstate,
                weight_taps=tw["conv_taps"],
                bias_dev=None,
                valid_len=valid_len,
                new_state_select=None if masks is None else masks.conv_select,
            )
            ttnn.deallocate(qkv)
            if self._gdn_flat_qkv:
                # Flat q/k/v: adapter splits heads inside untilize
                q = ttnn.slice(conv, (0, 0, 0), (1, T, kd))
                k = ttnn.slice(conv, (0, 0, kd), (1, T, 2 * kd))
                v = ttnn.slice(conv, (0, 0, 2 * kd), (1, T, self.qkv_dim_tp))
                _qkv_head_dims = (Nk, Dk, Nv, Dv)
            else:
                q = ttnn.reshape(ttnn.slice(conv, (0, 0, 0), (1, T, kd)), (1, T, Nk, Dk))
                k = ttnn.reshape(ttnn.slice(conv, (0, 0, kd), (1, T, 2 * kd)), (1, T, Nk, Dk))
                v = ttnn.reshape(ttnn.slice(conv, (0, 0, 2 * kd), (1, T, self.qkv_dim_tp)), (1, T, Nv, Dv))
                _qkv_head_dims = None
            ttnn.deallocate(conv)
        # GQA late-expand: adapter L2-norms at Nk, expands to Nv after
        beta = ttnn.reshape(ttnn.sigmoid(b), (1, T, Nv))
        ttnn.deallocate(b)
        if e4c.CFG.gdn_gates:
            # E4x gdn_gates: fp32 g from fp32 a (lossless cast), fp32 dt_bias and fp32 -exp(A_log), as HF; the delta op
            # takes fp32 or bf16 gates (chunk_gdn check_gdn_gate) and reads g as given.
            a32 = ttnn.typecast(a, ttnn.float32, memory_config=e4c.DRAM)
            sp32 = _softplus_add(a32, tw["dt_bias32"])
            ttnn.deallocate(a32)
            g = ttnn.multiply(tw["neg_exp_A32"], sp32, memory_config=e4c.DRAM)
            ttnn.deallocate(sp32)
            g = ttnn.reshape(g, (1, T, Nv))
        else:
            g = ttnn.reshape(ttnn.multiply(tw["neg_exp_A"], _softplus_add(a, tw["dt_bias"])), (1, T, Nv))
        ttnn.deallocate(a)

        _init_state = self.rec_state if carry else (None if return_state else self._zero_rec_f32)
        _delta_head_dims = _qkv_head_dims
        if sp is not None:
            if sp.use_fold(T):
                # Fold: ONE batch-1 call on the augmented value v' = [0 | v] (Dv' = Dk + Dv) from S'_0 = [I | 0]; its final
                # state is [A | B] and its outputs [U | O0], see sp.py. Needs the delta op's num_key_heads.
                assert _qkv_head_dims is not None, "the sp fold needs flat q/k/v"
                v = sp.gdn_fold_v(v)
                _init_state = sp.gdn_identity_ab
                _delta_head_dims = (Nk, Dk, Nv, Dk + Dv)
            else:
                # Batch 2: real inputs from a zero state (O0, B) and v = 0 from an identity state (U, A), see sp.py.
                q, k, v, beta, g = sp.gdn_batch2(q, k, v, beta, g)
                _init_state = sp.gdn_init2

        # Fused chunk_gated_delta_rule; also used for masked valid_len.
        from models.demos.blackhole.qwen36.tt.gdn.fused_chunk import (
            chunk_gated_delta_rule_fused_adapter,
            fused_chunk_enabled,
        )

        _use_fused = fused_chunk_enabled()
        _delta_fn = chunk_gated_delta_rule_fused_adapter if _use_fused else chunk_gated_delta_rule_seq_adapter
        # const_tiles / program_config / wy_inverse only apply to the fused op; the seq adapter has none of them.
        _extra = (
            {
                "const_tiles": self._fused_const_tiles,
                "program_config": self.gdn_program_config,
                "wy_inverse": self.gdn_wy_inverse,
            }
            if _use_fused
            else {}
        )
        _call = dict(
            chunk_size=chunk_size,
            scale=self.scale,
            device=self.mesh,
            cached_masks=self.chunk_seq_masks,
            qkv_head_dims=_delta_head_dims,
            return_o_bh=self._gdn_fuse_out,
            **_extra,
        )
        if checkpoint is not None:
            o, final_state, ck_rec = self._delta_rule_split(
                _delta_fn, _call, (q, k, v, beta, g), _init_state, checkpoint, valid_len, masks
            )
            if checkpoint.in_buffers:
                # A replay must find its checkpoint where the previous one was: copy into the persistent buffers.
                rec_buf, conv_buf = self.prefill_checkpoint_buffers
                ttnn.copy(ck_rec, rec_buf)
                ttnn.copy(ck_conv, conv_buf)
                ttnn.deallocate(ck_rec)
                ttnn.deallocate(ck_conv)
                ck_rec, ck_conv = rec_buf, conv_buf
            self._keep_prefill_checkpoint(ck_rec, ck_conv)
        else:
            if masks is not None:
                _call["masks"] = (masks.gate_mask, masks.qkv_mask)
            o, final_state = _delta_fn(q, k, v, beta, g, initial_state=_init_state, valid_len=valid_len, **_call)
        B, D = 1, self.qkv_dim_tp
        captured = None
        if sp is not None:
            # SP: the final state is only A and B of this row's slice; chain the rows' transforms into the entry
            # state and add its contribution to the outputs. Nothing is written back (from-zero-state single pass).
            if sp.use_fold(T):
                entry = sp.gdn_entry_state_fold(final_state, local_rows=T)
                o = sp.gdn_combine_fold(o, entry)
            else:
                entry = sp.gdn_entry_state(final_state, local_rows=T)
                o = sp.gdn_combine(o, entry)
        elif return_state:
            # Per-user prefill: return this user's state for assemble_batched_state to stitch
            # into the batched buffers. No self.* writeback; tensors are not deallocated here.
            captured = (final_state, conv_new_state)
        elif not carry_state:
            # Prefill-only caller: the state is never read again, so skip the writeback.
            ttnn.deallocate(final_state)
            if conv_new_state is not None:
                ttnn.deallocate(conv_new_state)
        else:
            # ---- Carry recurrent + conv state for the NEXT chunk (chunk-outer prefill). ----
            # In place (ttnn.copy) so the addresses the prefill/decode traces
            # baked in stay valid across execute_trace replays and across sequences.
            ttnn.copy(final_state, self.rec_state)
            ttnn.deallocate(final_state)
            ttnn.copy(conv_new_state, self.conv_carry)  # [1, K-1, D] last-K-1 conv inputs
            # ---- Finalize the decode conv window (last chunk / short prompt). ----
            # conv_states[1..K-1] = the last K-1 real conv inputs; [0] is the (shifted-out) zero.
            # Harmless to refresh every chunk — the last chunk's values are the ones decode reads.
            if capture_state:
                if self.conv_states is None:
                    self.reset_state()
                if self._zero_conv0 is not None:
                    ttnn.copy(self._zero_conv0, self.conv_states[0])
                else:
                    zero = ttnn.from_torch(
                        torch.zeros(1, B, D, dtype=torch.bfloat16),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.mesh,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                    )
                    ttnn.copy(zero, self.conv_states[0])
                    ttnn.deallocate(zero)
                for j in range(self.K - 1):
                    src = ttnn.reshape(ttnn.slice(conv_new_state, (0, j, 0), (1, j + 1, D)), (1, B, D))
                    ttnn.copy(src, self.conv_states[j + 1])
                # Prefill wrote the taps directly, so they are the truth and the [B,K,C] window
                # mirror is behind (_ensure_conv_win re-seeds it at the next eager spec seed).
                self._conv_taps_stale = False
                self._conv_win_stale = True
            ttnn.deallocate(conv_new_state)
        out = self._prefill_out_tail(o, z, T, o_head_major=self._gdn_fuse_out)
        if return_state:
            return out, captured[0], captured[1]
        return out

    def _prefill_out_tail(self, o, z, M, o_head_major, B=1):
        """Prefill out-projection tail on M token rows: per-head gated RMSNorm, SiLU(z) gate, row-parallel
        out-proj (column-parallel AGMM / fused MMRS / matmul + all-reduce) -> [1,1,M,dim(/tp)].

        o: the recurrence output. o_head_major=True: [B*Nv, M/B, Dv] head-major (return_o_bh=True); False: token-major
        [B, T, Nv, Dv] with B*T == M. z: [1, M, value_dim_tp] (consumed)."""
        tw, Nv, Dv = self.tw, self.Nv, self.Dv
        # Gated RMSNorm + SiLU(z); norm/flatten in L1, gated output in DRAM for out-proj
        _L1 = tpc.prefill_act_mem(M, ttnn.L1_MEMORY_CONFIG)  # DRAM above S=2048, as forward_prefill
        # E4x gated_norm: HiFi4 / fp32 dest / exact rms_norm (stock: the model's norm config)
        _gn_kw = dict(compute_kernel_config=e4c.GATED_NORM_CFG) if e4c.CFG.gated_norm else self._norm_kw
        if o_head_major:
            # Fuse adapter relayout with per-head rms_norm + head-flatten.
            # TILE-native head->token relayout (transpose + fold), dropping the
            # TILE->ROW_MAJOR->TILE round-trip. o is head-major (B,Nv,T,Dv).
            n = ttnn.rms_norm(
                o,
                weight=tw["norm_w"],
                epsilon=1e-6,
                memory_config=_L1,
                **_gn_kw,
            )
            ttnn.deallocate(o)
            n = ttnn.reshape(n, (B, Nv, M // B, Dv))
            # Fused head->token relayout: [B,Nv,T,Dv] -> [B,1,T,Nv*Dv] (rows stay user-major, token order).
            n = ttnn.experimental.nlp_concat_heads(n, memory_config=_L1)
            out_f = ttnn.reshape(n, (1, M, self.value_dim_tp))
        else:
            out_n = ttnn.rms_norm(
                o,
                weight=tw["norm_w"],
                epsilon=1e-6,
                memory_config=_L1,
                **_gn_kw,
            )
            ttnn.deallocate(o)
            out_f = ttnn.reshape(out_n, (1, M, self.value_dim_tp), memory_config=_L1)
            ttnn.deallocate(out_n)
        if self._out_colpar_prefill:
            # Column-parallel out-proj: the gate multiply emits the AGMM input directly as bf16 (the
            # only numerics change vs the fp32 MMRS arm: activation quantized to bf16 before the
            # matmul, as every other projection in the model already does).
            _bf8 = getattr(self.args, "prefill_agmm_bf8", False)
            # prefill_options.gdn_gated_bf8 (with the bf8 AGMM): the gate multiply emits the bf8 the gather sends
            _gdt = ttnn.bfloat8_b if (_bf8 and tpc.prefill_options(self.args).gdn_gated_bf8) else ttnn.bfloat16
            if e4c.CFG.gated_norm:  # E4x gated_norm
                gated = _e4x_silu_mul(out_f, z, _L1, _gdt)
            else:
                gated = _silu_mul(out_f, z, _L1, dtype=_gdt)
            ttnn.deallocate(out_f)
            ttnn.deallocate(z)
            # TODO(#57458): switch to the op's barrier_semaphore once it is wired up (see tpc.agmm_gather_buffer).
            out = tpc.all_gather_matmul_prefill(
                gated,
                tw["out_colpar"],
                self.tt_ccl,
                self.cfg,
                self.args.ccl_topology(),
                out_memory_config=_L1,
                persistent_output_buffer=tpc.agmm_gather_buffer(self.tt_ccl, gated, act_bf8=_bf8),
                act_bf8=_bf8,
                config_override=tpc.agmm_config_override(self.args, gated.shape[-2], "gdn_out"),
            )
            ttnn.deallocate(gated)
            return out
        if e4c.CFG.gated_norm:
            gated = _e4x_silu_mul(out_f, z, ttnn.DRAM_MEMORY_CONFIG, out_f.dtype)
        else:
            gated = _silu_mul(out_f, z, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(out_f)
        ttnn.deallocate(z)
        # Prefill: fused out-proj matmul + reduce-scatter (matmul_reduce_scatter_async), flag-gated.
        if self._fuse_out_mmrs_prefill:
            x_out = ttnn.reshape(gated, (1, 1, M, gated.shape[-1]))
            # fp32 output is load-bearing: o_proj is row-parallel, so the RS SUMS 4 per-device partials
            # across devices — bf16 there tanks PCC to ~0.69 even at ISL 2048 (test_oproj_dtype_isl). Keep fp32.
            out = tpc.matmul_reduce_scatter_prefill(
                x_out, tw["out"], self.tt_ccl, self.cfg, self.args.ccl_topology(), self.args.num_devices, ttnn.float32
            )
            ttnn.deallocate(gated)
            return out
        partial = self._row_proj(gated, tw["out"])
        ttnn.deallocate(gated)
        partial = ttnn.reshape(partial, (1, 1, M, partial.shape[-1]))
        return tpc.tp_reduce_scatter(
            partial, self.mesh, self.tt_ccl, self.args, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def alloc_group_scratch(self, Bg, zero_rec=None):
        """Persistent state outputs of forward_prefill_group for a group of `Bg` rows, without touching the self.*
        bindings: ``rec`` [Bg, Nv, Dk, Dv] (fp32 unless QWEN35_GDN_STATE_BF16=1, the reset_state rule) and ``conv`` = K
        tensors [1, Bg, C] bf16 TILE (the conv_states format with Bg rows; conv[0] stays zero, conv[m] row u = row u's
        conv input at valid_len-K+m). ``zero_rec``: an optional shared read-only fp32 zero [Bg, Nv, Dk, Dv]. Host
        writes: call before any trace capture."""
        from types import SimpleNamespace

        rep = ttnn.ReplicateTensorToMesh(self.mesh)

        def z(shape, dtype):
            return ttnn.from_torch(
                torch.zeros(*shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=rep,
            )

        rec_dtype = ttnn.bfloat16 if os.environ.get("QWEN35_GDN_STATE_BF16") == "1" else ttnn.float32
        return SimpleNamespace(
            Bg=Bg,
            rec=z((Bg, self.Nv, self.Dk, self.Dv), rec_dtype),
            zero_rec=zero_rec if zero_rec is not None else z((Bg, self.Nv, self.Dk, self.Dv), ttnn.float32),
            conv=[z((1, Bg, self.qkv_dim_tp), ttnn.bfloat16) for _ in range(self.K)],
        )

    def forward_prefill_group(self, x, Bg, Tb, masks, scratch, chunk_size=128, init=None):
        """Prefill one row (Bg = 1) right-padded to the bucket Tb, resumed from a prefix state, in one trace-safe pass.

        x:       [1, 1, Tb, dim/tp] K-sharded like forward_prefill's.
        masks:   dict of PERSISTENT device tensors: "bg" [1,Tb,1] fp32 TILE (1 for t < valid_len), "qkv" the same
                 values in bf16 (the adapter's q/k/v mask, as PrefillMasks.qkv_mask), "conv_sel" [1,K-1,Tb] bf16 TILE
                 one-hot of the last K-1 real rows.
        scratch: alloc_group_scratch(1). Receives the row's final recurrent state (rec) and conv taps (conv[m] for
                 m = 1..K-1) IN PLACE; self.rec_state / conv_states / B are never touched.
        init:    the prefix state, {"rec": [1,Nv,Dk,Dv] fp32 initial state, "hist": [1,K-1,C] ROW_MAJOR conv history
                 (the prefix's last K-1 conv-input rows)}.
        Returns the gated, out-projected output [1, 1, Tb, dim(/tp)] (rows beyond valid_len are padding garbage).
        Allocates nothing persistent and uploads nothing from the host: trace-safe given warm-up (agmm gather buffers)
        and persistent masks/scratch/init."""
        from models.demos.blackhole.qwen36.tt.gdn.fused_chunk import (
            chunk_gated_delta_rule_fused_adapter,
            fused_chunk_enabled,
        )

        assert Bg == 1 and init is not None, "forward_prefill_group runs one row resumed from a prefix state (init)"
        assert fused_chunk_enabled() and self._gdn_kda_conv, "forward_prefill_group needs the fused chunk op + KDA conv"
        assert scratch.Bg == Bg, (scratch.Bg, Bg)
        Nk, Nv, Dk, Dv = self.Nk, self.Nv, self.Dk, self.Dv
        C, kd = self.qkv_dim_tp, self.key_dim_tp
        if len(x.shape) == 4:
            x = ttnn.reshape(x, (1, x.shape[-2], x.shape[-1]))
        M = x.shape[1]
        assert M == Bg * Tb, (M, Bg, Tb)

        # Projection (DRAM outputs; L1 under prefill_options.gdn_l1).
        qkv_f, z, a, b = self._project_qkvzab(x, M, out_mc=ttnn.L1_MEMORY_CONFIG if self._gdn_l1 else None)
        qkv = ttnn.reshape(qkv_f, (Bg, Tb, C))
        # the conv op takes the row's 3-row history directly ([1, K-1, C] ROW_MAJOR, this chip's channels)
        self._ensure_kda_consts()
        q, k, v, _ = kda_conv_prefill(
            qkv,
            Tb,
            init["hist"],
            self.tw["conv_taps"],
            (kd, kd, self.value_dim_tp),
            self._kda_actual_start,
            emit_state=False,
            chunk_cap=self.args.kda_conv_chunk_cap,
            memory_config=self._conv_out_mc,
        )
        conv_new_state = ttnn.matmul(
            masks["conv_sel"],
            qkv,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=exact_select_cfg(),
            dtype=ttnn.bfloat16,
        )
        ttnn.deallocate(qkv)
        if self._gdn_flat_qkv:
            _qkv_head_dims = (Nk, Dk, Nv, Dv)
        else:
            q = ttnn.reshape(q, (Bg, Tb, Nk, Dk))
            k = ttnn.reshape(k, (Bg, Tb, Nk, Dk))
            v = ttnn.reshape(v, (Bg, Tb, Nv, Dv))
            _qkv_head_dims = None
        beta = ttnn.reshape(ttnn.sigmoid(b), (Bg, Tb, Nv))
        ttnn.deallocate(b)
        g = ttnn.reshape(ttnn.multiply(self.tw["neg_exp_A"], _softplus_add(a, self.tw["dt_bias"])), (Bg, Tb, Nv))
        ttnn.deallocate(a)

        o, final_state = chunk_gated_delta_rule_fused_adapter(
            q,
            k,
            v,
            beta,
            g,
            chunk_size=chunk_size,
            scale=self.scale,
            initial_state=init["rec"],
            device=self.mesh,
            valid_len=None,
            qkv_head_dims=_qkv_head_dims,
            return_o_bh=self._gdn_fuse_out,
            const_tiles=self._fused_const_tiles,
            program_config=None,
            wy_inverse=self.gdn_wy_inverse,
            masks=(masks["bg"], masks["qkv"]),
        )

        # ---- state outputs, in place into the persistent scratch ----
        rec_src = (
            final_state if final_state.dtype == scratch.rec.dtype else ttnn.typecast(final_state, scratch.rec.dtype)
        )
        ttnn.copy(rec_src, scratch.rec)
        if rec_src is not final_state:
            ttnn.deallocate(rec_src)
        ttnn.deallocate(final_state)
        for m in range(1, self.K):
            src = ttnn.reshape(ttnn.slice(conv_new_state, (0, m - 1, 0), (Bg, m, C)), (1, Bg, C))
            ttnn.copy(src, scratch.conv[m])
        ttnn.deallocate(conv_new_state)

        return self._prefill_out_tail(o, z, M, o_head_major=self._gdn_fuse_out, B=Bg)

    def forward_prefill_collect(self, x, chunk_size=128, valid_len=None):
        """Per-user prefill that stashes this user's B=1 state for later assembly.

        Called once per user; finalize_pending() then stitches the collected states into the
        batched decode buffers. Returns the user's prefill output (needed for residual + MLP)."""
        out, rec, conv = self.forward_prefill(x, chunk_size=chunk_size, valid_len=valid_len, return_state=True)
        self._pending.append((rec, conv))
        return out

    def finalize_pending(self):
        """Assemble the per-user states collected by forward_prefill_collect into the batched
        decode buffers (row u = user u), then clear the accumulator."""
        assert self._pending, "finalize_pending called with no collected per-user states"
        rec_list = [r for (r, _) in self._pending]
        conv_list = [c for (_, c) in self._pending]
        self.assemble_batched_state(rec_list, conv_list)
        self._pending = []

    def assemble_batched_state(self, rec_list, conv_new_list):
        """Stitch B per-user prefill states (from forward_prefill(return_state=True)) into the
        batched decode buffers.

        rec_list[u]: [1, Nv, Dk, Dv] recurrent state; conv_new_list[u]: [1, K-1, qkv_dim_tp]
        last-(K-1) conv inputs. Row u of rec_state and conv_states[1..K-1] becomes user u's state;
        conv_states[0] is zeroed (shifted-out tap). ttnn has no in-place row write, so buffers are
        built by concat along the batch dim (rec: dim 0; conv: dim 1).

        The result is copied into the fixed-address buffers.
        """
        if self.rec_state is None:
            self.reset_state()
        assert len(rec_list) == self.B and len(conv_new_list) == self.B, "need one state per batch row"
        D = self.qkv_dim_tp
        rec_batched = ttnn.concat(rec_list, dim=0)  # [B, Nv, Dk, Dv]
        conv_states = [
            ttnn.from_torch(
                torch.zeros(1, self.B, D, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        ]
        for m in range(1, self.K):  # conv_states[m] row u = conv_new_list[u][:, m-1]
            rows = [
                ttnn.reshape(ttnn.slice(conv_new_list[u], (0, m - 1, 0), (1, m, D)), (1, 1, D)) for u in range(self.B)
            ]
            cs = ttnn.concat(rows, dim=1)  # [1, B, D]
            for r in rows:
                ttnn.deallocate(r)
            conv_states.append(cs)

        rec_src = (
            rec_batched
            if rec_batched.dtype == self.rec_state.dtype
            else ttnn.typecast(rec_batched, self.rec_state.dtype)
        )
        ttnn.copy(rec_src, self.rec_state)
        if rec_src is not rec_batched:
            ttnn.deallocate(rec_src)
        ttnn.deallocate(rec_batched)
        for m in range(self.K):
            ttnn.copy(conv_states[m], self.conv_states[m])
            ttnn.deallocate(conv_states[m])
        self._conv_taps_stale = False  # taps written from outside: the window mirror is now behind
        self._conv_win_stale = True
        for t in rec_list:
            ttnn.deallocate(t)
        for t in conv_new_list:
            ttnn.deallocate(t)

    # ------------------------------------------------------------------ #
    # Per-slot state edits for vLLM continuous batching.
    # ------------------------------------------------------------------ #
    # The demo prefills all B users up front and assembles the whole batch at
    # once (assemble_batched_state). vLLM instead prefills ONE user at a time
    # into its decode slot while the other rows are mid-decode, and condenses
    # the batch when a request finishes. GDN's recurrent+conv state is a fixed
    # [B,...] buffer indexed by physical slot (not paged), so both events need a
    # single-row edit that preserves the other (live) rows. ttnn has no in-place
    # row write, so — exactly like assemble_batched_state — these rebuild the
    # buffer by slice+concat and ttnn.copy the result back (the copy preserves
    # the decode trace's baked buffer address).
    def _slice_along(self, buf, dim, lo, hi):
        """ttnn.slice of buf along `dim` for indices [lo, hi), other dims kept full."""
        start = [0] * len(buf.shape)
        end = list(buf.shape)
        start[dim] = lo
        end[dim] = hi
        return ttnn.slice(buf, tuple(start), tuple(end))

    def _row_shard_memcfg(self, nhw, width):
        """L1 height-shard config for a rank-4 TILE tensor flattened to (nhw, width) rows.

        ``ttnn.experimental.slice_write`` writes directly into an interleaved TILE output only when
        its input is sharded; with an interleaved input it round-trips the output through ROW_MAJOR,
        which mints a new buffer and breaks any address a trace baked in. So every slice_write into
        a persistent buffer shards its source with this config.
        """
        grid_size = self.mesh.compute_with_storage_grid_size()
        assert (
            grid_size.x >= 8 and grid_size.y >= 6
        ), f"GDN state write needs an 8x6 core rectangle, got {grid_size.x}x{grid_size.y}"
        assert nhw % ttnn.TILE_SIZE == 0, f"GDN state write rows {nhw} is not tile-aligned"
        n_tiles = nhw // ttnn.TILE_SIZE

        # Prefer the tuned 8x6=48-core rectangle when the tile count divides by 48, which depends on
        # the per-device head count as well as B (Nv_tp=12: 48*B tiles; Nv_tp=8: 32*B, so only B a
        # multiple of 3; Nv_tp=6: 24*B). Otherwise use the largest core count that divides the tiles.
        if n_tiles % 48 == 0:
            num_cores = 48
            grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 5))})
        else:
            num_cores = max(c for c in range(1, min(48, grid_size.x * grid_size.y) + 1) if n_tiles % c == 0)
            grid = ttnn.num_cores_to_corerangeset(num_cores, grid_size, row_wise=True)

        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                grid,
                (nhw // num_cores, width),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )

    def _write_recurrent_state_prefix(self, new_rec, B):
        """Write active rows [0:B] without reading or copying idle rows."""
        shard_memcfg = self._row_shard_memcfg(B * self.Nv * self.Dk, self.Dv)
        src = (
            new_rec
            if new_rec.dtype == self.rec_state.dtype
            else ttnn.typecast(new_rec, self.rec_state.dtype, memory_config=ttnn.L1_MEMORY_CONFIG)
        )
        sharded = ttnn.to_memory_config(src, shard_memcfg)
        ttnn.experimental.slice_write(
            sharded,
            self.rec_state,
            [0, 0, 0, 0],
            [B, self.Nv, self.Dk, self.Dv],
            [1, 1, 1, 1],
        )
        ttnn.deallocate(sharded)
        if src is not new_rec:
            ttnn.deallocate(src)
        ttnn.deallocate(new_rec)

    def _write_index(self, buf, src, idx, dim):
        """Replace slice `idx` of `buf` along `dim` with `src` (extent 1 along `dim`), preserving
        the other slices, via an in-place copy into `buf`. Consumes `src` (and the temporary
        slices). `src` must already match `buf`'s dtype."""
        n = buf.shape[dim]
        if n == 1:
            ttnn.copy(src, buf)
            ttnn.deallocate(src)
            return
        parts = []
        if idx > 0:
            parts.append(self._slice_along(buf, dim, 0, idx))
        parts.append(src)
        if idx < n - 1:
            parts.append(self._slice_along(buf, dim, idx + 1, n))
        new = ttnn.concat(parts, dim=dim)
        ttnn.copy(new, buf)
        ttnn.deallocate(new)
        for p in parts:
            ttnn.deallocate(p)

    def write_slot(self, slot, rec, convs):
        """Write one user's B=1 prefill state into decode `slot`, preserving every other (live)
        row. The per-slot analogue of assemble_batched_state for vLLM continuous batching.

        rec:   [1, Nv, Dk, Dv] the user's recurrent state.
        convs: list of K [1, 1, qkv_dim_tp] the user's conv taps (conv_states[m] column). Unlike
               assemble_batched_state (which zeroes tap 0), every tap is written straight from the
               user's B=1 prefill state, so decode continues from exactly the produced shift register.
        Consumes rec and convs. Requires the batched buffers (allocate_kv_caches(batch_size=B))."""
        assert self.rec_state is not None and self.conv_states is not None, "batched GDN state not allocated"
        assert 0 <= slot < self.B, f"slot {slot} out of range [0,{self.B})"
        self.sync_conv_taps()  # read-modify-write of the taps: they must be current first
        rec_src = rec if rec.dtype == self.rec_state.dtype else ttnn.typecast(rec, self.rec_state.dtype)
        if rec_src is not rec:
            ttnn.deallocate(rec)
        self._write_index(self.rec_state, rec_src, slot, dim=0)
        for m in range(self.K):
            c = convs[m]
            c_src = c if c.dtype == self.conv_states[m].dtype else ttnn.typecast(c, self.conv_states[m].dtype)
            if c_src is not c:
                ttnn.deallocate(c)
            self._write_index(self.conv_states[m], c_src, slot, dim=1)
        self._conv_win_stale = True

    def remap_slots(self, remap):
        """Reindex the batched decode state after a vLLM batch condense: slot i takes the state
        previously at slot remap[i] (identity entries are no-ops). Mirrors
        seed_manager.apply_slot_remap for GDN's per-slot recurrent+conv state, which the plugin's
        slot_remap does not itself move. In-place copy into the fixed buffers (preserves the decode
        trace's baked addresses)."""
        idx = [int(remap[i]) for i in range(self.B)]
        if all(idx[i] == i for i in range(self.B)):
            return
        self.sync_conv_taps()  # read-modify-write of the taps: they must be current first
        self._gather_indices(self.rec_state, idx, dim=0)
        for m in range(self.K):
            self._gather_indices(self.conv_states[m], idx, dim=1)
        self._conv_win_stale = True

    def remap_spec_slots(self, remap):
        """remap_slots plus the spec state: each user's ring blocks (every token slot) and E_prev row move too."""
        idx = [int(remap[i]) for i in range(self.B)]
        if all(idx[i] == i for i in range(self.B)):
            return
        self.remap_slots(idx)
        if self._spec_ring is None:
            return
        B, Nv, Dk, Dv = self.B, self.Nv, self.Dk, self.Dv
        T = self._spec_shape[1]
        r4 = ttnn.reshape(self._spec_ring, (T, B * Nv, Dk, Dv))
        assert (
            r4.buffer_address() == self._spec_ring.buffer_address()
        ), "the rank-4 ring view copied instead of aliasing; the copy would land in a temporary"
        parts = [ttnn.slice(r4, (0, j * Nv, 0, 0), (T, (j + 1) * Nv, Dk, Dv)) for j in idx]
        new = ttnn.concat(parts, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for p in parts:
            ttnn.deallocate(p)
        ttnn.copy(new, r4)
        ttnn.deallocate(new)
        self._gather_indices(self._verify_win_buf, idx, dim=0)

    def _gather_indices(self, buf, idx, dim):
        """Rebuild `buf` so slice i along `dim` becomes old slice idx[i], then copy back in place.
        `new` is fully materialized before the copy, so gathering from `buf` into itself is safe."""
        rows = [self._slice_along(buf, dim, idx[i], idx[i] + 1) for i in range(len(idx))]
        new = ttnn.concat(rows, dim=dim)
        ttnn.copy(new, buf)
        ttnn.deallocate(new)
        for r in rows:
            ttnn.deallocate(r)

    def forward_prefill_batched(self, x, chunk_size=128, valid_lens=None, carry=False):
        """Batched prefill: all B users in one pass (no per-user Python loop).

        The chunk-seq GDN kernel scans a leading BH = B*H batch dim, each (user, head) row an
        independent causal scan, so B is a true batch dim (not a time concat). Runs projection /
        conv-FIR / chunk-parallel recurrence over [B, T, *] and writes straight into the batched
        decode buffers (rec_state[B,Nv,Dk,Dv], conv_states[*][1,B,D]); row u == user u.

        x:          [B, T, dim] replicated (all users padded to a common bucket length T).
        valid_lens: optional list of B real token counts (< T => right-padding masked per row);
                    None => every row is full length T.
        carry:      False (default) => from scratch (single-shot). True => CHUNK-OUTER carry: read
                    the recurrent state (self.rec_state) and conv left-context (self._batched_conv_carry)
                    from the previous chunk and write the updated ones back, so a long prompt can be
                    prefilled chunk-by-chunk over the batch. Mirrors the B=1 forward_prefill carry;
                    the caller zeroes rec_state (reset_state_inplace) + _batched_conv_carry at
                    sequence start, so the first chunk reads zeros (== from scratch).

        KERNEL CAP: gated_delta_attn_seq maps one BH = B*Nv_tp row per core and is L1-bound, so BH
        must stay <= ~32 (at TP=4, Nv_tp=8 => B <= 4). Larger B trips an L1 clash (B=8) or the
        kernel's `BH <= compute_grid` assert (B=32); B>4 would need grouped launches (groups <=4).
        The model currently prefills per-user instead (see prefill_paged_peruser).
        """
        if self.rec_state is None:
            self.reset_state()
        tw, Nk, Nv, Dk, Dv = self.tw, self.Nk, self.Nv, self.Dk, self.Dv
        if len(x.shape) == 4:
            x = ttnn.reshape(x, (x.shape[-3], x.shape[-2], x.shape[-1]))  # [.,B,T,dim] -> [B,T,dim]
        B, T = x.shape[0], x.shape[1]
        D = self.qkv_dim_tp

        # Route through the shared per-token projection (handles _fuse_ab/_fuse_agmm — required
        # when the caller's norm skipped its post-AG and x arrives K-sharded, e.g. prefill_paged_
        # grouped). A plain ttnn.linear(x, tw["qkvz"]) here would (a) mismatch the K-sharded width
        # against the fused-weight's full-K height, and (b) KeyError on tw["ab"], which doesn't
        # exist when _fuse_ab folds a/b into tw["qkvz"]. Flatten the batch dim into the token dim
        # (the projection is per-token; user boundaries don't matter to a linear layer) since
        # _project_qkvzab's slicing assumes a leading dim of 1.
        x_flat = ttnn.reshape(x, (1, B * T, x.shape[-1]))
        qkv_flat, z_flat, a_flat, b_flat = self._project_qkvzab(x_flat, B * T, out_mc=ttnn.DRAM_MEMORY_CONFIG)
        qkv = ttnn.reshape(qkv_flat, (B, T, D))
        z = ttnn.reshape(z_flat, (B, T, self.qkvz_dim_tp - D))
        a = ttnn.reshape(a_flat, (B, T, Nv))
        b = ttnn.reshape(b_flat, (B, T, Nv))

        # FIR causal conv1d + SiLU over each user's sequence (per-row valid_len picks each user's
        # decode conv window). Chunk-outer carry: left-context = previous chunk's last K-1 inputs.
        if carry and getattr(self, "_batched_conv_carry", None) is None:
            # First chunk of a chunk-outer prefill: zeroed left-context (== from scratch).
            self._batched_conv_carry = ttnn.from_torch(
                torch.zeros(B, self.K - 1, D, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        conv_carry_in = self._batched_conv_carry if carry else None
        conv, conv_new_state = _causal_conv1d_fir(
            qkv,
            None,
            None,
            self.K,
            self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            conv_state=conv_carry_in,
            weight_taps=tw["conv_taps"],
            bias_dev=None,
            valid_len=valid_lens,
        )
        ttnn.deallocate(qkv)

        kd = self.key_dim_tp
        # Flat token-major q/k/v (no host head-split / GQA): the fused op does in-kernel L2-norm and
        # GQA (Nk->Nv) from qkv_head_dims, matching the single-user forward_prefill fused path.
        q = ttnn.slice(conv, (0, 0, 0), (B, T, kd))
        k = ttnn.slice(conv, (0, 0, kd), (B, T, 2 * kd))
        v = ttnn.slice(conv, (0, 0, 2 * kd), (B, T, D))
        ttnn.deallocate(conv)

        beta = ttnn.reshape(ttnn.sigmoid(b), (B, T, Nv))
        ttnn.deallocate(b)
        g = ttnn.reshape(ttnn.multiply(tw["neg_exp_A"], _softplus_add(a, tw["dt_bias"])), (B, T, Nv))
        ttnn.deallocate(a)

        # Chunk-parallel recurrence over the BH = B*Nv batch (each row an independent scan). Fused
        # chunk_gated_delta_rule (same op as single-user prefill); per-row valid_lens mask each user.
        from models.demos.blackhole.qwen36.tt.gdn.fused_chunk import (
            chunk_gated_delta_rule_fused_adapter,
            fused_chunk_enabled,
        )

        _use_fused = fused_chunk_enabled()
        _delta_fn = chunk_gated_delta_rule_fused_adapter if _use_fused else chunk_gated_delta_rule_seq_adapter
        _extra = (
            {
                "const_tiles": self._fused_const_tiles,
                "program_config": self.gdn_program_config,
                "wy_inverse": self.gdn_wy_inverse,
            }
            if _use_fused
            else {}
        )
        o, final_state = _delta_fn(
            q,
            k,
            v,
            beta,
            g,
            chunk_size=chunk_size,
            scale=self.scale,
            initial_state=self.rec_state if carry else None,
            device=self.mesh,
            cached_masks=self.chunk_seq_masks,
            valid_len=valid_lens,
            qkv_head_dims=(Nk, Dk, Nv, Dv),
            **_extra,
        )

        # ---- write the batched decode state directly (row u == user u) ----
        rec_src = (
            final_state
            if final_state.dtype == self.rec_state.dtype
            else ttnn.typecast(final_state, self.rec_state.dtype)
        )
        ttnn.copy(rec_src, self.rec_state)
        if rec_src is not final_state:
            ttnn.deallocate(rec_src)
        ttnn.deallocate(final_state)
        # conv_states[0] = shifted-out zero; conv_states[m] row u = conv_new_state[u, m-1].
        zero0 = ttnn.from_torch(
            torch.zeros(1, B, D, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        new_conv = [zero0]
        for m in range(1, self.K):
            cs = ttnn.reshape(ttnn.slice(conv_new_state, (0, m - 1, 0), (B, m, D)), (1, B, D))  # [1,B,D]
            new_conv.append(cs)
        if carry:
            # Preserve this chunk's last K-1 inputs as the next chunk's left-context (replace the
            # buffer just consumed by the FIR above).
            if conv_carry_in is not None:
                ttnn.deallocate(conv_carry_in)
            self._batched_conv_carry = conv_new_state  # [B, K-1, D]
        else:
            ttnn.deallocate(conv_new_state)
        for m in range(self.K):
            ttnn.copy(new_conv[m], self.conv_states[m])
            ttnn.deallocate(new_conv[m])
        self._conv_taps_stale = False  # taps written from outside: the window mirror is now behind
        self._conv_win_stale = True

        # ---- output (gated RMSNorm + SiLU(z) gate + row-parallel out proj + all-reduce) ----
        out_n = ttnn.rms_norm(o, weight=tw["norm_w"], epsilon=1e-6)
        ttnn.deallocate(o)
        out_f = ttnn.reshape(out_n, (B, T, self.value_dim_tp))
        ttnn.deallocate(out_n)
        gated = ttnn.multiply(out_f, ttnn.silu(z))
        ttnn.deallocate(out_f)
        ttnn.deallocate(z)
        partial = ttnn.linear(gated, tw["out"], compute_kernel_config=self.cfg, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(gated)
        partial = ttnn.reshape(partial, (1, B, T, partial.shape[-1]))
        return tt_all_reduce(
            partial,
            self.mesh,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=self.args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **tpc.prefill_rs_kwargs(self.args),
        )

    def forward_decode(self, x):
        if self.state_blocks is not None:
            return self._forward_decode_blocks(x)
        tw, Nk, Nv, Dk, Dv = self.tw, self.Nk, self.Nv, self.Dk, self.Dv
        Bmax = self.B
        _L1 = ttnn.L1_MEMORY_CONFIG  # keep decode conv→recurrence→norm/gate chain L1-resident
        if self.conv_states is None:
            self.reset_state()
        if len(x.shape) == 4:
            x = ttnn.reshape(x, (1, x.shape[-2], x.shape[-1]))

        # Active decode width, taken from the input. Normally == Bmax. BUCKETED decode: a request
        # feeds B<Bmax tokens and the whole step runs on state rows [0:B]; idle rows [B:Bmax] are
        # preserved. Conv taps are per-channel (broadcast over batch), so the conv weighted-sum
        # works at any width. The B==Bmax path is byte-identical to before.
        B = x.shape[-2]

        qkv, z, a, b = self._project_qkvzab(x, B, out_mc=_L1)

        # Conv1d shift-register + weighted sum + SiLU.
        # The K taps below ARE the shift register, so they must be current: a preceding fullbatch
        # verify advanced only the [B,K,C] window mirror. No-op (zero device ops, so trace-safe)
        # unless a spec verify actually ran — see sync_conv_taps.
        self.sync_conv_taps()
        st = self.conv_states
        if B < Bmax:
            # Bucketed decode: active requests occupy a contiguous prefix [0:B]; idle rows [B:Bmax]
            # hold no live request (a slot is re-initialized by prefill/write_slot when reused), so
            # they are don't-care. Pad the width-B new input up to Bmax and run the SAME full-width
            # shift-register as below -- the conv sum's active rows [0:B] are exact and the downstream
            # q/k/v slices take [0:B]. This keeps the op COUNT identical to the baseline path (just a
            # single pad), vs a per-row slice/concat that added ~4*K ops/layer and erased the width win.
            qkv = _replace(qkv, ttnn.pad(qkv, [(0, 0), (0, Bmax - B), (0, 0)], value=0.0, memory_config=_L1))
        for j in range(self.K - 1):
            ttnn.copy(st[j + 1], st[j])
        ttnn.copy(qkv, st[self.K - 1])
        self._conv_win_stale = True  # decode shifted the taps; the window mirror is now behind
        ttnn.deallocate(qkv)
        conv = ttnn.multiply(st[0], tw["conv_taps"][0], memory_config=_L1)
        for j in range(1, self.K):
            conv = ttnn.mac(st[j], tw["conv_taps"][j], conv)
        conv = ttnn.silu(conv, memory_config=_L1)

        kd = self.key_dim_tp
        q = ttnn.reshape(ttnn.slice(conv, (0, 0, 0), (1, B, kd)), (B, Nk, Dk))
        k = ttnn.reshape(ttnn.slice(conv, (0, 0, kd), (1, B, 2 * kd)), (B, Nk, Dk))
        v = ttnn.reshape(ttnn.slice(conv, (0, 0, 2 * kd), (1, B, self.qkv_dim_tp)), (B, Nv, Dv))
        ttnn.deallocate(conv)

        # GQA expand Q/K Nk→Nv; recurrence L2-norms + scales internally
        rf = Nv // Nk
        q = ttnn.repeat_interleave(q, rf, dim=1)
        k = ttnn.repeat_interleave(k, rf, dim=1)
        # Decode: hand q/k/v to the recurrent kernel in L1. The kernel typecasts + does a LOCAL
        # l2-norm (no cross-device gather), so placement is output-neutral here (unlike SDPA-q,
        # which hard-requires DRAM, and unlike the residual→DistributedNorm all-gather).
        q = ttnn.reshape(q, (B, 1, Nv, Dk), memory_config=_L1)
        k = ttnn.reshape(k, (B, 1, Nv, Dk), memory_config=_L1)
        v = ttnn.reshape(v, (B, 1, Nv, Dv), memory_config=_L1)

        beta = ttnn.reshape(ttnn.sigmoid(b, memory_config=_L1), (B, 1, Nv))
        ttnn.deallocate(b)
        g = ttnn.multiply(tw["neg_exp_A"], _softplus_add(a, tw["dt_bias"]), memory_config=_L1)
        ttnn.deallocate(a)
        g = ttnn.reshape(g, (B, 1, Nv))

        # fp32 decode step by default (QWEN35_GDN_DECODE_BF16=1 reverts)
        init_state = self.rec_state if B == Bmax else self._slice_along(self.rec_state, 0, 0, B)
        if self.use_fused_recurrent_decode:
            # Spec-decode path. The whole recurrence (decay->k.S->delta->outer->q.S) is ONE fused
            # device op rather than the ~13-op composite: 0.345 vs 0.541 ms, and closer to the FLA
            # reference (PCC 0.999991 vs 0.999981). Decode runs under trace, so the dispatch saving
            # is small — the reason spec decode selects it is CONSISTENCY. Spec verify advances GDN
            # with this same op, so decode and verify must use identical math or every greedy
            # near-tie flips between them and acceptance drops (measured 2.82 -> 2.00 /3 when the
            # two paths disagreed at ~1e-5).
            assert B == Bmax, "fused recurrent decode path supports full-batch only (spec decode)"
            o, new_rec = fused_recurrent_gated_delta_rule_ttnn(
                q,
                k,
                v,
                beta,
                g,
                scale=self.scale,
                initial_state=self.rec_state,
                device=self.mesh,
                high_precision=(os.environ.get("QWEN35_GDN_DECODE_BF16") != "1"),
            )
        else:
            o, new_rec = recurrent_gated_delta_rule_decode_ttnn(
                q,
                k,
                v,
                beta,
                g,
                scale=self.scale,
                initial_state=init_state,
                device=self.mesh,
                high_precision=(os.environ.get("QWEN35_GDN_DECODE_BF16") != "1"),
            )
        if init_state is not self.rec_state:
            ttnn.deallocate(init_state)
        # In-place update preserves rec_state address for decode trace replay
        if B == Bmax:
            ttnn.copy(new_rec, self.rec_state)
            ttnn.deallocate(new_rec)
        else:
            self._write_recurrent_state_prefix(new_rec, B)

        out_r = ttnn.reshape(o, (B, Nv, Dv))
        out_n = ttnn.rms_norm(out_r, weight=tw["norm_w"], epsilon=1e-6, memory_config=_L1)  # gated norm (no +1)
        ttnn.deallocate(out_r)
        out_f = ttnn.reshape(out_n, (1, B, self.value_dim_tp))
        ttnn.deallocate(out_n)
        gated = _silu_mul(out_f, z, _L1)
        ttnn.deallocate(out_f)
        ttnn.deallocate(z)

        partial = self._row_proj(gated, tw["out"])
        ttnn.deallocate(gated)
        partial = ttnn.reshape(partial, (1, 1, B, partial.shape[-1]))
        out = tt_all_reduce(
            partial,
            self.mesh,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=self.args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return out

    def _forward_decode_blocks(self, x):
        """Decode rows [0, B) on the state in vLLM KV cache blocks: ONE gdn_decode_step does the causal conv on the
        packed history, the gates, the recurrence and the gated norm, reading and writing the pages that
        state_blocks.idx names for each row. Then the out-projection and all-reduce of forward_decode."""
        tw, sb = self.tw, self.state_blocks
        if len(x.shape) == 4:
            x = ttnn.reshape(x, (1, x.shape[-2], x.shape[-1]))
        B = x.shape[-2]
        qkvzab = tpc.matmul_1d_decode(
            x, tw["qkvz"], self.args.gdn_qkvz_decode_1d_progcfg, self.cfg, out_memory_config=ttnn.L1_MEMORY_CONFIG
        )
        qkvzab = ttnn.reshape(qkvzab, (1, B, qkvzab.shape[-1]))  # [q | k | v | z | a | b] rows
        gated = ttnn.experimental.gdn.gdn_decode_step(
            qkvzab,
            tw["dt_bias_fp32"],
            tw["neg_exp_A_fp32"],
            sb.rec_k,
            tw["norm_w_1d"],
            self.Nv,
            self.Nk,
            self.Dk,
            self.Dv,
            scale=self.scale,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            output_dtype=ttnn.bfloat16,
            conv_hist=sb.hist,
            conv_taps=tw["conv_taps_packed"],
            qkvz_dim=self.qkvz_dim_tp,
            fast_mode=True,
            fp32_state=True,
            state_page_idx=sb.idx,
            **({} if sb.rec_v is None else {"state_pool2": sb.rec_v}),
        )  # [1, B, Nv * Dv]
        ttnn.deallocate(qkvzab)
        partial = self._row_proj(gated, tw["out"])
        ttnn.deallocate(gated)
        partial = ttnn.reshape(partial, (1, 1, B, partial.shape[-1]))
        return tt_all_reduce(
            partial,
            self.mesh,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=self.args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    # ------------------------------------------------------------------ #
    # Batched (multi-user) speculative verify
    # ------------------------------------------------------------------ #
    # One verify advances B users x T = K+1 candidate rows in one pass over the 32-row decode tile
    # (user-major: row u*T + j). Nothing commits here: the recurrent op writes every token's state
    # into a persistent ring and the conv window keeps every candidate's shift register, so the host
    # commits by handing the next replay selectors (state_blk_idx, conv_sel).
    #
    # Everything the body touches is persistent and allocated by prepare_spec_verify: the body runs
    # under a captured trace, where a first-time allocation or host write would either TT_FATAL at
    # capture or bake a throwaway address into the replay.

    def prepare_spec_verify(self, n_users, T):
        """Allocate the persistent buffers a batched spec verify reads and writes.

        n_users must be the full decode batch (the ring, the window and the row packing are all
        sized by it) and n_users * T must fit the one 32-row decode tile every decode matmul,
        head-split and norm config in this stack assumes.

        Allocates (idempotent for the same (n_users, T); a different shape frees and reallocates):
          _spec_ring      fp32 TILE DRAM [T*B*Nv, Dk, Dv]  per-token state ring (op writes in place)
          _verify_win_buf bf16 TILE DRAM [B, K-1+T, C]     E_prev, the conv window
          _conv_win_buf   bf16 TILE DRAM [B, K, C]         the durable shift register
          _spec_win_pad   bf16 TILE DRAM [B, T-1, C]       zero tail for the seed (T > 1 only)

        Call it eagerly, before the verify warmup pass, so the warmup compiles every program the
        captured body replays.
        """
        assert n_users == self.B, f"spec verify runs the whole decode batch: n_users={n_users}, B={self.B}"
        assert T >= 1, f"T must be at least 1, got {T}"
        assert (
            n_users * T <= tpc.TILE_SIZE
        ), f"{n_users} users x {T} rows = {n_users * T} exceeds the {tpc.TILE_SIZE}-row decode tile"
        if self.conv_states is None:
            self.reset_state()
        if self._spec_shape == (n_users, T):
            self._ensure_conv_win()
            return
        self._release_spec_bufs()
        B, Nv, Dk, Dv, K, C = self.B, self.Nv, self.Dk, self.Dv, self.K, self.qkv_dim_tp
        mc, cdt = ttnn.DRAM_MEMORY_CONFIG, self.conv_states[0].dtype
        # fp32 unconditionally: the fused op's ring mode reads and writes fp32 state blocks.
        self._spec_ring = ttnn.zeros(
            [T * B * Nv, Dk, Dv], device=self.mesh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=mc
        )
        self._verify_win_buf = ttnn.zeros(
            [B, K - 1 + T, C], device=self.mesh, dtype=cdt, layout=ttnn.TILE_LAYOUT, memory_config=mc
        )
        self._spec_win_pad = (
            None
            if T == 1
            else ttnn.zeros([B, T - 1, C], device=self.mesh, dtype=cdt, layout=ttnn.TILE_LAYOUT, memory_config=mc)
        )
        self._spec_shape = (n_users, T)
        self._ensure_conv_win()

    def seed_spec_state(self):
        """Load the live decode state into the spec buffers so the first replay can run with mi = 0.

        rec_state -> ring token slot 0 (blocks [0, B*Nv), where a mi = 0 state_blk_idx points); the
        conv shift register -> the first K rows of E_prev (a mi = 0 conv_sel reads them as concat
        rows 1 .. K-1). The window's remaining T-1 rows are zero padding no mi = 0 selector reaches.
        """
        assert self._spec_ring is not None, "seed_spec_state before prepare_spec_verify"
        B, Nv, Dk, Dv = self.B, self.Nv, self.Dk, self.Dv
        T = self._spec_shape[1]
        # 4D views: slice_write needs input/output/bounds at equal rank and a rank-4 sharded input,
        # and adding a leading unit dim to a TILE tensor is a pure view (same buffer, so the write
        # lands in the ring itself).
        src = ttnn.reshape(self.rec_state, (1, B * Nv, Dk, Dv))
        cast = None if src.dtype == ttnn.float32 else ttnn.typecast(src, ttnn.float32)
        sharded = ttnn.to_memory_config(src if cast is None else cast, self._row_shard_memcfg(B * Nv * Dk, Dv))
        if cast is not None:
            ttnn.deallocate(cast)
        ring4 = ttnn.reshape(self._spec_ring, (1, T * B * Nv, Dk, Dv))
        assert (
            ring4.buffer_address() == self._spec_ring.buffer_address()
        ), "the rank-4 ring view copied instead of aliasing; slice_write would write to a temporary"
        ttnn.experimental.slice_write(sharded, ring4, [0, 0, 0, 0], [1, B * Nv, Dk, Dv], [1, 1, 1, 1])
        ttnn.deallocate(sharded)
        self.sync_conv_win()  # taps are the truth outside the spec loop; mirror them into the window
        full = (
            self._conv_win_buf
            if self._spec_win_pad is None
            else ttnn.concat([self._conv_win_buf, self._spec_win_pad], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        )
        ttnn.copy(full, self._verify_win_buf)  # full-shape copy: _verify_win_buf keeps its address
        if full is not self._conv_win_buf:
            ttnn.deallocate(full)
        self._conv_taps_stale, self._conv_win_stale = False, False

    def seed_spec_rows(self, rows):
        """seed_spec_state for the users in ``rows`` only; every other user's ring blocks and E_prev row are kept.
        One fixed program per user offset: warm every user before trace capture."""
        assert self._spec_ring is not None, "seed_spec_rows before prepare_spec_verify"
        Nv, Dk, Dv, K, C = self.Nv, self.Dk, self.Dv, self.K, self.qkv_dim_tp
        T = self._spec_shape[1]
        rows = {int(u) for u in rows}
        self.sync_conv_win()
        ring_parts = {}
        for u in sorted(rows):
            s = ttnn.slice(self.rec_state, (u, 0, 0, 0), (u + 1, Nv, Dk, Dv))
            if s.dtype != ttnn.float32:
                c = ttnn.typecast(s, ttnn.float32)
                ttnn.deallocate(s)
                s = c
            ring_parts[u] = s
        full = (
            self._conv_win_buf
            if self._spec_win_pad is None
            else ttnn.concat([self._conv_win_buf, self._spec_win_pad], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        )
        e_parts = {u: ttnn.slice(full, (u, 0, 0), (u + 1, K - 1 + T, C)) for u in sorted(rows)}
        self._write_spec_rows(ring_parts, e_parts)
        if full is not self._conv_win_buf:
            ttnn.deallocate(full)
        self._conv_taps_stale, self._conv_win_stale = False, False

    def _write_spec_rows(self, ring_parts, e_parts):
        """Write per-user device tensors ([1, Nv, Dk, Dv] fp32 / [1, K-1+T, C]) into ring slot 0 / the E_prev row;
        users not given keep theirs. Deallocates the given tensors."""
        assert self._spec_ring is not None, "_write_spec_rows before prepare_spec_verify"
        B, Nv, Dk, Dv, K, C = self.B, self.Nv, self.Dk, self.Dv, self.K, self.qkv_dim_tp
        T = self._spec_shape[1]
        ring4 = ttnn.reshape(self._spec_ring, (1, T * B * Nv, Dk, Dv))
        assert (
            ring4.buffer_address() == self._spec_ring.buffer_address()
        ), "the rank-4 ring view copied instead of aliasing; slice_write would write to a temporary"
        parts = [
            ring_parts[u] if u in ring_parts else ttnn.slice(ring4, (0, u * Nv, 0, 0), (1, (u + 1) * Nv, Dk, Dv))
            for u in range(B)
        ]
        blk0 = ttnn.concat(parts, dim=1)
        for s in parts:
            ttnn.deallocate(s)
        sharded = ttnn.to_memory_config(blk0, self._row_shard_memcfg(B * Nv * Dk, Dv))
        ttnn.deallocate(blk0)
        ttnn.experimental.slice_write(sharded, ring4, [0, 0, 0, 0], [1, B * Nv, Dk, Dv], [1, 1, 1, 1])
        ttnn.deallocate(sharded)
        eparts = [
            e_parts[u] if u in e_parts else ttnn.slice(self._verify_win_buf, (u, 0, 0), (u + 1, K - 1 + T, C))
            for u in range(B)
        ]
        new = ttnn.concat(eparts, dim=0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for e in eparts:
            ttnn.deallocate(e)
        ttnn.copy(new, self._verify_win_buf)
        ttnn.deallocate(new)

    def save_spec_user(self, u):
        """Host copy of user u's ring blocks (every slot) and E_prev row.

        Returns ([D*T, Nv, Dk, Dv], [D, K-1+T, C]); D = devices.
        """
        assert self._spec_ring is not None, "save_spec_user before prepare_spec_verify"
        B, Nv, Dk, Dv, K, C = self.B, self.Nv, self.Dk, self.Dv, self.K, self.qkv_dim_tp
        T = self._spec_shape[1]
        r4 = ttnn.reshape(self._spec_ring, (T, B * Nv, Dk, Dv))
        ring_dev = ttnn.slice(r4, (0, u * Nv, 0, 0), (T, (u + 1) * Nv, Dk, Dv))
        e_dev = ttnn.slice(self._verify_win_buf, (u, 0, 0), (u + 1, K - 1 + T, C))
        comp = ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        ring, e = ttnn.to_torch(ring_dev, mesh_composer=comp), ttnn.to_torch(e_dev, mesh_composer=comp)
        ttnn.deallocate(ring_dev)
        ttnn.deallocate(e_dev)
        return ring, e

    def load_spec_users(self, states):
        """Write host states {u: (ring slot [D, Nv, Dk, Dv], E_prev row [D, K-1+T, C])}.

        Goes into ring slot 0 / the E_prev row of each u; other users kept.
        """
        mapper = ttnn.ShardTensorToMesh(self.mesh, dim=0)

        def up(x, dtype):
            return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=mapper)

        ring_parts = {u: up(r, ttnn.float32) for u, (r, _) in states.items()}
        e_parts = {u: up(e, self._verify_win_buf.dtype) for u, (_, e) in states.items()}
        self._write_spec_rows(ring_parts, e_parts)

    def _spec_step_options(self, T):
        """The gdn_spec_step options of a T-token verify: SPEC_STEP_FAST_OPTIONS at the tested geometry, else none."""
        geometry = (self.Nv, self.Nk, self.Dk, self.Dv, self.K)
        return dict(SPEC_STEP_FAST_OPTIONS) if T > 1 and geometry == SPEC_STEP_FAST_GEOMETRY else {}

    def _forward_verify_blocks(self, x, valid_len, n_users, decode_ar=None):
        """Speculative verify of n_users rows x T = valid_len / n_users tokens on the state in vLLM KV cache blocks:
        ONE gdn_spec_step reads each row's full state (recurrent state and packed history) from its start block and
        writes the full state after every token into the block that the verify tables name (state_blocks.verify,
        written by GdnBlockState.set_verify_blocks), so nothing is committed or kept here. Arithmetic of
        gdn_decode_step on the same blocks, token by token. Then the out-projection and all-reduce of decode; with
        decode_ar the out-projection writes the RES40 partial (decode_allreduce.ResidualAllReduce.out_matmul).
        n_users below the tables' rows (a verify row bucket) runs the tables' first n_users rows: gdn_spec_step reads
        them from the ctrl page of all rows (max_users)."""
        tw, sb = self.tw, self.state_blocks
        vb = getattr(sb, "verify", None)
        assert vb is not None and valid_len == n_users * vb.T, (
            f"the verify tables are bound for T = {getattr(vb, 'T', None)} tokens per row; got {valid_len} rows for "
            f"{n_users} users"
        )
        table_rows = getattr(vb, "rows", n_users)
        assert n_users <= table_rows, f"{n_users} verify users, the verify tables hold {table_rows} rows"
        if len(x.shape) == 4:
            x = ttnn.reshape(x, (1, x.shape[-2], x.shape[-1]))
        qkvzab = tpc.matmul_1d_decode(
            x, tw["qkvz"], self.args.gdn_qkvz_decode_1d_progcfg, self.cfg, out_memory_config=ttnn.L1_MEMORY_CONFIG
        )
        qkvzab = ttnn.reshape(qkvzab, (1, valid_len, qkvzab.shape[-1]))  # [q | k | v | z | a | b] rows u * T + t
        gated = ttnn.experimental.gdn.gdn_spec_step(
            qkvzab,
            None,  # no window pair: the history is in the blocks (conv_hist)
            None,
            sb.rec_k,
            vb.ctrl,
            tw["conv_taps_rows"],
            tw["dt_bias_fp32"],
            tw["neg_exp_A_fp32"],
            tw["norm_w_1d"],
            self.Nv,
            self.Nk,
            self.Dk,
            self.Dv,
            vb.T,
            n_users,
            self.qkvz_dim_tp,
            conv_kernel=self.K,
            scale=self.scale,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            output_dtype=ttnn.bfloat16,
            fast_mode=True,
            fp32_state=True,
            ring_page_idx=vb.idx,
            conv_hist=sb.hist,
            **({} if sb.rec_v is None else {"ring_pool2": sb.rec_v}),
            **({} if n_users == table_rows else {"max_users": table_rows}),
            **self._spec_step_options(vb.T),
        )  # [1, n_users * T, Nv * Dv]
        ttnn.deallocate(qkvzab)
        partial = None
        if decode_ar is not None and getattr(self.args, "proj_1d_decode", False):
            # In RES40 straight from the matmul (the K loop of _row_proj's 1D decode matmul), so no reshard.
            partial = decode_ar.out_matmul(gated, tw["out"], self.cfg)
        if partial is None:
            partial = self._row_proj(gated, tw["out"])
            partial = ttnn.reshape(partial, (1, 1, valid_len, partial.shape[-1]))
        ttnn.deallocate(gated)
        if decode_ar is not None:
            return decode_ar.all_reduce(partial)
        return tt_all_reduce(
            partial,
            self.mesh,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=self.args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def forward_verify_recurrent(
        self, x, valid_len, pre_gathered=False, n_users=1, state_blk_idx=None, conv_sel=None, decode_ar=None
    ):
        """Batched hybrid spec-decode verify for GDN: advance B users x T candidate rows at once.

        x : [1, 1, bucket, dim] prefill-normed input; the first ``valid_len`` rows are real and
        user-major (row u*T + j == user u, candidate j). Returns [1, 1, bucket, dim/tp], zero-padded
        past ``valid_len`` (nothing downstream reads those rows: attention is causal and verify only
        row-selects real rows).

        valid_len  : n_users * T real rows; must fit one 32-row decode tile.
        pre_gathered: x is already full-dim (decode-config verify runs the layer norms in
                     Mode.DECODE, which gathers pre-norm), so skip the all-gather.
        n_users    : number of real users packed into the tile; must equal self.B.
        state_blk_idx: device uint32 ROW_MAJOR [B*Nv], from spec_state_blk_idx(mi, B, Nv). Selects
                     each (user, head)'s initial state block inside the ring.
        conv_sel   : device bf16 TILE [B, K-1+T, K-1+2T] one-hot, from spec_conv_sel(mi, B, T, K).
                     Rebuilds each user's conv window from the accepted prefix + the new rows.

        Side effects: the ring is updated in place (every candidate's state, for every user) and
        _verify_win_buf becomes the new E_prev. rec_state and conv_states are untouched; the host
        commits later by index.

        With the state in vLLM KV cache blocks (state_blocks bound) the verify reads and writes the blocks instead
        (_forward_verify_blocks); state_blk_idx and conv_sel are not used. Only then may decode_ar (a
        decode_allreduce.ResidualAllReduce, x the norm of the replicated decode residual) sum the out-projection
        partials and add the residual.
        """
        if self.state_blocks is not None:
            assert pre_gathered, "the verify on KV cache blocks takes the decode-config (full-dim) norm output"
            return self._forward_verify_blocks(x, valid_len, n_users, decode_ar)
        if decode_ar is not None:
            raise ValueError("the replicated decode residual needs the GDN state in vLLM KV cache blocks")
        assert valid_len <= tpc.TILE_SIZE, f"verify bucket {valid_len} exceeds one tile"
        assert n_users == self.B, f"spec verify runs the whole decode batch: n_users={n_users}, B={self.B}"
        assert valid_len % n_users == 0, f"valid_len {valid_len} is not {n_users} whole user row-groups"
        T = valid_len // n_users
        assert self._spec_shape == (n_users, T), (
            f"spec buffers are sized for {self._spec_shape}, verify asked for {(n_users, T)}; "
            "call prepare_spec_verify(n_users, T) before capture"
        )
        qkv_all, z_all, a_all, b_all, bucket = self._verify_project(x, valid_len, pre_gathered)
        return self._verify_fullbatch(qkv_all, z_all, a_all, b_all, T, n_users, bucket, state_blk_idx, conv_sel)

    def _verify_project(self, x, valid_len, pre_gathered):
        """Gather the real rows to full dim and run one decode qkvzab projection over them.

        Used by the batched verify. ``_project_qkvzab`` at S = valid_len <= TILE_SIZE
        routes through matmul_1d_decode, the projection a plain decode step runs. That matmul is
        row-independent and processes a full 32-row M-tile however many rows are real, so one
        projection over every user's rows is per-row identical to projecting them one at a time. The
        AGMM prefill projection rounds differently and would drift the state away from plain decode.
        Returns (qkv, z, a, b, bucket).
        """
        mc = ttnn.DRAM_MEMORY_CONFIG
        if self.conv_states is None:
            self.reset_state()
        # Decode-config verify hands us the DECODE attn-norm output, which is L1 WIDTH-SHARDED.
        # We slice valid rows out of it below, so interleave first (row-slicing a width-shard is not
        # supported). We then own that copy and must free it.
        _x_owned = False
        if pre_gathered and x.is_sharded():
            x = ttnn.to_memory_config(x, mc)
            _x_owned = True
        if len(x.shape) == 4:
            x = ttnn.reshape(x, (1, x.shape[-2], x.shape[-1]))
        bucket = x.shape[-2]  # x is K-sharded [1, bucket, dim/tp] (full-dim when pre_gathered)
        R = valid_len  # real rows, user-major

        x_valid = x if R == bucket else ttnn.slice(x, (0, 0, 0), (1, R, x.shape[-1]))
        if pre_gathered:
            # Already full-dim [1, bucket, dim]: gathering again would quadruple the feature dim.
            xg = x_valid
        else:
            # x is 3D [1, R, dim/tp] here (reshaped above), so gather the last (feature) dim.
            xg = tt_all_gather(
                x_valid,
                self.mesh,
                self.tt_ccl,
                cluster_axis=None,
                dim=-1,
                topology=self.args.ccl_topology(),
                memory_config=mc,
            )
            if x_valid is not x:
                ttnn.deallocate(x_valid)
        qkv_all, z_all, a_all, b_all = self._project_qkvzab(xg, R, out_mc=mc)
        if xg is not x:
            ttnn.deallocate(xg)
        if _x_owned:
            ttnn.deallocate(x)
        return qkv_all, z_all, a_all, b_all, bucket

    def forward_seed_recurrent(self, x, valid_len, pre_gathered=False, n_users=1):
        """The spec loop's seed: advance GDN by one row per user with the verify's arithmetic.

        Same shape as a plain decode step (B users x 1 token) but built from the verify's pieces: the
        packed KDA conv over each user's [K, C] window (``_kda_conv_packed``) instead of the K-tap
        shift-register MAC. The two are not bit-equal, and the state the seed leaves is what every
        later verify replay resumes from; seeding with the decode formulation would fork the greedy
        trajectory at a near tie.

        Non-ring, unlike ``forward_verify_recurrent``: the spec ring and E_prev do not exist yet
        (``prepare_spec_verify`` runs later, inside ``capture_verify_trace``). It advances the
        durable state (``rec_state`` in place; ``_conv_win_buf`` and the K taps to the new window),
        which ``seed_spec_state`` later copies into the ring and E_prev.

        x : [1, 1, B, dim] (full-dim when ``pre_gathered``). Returns [1, 1, B, dim/tp].
        """
        assert n_users == self.B, f"the seed runs the whole decode batch: n_users={n_users}, B={self.B}"
        assert valid_len == n_users, f"the seed is one row per user: valid_len={valid_len}, n_users={n_users}"
        assert n_users <= tpc.TILE_SIZE, f"{n_users} users exceeds the {tpc.TILE_SIZE}-row decode tile"
        qkv_all, z_all, a_all, b_all, bucket = self._verify_project(x, valid_len, pre_gathered)
        return self._seed_fullbatch(qkv_all, z_all, a_all, b_all, n_users, bucket)

    def _seed_fullbatch(self, qkv_all, z_all, a_all, b_all, n_users, bucket):
        """``_verify_fullbatch`` at T = 1, run against the durable state instead of the ring."""
        mc = ttnn.DRAM_MEMORY_CONFIG
        C, K = self.qkv_dim_tp, self.K
        B = n_users

        # The carry is taps [1, K) of the [B, K, C] mirror; E = [carry(K-1) ; this row(1)] is both the
        # conv input and the new shift register. _ensure_conv_win() first makes the mirror current
        # (prefill, reset and plain decode steps move the taps under it).
        self._ensure_conv_win()
        qkv_new = self._rows_to_users(qkv_all, B, 1, C)  # [B, 1, C]
        carry = ttnn.slice(self._conv_win_buf, (0, 1, 0), (B, K, C))  # [B, K-1, C]
        E = ttnn.concat([carry, qkv_new], dim=1, memory_config=mc)  # [B, K, C]
        ttnn.deallocate(carry)
        ttnn.deallocate(qkv_new)
        q_all, k_all, v_all = self._kda_conv_packed(E, 1)  # each [1, B, width], SiLU applied

        q_all, k_all, v_all, beta_all, g_all = self._heads_and_gates(q_all, k_all, v_all, a_all, b_all, B, 1)

        # Plain mode: the initial state is the durable rec_state and the op returns the final state
        # only (no per-token ring exists yet, and at T = 1 the two coincide). The call and its
        # [B,1,Nv,*] shapes match the fused recurrent decode step, so it adds no new program.
        o_all, states = fused_recurrent_gated_delta_rule_ttnn(
            q_all,
            k_all,
            v_all,
            beta_all,
            g_all,
            scale=self.scale,
            initial_state=self.rec_state,
            device=self.mesh,
            output_per_token_state=False,
            high_precision=(os.environ.get("QWEN35_GDN_DECODE_BF16") != "1"),
        )
        for t in (q_all, k_all, v_all, beta_all, g_all):
            ttnn.deallocate(t)

        # rec_state is written in place (decode traces bake its address); the new shift register is E
        # itself, which already has exactly K rows.
        ttnn.copy(states, self.rec_state)
        ttnn.deallocate(states)
        ttnn.copy(E, self._conv_win_buf)
        ttnn.deallocate(E)
        # Push the window back out to the K taps rather than leaving them stale. sync_conv_win()
        # branches on _conv_taps_stale, and the throwaway seed_spec_state() inside
        # capture_verify_trace exists only to compile the branch the real post-capture
        # seed_spec_state() takes, so both calls must see the same flags. A stale-tap window would
        # also make the next plain decode step (sync_conv_taps) pay K slice+copy per layer while the
        # verify trace is parked.
        self._conv_taps_stale, self._conv_win_stale = True, False
        self.sync_conv_taps()  # clears _conv_taps_stale; both mirrors now hold the seeded window

        return self._out_tail(o_all, z_all, B, bucket)

    def _rows_to_users(self, t, B, T, width):
        """[1, B*T, width] -> [B, T, width]. Rows are user-major, so this is a pure regroup.

        B == 1 is the identity (the same buffer is returned, so free only one handle). For B > 1 the
        reshape allocates, because each user's T rows have to start a fresh tile row; the source is
        freed here. The tiled reshape builds a host page-map on a program-cache miss, so a traced
        body must have been warmed up at this exact shape.
        """
        if B == 1:
            return t
        out = ttnn.reshape(t, (B, T, width))
        ttnn.deallocate(t)
        return out

    def _heads_and_gates(self, q_all, k_all, v_all, a_all, b_all, B, T):
        """Packed-conv q/k/v and the raw a/b rows -> the fused recurrent op's inputs.

        q/k/v become [B, T, heads, D] (q/k repeated up to the value-head count); beta and g are
        [B, T, Nv]. Consumes every input."""
        tw, Nk, Nv, Dk, Dv = self.tw, self.Nk, self.Nv, self.Dk, self.Dv
        _L1 = ttnn.L1_MEMORY_CONFIG
        q_all = _replace(q_all, ttnn.reshape(q_all, (B, T, Nk, Dk)))
        k_all = _replace(k_all, ttnn.reshape(k_all, (B, T, Nk, Dk)))
        v_all = _replace(v_all, ttnn.reshape(v_all, (B, T, Nv, Dv)))
        rf = Nv // Nk
        if rf != 1:
            q_all = _replace(q_all, ttnn.repeat_interleave(q_all, rf, dim=2))
            k_all = _replace(k_all, ttnn.repeat_interleave(k_all, rf, dim=2))
        a_new = self._rows_to_users(a_all, B, T, Nv)
        b_new = self._rows_to_users(b_all, B, T, Nv)
        beta_all = ttnn.sigmoid(b_new, memory_config=_L1)
        ttnn.deallocate(b_new)
        g_all = ttnn.multiply(tw["neg_exp_A"], _softplus_add(a_new, tw["dt_bias"]), memory_config=_L1)
        ttnn.deallocate(a_new)
        return q_all, k_all, v_all, beta_all, g_all

    def _out_tail(self, o_all, z_all, R, bucket):
        """Gated norm, out-proj and all-reduce over R rows, zero-padded to the bucket.

        rms_norm normalises over the last dim, so one call covers every row. Consumes o_all, z_all."""
        tw, Nv, Dv = self.tw, self.Nv, self.Dv
        _L1, mc, rm = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT
        out_n = ttnn.rms_norm(ttnn.reshape(o_all, (R, Nv, Dv)), weight=tw["norm_w"], epsilon=1e-6, memory_config=_L1)
        ttnn.deallocate(o_all)
        out_f_b = ttnn.reshape(out_n, (1, R, self.value_dim_tp))
        ttnn.deallocate(out_n)
        gated = _silu_mul(out_f_b, z_all, mc)
        ttnn.deallocate(out_f_b)
        ttnn.deallocate(z_all)
        partial = self._row_proj(gated, tw["out"])
        ttnn.deallocate(gated)
        partial = ttnn.reshape(partial, (1, 1, R, partial.shape[-1]))
        o_red = tt_all_reduce(
            partial, self.mesh, self.tt_ccl, cluster_axis=0, dim=3, topology=self.args.ccl_topology(), memory_config=mc
        )
        if R < bucket:
            o_rm = ttnn.to_layout(o_red, rm)
            ttnn.deallocate(o_red)
            pad = self._verify_pad_buf(bucket - R, o_rm.shape[-1], o_rm.dtype, rm, mc)
            o_full = ttnn.concat([o_rm, pad], dim=2, memory_config=mc)
            ttnn.deallocate(o_rm)
            o_red = ttnn.to_memory_config(ttnn.to_layout(o_full, ttnn.TILE_LAYOUT), mc)
            ttnn.deallocate(o_full)
        return o_red

    def _verify_fullbatch(self, qkv_all, z_all, a_all, b_all, T, n_users, bucket, state_blk_idx, conv_sel):
        """Device body of a batched verify over already-projected [1, B*T, *] rows; no per-token loop."""
        mc = ttnn.DRAM_MEMORY_CONFIG
        C = self.qkv_dim_tp
        B = n_users

        # cat = [E_prev(K-1+T) ; new qkv(T)] per user; conv_sel is one-hot, so the matmul is an exact
        # row gather (bf16 in, HiFi4 + fp32 accumulate) that drops the rows the last commit rejected
        # and appends the new inputs. E_new is both the next E_prev and the conv input.
        qkv_new = self._rows_to_users(qkv_all, B, T, C)
        cat = ttnn.concat([self._verify_win_buf, qkv_new], dim=1, memory_config=mc)  # [B, K-1+2T, C]
        ttnn.deallocate(qkv_new)
        E_new = ttnn.matmul(conv_sel, cat, compute_kernel_config=self._cfg_onehot, memory_config=mc)
        ttnn.deallocate(cat)
        # In place, so the trace's baked address survives. The staleness flags are deliberately not
        # touched: for the whole spec loop the durable conv truth is _verify_win_buf plus the host's
        # mi, so both the K conv_states taps and _conv_win_buf are behind it, and marking one stale
        # would claim the other is current. No in-loop consumer may read either; the loop's own carry
        # is this buffer and conv_sel.
        ttnn.copy(E_new, self._verify_win_buf)
        q_all, k_all, v_all = self._kda_conv_packed(E_new, T)  # each [1, B*T, width], SiLU applied
        ttnn.deallocate(E_new)

        q_all, k_all, v_all, beta_all, g_all = self._heads_and_gates(q_all, k_all, v_all, a_all, b_all, B, T)

        # Ring mode: each (user, head)'s initial state is the ring block state_blk_idx names, and every
        # token's state is written back in place. The returned state is self._spec_ring itself, so
        # there is nothing to copy or free.
        o_all, _ring = fused_recurrent_gated_delta_rule_ttnn(
            q_all,
            k_all,
            v_all,
            beta_all,
            g_all,
            scale=self.scale,
            initial_state=self._spec_ring,
            device=self.mesh,
            output_per_token_state=True,
            high_precision=(os.environ.get("QWEN35_GDN_DECODE_BF16") != "1"),
            initial_state_block_idx=state_blk_idx,
        )
        for t in (q_all, k_all, v_all, beta_all, g_all):
            ttnn.deallocate(t)

        return self._out_tail(o_all, z_all, B * T, bucket)

    def _verify_pad_buf(self, rows, width, dtype, layout, mc):
        """Persistent zero pad for the trace-safe verify output (bucket - valid_len rows). Allocated
        once per (rows,width,dtype) at a fixed address so the pad concat is trace-capturable; ttnn.zeros
        allocates a fresh buffer each call, which is a host write that TT_FATALs inside a captured trace.
        First call (verify warmup, before begin_trace_capture) allocates; later calls reuse the buffer."""
        cache = getattr(self, "_verify_pad_cache", None)
        if cache is None:
            cache = self._verify_pad_cache = {}
        key = (rows, width, dtype, layout)
        buf = cache.get(key)
        if buf is None:
            buf = ttnn.zeros([1, 1, rows, width], device=self.mesh, dtype=dtype, layout=layout, memory_config=mc)
            cache[key] = buf
        return buf

    def _ensure_conv_win(self):
        """Allocate the persistent [B, K, qkv_dim_tp] shift register once, seeded from conv_states.

        Allocate-and-seed happens on an eager call (prepare_spec_verify, the spec loop's seed),
        never lazily inside a captured trace: by capture time the buffer exists and the trace body
        only ever reads/writes it at fixed offsets, which the warmup pass has already compiled.

        Re-seeds an EXISTING buffer whose taps moved underneath it (`_conv_win_stale`: a new prompt's
        prefill, a reset, a plain decode step)."""
        if self._conv_win_buf is None:
            self._conv_win_buf = ttnn.zeros(
                [self.B, self.K, self.qkv_dim_tp],
                device=self.mesh,
                dtype=self.conv_states[0].dtype,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._conv_win_stale = True
        if self._conv_win_stale:
            self.sync_conv_win()

    def sync_conv_taps(self):
        """Rebuild conv_states[0..K-1] from the persistent window — the inverse of sync_conv_win.

        A batched verify advances only _conv_win_buf / _verify_win_buf (see _verify_fullbatch), so
        the K tap buffers go stale while nothing reads them. Every tap consumer calls this first; it
        is a no-op (zero device ops, so safe in a traced body) unless a verify ran since the taps
        were last written."""
        if not self._conv_taps_stale:
            return
        self._conv_taps_stale = False
        if self._conv_win_buf is None or self.conv_states is None:
            return
        B, C = self.B, self.qkv_dim_tp
        for j in range(self.K):
            row = ttnn.slice(self._conv_win_buf, (0, j, 0), (B, j + 1, C))  # [B, 1, C]
            src = ttnn.reshape(row, (1, B, C))
            ttnn.copy(src, self.conv_states[j])
            ttnn.deallocate(src)
            if B > 1:  # B == 1 makes the reshape an identity (src is row)
                ttnn.deallocate(row)

    def sync_conv_win(self):
        """Mirror conv_states[0..K-1] into the persistent [B, K, qkv_dim_tp] shift-register buffer.

        conv_states stay the source of truth outside the spec loop (prefill fills them, the decode
        path shifts them, slot edits rewrite them); this buffer is the copy the batched verify seeds
        E_prev from, so it has to be re-seeded whenever conv_states are set from outside."""
        if self._conv_win_buf is None or self.conv_states is None:
            return
        if self._conv_taps_stale:
            # The window is the truth here (a verify advanced it and left the taps behind), so copying
            # the taps over it would undo the verify. Bring the taps forward instead; both mirrors
            # then agree and there is nothing left to copy.
            self.sync_conv_taps()
            self._conv_win_stale = False
            return
        B, C = self.B, self.qkv_dim_tp
        rows = [ttnn.reshape(c, (B, 1, C)) for c in self.conv_states]  # [1,B,C] -> [B,1,C]
        w = ttnn.concat(rows, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # [B, K, C]
        ttnn.copy(w, self._conv_win_buf)
        ttnn.deallocate(w)
        if B > 1:  # B == 1 makes the reshape an identity (rows[j] is conv_states[j])
            for r in rows:
                ttnn.deallocate(r)
        self._conv_win_stale = False
