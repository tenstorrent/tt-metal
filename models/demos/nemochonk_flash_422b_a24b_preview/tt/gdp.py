# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaProduct (GDP) linear attention on the [SP, TP] = [8, 4] mesh (linear_dense / linear_none / linear_moe).

Per chip: the SP row's 640 positions of one chunk, the TP column's 10 of 40 heads (q 128, k 3 x 128, v 3 x 64).

    proj      = x [W_q | W_k | W_v | W_gate]^T                  bf16, one linear; k / v channels reordered at load to
                                                                (householder j, head, dim) so a reshape interleaves them
    q, k, v   = qkv_causal_conv1d_silu(proj[:, :7040])          history = the served conv_state on the row holding the
                                                                chunk's first position, the previous SP row's last three
                                                                pre-conv rows (all_gather over axis 0) elsewhere
    sub-steps : token t runs as 3 delta-rule steps 3t + j: k_j, v_j, beta_j; the decay g_t on j = 0 only (0 after);
                q_t on every step (only step 3t + 2's output is kept). k / v / beta / g are laid out (j, head) per token
                by their weights, so [T, 3 x W] -> [3T, W] is a row-major reshape.
    SP fold   : chunk_gated_delta_rule on v' = [0 | v] from S'_0 = [I | 0] (qwen36 sp.py) gives a transform
                S_out = A S_in + B (final state [A | B]) and outputs o' = [U | O0]; the rows' [A - I | B] are
                all_gathered over axis 0 (bf16) and chained from the served gdp_state (chain_affine_transforms) into
                the row's entry state S_c and the chunk's final state; o = O0 + U S_c
    GDP_SCAN  : "exact" (default): every 32-step chunk's transform (U, O0, [A | B]) is composed from fp32 matmuls with
                bf16 hi + lo operands (_chunks_exact: cumsum decay, WY inverse as a product of nilpotent powers), and
                the per-chunk transforms are composed by a parallel-prefix scan of the same exact matmuls.
                "chunk": the per-chunk transforms by chunk_gated_delta_rule (batch 3 rows / 32) from [I | 0], same
                scan; its TF32 prep is ~0.4 % off per transform and compounds on non-decaying heads (layer-4 attention
                rel 0.0285 vs 0.0025 exact). The op's own scan carries its state between chunks at TF32 (about
                -2^-11 per chunk). "row": one op call per row (faster, both losses).
    out       = wo(rms_norm_head(o * silu(gate)) * o_norm)      fp32 partial [640, 5632], reduce_scatter over axis 1
                                                                -> [640, 1408] (the column's hidden slice), bf16

The op's state is [K, V] per head (key x value), the transpose of the reference's gdp_state [40, 64, 128].
The served state (TtGdpState) lives on the device: gdp_state [10, 128, 64] fp32 per chip (TP-sharded by head) and
conv_state [1, 3, 7040] bf16 ROW_MAJOR (TP-sharded by channel), identical on the 8 SP rows; forward() replaces both.
Chunk starts must be multiples of the SP row length (640): a start inside a row would split that row's sequence
into a head and a tail, which the per-row transform does not model.
Pad rows (positions >= ``end``, the server's actual_end) never enter the state: g = 0 and beta = 0 there (an identity
transform), and the conv tail is the last three pre-conv rows before ``end``. ``pos`` is the position the state
stands at (None after a harness load_state without a length).
"""

from __future__ import annotations

import torch

import ttnn

from .positions import RowOffsets
from .settings import settings

CONV_HISTORY = 3  # kernel 4: three preceding pre-conv rows
EXP_FLOOR = -80.0  # the exact chunk transform's log-decay floor before exp (fp32's normal range ends at ~-87)


def compute_config(mesh, fidelity: str, fp32_acc: bool):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=getattr(ttnn.MathFidelity, fidelity),
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=False,
    )


def conv_channel_chunk(channels: int, cap: int = 512) -> int:
    """The largest tile-aligned divisor of ``channels`` not above ``cap`` (qwen36 tp.py:kda_channel_chunk_size)."""
    for c in range(min(cap, channels) - min(cap, channels) % 32, 0, -32):
        if channels % c == 0:
            return c
    raise ValueError(f"no tile-aligned channel chunk divides {channels}")


class GdpGeometry:
    """Head and channel bookkeeping of one TP column (checkpoint indices of what the chip holds, in chip order)."""

    def __init__(self, cfg: dict, tp: int):
        self.nh_all = cfg["linear_num_value_heads"]
        assert cfg["linear_num_key_heads"] == self.nh_all
        self.dk, self.dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        self.nhh, self.kernel = cfg["linear_num_householder"], cfg["linear_conv_kernel_dim"]
        assert self.kernel == CONV_HISTORY + 1, "qkv_causal_conv1d_silu is a 4-tap conv"
        self.tp = tp
        self.nh = self.nh_all // tp  # heads per column
        self.q_all, self.k_all = self.nh_all * self.dk, self.nh_all * self.nhh * self.dk
        self.v_all = self.nh_all * self.nhh * self.dv
        self.qw, self.kw, self.vw = self.nh * self.dk, self.nh * self.nhh * self.dk, self.nh * self.nhh * self.dv
        self.conv_w = self.qw + self.kw + self.vw  # conv channels per chip
        self.gw = self.nh * self.dv  # gate / o_norm / wo input width per chip

    def channels(self, c: int) -> torch.Tensor:
        """Checkpoint q|k|v channel ids (0 .. 28160) of column c in chip order: q (head, d), k (j, head, d),
        v (j, head, dv)."""
        h = torch.arange(self.nh) + c * self.nh
        q = (h[:, None] * self.dk + torch.arange(self.dk)).flatten()
        j = torch.arange(self.nhh)
        k = ((h[None, :, None] * self.nhh + j[:, None, None]) * self.dk + torch.arange(self.dk)).flatten()
        v = ((h[None, :, None] * self.nhh + j[:, None, None]) * self.dv + torch.arange(self.dv)).flatten()
        return torch.cat([q, self.q_all + k, self.q_all + self.k_all + v])

    def heads(self, c: int) -> torch.Tensor:
        return torch.arange(self.nh) + c * self.nh

    def gate_cols(self, c: int) -> torch.Tensor:
        return torch.arange(self.gw) + c * self.gw


class TtGdpState:
    """One sequence slot's GDP state on the device: gdp [nh, dk, dv] fp32 TILE per chip, conv [1, 3, conv_w] bf16
    ROW_MAJOR per chip; TP-sharded, replicated over the SP rows."""

    def __init__(self, mesh, geo: GdpGeometry, gdp: ttnn.Tensor, conv: ttnn.Tensor):
        self.mesh, self.geo, self.gdp, self.conv = mesh, geo, gdp, conv

    @classmethod
    def from_torch(cls, mesh, geo: GdpGeometry, tensors: dict | None) -> "TtGdpState":
        """From the reference layout (gdp_state [40, 64, 128], conv_state [28160, 3]); zeros when None."""
        tp = geo.tp
        if tensors is None:
            gdp = torch.zeros(geo.nh_all, geo.dk, geo.dv)
            conv = torch.zeros(1, CONV_HISTORY, tp * geo.conv_w)
        else:
            gdp = tensors["gdp_state"].float().transpose(-1, -2)  # [40, dk, dv]: the op's key x value
            cs = tensors["conv_state"].float()  # [28160, 3], oldest first
            conv = torch.cat([cs[geo.channels(c)] for c in range(tp)], 0).t().reshape(1, CONV_HISTORY, -1)
        shape = tuple(mesh.shape)
        g = ttnn.from_torch(
            gdp.contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(None, 0)),
        )
        h = ttnn.from_torch(
            conv.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(None, 2)),
        )
        return cls(mesh, geo, g, h)

    def to_torch(self) -> dict:
        """Reference layout from SP row 0's chips: gdp_state [40, 64, 128], conv_state [28160, 3] (fp32)."""
        geo, tp, shape = self.geo, self.geo.tp, tuple(self.mesh.shape)
        g = ttnn.to_torch(self.gdp, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=shape, dims=(1, 0)))
        g = g[:, : geo.dk, :].transpose(-1, -2).float()  # [40, SP x dk, dv]: SP row 0's copy
        h = ttnn.to_torch(self.conv, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=shape, dims=(0, 2)))
        h = h[0].float().reshape(CONV_HISTORY, tp, geo.conv_w)
        conv = torch.zeros(tp * geo.conv_w, CONV_HISTORY)
        for c in range(tp):
            conv[geo.channels(c)] = h[:, c].t()
        return {"gdp_state": g.contiguous(), "conv_state": conv}

    def free(self) -> None:
        ttnn.deallocate(self.gdp)
        ttnn.deallocate(self.conv)


class TtGdpAttention:
    """GDP attention of one layer. ``w``: the layer's attention tensors by their checkpoint names under
    ``attention.`` (wq, wk, wv, wo_gate, w_decay, w_beta, q/k/v_conv1d, decay.A_log, decay.dt_bias, o_norm, wo)."""

    def __init__(self, mesh, cfg: dict, w: dict, chunk: int, sp_axis: int = 0, tp_axis: int = 1):
        self.mesh, self.sp_axis, self.tp_axis = mesh, sp_axis, tp_axis
        shape = tuple(mesh.shape)
        self.sp, tp = shape[sp_axis], shape[tp_axis]
        assert (sp_axis, tp_axis) == (0, 1), "mesh [SP, TP]"
        g = self.geo = GdpGeometry(cfg, tp)
        self.eps, self.l2_eps, self.lower = (
            cfg["rms_norm_eps"],
            cfg["linear_l2norm_eps"],
            cfg["linear_decay_lower_bound"],
        )
        assert self.l2_eps == 1e-6, "chunk_gated_delta_rule's in-kernel q/k L2 norm uses eps 1e-6"
        self.chunk = chunk
        self.rows = chunk // self.sp  # positions per SP row
        assert self.rows * self.sp == chunk and self.rows % 32 == 0
        H = w["wq.weight"].shape[1]
        self.H = H
        dram = ttnn.DRAM_MEMORY_CONFIG

        def col_sharded(per_col, dtype, dim, layout=ttnn.TILE_LAYOUT):
            """torch tensors, one per TP column -> concatenated along ``dim``, sharded over axis 1, replicated over
            the SP rows."""
            t = torch.cat(per_col, dim)
            return ttnn.from_torch(
                t.contiguous(),
                dtype=dtype,
                layout=layout,
                device=mesh,
                memory_config=dram,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(None, dim)),
            )

        def rep(t, dtype, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(
                t.contiguous(),
                dtype=dtype,
                layout=layout,
                device=mesh,
                memory_config=dram,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        qkv_w = torch.cat([w["wq.weight"], w["wk.weight"], w["wv.weight"]], 0)  # [28160, H] checkpoint channels
        conv_w = torch.cat([w["q_conv1d.weight"], w["k_conv1d.weight"], w["v_conv1d.weight"]], 0).reshape(
            qkv_w.shape[0], g.kernel
        )
        # main projection per column: [conv channels | gate], transposed [H, 7040 + 640]
        main = [torch.cat([qkv_w[g.channels(c)], w["wo_gate.weight"][g.gate_cols(c)]], 0).t() for c in range(tp)]
        self.w_main = col_sharded([m.unsqueeze(0).unsqueeze(0) for m in main], ttnn.bfloat8_b, 3)
        self.main_w = main[0].shape[1]
        # decay / beta projections, one 32-wide column block per householder step j (heads in its first nh columns):
        # decay weights on j = 0 only (the decay of a token applies once), beta per (j, head)
        blk = 32
        assert g.nh <= blk
        wb = w["w_beta.weight"].reshape(g.nh_all, g.nhh, H)
        A = -torch.exp(w["decay.A_log"].float())
        dtb = w["decay.dt_bias"].float()
        gb, consts_a, consts_b = [], [], []
        for c in range(tp):
            hs = g.heads(c)
            wd = torch.zeros(g.nhh * blk, H)
            wbeta = torch.zeros(g.nhh * blk, H)
            na = torch.zeros(g.nhh * blk)
            db = torch.zeros(g.nhh * blk)
            wd[: g.nh] = w["w_decay.weight"][hs]
            na[: g.nh] = A[hs]
            db[: g.nh] = dtb[hs]
            for j in range(g.nhh):
                wbeta[j * blk : j * blk + g.nh] = wb[hs, j]
            gb.append(torch.cat([wd, wbeta], 0).t().unsqueeze(0).unsqueeze(0))  # [1, 1, H, 2 * 96]
            consts_a.append(na.reshape(1, 1, 1, -1))
            consts_b.append(db.reshape(1, 1, 1, -1))
        self.gbw = g.nhh * blk
        self.w_gb = col_sharded(gb, ttnn.bfloat8_b, 3)
        self.neg_a = col_sharded(consts_a, ttnn.float32, 3)  # -exp(A_log) on j = 0, 0 on j > 0 (g = 0 there)
        self.dt_bias = col_sharded(consts_b, ttnn.float32, 3)
        # conv taps: four [1, 1, 7040] bf16 TILE, tap j multiplies row t - 3 + j
        cw = [conv_w[g.channels(c)] for c in range(tp)]
        self.taps = [col_sharded([x[:, j].reshape(1, 1, -1) for x in cw], ttnn.bfloat16, 2) for j in range(g.kernel)]
        # SP fold constants: v placement P [nh dv, nh (dk + dv)] (v of head h into the right dv columns of its block)
        dkv = g.dk + g.dv
        place = torch.zeros(g.nh * g.dv, g.nh * dkv)
        for h in range(g.nh):
            place[h * g.dv : (h + 1) * g.dv, h * dkv + g.dk : (h + 1) * dkv] = torch.eye(g.dv)
        self.place = rep(place.reshape(1, *place.shape), ttnn.bfloat16)
        ident = torch.zeros(1, g.nh, g.dk, dkv)
        ident[:, :, :, : g.dk] = torch.eye(g.dk)
        self.ident_ab = rep(ident, ttnn.float32)  # [I | 0]: the fold's initial state, subtracted to form [E | B]
        self.scan = settings.get("GDP_SCAN")
        self.nc = g.nhh * self.rows // 32  # 32-step chunks per SP row
        if self.scan == "chunk":
            grid = mesh.compute_with_storage_grid_size()
            self.group = max(1, (grid.x * grid.y) // g.nh)  # chunks per op call: the phased scan needs a core per head
            sizes = {min(self.group, self.nc - c0) for c0 in range(0, self.nc, self.group)}
            self.ident_chunks = {n: rep(ident.expand(n, -1, -1, -1), ttnn.float32) for n in sizes}
        if self.scan == "exact":
            # the chunk transform's constants: lower masks, identities
            C = 32
            self.tril_c = rep(torch.tril(torch.ones(C, C)).reshape(1, 1, C, C), ttnn.float32)
            self.neg_stril_c = rep(-torch.tril(torch.ones(C, C), -1).reshape(1, 1, C, C), ttnn.float32)
            self.eye_c = rep(torch.eye(C).reshape(1, 1, C, C), ttnn.float32)
            ii, jj = torch.arange(C)[:, None], torch.arange(C)[None, :]
            self.wy_masks = [
                rep(
                    ((ii // (2 * b) == jj // (2 * b)) & ((ii // b) % 2 == 1) & ((jj // b) % 2 == 0))
                    .float()
                    .reshape(1, 1, C, C),
                    ttnn.float32,
                )
                for b in (1, 2, 4, 8, 16)
            ]
            self.eye_k = rep(torch.eye(g.dk).reshape(1, 1, g.dk, g.dk), ttnn.float32)
        if self.scan in ("chunk", "exact"):
            self.b_mask = rep((torch.arange(dkv) >= g.dk).float().reshape(1, 1, 1, dkv), ttnn.float32)
        if self.scan in ("chunk", "exact"):
            # q / k L2 norm per head on the device (the op's in-kernel norm biases |k| low, which compounds through the
            # chunk transforms): 0/1 head-block matrices for the sum of squares and its broadcast back
            blk = torch.zeros(g.qw, g.nh)
            for h in range(g.nh):
                blk[h * g.dk : (h + 1) * g.dk, h] = 1.0
            self.head_sum = rep(blk.reshape(1, g.qw, g.nh), ttnn.bfloat16)
            self.head_bcast = rep(blk.t().reshape(1, g.nh, g.qw), ttnn.bfloat16)
        # chunk_gated_delta_rule constant tiles (passed in, so the op never uploads them per call)
        C = 32
        masks = torch.zeros(32, 96)
        ii, jj = torch.arange(32)[:, None], torch.arange(32)[None, :]
        masks[:, 0:32] = ((ii < 16) & (jj < 16)).float()
        masks[:, 32:64] = ((ii >= 16) & (jj >= 16)).float()
        masks[:, 64:96] = ((ii >= 16) & (jj < 16)).float()
        self.gdn_consts = {
            "eye": rep(torch.eye(C).reshape(1, 1, C, C), ttnn.float32),
            "tril": rep(torch.tril(torch.ones(C, C)).reshape(1, 1, C, C), ttnn.float32),
            "ones": rep(torch.ones(1, 1, C, C), ttnn.float32),
            "masks": rep(masks.reshape(1, 1, 32, 96), ttnn.float32),
        }
        # the conv / chain ops' actual_start: only its chronology matters (first SP row = (start / rows) % SP), so
        # one scalar per possible first row, built here
        self.starts = [
            rep(torch.tensor([r * self.rows], dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            for r in range(self.sp)
        ]
        # conv predecessor: SP row r reads row (r - 1) mod SP's last three pre-conv rows out of the gathered last tile
        # rows [SP * 32, 7040] (rows 32 p + 29 .. 31 of row p); the row holding the chunk's first position ignores it
        idx = torch.tensor(
            [[32 * ((r - 1) % self.sp) + 32 - CONV_HISTORY + i for i in range(CONV_HISTORY)] for r in range(self.sp)],
            dtype=torch.int32,
        )
        self.pred_idx = ttnn.from_torch(
            idx,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=dram,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(0, None)),
        )
        self.conv_cfg = ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=conv_channel_chunk(g.conv_w))
        # output: o_norm per column [1, 1, 1, 640] bf16, wo^T per column [640, H] bfp8 (row-parallel)
        self.o_norm = col_sharded(
            [w["o_norm.weight"][g.gate_cols(c)].reshape(1, 1, 1, -1) for c in range(tp)], ttnn.bfloat16, 3
        )
        self.w_o = col_sharded(
            [w["wo.weight"][:, g.gate_cols(c)].t().unsqueeze(0).unsqueeze(0) for c in range(tp)], ttnn.bfloat8_b, 2
        )
        self.mm_cfg = compute_config(mesh, settings.get("GDP_FIDELITY"), settings.get("GDP_FP32_ACC"))
        self.wy = getattr(ttnn.ChunkGdnWyInverse, settings.get("GDP_WY_INVERSE"))
        self.offsets = RowOffsets(mesh, chunk, sp_axis)
        self.zero = TtGdpState.from_torch(mesh, g, None)
        self.state = None
        self.pos = 0

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Start a new sequence: the state is the zero state."""
        self._set_state(None)
        self.pos = 0

    def load_state(self, tensors: dict, length: int | None = None) -> None:
        """Harness boundary: the reference-layout state as of position ``length`` (the chunk start)."""
        self._set_state(TtGdpState.from_torch(self.mesh, self.geo, tensors))
        self.pos = length

    def _set_state(self, st) -> None:
        if self.state is not None and self.state is not self.zero:
            self.state.free()
        self.state = st

    # ------------------------------------------------------------------ forward
    def __call__(self, x: ttnn.Tensor, start: int, end: int | None = None) -> ttnn.Tensor:
        """x: attn_norm [1, 1, rows, H] bf16 (the SP row's positions, full width). Returns attn_out [1, 1, rows, H/TP]
        bf16 and replaces self.state with the state as of ``end`` (default: the chunk's end). start 0 starts from the
        zero state; any other start must be the position the state stands at."""
        g, dram = self.geo, ttnn.DRAM_MEMORY_CONFIG
        rows = x.shape[2]
        assert rows == self.rows, f"{rows} rows per SP row, built for {self.rows}"
        assert start % self.rows == 0, f"start {start}: not a multiple of the SP row length {self.rows}"
        n = self.chunk if end is None else end - start
        assert 0 < n <= self.chunk, f"chunk [{start}, {end}): not inside one chunk of {self.chunk}"
        if start != 0 and self.pos is not None and start != self.pos:
            raise NotImplementedError(
                f"chunk start {start} but the GDP state stands at {self.pos}: a pulled-back chunk (rows below the "
                "state position not fed again) is not built; the server sends none with prefix reuse off"
            )
        if start == 0 or self.state is None:
            self.reset()
        st = self.state if self.state is not None else self.zero
        first = (start // self.rows) % self.sp
        tail = (first + self.sp - 1) % self.sp
        actual_start = self.starts[first]

        # projections: [q | k | v | gate] bf16; [decay (3 x 32) | beta (3 x 32)] fp32
        proj = ttnn.linear(x, self.w_main, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=self.mm_cfg)
        gb = ttnn.linear(x, self.w_gb, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.mm_cfg)

        # conv history from the previous SP row: every row's last tile row, gathered over axis 0
        last = ttnn.slice(proj, [0, 0, rows - 32, 0], [1, 1, rows, g.conv_w], memory_config=dram)
        gathered = ttnn.all_gather(last, dim=2, cluster_axis=self.sp_axis, memory_config=dram)  # [1, 1, SP*32, C]
        ttnn.deallocate(last)
        table = ttnn.to_layout(gathered, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(gathered)
        table = ttnn.reshape(table, (self.sp * 32, g.conv_w))
        pred = ttnn.embedding(self.pred_idx, table, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        pred = ttnn.reshape(pred, (1, CONV_HISTORY, g.conv_w))
        # the chunk's last three pre-conv rows (the tail row's): the next chunk's conv_state, on every SP row; a short
        # chunk's are the three before its end
        if n == self.chunk:
            new_conv = ttnn.slice(
                table, [32 * tail + 32 - CONV_HISTORY, 0], [32 * (tail + 1), g.conv_w], memory_config=dram
            )
            new_conv = ttnn.reshape(new_conv, (1, CONV_HISTORY, g.conv_w))
        else:
            new_conv = self._conv_tail(proj, table, st.conv, n, first)
        ttnn.deallocate(table)

        proj3 = ttnn.reshape(proj, (1, rows, self.main_w))
        q, k, v = ttnn.experimental.kda.qkv_causal_conv1d_silu(
            proj3,
            st.conv,
            *self.taps,
            g.qw,
            g.kw,
            g.vw,
            program_config=self.conv_cfg,
            actual_start=actual_start,
            predecessor_carry=pred,
            memory_config=dram,
            sequence_parallel_axis=self.sp_axis,
        )
        ttnn.deallocate(pred)
        gate = ttnn.slice(proj, [0, 0, 0, g.conv_w], [1, 1, rows, self.main_w], memory_config=dram)
        ttnn.deallocate(proj)

        # sub-steps: [rows, 3 x W] -> [3 rows, W] (row 3t + j), through ROW_MAJOR
        steps = g.nhh * rows

        def interleave(t, width):
            r = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
            ttnn.deallocate(t)
            r = ttnn.reshape(r, (1, steps, width))
            out = ttnn.to_layout(r, ttnn.TILE_LAYOUT, memory_config=dram)
            ttnn.deallocate(r)
            return out

        q3 = ttnn.concat([q] * g.nhh, dim=2, memory_config=dram)
        ttnn.deallocate(q)
        q_s = interleave(q3, g.qw)
        k_s = interleave(k, g.qw)
        v_s = interleave(v, g.nh * g.dv)

        # g = max(-exp(A_log) softplus(a + dt_bias), lower) on j = 0, 0 on j > 0; beta = sigmoid(b) (fp32)
        a = ttnn.slice(gb, [0, 0, 0, 0], [1, 1, rows, self.gbw], memory_config=dram)
        b = ttnn.slice(gb, [0, 0, 0, self.gbw], [1, 1, rows, 2 * self.gbw], memory_config=dram)
        ttnn.deallocate(gb)
        sp_ = ttnn.softplus(ttnn.add(a, self.dt_bias, memory_config=dram), beta=1.0, threshold=20.0, memory_config=dram)
        ttnn.deallocate(a)
        gg = ttnn.multiply(sp_, self.neg_a, memory_config=dram)
        ttnn.deallocate(sp_)
        if self.lower is not None:
            gg = ttnn.maximum(gg, float(self.lower), memory_config=dram)
        beta = ttnn.sigmoid(b, memory_config=dram)
        ttnn.deallocate(b)
        valid = self.offsets.valid(start, n)  # pad rows: g = 0, beta = 0 (an identity step)
        if valid is not None:
            gm = ttnn.multiply(gg, valid, memory_config=dram)
            bm = ttnn.multiply(beta, valid, memory_config=dram)
            for t in (gg, beta, valid):
                ttnn.deallocate(t)
            gg, beta = gm, bm
        self.pos = start + n
        g_s = ttnn.slice(interleave(gg, 32), [0, 0, 0], [1, steps, g.nh], memory_config=dram)
        beta_s = ttnn.slice(interleave(beta, 32), [0, 0, 0], [1, steps, g.nh], memory_config=dram)

        if self.scan == "exact":
            u, o0, fin = self._chunks_exact(q_s, k_s, v_s, g_s, beta_s)
            return self._finish_scan(u, o0, fin, st, actual_start, gate, new_conv)
        v_aug = ttnn.matmul(v_s, self.place, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=self.mm_cfg)
        ttnn.deallocate(v_s)
        if self.scan == "chunk":
            u, o0, fin = self._chunks_op(q_s, k_s, v_aug, g_s, beta_s)
            return self._finish_scan(u, o0, fin, st, actual_start, gate, new_conv)

        # the row's transform: S'_0 = [I | 0] on v' = [0 | v] -> o' = [U | O0], final [A | B]
        o_aug, fin = ttnn.transformer.chunk_gated_delta_rule(
            q_s,
            k_s,
            v_aug,
            g_s,
            beta_s,
            scale=g.dk**-0.5,
            initial_state=self.ident_ab,
            output_final_state=True,
            chunk_size=32,
            output_head_major=True,
            wy_inverse=self.wy,
            num_key_heads=g.nh,
            **self.gdn_consts,
        )
        for t in (q_s, k_s, v_aug, g_s, beta_s):
            ttnn.deallocate(t)

        # chain the rows' transforms from the served state: this row's entry state and the chunk's final state
        eb = ttnn.subtract(fin, self.ident_ab, dtype=ttnn.float32, memory_config=dram)
        ttnn.deallocate(fin)
        eb16 = ttnn.typecast(eb, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(eb)
        eb_all = ttnn.all_gather(eb16, dim=0, cluster_axis=self.sp_axis, memory_config=dram)  # [SP, nh, dk, dk+dv]
        ttnn.deallocate(eb16)
        entry, final = ttnn.experimental.kda.chain_affine_transforms(
            eb_all,
            st.gdp,
            actual_start=actual_start,
            local_rows=self.rows,
            memory_config=dram,
            sequence_parallel_axis=self.sp_axis,
        )
        ttnn.deallocate(eb_all)

        # outputs of the kept sub-steps (3t + 2): o = O0 + U S_c, fp32
        dkv = g.dk + g.dv
        o_rm = ttnn.to_layout(o_aug, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)  # [nh, 3 rows, dk + dv]
        ttnn.deallocate(o_aug)
        o_rm = ttnn.reshape(o_rm, (1, g.nh, rows, g.nhh * dkv))
        base = (g.nhh - 1) * dkv
        u = ttnn.slice(o_rm, [0, 0, 0, base], [1, g.nh, rows, base + g.dk], memory_config=dram)
        o0 = ttnn.slice(o_rm, [0, 0, 0, base + g.dk], [1, g.nh, rows, base + dkv], memory_config=dram)
        ttnn.deallocate(o_rm)
        u = ttnn.to_layout(u, ttnn.TILE_LAYOUT, memory_config=dram)
        o0 = ttnn.to_layout(o0, ttnn.TILE_LAYOUT, memory_config=dram)
        us = ttnn.matmul(
            u,
            ttnn.reshape(entry, (1, g.nh, g.dk, g.dv)),
            dtype=ttnn.float32,
            memory_config=dram,
            compute_kernel_config=self.mm_cfg,
        )
        ttnn.deallocate(u)
        ttnn.deallocate(entry)
        o = ttnn.add(o0, us, dtype=ttnn.bfloat16, memory_config=dram)  # [1, nh, rows, dv]
        ttnn.deallocate(o0)
        ttnn.deallocate(us)
        return self._output(o, gate, final, new_conv)

    def _conv_tail(self, proj, table, conv, n: int, first: int):
        """The last three pre-conv rows before the chunk's position n (chunk-relative) -> [1, 3, conv_w] on every SP
        row. A row comes from the gathered last tile rows ``table`` [SP x 32, C], from a gathered window of the rows
        around n, or, before the chunk, from the served ``conv`` state."""
        g, dram, rows = self.geo, ttnn.DRAM_MEMORY_CONFIG, self.rows
        need = []
        for rel in range(n - CONV_HISTORY, n):
            if rel < 0:
                need.append(("conv", CONV_HISTORY + rel))
                continue
            r, l = (rel // rows + first) % self.sp, rel % rows
            need.append(("last", 32 * r + l - (rows - 32)) if l >= rows - 32 else ("win", r, l))
        win, w0, ww = None, 0, 0
        ls = [x[2] for x in need if x[0] == "win"]
        if ls:
            w0 = (min(ls) // 32) * 32
            ww = min(64, rows - w0)
            part = ttnn.slice(proj, [0, 0, w0, 0], [1, 1, w0 + ww, g.conv_w], memory_config=dram)
            gat = ttnn.all_gather(part, dim=2, cluster_axis=self.sp_axis, memory_config=dram)
            ttnn.deallocate(part)
            win = ttnn.to_layout(gat, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
            ttnn.deallocate(gat)
            win = ttnn.reshape(win, (self.sp * ww, g.conv_w))
        hist = ttnn.reshape(conv, (CONV_HISTORY, g.conv_w))
        picks = []
        for x in need:
            if x[0] == "win":
                src, i = win, x[1] * ww + x[2] - w0
            else:
                src, i = (hist if x[0] == "conv" else table), x[1]
            picks.append(ttnn.slice(src, [i, 0], [i + 1, g.conv_w], memory_config=dram))
        out = ttnn.concat(picks, dim=0, memory_config=dram)
        for t in picks:
            ttnn.deallocate(t)
        if win is not None:
            ttnn.deallocate(win)
        return ttnn.reshape(out, (1, CONV_HISTORY, g.conv_w))

    def _output(self, o, gate, final, new_conv):
        """o [1, nh, rows, dv] bf16 -> attn_out [1, 1, rows, H/TP]; the state after the chunk becomes self.state."""
        g, dram = self.geo, ttnn.DRAM_MEMORY_CONFIG
        rows = o.shape[2]

        # y = rms_norm_head(o * silu(gate)) * o_norm, token-major [1, rows, nh, dv] for the per-head norm
        o_t = ttnn.permute(o, (0, 2, 1, 3), memory_config=dram)
        ttnn.deallocate(o)
        sg = ttnn.silu(gate, memory_config=dram)
        ttnn.deallocate(gate)
        sg = ttnn.reshape(sg, (1, rows, g.nh, g.dv))
        y = ttnn.multiply(o_t, sg, memory_config=dram)
        ttnn.deallocate(o_t)
        ttnn.deallocate(sg)
        yn = ttnn.rms_norm(y, epsilon=self.eps, memory_config=dram, compute_kernel_config=self.mm_cfg)
        ttnn.deallocate(y)
        yn = ttnn.reshape(yn, (1, 1, rows, g.gw))
        yw = ttnn.multiply(yn, self.o_norm, memory_config=dram)
        ttnn.deallocate(yn)

        # wo row-parallel: fp32 partial [rows, H], reduce_scatter over the TP axis -> [rows, H/TP]
        part = ttnn.linear(yw, self.w_o, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.mm_cfg)
        ttnn.deallocate(yw)
        red = ttnn.reduce_scatter(part, dim=3, cluster_axis=self.tp_axis, memory_config=dram)
        ttnn.deallocate(part)
        out = ttnn.typecast(red, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(red)

        self._set_state(TtGdpState(self.mesh, g, final, new_conv))
        return out

    # ------------------------------------------------------------------ per-chunk transforms + exact scan
    def _split(self, t):
        """fp32 t -> (hi, lo) bf16 with hi + lo = t to about 2^-17 relative."""
        dram = ttnn.DRAM_MEMORY_CONFIG
        hi = ttnn.typecast(t, ttnn.bfloat16, memory_config=dram)
        hf = ttnn.typecast(hi, ttnn.float32, memory_config=dram)
        r = ttnn.subtract(t, hf, memory_config=dram)
        ttnn.deallocate(hf)
        lo = ttnn.typecast(r, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(r)
        return hi, lo

    def _mm(self, a, b):
        """a @ b for fp32 a, b without the FPU's TF32 read of fp32 operands: ah bh + ah bl + al bh, fp32 out."""
        dram = ttnn.DRAM_MEMORY_CONFIG
        ah, al = self._split(a)
        bh, bl = self._split(b)
        out = None
        for x, y in ((ah, bh), (ah, bl), (al, bh)):
            p = ttnn.matmul(x, y, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.mm_cfg)
            if out is None:
                out = p
            else:
                n = ttnn.add(out, p, memory_config=dram)
                ttnn.deallocate(out)
                ttnn.deallocate(p)
                out = n
        for t in (ah, al, bh, bl):
            ttnn.deallocate(t)
        return out

    def _mm_c(self, a, b):
        """a @ b for fp32 a and an exact bf16 constant b: ah b + al b, fp32 out."""
        dram = ttnn.DRAM_MEMORY_CONFIG
        ah, al = self._split(a)
        x = ttnn.matmul(ah, b, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.mm_cfg)
        y = ttnn.matmul(al, b, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.mm_cfg)
        for t in (ah, al):
            ttnn.deallocate(t)
        out = ttnn.add(x, y, memory_config=dram)
        ttnn.deallocate(x)
        ttnn.deallocate(y)
        return out

    def _l2norm_heads(self, x, dtype=ttnn.bfloat16):
        """x [1, S, nh dk] bf16 -> [nc, 32, nh, dk] ``dtype``, every head's row divided by sqrt(sum x^2 + eps) in fp32
        (squares and rsqrt on the SFPU, the head sums as exact hi / lo matmuls), rounded once to ``dtype``."""
        g, dram = self.geo, ttnn.DRAM_MEMORY_CONFIG
        xf = ttnn.typecast(x, ttnn.float32, memory_config=dram)
        ttnn.deallocate(x)
        sq = ttnn.multiply(xf, xf, memory_config=dram)
        ss = self._mm_c(sq, self.head_sum)  # [1, S, nh]
        ttnn.deallocate(sq)
        rs = ttnn.rsqrt(ttnn.add(ss, self.l2_eps, memory_config=dram), memory_config=dram)
        ttnn.deallocate(ss)
        rse = self._mm_c(rs, self.head_bcast)  # [1, S, nh dk]
        ttnn.deallocate(rs)
        xn = ttnn.multiply(xf, rse, memory_config=dram)
        ttnn.deallocate(xf)
        ttnn.deallocate(rse)
        if dtype == ttnn.float32:
            x16 = xn
        else:
            x16 = ttnn.typecast(xn, dtype, memory_config=dram)
            ttnn.deallocate(xn)
        r = ttnn.to_layout(x16, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(x16)
        r = ttnn.reshape(r, (self.nc, 32, g.nh, g.dk))
        out = ttnn.to_layout(r, ttnn.TILE_LAYOUT, memory_config=dram)
        ttnn.deallocate(r)
        return out

    def _compose(self, x, y):
        """x after y, both [n, nh, dk, dk + dv] = [A | B]: [A_x A_y | A_x B_y + B_x] = A_x @ y + [0 | B_x]."""
        g, dram = self.geo, ttnn.DRAM_MEMORY_CONFIG
        n = x.shape[0]
        ax = ttnn.slice(x, [0, 0, 0, 0], [n, g.nh, g.dk, g.dk], memory_config=dram)
        z = self._mm(ax, y)
        ttnn.deallocate(ax)
        bx = ttnn.multiply(x, self.b_mask, memory_config=dram)
        out = ttnn.add(z, bx, memory_config=dram)
        ttnn.deallocate(z)
        ttnn.deallocate(bx)
        return out

    def _heads_major(self, x, width):
        """[1, S, nh width] -> [nc, nh, 32, width] (chunk, head, step in chunk), same dtype."""
        g, dram = self.geo, ttnn.DRAM_MEMORY_CONFIG
        r = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(x)
        r = ttnn.reshape(r, (self.nc, 32, g.nh, width))
        t = ttnn.to_layout(r, ttnn.TILE_LAYOUT, memory_config=dram)
        ttnn.deallocate(r)
        out = ttnn.permute(t, (0, 2, 1, 3), memory_config=dram)
        ttnn.deallocate(t)
        return out

    def _per_step(self, x, col: bool):
        """[1, S, nh] fp32 -> its rows [nc, nh, 1, 32], or columns [nc, nh, 32, 1] (one value per step in chunk)."""
        g, dram = self.geo, ttnn.DRAM_MEMORY_CONFIG
        t = ttnn.reshape(x, (self.nc, 32, g.nh))
        tr = ttnn.transpose(t, -2, -1, memory_config=dram)  # [nc, nh, 32]
        row = ttnn.reshape(tr, (self.nc, g.nh, 1, 32))
        if not col:
            return row
        out = ttnn.transpose(row, -2, -1, memory_config=dram)
        ttnn.deallocate(row)
        return out

    def _chunks_exact(self, q_s, k_s, v_s, g_s, beta_s):
        """Every 32-step chunk's transform from S_in in fp32 (exact hi / lo matmuls), per (chunk, head):
            gam = cumsum(g), E_ij = exp(gam_i - gam_j) (i >= j), N = -strict_lower(beta_i k_i.k_j E_ij),
            T = (I - N)^-1 blockwise: T = I; T += T (N o m_b) T for b = 1, 2, 4, 8, 16
            u = T (beta v), w = T (beta e^gam k), M = (q k^T) * E (q scaled by dk^-1/2)
            outputs o = O0 + U S_in: U = e^gam q - M w, O0 = M u
            S_out = A S_in + B: A = e^gam_C I - Kd^T w, B = Kd^T u, Kd = e^(gam_C - gam) k
        Returns U [nc, nh, 32, dk], O0 [nc, nh, 32, dv], [A | B] [nc, nh, dk, dk + dv] (all fp32)."""
        g, dram = self.geo, ttnn.DRAM_MEMORY_CONFIG
        nc, C = self.nc, 32

        def mul(a, b):
            return ttnn.multiply(a, b, memory_config=dram)

        def free(*ts):
            for t in ts:
                ttnn.deallocate(t)

        q = self._l2norm_heads(q_s, ttnn.float32)  # [nc, 32, nh, dk]
        k = self._l2norm_heads(k_s, ttnn.float32)
        q = ttnn.permute(q, (0, 2, 1, 3), memory_config=dram)
        k_ = ttnn.permute(k, (0, 2, 1, 3), memory_config=dram)  # [nc, nh, 32, dk]
        ttnn.deallocate(k)
        k = k_
        qs = ttnn.multiply(q, float(g.dk**-0.5), memory_config=dram)
        ttnn.deallocate(q)
        v16 = self._heads_major(v_s, g.dv)
        v = ttnn.typecast(v16, ttnn.float32, memory_config=dram)  # [nc, nh, 32, dv]
        ttnn.deallocate(v16)

        # gam = cumsum of g within the chunk, its columns, the decay matrix E. Not a matmul with upper ones: the
        # FPU's accumulation keeps ~2^-13 of the partial sums, and gam reaches ~-200 (2.5 % in every decay)
        g_row = self._per_step(g_s, col=False)
        ttnn.deallocate(g_s)
        gam_row = ttnn.cumsum(ttnn.reshape(g_row, (nc, g.nh, C)), dim=-1)  # [nc, nh, 32] fp32 adds
        ttnn.deallocate(g_row)
        gam_row = ttnn.reshape(gam_row, (nc, g.nh, 1, C))
        gam_col = ttnn.transpose(gam_row, -2, -1, memory_config=dram)  # [nc, nh, 32, 1]

        def exp_neg(t):
            """exp of a log-decay (<= 0): a chunk's cumulative decay reaches ~-200 (g >= -20 per token), below fp32's
            normal range, where the SFPU exp is not 0; floored at -80 (e^-80 ~ 2e-35, a zero in every use)."""
            c = ttnn.clamp(t, min=EXP_FLOOR, max=0.0, memory_config=dram)
            out = ttnn.exp(c, memory_config=dram)
            ttnn.deallocate(c)
            return out

        d = ttnn.subtract(gam_col, gam_row, memory_config=dram)  # [nc, nh, 32, 32] gam_i - gam_j
        ed = exp_neg(d)  # the upper triangle (> 0) clamps to 0 and is masked
        ttnn.deallocate(d)
        E = mul(ed, self.tril_c)
        ttnn.deallocate(ed)
        egam = exp_neg(gam_col)  # [nc, nh, 32, 1]
        gam_last = ttnn.slice(gam_col, [0, 0, C - 1, 0], [nc, g.nh, C, 1], memory_config=dram)  # [nc, nh, 1, 1]
        dl = ttnn.subtract(gam_last, gam_col, memory_config=dram)
        edl = exp_neg(dl)  # e^(gam_C - gam) [nc, nh, 32, 1]
        egl = exp_neg(gam_last)  # [nc, nh, 1, 1]
        free(gam_row, gam_col, gam_last, dl)
        beta = self._per_step(beta_s, col=True)  # [nc, nh, 32, 1]
        ttnn.deallocate(beta_s)

        # T = (I - N)^-1, N = -strict_lower(beta_i (k k^T)_ij E_ij)
        kt = ttnn.transpose(k, -2, -1, memory_config=dram)  # [nc, nh, dk, 32]
        kk = self._mm(k, kt)
        ttnn.deallocate(kt)
        n = mul(mul(kk, beta), mul(E, self.neg_stril_c))
        ttnn.deallocate(kk)
        # blockwise: with T the inverse of the diagonal b-blocks, the 2b-blocks' inverse is T + T (N o m_b) T (m_b: the
        # lower-left b x b quarter of every 2b-block). Its intermediates stay bounded by |T|, unlike the product of
        # nilpotent powers, whose cancelling terms amplify the matmuls' rounding (T rel 0.005 on the layer-4 input)
        tinv = ttnn.clone(self.eye_c, memory_config=dram)
        for m in self.wy_masks:
            nm = mul(n, m)
            tn = self._mm(tinv, nm)
            ttnn.deallocate(nm)
            tnt = self._mm(tn, tinv)
            ttnn.deallocate(tn)
            t2 = ttnn.add(tinv, tnt, memory_config=dram)
            free(tinv, tnt)
            tinv = t2
        ttnn.deallocate(n)

        bv = mul(v, beta)
        ttnn.deallocate(v)
        u = self._mm(tinv, bv)  # [nc, nh, 32, dv]
        ttnn.deallocate(bv)
        bek = mul(k, mul(beta, egam))
        w = self._mm(tinv, bek)  # [nc, nh, 32, dk]
        free(bek, tinv, beta)

        # outputs: M = (q k^T) * E; U = e^gam q - M w; O0 = M u
        kt = ttnn.transpose(k, -2, -1, memory_config=dram)
        qk = self._mm(qs, kt)
        ttnn.deallocate(kt)
        M = mul(qk, E)
        free(qk, E)
        mw = self._mm(M, w)
        eq = mul(qs, egam)
        U = ttnn.subtract(eq, mw, memory_config=dram)
        free(mw, eq, qs, egam)
        O0 = self._mm(M, u)
        ttnn.deallocate(M)

        # the chunk's transform: A = e^gam_C I - Kd^T w, B = Kd^T u
        kd = mul(k, edl)
        free(k, edl)
        kdt = ttnn.transpose(kd, -2, -1, memory_config=dram)  # [nc, nh, dk, 32]
        ttnn.deallocate(kd)
        kw = self._mm(kdt, w)
        ei = mul(self.eye_k, egl)  # [nc, nh, dk, dk]
        A = ttnn.subtract(ei, kw, memory_config=dram)
        free(kw, ei, egl, w)
        B = self._mm(kdt, u)
        free(kdt, u)
        fin = ttnn.concat([A, B], dim=3, memory_config=dram)
        free(A, B)
        return U, O0, fin

    def _chunks_op(self, q_s, k_s, v_aug, g_s, beta_s):
        """Every 32-step chunk's transform by chunk_gated_delta_rule from [I | 0] on v' = [0 | v]: U, O0, [A | B]."""
        g, dram = self.geo, ttnn.DRAM_MEMORY_CONFIG
        nc, C, dkv = self.nc, 32, g.dk + g.dv
        # every 32-step chunk from [I | 0]: o' [nc nh, C, dk + dv] (chunk-major), its transform [nc, nh, dk, dk + dv];
        # in groups of chunks whose heads fit the op's one-core-per-head scan
        ins = [
            self._l2norm_heads(q_s),
            self._l2norm_heads(k_s),
            ttnn.reshape(v_aug, (nc, C, g.nh * dkv)),
            ttnn.reshape(g_s, (nc, C, g.nh)),
            ttnn.reshape(beta_s, (nc, C, g.nh)),
        ]
        os_, fins = [], []
        for c0 in range(0, nc, self.group):
            c1 = min(nc, c0 + self.group)
            part = [
                ttnn.slice(t, [c0] + [0] * (len(t.shape) - 1), [c1] + list(t.shape)[1:], memory_config=dram)
                for t in ins
            ]
            o_p, f_p = ttnn.transformer.chunk_gated_delta_rule(
                *part,
                scale=g.dk**-0.5,
                initial_state=self.ident_chunks[c1 - c0],
                output_final_state=True,
                chunk_size=C,
                output_head_major=True,
                wy_inverse=self.wy,
                **self.gdn_consts,
            )
            for t in part:
                ttnn.deallocate(t)
            os_.append(o_p)
            fins.append(f_p)
        for t in ins[:2] + [v_aug, g_s, beta_s]:
            ttnn.deallocate(t)
        o_c = ttnn.concat(os_, dim=0, memory_config=dram) if len(os_) > 1 else os_[0]
        fin = ttnn.concat(fins, dim=0, memory_config=dram) if len(fins) > 1 else fins[0]
        if len(os_) > 1:
            for t in os_ + fins:
                ttnn.deallocate(t)
        o_c = ttnn.reshape(o_c, (nc, g.nh, C, dkv))
        u = ttnn.slice(o_c, [0, 0, 0, 0], [nc, g.nh, C, g.dk], memory_config=dram)
        o0 = ttnn.slice(o_c, [0, 0, 0, g.dk], [nc, g.nh, C, dkv], memory_config=dram)
        ttnn.deallocate(o_c)
        return u, o0, ttnn.reshape(fin, (nc, g.nh, g.dk, dkv))

    def _finish_scan(self, u, o0, fin, st, actual_start, gate, new_conv):
        """Per-chunk U, O0, [A | B] -> the scan over the row's chunks, the SP chain, the kept outputs, _output."""
        g, dram = self.geo, ttnn.DRAM_MEMORY_CONFIG
        nc, dkv = self.nc, g.dk + g.dv
        # inclusive scan: P_n = T_n o ... o T_0 (Hillis-Steele, log2(nc) levels)
        P = fin
        d = 1
        while d < nc:
            later = ttnn.slice(P, [d, 0, 0, 0], [nc, g.nh, g.dk, dkv], memory_config=dram)
            earlier = ttnn.slice(P, [0, 0, 0, 0], [nc - d, g.nh, g.dk, dkv], memory_config=dram)
            z = self._compose(later, earlier)
            ttnn.deallocate(later)
            ttnn.deallocate(earlier)
            head = ttnn.slice(P, [0, 0, 0, 0], [d, g.nh, g.dk, dkv], memory_config=dram)
            nP = ttnn.concat([head, z], dim=0, memory_config=dram)
            for t in (head, z, P):
                ttnn.deallocate(t)
            P = nP
            d *= 2
        # the row's transform -> SP chain -> the row's entry state S_r and the chunk's final state
        row = ttnn.slice(P, [nc - 1, 0, 0, 0], [nc, g.nh, g.dk, dkv], memory_config=dram)
        eb = ttnn.subtract(row, self.ident_ab, dtype=ttnn.float32, memory_config=dram)
        ttnn.deallocate(row)
        eb16 = ttnn.typecast(eb, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(eb)
        eb_all = ttnn.all_gather(eb16, dim=0, cluster_axis=self.sp_axis, memory_config=dram)
        ttnn.deallocate(eb16)
        entry, final = ttnn.experimental.kda.chain_affine_transforms(
            eb_all,
            st.gdp,
            actual_start=actual_start,
            local_rows=self.rows,
            memory_config=dram,
            sequence_parallel_axis=self.sp_axis,
        )
        ttnn.deallocate(eb_all)
        # each chunk's entry state: S_r, then R_n = A_n S_r + B_n (the state after chunks 0 .. n) for n < nc - 1
        s_r = ttnn.reshape(entry, (1, g.nh, g.dk, g.dv))
        s_rep = ttnn.repeat(s_r, [nc - 1, 1, 1, 1])
        pa = ttnn.slice(P, [0, 0, 0, 0], [nc - 1, g.nh, g.dk, g.dk], memory_config=dram)
        pb = ttnn.slice(P, [0, 0, 0, g.dk], [nc - 1, g.nh, g.dk, dkv], memory_config=dram)
        ttnn.deallocate(P)
        ra = self._mm(pa, s_rep)
        for t in (pa, s_rep):
            ttnn.deallocate(t)
        r = ttnn.add(ra, pb, memory_config=dram)
        ttnn.deallocate(ra)
        ttnn.deallocate(pb)
        entries = ttnn.concat([s_r, r], dim=0, memory_config=dram)  # [nc, nh, dk, dv]
        ttnn.deallocate(r)
        ttnn.deallocate(entry)
        # outputs: o = O0 + U S_entry per chunk, then the kept sub-steps (3t + 2)
        us = self._mm(u, entries)
        ttnn.deallocate(u)
        ttnn.deallocate(entries)
        o = ttnn.add(o0, us, memory_config=dram)  # [nc, nh, C, dv] fp32
        ttnn.deallocate(o0)
        ttnn.deallocate(us)
        oh = ttnn.permute(o, (1, 0, 2, 3), memory_config=dram)  # [nh, nc, C, dv]
        ttnn.deallocate(o)
        o_rm = ttnn.to_layout(oh, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(oh)
        o_rm = ttnn.reshape(o_rm, (1, g.nh, self.rows, g.nhh * g.dv))
        sel = ttnn.slice(o_rm, [0, 0, 0, (g.nhh - 1) * g.dv], [1, g.nh, self.rows, g.nhh * g.dv], memory_config=dram)
        ttnn.deallocate(o_rm)
        sel = ttnn.to_layout(sel, ttnn.TILE_LAYOUT, memory_config=dram)
        o16 = ttnn.typecast(sel, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(sel)
        return self._output(o16, gate, final, new_conv)
