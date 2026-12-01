# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaNet of Qwen3.8-Flash-Next on Blackhole Galaxy: the qwen36 TPGatedDeltaNet with an fp32 g-gate.

Reference: HF Qwen4ExpTextGatedDeltaNet, g = -exp(A_log) * softplus(a + dt_bias), the log decay of the recurrent
state. qwen36 computes softplus(a + dt_bias) as a bf16 SOFTPLUS post-activation, which returns 0 for inputs below
about -8 and is ~75% low between -8 and -4. Flash-Next's a + dt_bias is negative for most tokens, so those tokens
get g = 0 (no decay): the state forgets too slowly and the error grows with the position, in prefill and decode
(layer 0 GDN output against HF over a 1920-token prefill: PCC 0.9994 in the first 128 tokens, 0.9887 in the last).
The standalone ttnn.softplus in fp32 matches torch (relative error < 1e-4 on [-17, 10]); the fused SOFTPLUS
activation flushes to 0 even on fp32 inputs, so the gate is an fp32 add followed by ttnn.softplus. dt_bias is kept
in fp32 from load time, so the add needs no typecast (decode: ~130 us per layer over the fused bf16 op, against
~300 us with both operands typecast per call).

Prefill continues the sequence across calls (chunked prefill): the recurrent and conv state are carried from one
forward_prefill to the next until reset_state.

Kept separate from qwen36 so that Qwen3.8-only changes never touch the validated Qwen3.6 model: the class inherits
TPGatedDeltaNet and, for the duration of its own prefill / decode calls only, replaces the module-level
_softplus_add the qwen36 code calls.

One user per chip (tt/slots.py): mesh row r holds `cols` users. Their decode state is one batch, the recurrent state
[users, ...] and the conv window [1, users, ...] (row u = user u), so a decode step of the row's users is one qwen36
decode call with B = users (forward_decode_row). Prefill runs one user at a time (the qwen36 chunk kernel keeps
B * heads-per-device <= ~32, and Flash-Next has 12 GDN heads per device): the user's rows are copied out of the batch
into B = 1 buffers, prefilled, and written back in place (the batch keeps its device address for a decode trace).
The users of one column are in different mesh rows and may have prompts of different lengths, so a prefill call takes
the number of valid tokens per row (row_valid): past it beta and g are zeroed, which makes the state update the
identity (as qwen36's own valid_len masking does, but per row), and the conv state is taken at that point. A row with
no valid tokens keeps its state unchanged. A decode step keeps the state of the users that do not take it
(slots.DecodeKeep): the fused decode (gdn_conv_decode, then gdn_decode_qkv) writes neither their conv window nor their
recurrent state (the ops' masks); the unfused one zeroes their beta and g and its window shift selects their old taps.
Either way a paused user's state does not move.

The recurrent state of a user is a contiguous run of tiles of the batch, so _put_user writes it back in place with one
page copy (update_padded_kv_cache direct_offset) whose offset is a runtime argument: one program for every user, and no
rewrite of the other users' rows.

Speculative verify steps (forward_verify_row) with prefix_scan (QWEN38_SPEC_GDN_SCAN, off by default, unvalidated) run
the whole layer over all k + 1 inputs per user at once: the conv over every row from each user's slot (conv_verify_rows:
the conv inputs 1..k of the pass are the window's slots, _conv_ahead), then the recurrence of all inputs in one program
(tt/fused/gdn_verify.py) that leaves the state after input t in prefix slot t (slot 0: the live state, slots 1..k:
_row_ahead) and starts from the slot the model's GdnSlotSelection names (tt/gdn_slots.py); the layer's state then needs
no snapshots and no commit. With QWEN38_VERIFY_GDN_ROWS_SCAN (on by default) the pass's GDN body from the projection
to the gated rows is one program instead (tt/fused/gdn_rows_scan.py, _verify_rows_scan): only the conv window's start
and commit (conv_window_commit) stay ttnn ops.
"""

import os
from contextlib import contextmanager

import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.gdn import fused_chunk
from models.demos.blackhole.qwen36.tt.gdn import tp as qwen36_gdn
from models.demos.blackhole.qwen36.tt.gdn.tp import TPGatedDeltaNet
from models.demos.qwen38_flash_next.tt.fused import gdn_rows_scan as rows_scan
from models.demos.qwen38_flash_next.tt.fused.gdn_verify import gdn_verify
from models.demos.qwen38_flash_next.tt.matmul_configs import call_program_config
from models.demos.qwen38_flash_next.tt.row_split import ROW_ALIGN, zero_
from models.demos.qwen38_flash_next.tt.run_config import GDN_STATE_BF16_ENV, gdn_state_bf16
from models.demos.qwen38_flash_next.tt.slots import per_chip

# Row-split prefill scan: fp32 state matmuls, fp32 accumulation.
_SCAN_COMPUTE = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)


# Set to "1": the GDN recurrent state in bf16 instead of fp32 (qwen36's switch, read by its TPGatedDeltaNet too).
def gdn_state_dtype():
    """The dtype of the GDN recurrent state: fp32, or bf16 with GDN_STATE_BF16_ENV=1 (tt/run_config.py). The row-split
    prefill needs fp32."""
    return ttnn.bfloat16 if gdn_state_bf16() else ttnn.float32


def softplus_add_fp32(a, bias):
    """softplus(a + bias) -> fp32 (a bf16, bias fp32)."""
    return ttnn.add(
        a,
        bias,
        dtype=ttnn.float32,
        activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SOFTPLUS, 1.0, 20.0)],
    )


def load_gdn_qkvzab_dram_sharded(mesh, sd, args, cache_dir=None):
    """The folded [qkv | z | a | b] GDN input weight, DRAM-sharded for QWEN38_GDN_DRAM_READERS (Task 65.4): folded as
    qwen36's load_gdn_weights_tp folds it, each chip's columns zero-padded to the full width of its bank shards. The
    prefill matmul reads a DRAM-sharded weight with partly filled last banks wrongly (test_gdn_dram_sharded_layout);
    _project_qkvzab slices the padded columns' outputs away."""
    P = "linear_attn." if any(k.startswith("linear_attn.") for k in sd) else ""
    qkv_key = P + ("in_proj_qkv.weight" if (P + "in_proj_qkv.weight") in sd else "qkv_proj.weight")
    qkv = tpc.prepare_gdn_qkv(
        sd[qkv_key], args.gdn_key_dim, args.gdn_value_dim, args.gdn_nk, args.gdn_dk, args.gdn_nv, args.gdn_dv, args.tp
    )
    z, a, b = (sd[P + f"in_proj_{n}.weight"] for n in "zab")
    qkv_per, z_per, nv_per = args.gdn_qkv_dim_tp, args.gdn_z_dim_tp, args.gdn_nv_tp
    blocks = []
    for d in range(args.tp):
        block = torch.cat(
            [
                qkv[d * qkv_per : (d + 1) * qkv_per],
                z[d * z_per : (d + 1) * z_per],
                a[d * nv_per : (d + 1) * nv_per],
                b[d * nv_per : (d + 1) * nv_per],
            ],
            dim=0,
        )
        blocks.append(torch.nn.functional.pad(block, (0, 0, 0, args.gdn_qkvzab_padded_dim_tp - block.shape[0])))
    return tpc.shard_w(
        torch.cat(blocks, dim=0),
        mesh,
        dim=-1,
        memory_config=args.gdn_qkvzab_weight_memcfg,
        cache_path=None if cache_dir is None else str(cache_dir / "qkvzab.dramshard.padded"),
        dtype=ttnn.bfloat8_b,
    )


def load_gdn_weights(mesh, sd, args, cache_dir=None):
    """qwen36's load_gdn_weights_tp; with QWEN38_GDN_DRAM_READERS the folded qkvzab weight it loads interleaved is
    replaced by the padded DRAM-sharded one (load_gdn_qkvzab_dram_sharded)."""
    tw = qwen36_gdn.load_gdn_weights_tp(mesh, sd, args, cache_dir=cache_dir)
    if getattr(args, "gdn_dram_readers", None):
        ttnn.deallocate(tw["qkvz"])
        tw["qkvz"] = load_gdn_qkvzab_dram_sharded(mesh, sd, args, cache_dir=cache_dir)
    return tw


@contextmanager
def _fp32_g_gate():
    saved = qwen36_gdn._softplus_add
    qwen36_gdn._softplus_add = softplus_add_fp32
    try:
        yield
    finally:
        qwen36_gdn._softplus_add = saved


class Qwen38GatedDeltaNet(TPGatedDeltaNet):
    def __init__(
        self,
        mesh,
        args,
        tw,
        tt_ccl,
        decode_fused=True,
        decode_matmul_configs=False,
        conv_fused=True,
        norm_fused=True,
        prefix_scan=False,
    ):
        """decode_matmul_configs: the decode projections (separate [qkv | z], out) on their DECODE_CONFIGS configs
        (tt/matmul_configs.py; the decoder layer passes decoder_layer.projection_decode_configs)."""
        super().__init__(mesh, args, tw, tt_ccl)
        # Decode recurrence through the fused ttnn.transformer.gdn_decode op instead of the ttnn op chain.
        self.decode_fused = decode_fused
        # With decode_fused: the decode conv as gdn_conv_decode and q / k / v read by gdn_decode_qkv
        # (_conv_recurrence_decode; run_config.GDN_CONV_FUSED_ENV); off: qwen36's conv chain before gdn_decode.
        self.conv_fused = conv_fused
        # With conv_fused: the output norm and gate as gdn_rms_norm_gated (_output_gate_decode;
        # run_config.GDN_NORM_FUSED_ENV); off: qwen36's norm and gate.
        self.norm_fused = norm_fused
        # gdn_rms_norm_gated takes the norm weight fp32 in every row of a tile [1, 32, V]; made here, once, not in a
        # traced step.
        self._norm_w_rows = (
            ttnn.repeat(ttnn.typecast(self.tw["norm_w"], ttnn.float32), [1, ttnn.TILE_SIZE, 1])
            if decode_fused and conv_fused and norm_fused and self.out_gate == "sigmoid"
            else None
        )
        self.decode_matmul_configs = decode_matmul_configs
        self.grid = mesh.compute_with_storage_grid_size()
        # Verify steps through the prefix-slot scan (tt/fused/gdn_verify.py) once enable_prefix_slots gave it slots.
        # Off by default (run_config.SPEC_GDN_SCAN_ENV): its kernels have never run on the Galaxy.
        self.prefix_scan = prefix_scan
        self._row_ahead = None  # prefix slots 1..k of the users' recurrent state [k * users, Nv, Dk, Dv] fp32
        self._conv_ahead = None  # conv inputs 1..k of the last verify pass [k, users, C] (the conv window's slots)
        self._selection = None  # the model's GdnSlotSelection (sel: each user's slot)
        self._settle_inputs = None  # zero q, k, v, beta, g of one token (settle_slots)
        self._rows_scan_constants = None  # gdn_rows_scan's gate constant tiles (enable_prefix_slots, rows scan on)
        # TEN-53: experimental wider depthwise prefill convolution.
        # Disabled by default pending Galaxy validation.
        self.enable_wider_prefill_conv = os.environ.get("QWEN38_GDN_WIDE_PREFILL_CONV", "0") == "1"
        dt_bias = self.tw["dt_bias"]
        self.tw["dt_bias"] = ttnn.typecast(dt_bias, ttnn.float32)
        ttnn.deallocate(dt_bias)
        # gdn_decode_qkv makes g from the raw a itself (_conv_recurrence_decode) and takes -exp(A_log) in fp32; made
        # here, once, not in a traced step.
        self._neg_exp_A32 = ttnn.typecast(self.tw["neg_exp_A"], ttnn.float32) if decode_fused and conv_fused else None
        # Chunked prefill: each forward_prefill continues from the recurrent and conv state the previous one left
        # (qwen36's cross-chunk carry); reset_state starts a new sequence from zeros.
        self._stable_state = True
        # One user per chip (init_users): the users that take a decode step. None in the one-user-per-row layout,
        # where every row decodes.
        self._keep = None
        self._wide_conv1d_wprep = {}
        self.wide_prefill_max_tokens = int(os.environ.get("QWEN38_GDN_WIDE_PREFILL_MAX_TOKENS", "256"))
        # DRAM-sharded input projection (QWEN38_GDN_DRAM_READERS): qwen36 then also fuses the prefill all-gather into
        # the qkvzab matmul, which takes a K-sharded input; the Flash-Next decoder layer gives the GDN the replicated one.
        self._fuse_agmm = False
        # The padded DRAM-sharded qkvzab weight (load_gdn_weights with QWEN38_GDN_DRAM_READERS).
        self._dram_sharded = tw["qkvz"].memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED

    def _project_qkvzab(self, x, S, out_mc=None):
        """qwen36's projection, with a prefill's q / k / v / z / a / b in DRAM as on the interleaved weights: with the
        DRAM-sharded fused weight qwen36 would place them in L1 (out_mc), where a long chunk's z clashes with the scan
        kernel's buffers."""
        if self._fuse_ab and S > tpc.TILE_SIZE:
            out_mc = None
        return super()._project_qkvzab(x, S, out_mc=out_mc)

    def _conv1d_prefill_optimized(self, qkv, T, conv_state):
        """Depthwise causal conv1d + SiLU via ttnn.conv1d. Returns (out [1,T,C], new_state [1,K-1,C]) DRAM TILE.

        Prepends K-1 carry rows with padding=0 so one program serves every chunk (native pad only zeros,
        so it can't inject cross-chunk carry into a shared trace).
        """
        # WIDTH_SHARDED is experimental for depthwise convolution.
        # Log once per input length so the selected path is observable.
        if not hasattr(self, "_wide_conv_logged"):
            self._wide_conv_logged = set()

        if T not in self._wide_conv_logged:
            logger.info(
                "TEN-53: experimental GDN prefill conv: T={}, channels={}",
                T,
                self.qkv_dim_tp,
            )
            self._wide_conv_logged.add(T)

        dev, K, C = self.mesh, self.K, self.qkv_dim_tp
        _dram = ttnn.DRAM_MEMORY_CONFIG
        Lin = (K - 1) + T
        if conv_state is None:
            pad = ttnn.zeros(
                [1, K - 1, C], device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=_dram
            )
            xin = ttnn.concat([pad, qkv], dim=1, memory_config=_dram)
            ttnn.deallocate(pad)
        else:
            xin = ttnn.concat([conv_state, qkv], dim=1, memory_config=_dram)
        # Preserve the last K-1 rows of the combined carry and input.
        # This also handles chunks shorter than the convolution kernel.
        state_slice = ttnn.slice(xin, (0, Lin - (K - 1), 0), (1, Lin, C))
        state_tiled = ttnn.to_layout(state_slice, ttnn.TILE_LAYOUT)
        new_state = ttnn.to_memory_config(state_tiled, _dram)

        # Free only independently allocated intermediate buffers.
        # Preserve new_state and any storage shared with xin.
        keep_addresses = {xin.buffer_address(), new_state.buffer_address()}
        if state_tiled.buffer_address() not in keep_addresses:
            ttnn.deallocate(state_tiled)
        keep_addresses.add(state_tiled.buffer_address())
        if state_slice.buffer_address() not in keep_addresses:
            ttnn.deallocate(state_slice)

        xin = ttnn.to_layout(xin, ttnn.ROW_MAJOR_LAYOUT, memory_config=_dram)
        xin = ttnn.reshape(xin, (1, Lin, 1, C))
        cc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=tpc.PACKER_L1_ACC
        )
        # Needs l1_small_size on the device (prefill/demo set 24576); matches the validated A/B config.
        # TEN-53: experimental short-prefill depthwise convolution using
        # HEIGHT_SHARDED; WIDTH_SHARDED is incompatible with current grouped weight lowering.
        # Long sequences use the inherited Qwen3.6 implementation.
        layouts = {
            "HEIGHT": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            "BLOCK": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            "WIDTH": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        }
        layout_name = os.environ.get("QWEN38_GDN_PREFILL_LAYOUT", "HEIGHT").upper()
        if layout_name not in layouts:
            raise ValueError(f"Unsupported GDN prefill layout: {layout_name}")
        conv_layout = layouts[layout_name]
        logger.info("TEN-53 GDN prefill: layout={}, T={}", layout_name, T)
        grid_x = int(os.environ.get("QWEN38_GDN_PREFILL_GRID_X", "0"))
        grid_y = int(os.environ.get("QWEN38_GDN_PREFILL_GRID_Y", "1"))

        conv_kwargs = {
            "weights_dtype": ttnn.bfloat16,
            "shard_layout": conv_layout,
        }

        if grid_x > 0:
            if layout_name != "HEIGHT":
                raise ValueError("Explicit TEN-53 core grid currently supports HEIGHT only")

            compute_grid = dev.compute_with_storage_grid_size()
            if not (1 <= grid_x <= compute_grid.x):
                raise ValueError(f"Invalid grid_x={grid_x}")
            if not (1 <= grid_y <= compute_grid.y):
                raise ValueError(f"Invalid grid_y={grid_y}")

            conv_kwargs.update(
                override_sharding_config=True,
                core_grid=ttnn.CoreRangeSet(
                    {
                        ttnn.CoreRange(
                            ttnn.CoreCoord(0, 0),
                            ttnn.CoreCoord(grid_x - 1, grid_y - 1),
                        )
                    }
                ),
            )

        conv_cfg = ttnn.Conv1dConfig(**conv_kwargs)
        # Prepare once per input geometry/layout; reuse during traced replay.
        cache_key = (Lin, conv_layout, grid_x, grid_y)
        if cache_key not in self._wide_conv1d_wprep:
            self._wide_conv1d_wprep[cache_key] = ttnn.prepare_conv_weights(
                weight_tensor=self.tw["conv_w1d"],
                input_memory_config=_dram,
                input_layout=ttnn.ROW_MAJOR_LAYOUT,
                weights_format="OIHW",
                in_channels=C,
                out_channels=C,
                batch_size=1,
                input_height=1,
                input_width=Lin,
                kernel_size=(1, K),
                stride=(1, 1),
                padding=(0, 0),
                dilation=(1, 1),
                has_bias=False,
                groups=C,
                device=dev,
                input_dtype=ttnn.bfloat16,
                conv_config=conv_cfg,
                compute_config=cc,
            )
        prepared_weights = self._wide_conv1d_wprep[cache_key]

        out = ttnn.conv1d(
            input_tensor=xin,
            weight_tensor=prepared_weights,
            device=dev,
            in_channels=C,
            out_channels=C,
            batch_size=1,
            input_length=Lin,
            kernel_size=K,
            stride=1,
            padding=0,
            dilation=1,
            groups=C,
            dtype=ttnn.bfloat16,
            conv_config=conv_cfg,
            compute_config=cc,
            # L1_FULL slice: keep the conv in L1 instead of DRAM-width-slicing. The DRAM-slice path does
            # host reads that begin_trace_capture rejects (see uniad); L1_FULL is trace-safe (as UNet).
            slice_config=ttnn.Conv2dL1FullSliceConfig,
            return_output_dim=False,
            return_weights_and_bias=False,
        )
        ttnn.deallocate(xin)
        out = ttnn.sharded_to_interleaved(out, _dram)
        out = ttnn.reshape(out, (1, T, C))
        out = ttnn.to_layout(out, ttnn.TILE_LAYOUT, memory_config=_dram)
        # SiLU stays separate (folding via conv_config.activation drops PCC to ~0.84 on this depthwise).
        result = (ttnn.silu(out, memory_config=_dram), new_state)
        return result

    def _col_proj(self, x, weight, decode_progcfg, out_memory_config=ttnn.DRAM_MEMORY_CONFIG):
        """qwen36's column-parallel projection; with decode_matmul_configs, a decode step of the separate [qkv | z]
        weight (tw["qkvz"] without the folded a / b, the only one of _project_qkvzab's projections with a config) runs
        its config (tt/matmul_configs.py "gdn_qkvz") on the interleaved weight. Selected by projection, not by shape."""
        separate_qkvz_weight = weight is self.tw["qkvz"] and not self._fuse_ab
        config = (
            call_program_config(self.decode_matmul_configs, "gdn_qkvz", x, weight, self.grid)
            if separate_qkvz_weight
            else None
        )
        if config is not None:
            return tpc.matmul_1d_decode(x, weight, config, self.cfg, out_memory_config=out_memory_config)
        return super()._col_proj(x, weight, decode_progcfg, out_memory_config=out_memory_config)

    def _row_proj(self, x, weight):
        """Bound the GDN output projection's L1 footprint for large prefills."""
        max_tokens = 4096
        tokens = x.shape[-2]

        if tokens <= max_tokens:
            config = call_program_config(
                self.decode_matmul_configs,
                "gdn_out",
                x,
                weight,
                self.grid,
            )
            if config is not None:
                return tpc.matmul_1d_decode(
                    x,
                    weight,
                    config,
                    self.cfg,
                    out_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            return super()._row_proj(x, weight)

        # Split only the independent token dimension. Keep the original
        # projection implementation and perform TP reduction after joining.
        parts = []
        try:
            for start in range(0, tokens, max_tokens):
                end = min(start + max_tokens, tokens)
                x_part = ttnn.slice(
                    x,
                    (0, start, 0),
                    (x.shape[0], end, x.shape[-1]),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                try:
                    parts.append(super()._row_proj(x_part, weight))
                finally:
                    ttnn.deallocate(x_part)

            return ttnn.concat(
                parts,
                dim=1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        finally:
            for part in parts:
                ttnn.deallocate(part)

    def forward_prefill(self, *args, **kwargs):
        with _fp32_g_gate():
            return super().forward_prefill(*args, **kwargs)

    def _batched_prefill_zero(self, B, D):
        """Reuse a device-resident zero source during stable-state prefill.

        Return an owned clone because the parent implementation releases
        temporary convolution-window tensors after copying them.
        """
        if self._stable_state and self.conv_states is not None:
            for name in ("_zero_conv0_batched", "_zero_conv0"):
                zero = getattr(self, name, None)
                if zero is not None and tuple(zero.shape) == (1, B, D):
                    return ttnn.clone(zero)

        return super()._batched_prefill_zero(B, D)

    def forward_prefill_batched(self, *args, **kwargs):
        with _fp32_g_gate():
            return super().forward_prefill_batched(*args, **kwargs)

    def forward_decode(self, *args, **kwargs):
        with _fp32_g_gate():
            return super().forward_decode(*args, **kwargs)

    def _recurrence_decode_fused(self, q, k, v, beta, g):
        """qwen36's fused step; with paused users (keep), the op leaves their recurrent state unwritten (its mask)."""
        mask = None if self._keep is None else self._keep.gate
        return super()._recurrence_decode_fused(q, k, v, beta, g, mask=mask)

    def _conv_window_push(self, qkv):
        """qwen36's window shift; with paused users (keep), each tap is one select in place (where on the keep.conv
        flag, exact), so a paused user's window does not move."""
        keep = self._keep
        if keep is None:
            return super()._conv_window_push(qkv)
        st = self.conv_states
        # Tap j reads tap j + 1 before tap j + 1 is written, so the shift in place is safe in this order.
        for w, new in zip(st, [*st[1:], qkv]):
            ttnn.where(keep.conv, new, w, output_tensor=w)
        ttnn.deallocate(qkv)

    def _output_gate_decode(self, o, z):
        """qwen36's decode from the recurrence to the output projection; with the fused decode (TEN-106) one op,
        gdn_rms_norm_gated (the per-head RMS norm and the sigmoid(z) gate, straight into the [1, B, value_dim_tp]
        layout). Flash-Next's output gate is sigmoid; any other gate keeps qwen36's chain."""
        if self._norm_w_rows is None:
            return super()._output_gate_decode(o, z)
        gated = ttnn.transformer.gdn_rms_norm_gated(
            o, z, self._norm_w_rows, eps=1e-6, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        ttnn.deallocate(o)
        ttnn.deallocate(z)
        return gated

    def _conv_recurrence_decode(self, qkv, a, b):
        """qwen36's decode from the input projection to the recurrence; with the fused decode as two ops (TEN-106):
        gdn_conv_decode (window shift, conv and SiLU in one program; a paused user's window stays: keep.conv) and
        gdn_decode_qkv, which reads q / k / v straight from the conv output (no slices, head repeats, reshapes or
        typecasts), makes beta and g from the raw b and a (no sigmoid, softplus, multiply or typecast ops) and leaves a
        paused user's recurrent state unwritten (keep.gate)."""
        if not (self.decode_fused and self.conv_fused and self._stable_state):
            return super()._conv_recurrence_decode(qkv, a, b)
        tw = self.tw
        _L1 = ttnn.L1_MEMORY_CONFIG
        keep = self._keep

        conv = ttnn.transformer.gdn_conv_decode(
            qkv, self.conv_states, tw["conv_taps"], mask=None if keep is None else keep.conv, memory_config=_L1
        )
        ttnn.deallocate(qkv)

        # The trace baked in rec_state's address, so it has to be the fp32 interleaved buffer itself (as qwen36's
        # _recurrence_decode_fused).
        assert (
            self.rec_state.dtype == ttnn.float32 and not self.rec_state.memory_config().is_sharded()
        ), "decode_fused needs the fp32 interleaved rec_state (unset QWEN35_GDN_STATE_BF16)"
        # b and a go in raw: the op makes beta = sigmoid(b) and g = neg_exp_A * softplus(a + dt_bias) itself.
        o = ttnn.transformer.gdn_decode_qkv(
            conv,
            b,
            a,
            self.rec_state,
            scale=self.scale,
            eps=qwen36_gdn.L2_NORM_EPS,
            memory_config=_L1,
            mask=None if keep is None else keep.gate,
            dt_bias=tw["dt_bias"],
            neg_exp_A=self._neg_exp_A32,
        )
        for t in (conv, a, b):
            ttnn.deallocate(t)
        return o

    # ------------------------------------------------------------------------------------- one user per chip
    def _zeros(self, shape, dtype=ttnn.bfloat16):
        return ttnn.from_torch(
            torch.zeros(*shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def init_users(self, n_users):
        """The state of n_users users per mesh row as one batch (zeros, allocated once): recurrent state
        [n_users, Nv, Dk, Dv], K conv-window taps [1, n_users, qkv_dim_tp] and the prefill conv carry
        [n_users, K - 1, qkv_dim_tp]."""
        self.n_users = n_users
        self._row_rec = self._zeros((n_users, self.Nv, self.Dk, self.Dv), gdn_state_dtype())
        self._row_conv = [self._zeros((1, n_users, self.qkv_dim_tp)) for _ in range(self.K)]
        # Each user's prefill conv carry (its last K - 1 conv inputs), row u = user u.
        self._row_carry = self._zeros((n_users, self.K - 1, self.qkv_dim_tp))
        # qwen36's prefill zeroes tap 0 of the decode window from this (B = 1, one user at a time); without it, it
        # uploads a zero tile on every prefill chunk.
        self._zero_conv0 = self._zeros((1, 1, self.qkv_dim_tp))
        # Persistent zero source for batched prefill trace capture.
        self._zero_conv0_batched = self._zeros((1, n_users, self.qkv_dim_tp))
        self._keep = None
        self.B = 1
        self.rec_state = self.conv_states = self.conv_carry = None

    def reset_state(self):
        """With users (init_users): every user's state back to zeros, in place (the buffers keep their addresses).
        Without: qwen36's (allocates the B-row state)."""
        if getattr(self, "n_users", None) is None:
            return super().reset_state()
        self._assert_settled("reset_state")
        for buf in self.state_buffers():
            zero = ttnn.zeros_like(buf)
            ttnn.copy(zero, buf)
            ttnn.deallocate(zero)

    def state_buffers(self):
        """Every device tensor of the users' state (a traced decode saves and restores them around its warm-up). With
        the prefix scan the conv ahead rows too: a warm-up pass rewrites them while sel may still point into them."""
        ahead = [] if self._conv_ahead is None else [self._conv_ahead]
        return [self._row_rec, *self._row_conv, self._row_carry, *ahead]

    def forward_decode_row(self, x, keep=None):
        """One decode step of the row's users: x [1, 1, users, dim] (user u's token in row u) -> [1, 1, users, dim].
        keep: slots.DecodeKeep of the step (None: every user takes it). A user that does not keeps its recurrent
        state and conv window (its output is unused)."""
        self._assert_settled("a decode step")
        self.B = self.n_users
        self.rec_state, self.conv_states = self._row_rec, self._row_conv
        self._keep = keep
        try:
            with _paused_users_hold(self):
                return self.forward_decode(x)
        finally:
            self._keep = None
            self.B = 1
            self.rec_state = self.conv_states = None

    def forward_verify_row(self, x, keep, n, record):
        """n decode tokens per user in one call (a speculative verify step, tt/spec_verify.py), fused recurrence only:
        x [1, 1, n * users, dim] token-major (row t * users + u: user u's input t) -> [1, 1, n * users, dim]. The input
        projection, the beta / g gates, the output norm, gate and projection and the all-reduce take all n * users rows
        at once (rows a plain step's tile holds as padding); the conv window and the recurrence advance token by token,
        and record(t) runs after token t (the state after it, for the rollback). keep: as forward_decode_row (the same
        users take every token). With the prefix scan (scan_ready) nothing goes token by token: the conv runs over all
        rows from each user's slot (conv_verify_rows), the recurrence of all n tokens is one gdn_verify call, both leave
        the state after input t in prefix slot t, and record is not called (spec_verify.verify_recorded_states holds
        nothing of the layer)."""
        assert self.decode_fused, "forward_verify_row needs the fused decode recurrence"
        tw, Nk, Nv, Dk, Dv = self.tw, self.Nk, self.Nv, self.Dk, self.Dv
        users = self.n_users
        rows = n * users
        assert x.shape[-2] == rows, f"verify rows {x.shape[-2]} for {n} tokens of {users} users"
        _L1 = ttnn.L1_MEMORY_CONFIG
        self.B = users
        self.rec_state, self.conv_states = self._row_rec, self._row_conv
        scan = self.scan_ready
        # The scan holds the users that do not take the step inside conv_verify_rows / verify_rows_inputs.
        held = [ttnn.clone(w) for w in self._row_conv] if keep is not None and not scan else None
        self._keep = keep
        try:
            if scan and self.rows_scan_ready:  # the whole GDN body as one program (gdn_rows_scan)
                gated = self._verify_rows_scan(x, n, keep)
            else:
                with _fp32_g_gate():
                    x3 = ttnn.reshape(x, (1, rows, x.shape[-1]))
                    qkv, z, a, b = self._project_qkvzab(x3, rows, out_mc=_L1)
                    beta_all = ttnn.sigmoid(b, memory_config=_L1)  # [1, rows, Nv]
                    ttnn.deallocate(b)
                    g_all = ttnn.multiply(
                        tw["neg_exp_A"], qwen36_gdn._softplus_add(a, tw["dt_bias"]), memory_config=_L1
                    )
                    ttnn.deallocate(a)
                    if scan:
                        out_r = self._verify_scan(qkv, beta_all, g_all, n, keep)
                    else:
                        outs = []
                        for t in range(n):
                            o = self._recurrence_decode_fused(*self._verify_token_inputs(qkv, beta_all, g_all, t))
                            outs.append(ttnn.reshape(o, (users, Nv, Dv)))
                            record(t)
                        out_r = ttnn.concat(outs, dim=0, memory_config=_L1)  # [rows, Nv, Dv], token-major
                        for t in outs:
                            ttnn.deallocate(t)
                    for t in (qkv, beta_all, g_all):
                        ttnn.deallocate(t)
                out_n = ttnn.rms_norm(out_r, weight=tw["norm_w"], epsilon=1e-6, memory_config=_L1)  # gated norm (no +1)
                ttnn.deallocate(out_r)
                out_f = ttnn.reshape(out_n, (1, rows, self.value_dim_tp))
                gated = qwen36_gdn._gate_mul(out_f, z, _L1, gate=self.out_gate)
                ttnn.deallocate(out_n)
                ttnn.deallocate(z)
            partial = self._row_proj(gated, tw["out"])
            ttnn.deallocate(gated)
            partial = ttnn.reshape(partial, (1, 1, rows, partial.shape[-1]))
            return tpc.tp_all_reduce(partial, self.mesh, self.tt_ccl, self.args)
        finally:
            self._keep = None
            self.B = 1
            self.rec_state = self.conv_states = None
            if held is not None:  # the users that do not take the step keep their window (as forward_decode_row)
                for w, old in zip(self._row_conv, held):
                    new_part = ttnn.multiply(w, keep.conv)
                    old_part = ttnn.multiply(old, keep.conv_hold)
                    kept = ttnn.add(new_part, old_part)
                    ttnn.copy(kept, w)
                    for t in (kept, new_part, old_part, old):
                        ttnn.deallocate(t)

    def _verify_token_inputs(self, qkv, beta_all, g_all, t):
        """Token t of forward_verify_row: its conv window step (forward_decode's, on rows t * users ..; the window
        advances in place) -> the recurrence inputs q, k [users, 1, Nv, Dk], v [users, 1, Nv, Dv], beta, g [users, 1,
        Nv] of _recurrence_decode_fused."""
        tw, Nk, Nv, Dk, Dv = self.tw, self.Nk, self.Nv, self.Dk, self.Dv
        B, kd, _L1 = self.n_users, self.key_dim_tp, ttnn.L1_MEMORY_CONFIG
        lo, hi = t * B, (t + 1) * B
        st = self.conv_states
        for j in range(self.K - 1):
            ttnn.copy(st[j + 1], st[j])
        qkv_t = ttnn.slice(qkv, (0, lo, 0), (1, hi, self.qkv_dim_tp), memory_config=_L1)
        ttnn.copy(qkv_t, st[self.K - 1])
        ttnn.deallocate(qkv_t)
        conv = ttnn.multiply(st[0], tw["conv_taps"][0], memory_config=_L1)
        for j in range(1, self.K):
            conv = ttnn.mac(st[j], tw["conv_taps"][j], conv)
        conv = ttnn.silu(conv, memory_config=_L1)
        q = ttnn.reshape(ttnn.slice(conv, (0, 0, 0), (1, B, kd)), (B, Nk, Dk))
        k = ttnn.reshape(ttnn.slice(conv, (0, 0, kd), (1, B, 2 * kd)), (B, Nk, Dk))
        v = ttnn.reshape(ttnn.slice(conv, (0, 0, 2 * kd), (1, B, self.qkv_dim_tp)), (B, Nv, Dv))
        ttnn.deallocate(conv)
        rf = Nv // Nk
        q = ttnn.reshape(ttnn.repeat_interleave(q, rf, dim=1), (B, 1, Nv, Dk), memory_config=_L1)
        k = ttnn.reshape(ttnn.repeat_interleave(k, rf, dim=1), (B, 1, Nv, Dk), memory_config=_L1)
        v = ttnn.reshape(v, (B, 1, Nv, Dv), memory_config=_L1)
        beta = ttnn.reshape(ttnn.slice(beta_all, (0, lo, 0), (1, hi, Nv), memory_config=_L1), (B, 1, Nv))
        g = ttnn.reshape(ttnn.slice(g_all, (0, lo, 0), (1, hi, Nv), memory_config=_L1), (B, 1, Nv))
        return q, k, v, beta, g

    # ---------------------------------------------------------------------------- prefix slots (verify scan)
    @property
    def scan_ready(self):
        """Whether verify steps run the prefix-slot scan: switched on (prefix_scan), the fused decode (the scan is its
        kernels' token loop) and slots given (enable_prefix_slots)."""
        return self.prefix_scan and self.decode_fused and self._row_ahead is not None

    @property
    def slots_pending(self):
        """Whether a user's recurrent state is outside the live slot (Qwen38FlashNextModel.settle_gdn_slots)."""
        return self._selection is not None and self._selection.pending

    def _assert_settled(self, what):
        assert not self.slots_pending, f"{what} reads the live GDN state: settle the prefix slots first"

    def enable_prefix_slots(self, selection, ahead_blocks):
        """Prefix slots 1..ahead_blocks next to the live state (zeros, allocated once and grown only before any trace
        captured them; the caller checks) and the model's slot selection."""
        assert getattr(self, "n_users", None) is not None, "prefix slots need the users' state (init_users)"
        assert gdn_state_dtype() == ttnn.float32, "the prefix scan keeps fp32 state (gdn_decode's)"
        self._assert_settled("growing the prefix slots")
        self._selection = selection
        if self.rows_scan_switch and self._rows_scan_constants is None:  # once, before any trace captures a pass
            self._rows_scan_constants = rows_scan.gate_constants(ttnn, self.tw["dt_bias"], self.tw["neg_exp_A"])
        if self._row_ahead is not None and self._row_ahead.shape[0] >= ahead_blocks * self.n_users:
            return
        for t in (self._row_ahead, self._conv_ahead):
            if t is not None:
                ttnn.deallocate(t)
        self._row_ahead = self._zeros((ahead_blocks * self.n_users, self.Nv, self.Dk, self.Dv), ttnn.float32)
        self._conv_ahead = self._zeros((ahead_blocks, self.n_users, self.qkv_dim_tp))  # slots on dim 0

    def prefix_slot_bytes(self):
        """Device bytes of the ahead slots per chip, recurrent state and conv inputs (logical, before tile padding; 0
        without)."""
        if self._row_ahead is None:
            return 0
        rows = self._row_ahead.shape[0]  # ahead blocks x users
        return rows * self.Nv * self.Dk * self.Dv * 4 + rows * self.qkv_dim_tp * 2

    def _verify_scan(self, qkv, beta_all, g_all, n, keep):
        """forward_verify_row's n tokens with the prefix scan, every op over all n * users rows: the conv from each
        user's slot (conv_verify_rows), the recurrence inputs (verify_rows_inputs), then one gdn_verify call -> o
        [n * users, Nv, Dv] fp32, token-major."""
        _L1 = ttnn.L1_MEMORY_CONFIG
        users, tw = self.n_users, self.tw
        keep_rows = getattr(keep, "verify_rows", None)  # verify_keep_rows, once per pass (model._verify_slot_masks)
        conv = conv_verify_rows(
            ttnn,
            self._row_conv,
            self._conv_ahead,
            self._selection.conv_select,
            qkv,
            tw["conv_taps"],
            n,
            users,
            keep=keep,
            memory_config=_L1,
            keep_rows=keep_rows,
        )
        dims = (self.Nk, self.Nv, self.Dk, self.Dv, self.key_dim_tp)
        gate = None if keep is None else keep.gate
        gate_rows = None if keep_rows is None else keep_rows.gate
        cast_once = getattr(self.args, "verify_gdn_cast_once", False)  # run_config.VERIFY_GDN_CAST_ONCE_ENV
        q, k, v, beta, g = verify_rows_inputs(
            ttnn, conv, beta_all, g_all, n, users, dims, gate, _L1, gate_rows=gate_rows, cast_once=cast_once
        )
        ttnn.deallocate(conv)
        o = self._scan(q, k, v, beta, g, n)
        for x in (q, k, v, beta, g):
            ttnn.deallocate(x)
        return ttnn.reshape(o, (n * users, self.Nv, self.Dv))

    # ------------------------------------------------------------------- the verify pass as one program
    @property
    def rows_scan_switch(self):
        """QWEN38_VERIFY_GDN_ROWS_SCAN (run_config.VERIFY_GDN_ROWS_SCAN_ENV, args.verify_gdn_rows_scan)."""
        return bool(getattr(self.args, "verify_gdn_rows_scan", False))

    @property
    def rows_scan_ready(self):
        """Whether a verify pass runs its GDN body as one program (tt/fused/gdn_rows_scan.py): switched on, the
        prefix scan ready (the program writes its prefix slots), the fused [qkv | z | a | b] projection (it reads a
        and b from the projection's packed tile) and its gate constants built (enable_prefix_slots)."""
        return (
            self.rows_scan_switch
            and self.scan_ready
            and bool(getattr(self, "_fuse_ab", False))
            and self._rows_scan_constants is not None
        )

    def _rows_scan_geometry(self, n):
        return rows_scan.Geometry(
            users=self.n_users,
            heads=self.Nv,
            key_heads=self.Nk,
            dk=self.Dk,
            dv=self.Dv,
            tokens=n,
            slots=1 + self._row_ahead.shape[0] // self.n_users,
        )

    def _project_qkvzab_rows(self, x3, rows):
        """The fused [qkv | z | a | b] projection of a verify pass's rows, unsliced, in L1: qwen36 _project_qkvzab's
        decode matmul (S <= 32) without its five slices (the program reads q / k / v / z / a / b tiles itself)."""
        if getattr(self.args, "proj_1d_decode", False):
            return tpc.matmul_1d_decode(
                x3,
                self.tw["qkvz"],
                self.args.gdn_qkvz_decode_1d_progcfg,
                self.cfg,
                out_memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        return self._col_proj(
            x3, self.tw["qkvz"], self.args.gdn_qkvzab_progcfg, out_memory_config=ttnn.L1_MEMORY_CONFIG
        )

    def _verify_rows_scan(self, x, n, keep):
        """forward_verify_row's GDN body up to the gated rows as one program: the projection (one matmul), the conv
        window's start and commit (conv_window_commit: data moves only, held users keep their window), then
        gdn_rows_scan (conv, gates, the recurrence into the prefix slots, the gated norm) -> gated [1, n * users,
        value_dim] bf16 L1, token-major, the out projection's input."""
        users, _L1 = self.n_users, ttnn.L1_MEMORY_CONFIG
        rows = n * users
        geometry = self._rows_scan_geometry(n)
        assert self._selection.slots <= geometry.slots, f"sel up to {self._selection.slots - 1}, {geometry.slots} slots"
        x3 = ttnn.reshape(x, (1, rows, x.shape[-1]))
        qkvzab = self._project_qkvzab_rows(x3, rows)
        qkv = ttnn.slice(qkvzab, (0, 0, 0), (1, rows, self.qkv_dim_tp), memory_config=_L1)
        start = conv_window_commit(
            ttnn,
            self._row_conv,
            self._conv_ahead,
            self._selection.conv_select,
            qkv,
            n,
            users,
            keep=keep,
            keep_rows=getattr(keep, "verify_rows", None),
        )
        ttnn.deallocate(qkv)
        gated = rows_scan.gdn_rows_scan(
            qkvzab,
            start,
            self.tw["conv_taps"],
            self._rows_scan_constants,
            self.tw["norm_w"],
            None if keep is None else keep.gate,
            self._selection.tensor,
            self._row_rec,
            self._row_ahead,
            geometry,
            scale=self.scale,
            eps=qwen36_gdn.L2_NORM_EPS,
            rms_eps=1e-6,
            gate=self.out_gate,
            memory_config=_L1,
        )
        ttnn.deallocate(start)
        ttnn.deallocate(qkvzab)
        return gated

    def _scan(self, q, k, v, beta, g, n):
        # Every sel the selection may hold must be a slot of this layer (review finding 1: the kernel reads it as is).
        layer_slots = 1 + self._row_ahead.shape[0] // self.n_users
        assert self._selection.slots <= layer_slots, f"sel up to {self._selection.slots - 1}, {layer_slots} slots"
        return gdn_verify(
            q,
            k,
            v,
            beta,
            g,
            self._row_rec,
            self._row_ahead,
            self._selection.tensor,
            n,
            scale=self.scale,
            eps=qwen36_gdn.L2_NORM_EPS,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

    def settle_slots(self):
        """Every user's state from its selected slot into the live slot: gdn_verify with one token of zeros (beta = g
        = 0: the identity step), and the conv window at its slot into the live taps (conv_start_window). The model
        writes sel = 0 after every GDN layer has settled."""
        if self._settle_inputs is None:
            B, Nv, Dk, Dv = self.n_users, self.Nv, self.Dk, self.Dv
            self._settle_inputs = [
                self._zeros(shape, ttnn.float32) for shape in ((B, 1, Nv, Dk), (B, 1, Nv, Dk), (B, 1, Nv, Dv))
            ] + [self._zeros((B, 1, Nv), ttnn.float32) for _ in range(2)]
        o = self._scan(*self._settle_inputs, 1)
        ttnn.deallocate(o)
        window = conv_start_window(ttnn, self._row_conv, self._conv_ahead, self._selection.conv_select)
        write_live_window(ttnn, window, self._row_conv, self.n_users)
        ttnn.deallocate(window)

    def _hold_paused(self, beta, g):
        """beta, g [users, 1, Nv] of a decode step -> zero for the users that do not take it (the recurrence is then
        the identity for them: no decay, no update)."""
        keep = self._keep
        if keep is None:
            return beta, g
        held = [ttnn.multiply(t, keep.gate) for t in (beta, g)]
        ttnn.deallocate(beta)
        ttnn.deallocate(g)
        return held

    def _take_user(self, user):
        """Point the qwen36 state attributes at B = 1 copies of this user's rows of the batch (and its carry)."""
        rec = ttnn.slice(self._row_rec, (user, 0, 0, 0), (user + 1, self.Nv, self.Dk, self.Dv))
        conv = [ttnn.slice(c, (0, user, 0), (1, user + 1, self.qkv_dim_tp)) for c in self._row_conv]
        carry = ttnn.slice(self._row_carry, (user, 0, 0), (user + 1, self.K - 1, self.qkv_dim_tp))
        self.B = 1
        self.rec_state, self.conv_states, self.conv_carry = rec, conv, carry

    def _put_user(self, user, keep=False):
        """Write the B = 1 state back into the user's rows of the batch, in place (consumes it; keep=True: leaves it,
        for the split's fixed buffers). The recurrent state (the bulk) is a page copy at a runtime offset; the conv
        window (K rows of one tile row) is rebuilt by _write_index."""
        rows = self.Nv * self.Dk  # one user's rows of the [1, 1, users * Nv * Dk, Dv] view
        batch = ttnn.view(self._row_rec, (1, 1, self.n_users * rows, self.Dv))
        src = ttnn.view(self.rec_state, (1, 1, rows, self.Dv))
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            batch, src, 0, 0, 1, user * rows, 0, direct_offset=True
        )
        if not keep:
            ttnn.deallocate(self.rec_state)
        for row, c in zip(self._row_conv, self.conv_states):
            self._write_index(row, ttnn.clone(c) if keep else c, user, dim=1)  # _write_index consumes its source
        carry = ttnn.clone(self.conv_carry) if keep else self.conv_carry
        self._write_index(self._row_carry, carry, user, dim=0)
        self.rec_state = self.conv_states = self.conv_carry = None

    def restart_rows(self, user, new_rows):
        """A new sequence for this user on the mesh rows new_rows (bool [rows]): zero its state there only."""
        self._assert_settled("restart_rows")
        self._take_user(user)
        keep = self._row_values(~torch.as_tensor(new_rows), ttnn.float32)
        for buf in [self.rec_state, self.conv_carry, *self.conv_states]:
            mask = keep if buf.dtype == ttnn.float32 else ttnn.typecast(keep, buf.dtype)
            kept = ttnn.multiply(buf, mask)
            ttnn.copy(kept, buf)
            ttnn.deallocate(kept)
            if mask is not keep:
                ttnn.deallocate(mask)
        ttnn.deallocate(keep)
        self._put_user(user)

    def _split_user_state(self):
        """The B = 1 state buffers of a slot row-split prefill (recurrent state, conv window), allocated once and kept:
        the split steps read and write them at fixed addresses (a captured step replays on them)."""
        if getattr(self, "_split_rec", None) is None:
            self._split_rec = ttnn.slice(self._row_rec, (0, 0, 0, 0), (1, self.Nv, self.Dk, self.Dv))
            self._split_conv = [ttnn.slice(c, (0, 0, 0), (1, 1, self.qkv_dim_tp)) for c in self._row_conv]
            # The prefill conv carry too: the user's own row of _row_carry would put the column into a traced step.
            self._split_conv_carry = ttnn.slice(self._row_carry, (0, 0, 0), (1, self.K - 1, self.qkv_dim_tp))
        return self._split_rec, self._split_conv, self._split_conv_carry

    def begin_split_user(self, user):
        """A row-split prefill of a new user in column `user` (Qwen38FlashNextModel.prefill_slot_split): point the
        state attributes at the fixed B = 1 split buffers (_split_user_state, conv carry included), all zeroed in
        place. The split leaves the same state on every mesh row; end_split_user writes it back into the user's rows of
        every row's batch."""
        rec, conv, carry = self._split_user_state()
        self.B = 1
        self.rec_state, self.conv_states, self.conv_carry = rec, conv, carry
        for buf in [self.rec_state, self.conv_carry, *self.conv_states]:
            zero_(buf)

    def end_split_user(self, user):
        """After the last row-split step (or a failed one): the user's state copied back into the batch (_put_user),
        the state attributes restored; the split buffers stay allocated for the next split, which zeroes them in place
        (the conv carry goes into the user's row of _row_carry)."""
        self._put_user(user, keep=True)

    def restart_users(self, new):
        """New sequences in the slots new (bool [rows, users]): zero those users' state on those mesh rows, all users
        at once (one multiply per state buffer)."""
        self._assert_settled("restart_users")
        keep = (~torch.as_tensor(new, dtype=torch.bool)).float()  # [rows, users]
        B = self.n_users
        shapes = {
            id(self._row_rec): (B, 1, 1, 1),
            id(self._row_carry): (B, 1, 1),
            **{id(w): (1, B, 1) for w in self._row_conv},
        }
        # The live state only, not state_buffers(): the conv ahead rows (prefix scan) need no zeroing, the model settles
        # before a prefill (sel = 0 never reads them) and the next verify pass rewrites them (review2 finding 1).
        for buf in (self._row_rec, *self._row_conv, self._row_carry):
            mask = ttnn.reshape(self._row_values(keep, buf.dtype), shapes[id(buf)])
            kept = ttnn.multiply(buf, mask)
            ttnn.copy(kept, buf)
            ttnn.deallocate(kept)
            ttnn.deallocate(mask)

    def prepare_prefill_users(self, valid, T):
        """Prepare batched GDN runtime inputs outside trace capture."""
        B = self.n_users
        valid = torch.as_tensor(valid, dtype=torch.long).reshape(-1, B)
        K1 = self.K - 1

        mask = (torch.arange(T)[None, None, :] < valid[:, :, None]).float()[..., None]

        selector = torch.zeros(valid.shape[0], B, K1, T + K1)
        offsets = torch.arange(K1)

        indices = valid[..., None, None] + offsets.view(1, 1, K1, 1)
        selector.scatter_(-1, indices, 1.0)

        waiting = valid == 0

        return {
            "mask": ttnn.reshape(self._row_values(mask, ttnn.float32), (B, T, 1)),
            "selector": ttnn.reshape(
                self._row_values(selector, ttnn.bfloat16),
                (B, K1, T + K1),
            ),
            "waiting": ttnn.reshape(
                self._row_values(waiting.float(), ttnn.bfloat16),
                (1, B, 1),
            ),
            "keep_rec": self._row_values(waiting.float(), ttnn.float32),
            "take_rec": self._row_values((~waiting).float(), ttnn.float32),
        }

    def forward_prefill_users(self, x, valid, chunk_size=128, prepared=None):
        """Prefill pass of every user of the row together (qwen36 forward_prefill_batched with B = users, on the
        row's state buffers in place: no per-user slices or copies). x [1, 1, users * T, dim] (user u's tokens in
        segment u), valid int [rows, users] (valid tokens of each user's segment on each mesh row; 0 = the user
        keeps its state there) -> [1, 1, users * T, dim] (tokens past a user's valid count: unused).
        Per (row, user): beta and g are zeroed past the valid tokens (the recurrence is then the identity), the conv
        carry is taken at the last valid token, and a user with no valid token keeps its decode conv window."""
        self._assert_settled("a prefill")
        B = self.n_users
        T = x.shape[-2] // B
        valid = torch.as_tensor(valid).reshape(-1, B)
        owns_prepared = prepared is None
        if not owns_prepared:
            assert self._stable_state, "Cached batched GDN requires stable state buffers"
            zero = getattr(self, "_zero_conv0_batched", None)
            assert zero is not None and tuple(zero.shape) == (
                1,
                B,
                self.qkv_dim_tp,
            ), "Cached batched GDN requires a persistent zero buffer"

        if owns_prepared:
            prepared = self.prepare_prefill_users(valid, T)

        mask = prepared["mask"]
        sel = prepared["selector"]
        waiting = valid == 0

        # Cached batched execution currently requires full occupancy.
        # Exact-topology signatures prevent replay with waiting users.
        # Revisit this condition before supporting dynamic occupancy.
        preserve_waiting = bool(waiting.any())

        windows = [ttnn.clone(w) for w in self._row_conv] if preserve_waiting else None
        old_rec = ttnn.clone(self._row_rec) if preserve_waiting else None

        self.B = B
        self.rec_state, self.conv_states = self._row_rec, self._row_conv
        # forward_prefill_batched frees the carry it reads and keeps the new one: give it a copy, so the row's
        # carry buffer keeps its address.
        self._batched_conv_carry = ttnn.clone(self._row_carry)
        try:
            # step_mask zeroes beta and g past each user's valid tokens; carry_select takes the conv carry there.
            out = self.forward_prefill_batched(
                ttnn.reshape(x, (1, B, T, x.shape[-1])),
                chunk_size=chunk_size,
                carry=True,
                step_mask=mask,
                carry_select=sel,
            )
        finally:
            self.B = 1
            self.rec_state = self.conv_states = None
        ttnn.copy(self._batched_conv_carry, self._row_carry)
        ttnn.deallocate(self._batched_conv_carry)
        self._batched_conv_carry = None
        if old_rec is not None:
            self._keep_waiting_state(
                self._row_rec,
                old_rec,
                waiting,
                (B, 1, 1, 1),
                prepared=prepared,
            )
        if windows is not None:
            wait = prepared["waiting"]
            for w, old in zip(self._row_conv, windows):
                kept = ttnn.where(wait, old, w)
                ttnn.copy(kept, w)
                for t in (kept, old):
                    ttnn.deallocate(t)
        if owns_prepared:
            for tensor in prepared.values():
                ttnn.deallocate(tensor)

        return ttnn.reshape(out, (1, 1, B * T, out.shape[-1]))

    # ---- Prefix-cache snapshots (tt/prefix_cache.py): one user's recurrent state and prefill conv carry ----

    def init_snapshots(self, size):
        """A pool of `size` snapshots per user (zeros, allocated once, before any decode trace): entry e of user u
        holds, on each mesh row, the state of that row's user u at some prompt position (host bookkeeping:
        PrefixSnapshotIndex). The decode conv window needs none: a prefill rebuilds it (capture_state)."""
        rec_dtype = self._row_rec.dtype
        self._snapshots = [
            [
                (self._zeros((1, self.Nv, self.Dk, self.Dv), rec_dtype), self._zeros((1, self.K - 1, self.qkv_dim_tp)))
                for _ in range(size)
            ]
            for _ in range(self.n_users)
        ]

    def snapshot_bytes(self):
        """Device bytes of one snapshot entry of one user, per chip."""
        rec = self.Nv * self.Dk * self.Dv * (4 if self._row_rec.dtype == ttnn.float32 else 2)
        carry = ttnn.TILE_SIZE * self.qkv_dim_tp * 2  # K - 1 rows, one tile row
        return rec + carry

    def _select_rows(self, dst, src, rows):
        """dst := src on the mesh rows `rows` (bool [rows]), dst elsewhere; in place. Exact (x * 1 + y * 0)."""
        on = self._row_values(torch.as_tensor(rows).float(), dst.dtype)
        off = self._row_values((~torch.as_tensor(rows)).float(), dst.dtype)
        new_part = ttnn.multiply(src, on)
        old_part = ttnn.multiply(dst, off)
        out = ttnn.add(new_part, old_part)
        ttnn.copy(out, dst)
        for t in (new_part, old_part, out, on, off):
            ttnn.deallocate(t)

    def save_rows(self, user, rows, entry):
        """Snapshot user `user`'s recurrent state and conv carry into its pool entry `entry`, on the mesh rows `rows`
        (bool [rows]); the entry keeps its contents on the other rows."""
        self._assert_settled("save_rows")
        rec_dst, carry_dst = self._snapshots[user][entry]
        rec = ttnn.slice(self._row_rec, (user, 0, 0, 0), (user + 1, self.Nv, self.Dk, self.Dv))
        self._select_rows(rec_dst, rec, rows)
        ttnn.deallocate(rec)
        carry = ttnn.slice(self._row_carry, (user, 0, 0), (user + 1, self.K - 1, self.qkv_dim_tp))
        self._select_rows(carry_dst, carry, rows)
        ttnn.deallocate(carry)

    def restore_rows(self, user, rows, entry):
        """The opposite of save_rows: user `user`'s recurrent state and conv carry from its pool entry `entry`, on the
        mesh rows `rows`; the other rows keep theirs."""
        self._assert_settled("restore_rows")
        rec_src, carry_src = self._snapshots[user][entry]
        self._take_user(user)
        self._select_rows(self.rec_state, rec_src, rows)
        self._select_rows(self.conv_carry, carry_src, rows)
        self._put_user(user)

    def prepare_prefill_rows(self, row_valid, T):
        """Prepare reusable per-row masks and convolution selectors outside capture."""
        valid = torch.as_tensor(row_valid, dtype=torch.long)
        K = self.K
        token_mask = (torch.arange(T)[None, :] < valid[:, None]).float()[:, :, None]
        selector = torch.zeros(valid.shape[0], K - 1, T + K - 1)
        offsets = torch.arange(K - 1)
        for r, e in enumerate(valid.tolist()):
            selector[r, offsets, e + offsets] = 1.0
        return {
            "mask": self._row_values(token_mask, ttnn.float32, T),
            "selector": self._row_values(selector, ttnn.bfloat16, None),
            "waiting": self._row_values((valid == 0).float(), ttnn.bfloat16),
            "keep_rec": self._row_values((valid == 0).float(), ttnn.float32),
            "take_rec": self._row_values((valid != 0).float(), ttnn.float32),
        }

    def forward_prefill_rows(self, x, user, row_valid, chunk_size=128, prepared=None):
        """Prefill chunk of this user on every mesh row: x [1, 1, T, dim], row_valid int [rows] (valid tokens of
        the chunk on each row; 0 = the row keeps its state). Returns the GDN output [1, 1, T, dim] (rows past their
        valid tokens: unused)."""
        self._assert_settled("a prefill")
        self._take_user(user)
        T = x.shape[-2]
        valid = torch.as_tensor(row_valid)
        self._row_valid = valid
        mask = (
            prepared["mask"]
            if prepared is not None
            else self._row_values((torch.arange(T)[None, :] < valid[:, None]).float()[:, :, None], ttnn.float32, T)
        )
        self._prepared_conv_selector = prepared["selector"] if prepared is not None else None
        saved = fused_chunk.chunk_gated_delta_rule_fused_adapter

        def masked(q, k, v, beta, g, *args, **kwargs):
            beta = ttnn.multiply(beta, mask)
            g = ttnn.multiply(g, mask)
            return saved(q, k, v, beta, g, *args, **kwargs)

        # capture_state rewrites the decode conv window of every row from the new conv state; a row that only
        # waits (a user decoding before this prefill) must keep its window, which has moved on since its prefill.
        waiting = valid == 0
        windows = [ttnn.clone(w) for w in self.conv_states] if waiting.any() else None
        old_rec = ttnn.clone(self.rec_state) if waiting.any() else None
        fused_chunk.chunk_gated_delta_rule_fused_adapter = masked
        try:
            out = self.forward_prefill(x, chunk_size=chunk_size, capture_state=True)
        finally:
            fused_chunk.chunk_gated_delta_rule_fused_adapter = saved
            self._row_valid = None
            self._prepared_conv_selector = None
            if prepared is None:
                ttnn.deallocate(mask)
        if old_rec is not None:
            self._keep_waiting_state(
                self.rec_state,
                old_rec,
                waiting,
                (1, 1, 1, 1),
                prepared=prepared,
            )
        if windows is not None:
            wait = prepared["waiting"] if prepared is not None else self._row_values(waiting.float(), ttnn.bfloat16)
            for w, old in zip(self.conv_states, windows):
                kept = ttnn.where(wait, old, w)
                ttnn.copy(kept, w)
                for t in (kept, old):
                    ttnn.deallocate(t)
            if prepared is None:
                ttnn.deallocate(wait)
        self._put_user(user)
        return out

    def _conv1d_prefill(self, qkv, T, conv_state):
        """qwen36's conv; with per-row valid tokens, the new conv state (the last K - 1 conv inputs) is taken at each
        row's last valid token instead of at T (at 0 valid tokens: the incoming state, i.e. unchanged)."""
        valid = getattr(self, "_row_valid", None)
        if valid is None:
            if self.enable_wider_prefill_conv and T <= self.wide_prefill_max_tokens:
                return self._conv1d_prefill_optimized(qkv, T, conv_state)
            return super()._conv1d_prefill(qkv, T, conv_state)
        K = self.K
        carry = conv_state
        if carry is None:
            carry = ttnn.zeros(
                (1, K - 1, self.qkv_dim_tp), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh
            )
        xin = ttnn.concat([carry, qkv], dim=1)  # [1, K - 1 + T, C]: input row j is token j - (K - 1)
        if carry is not conv_state:
            ttnn.deallocate(carry)
        sel_t = getattr(self, "_prepared_conv_selector", None)
        owns_selector = sel_t is None
        if owns_selector:
            sel = torch.zeros(valid.shape[0], K - 1, T + K - 1)
            offsets = torch.arange(K - 1)
            for r, e in enumerate(valid.tolist()):
                sel[r, offsets, e + offsets] = 1.0
            sel_t = self._row_values(sel, ttnn.bfloat16, None)
        out, at_end = super()._conv1d_prefill(qkv, T, conv_state)
        ttnn.deallocate(at_end)
        new_state = ttnn.matmul(sel_t, xin, compute_kernel_config=_EXACT)
        if owns_selector:
            ttnn.deallocate(sel_t)
        ttnn.deallocate(xin)
        return out, new_state

    def _keep_waiting_state(self, state, old, waiting, shape, prepared=None):
        """Put back old (a copy of state from before the pass, consumed) where waiting (bool, one value per mesh row
        and user, reshaped to shape to broadcast over state): beta = g = 0 makes the pass the identity for a waiting
        user, but the chunk op's fp32 matmuls still round its state; it must keep it exactly. x * 1 + y * 0 = x."""
        if prepared is not None:
            keep = ttnn.reshape(prepared["keep_rec"], shape)
            take = ttnn.reshape(prepared["take_rec"], shape)
        else:
            keep = ttnn.reshape(self._row_values(waiting.float(), ttnn.float32), shape)
            take = ttnn.reshape(self._row_values((~waiting).float(), ttnn.float32), shape)
        kept_old = ttnn.multiply(old, keep, dtype=ttnn.float32)
        kept_new = ttnn.multiply(state, take, dtype=ttnn.float32)
        kept = ttnn.add(kept_old, kept_new, dtype=ttnn.float32)
        ttnn.copy(kept, state)
        for t in (kept_old, kept_new, kept, old):
            ttnn.deallocate(t)
        if prepared is None:
            ttnn.deallocate(keep)
            ttnn.deallocate(take)

    def _row_values(self, values, dtype, _=None):
        """values [rows, *shape] -> one value per mesh row (the same on the row's columns), TILE [1, *shape]."""
        values = torch.as_tensor(values)
        cols = self.mesh.shape[1]
        per_device = values[:, None].expand(values.shape[0], cols, *values.shape[1:]).contiguous()
        t = per_chip(self.mesh, per_device, dtype, layout=ttnn.TILE_LAYOUT)  # [1, 1, *shape]
        return ttnn.reshape(t, (1, *values.shape[1:])) if values.dim() > 1 else t

    # ---- Row-split prefill (one prompt on all mesh rows, tt/row_split.py) ----

    def forward_prefill_split(self, x, step):
        """One step of a row-split prefill. x [1, 1, C, dim]: on mesh row r the step's tokens of row r (row_split.py);
        -> [1, 1, C, dim] like forward_prefill. Continues the recurrent state of the previous step (identical on every
        row) and leaves the state after the step's last real token on every row; after the last step the conv window
        is set for decode."""
        self._assert_settled("a row-split prefill")
        with _fp32_g_gate():
            return self._forward_prefill_split(x, step)

    def _forward_prefill_split(self, x, step):
        from models.demos.blackhole.qwen36.tt.gdn.fused_chunk import chunk_gated_delta_rule_fused_adapter

        tw, Nk, Nv, Dk, Dv = self.tw, self.Nk, self.Nv, self.Dk, self.Dv
        split, rows = step.mesh_split, step.rows
        _dram = ttnn.DRAM_MEMORY_CONFIG
        if len(x.shape) == 4:
            x = ttnn.reshape(x, (1, x.shape[-2], x.shape[-1]))
        T, D, K1 = x.shape[1], self.qkv_dim_tp, self.K - 1
        assert T == step.chunk, f"GDN split prefill of {T} tokens, step chunk {step.chunk}"
        assert Dk == Dv, f"the scan's identity state needs Dk == Dv, got {Dk}, {Dv}"
        if self.rec_state is None or self.conv_carry is None:
            self.reset_state()
        assert (
            self.rec_state.dtype == ttnn.float32
        ), f"row-split prefill needs the fp32 GDN state (unset {GDN_STATE_BF16_ENV})"
        if step.is_first:
            # A new sequence: reset_state zeroed rec_state; the conv halo before position 0 is zeros. The carry is
            # allocated once and then zeroed / advanced in place (fixed address for a captured step).
            if getattr(self, "_split_carry", None) is None:
                self._split_carry = ttnn.zeros(
                    (1, 1, K1, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=_dram
                )
            else:
                zero_(self._split_carry)

        qkv, z, a, b = self._project_qkvzab(x, T, out_mc=ttnn.L1_MEMORY_CONFIG)

        # Conv halo: the K-1 conv inputs before each row's chunk (row r - 1's last ones; the carry on row 0).
        tail = ttnn.slice(qkv, (0, T - K1, 0), (1, T, D), memory_config=_dram)
        halo4 = split.halo(ttnn.reshape(tail, (1, 1, K1, D)), self._split_carry)  # advances the carry in place
        ttnn.deallocate(tail)
        halo = ttnn.reshape(halo4, (1, K1, D))
        decode_window = None
        if step.is_last:
            # Decode conv window: the last K-1 real conv inputs, from the row holding the prompt's last token. Both
            # picks are one-hot step inputs (no host value of where the prompt ends in the ops); exact for bf16.
            # (no to_memory_config copy of qkv: when qkv is already in DRAM it returns qkv itself)
            joined = ttnn.concat([halo, qkv], dim=1, memory_config=_dram)
            # joined rows last_valid .. last_valid + K-1 = the K-1 inputs before position last_valid
            if joined.dtype == ttnn.bfloat16:
                select = step.window_select("gdn_window_select", K1, K1 + T, dtype=joined.dtype)
                window = ttnn.matmul(select, joined, compute_kernel_config=_EXACT, memory_config=_dram)
            else:  # a one-hot matmul is not exact in fp32: the slice at the host value
                assert not step.capturing, "a traced split step needs the bf16 conv inputs (one-hot window pick)"
                last = step.last_valid
                window = ttnn.slice(joined, (0, last, 0), (1, last + K1, D), memory_config=_dram)
            ttnn.deallocate(joined)
            window4 = ttnn.reshape(window, (1, 1, K1, D))
            decode_window = ttnn.reshape(split.select_row(window4, step.last_row_onehot(window.dtype)), (1, K1, D))
            ttnn.deallocate(window)
        conv, conv_new_state = self._conv1d_prefill(qkv, T, halo)
        ttnn.deallocate(conv_new_state)
        ttnn.deallocate(qkv)
        ttnn.deallocate(halo)

        kd = self.key_dim_tp
        q = ttnn.slice(conv, (0, 0, 0), (1, T, kd))
        k = ttnn.slice(conv, (0, 0, kd), (1, T, 2 * kd))
        v = ttnn.slice(conv, (0, 0, 2 * kd), (1, T, self.qkv_dim_tp))
        ttnn.deallocate(conv)
        beta = ttnn.reshape(ttnn.sigmoid(b), (1, T, Nv))
        ttnn.deallocate(b)
        g = ttnn.reshape(ttnn.multiply(tw["neg_exp_A"], qwen36_gdn._softplus_add(a, tw["dt_bias"])), (1, T, Nv))
        ttnn.deallocate(a)
        mask = step.token_mask()
        if mask is not None:
            # Padding: beta = g = 0 makes a token an identity state update, so the state stops at the last real token.
            masked_beta = ttnn.multiply(beta, mask, memory_config=_dram)
            masked_g = ttnn.multiply(g, mask, memory_config=_dram)
            ttnn.deallocate(beta)
            ttnn.deallocate(g)
            beta, g = masked_beta, masked_g

        common = dict(
            chunk_size=ROW_ALIGN,  # the GDN chunk op's chunk; every row's chunk is a multiple of it
            scale=self.scale,
            device=self.mesh,
            cached_masks=self.chunk_seq_masks,
            valid_len=None,
            qkv_head_dims=(Nk, Dk, Nv, Dv),
            return_o_bh=self._gdn_fuse_out,
            const_tiles=self._fused_const_tiles,
        )
        # Pass 1: this row's segment from a zero state -> local output o0 and B (the segment's state from zero). The
        # zero state is the prepared one: given none, the op uploads its own (not allowed in a traced split step).
        o0, b_seg = chunk_gated_delta_rule_fused_adapter(
            q, k, v, beta, g, initial_state=split.zero_state(Nv, Dk), **common
        )
        zero_v = ttnn.zeros_like(v)
        ttnn.deallocate(v)
        # Pass 2: from the identity state with v = 0 -> A (the segment's state transition).
        unused, a_seg = chunk_gated_delta_rule_fused_adapter(
            q, k, zero_v, beta, g, initial_state=split.identity_state(Nv, Dk), **common
        )
        ttnn.deallocate(unused)
        a_all = split.gather_rows(a_seg, dim=0)  # [rows, Nv, Dk, Dv], row order
        b_all = split.gather_rows(b_seg, dim=0)
        ttnn.deallocate(a_seg)
        ttnn.deallocate(b_seg)

        # Scan over the rows (identical on every row): S_0 = carried state, S_j = A_{j-1} S_{j-1} + B_{j-1}.
        def seg(t, j):
            return ttnn.slice(t, (j, 0, 0, 0), (j + 1, Nv, Dk, Dv), memory_config=_dram)

        def advance(s, j):
            a_j, b_j = seg(a_all, j), seg(b_all, j)
            moved = ttnn.matmul(a_j, s, dtype=ttnn.float32, compute_kernel_config=_SCAN_COMPUTE, memory_config=_dram)
            out = ttnn.add(moved, b_j, dtype=ttnn.float32, memory_config=_dram)
            for t in (a_j, b_j, moved):
                ttnn.deallocate(t)
            return out

        starts = [self.rec_state]
        for j in range(1, rows):
            starts.append(advance(starts[-1], j - 1))
        final = advance(starts[-1], rows - 1)
        start_state = split.pick(starts)
        for s in starts[1:]:
            ttnn.deallocate(s)
        ttnn.deallocate(a_all)
        ttnn.deallocate(b_all)

        # Pass 3: the contribution of the true start state (v = 0), added to the local output.
        correction, unused_state = chunk_gated_delta_rule_fused_adapter(
            q, k, zero_v, beta, g, initial_state=start_state, **common
        )
        ttnn.deallocate(unused_state)
        o = ttnn.add(o0, correction)
        for t in (o0, correction, q, k, zero_v, beta, g, start_state):
            ttnn.deallocate(t)

        ttnn.copy(final, self.rec_state)
        ttnn.deallocate(final)
        if decode_window is not None:
            self._set_decode_conv_window(decode_window)
            ttnn.deallocate(decode_window)
        return self._prefill_output(o, z, T)

    def _set_decode_conv_window(self, window):
        """conv_states[1..K-1] = window [1, K-1, D] (the last K-1 real conv inputs), conv_states[0] = 0 (as
        forward_prefill's capture_state)."""
        B, D = 1, self.qkv_dim_tp
        if self.conv_states is None:
            self.reset_state()
        ttnn.copy(self._zero_conv0, self.conv_states[0])
        for j in range(self.K - 1):
            src = ttnn.reshape(ttnn.slice(window, (0, j, 0), (1, j + 1, D)), (1, B, D))
            ttnn.copy(src, self.conv_states[j + 1])
        ttnn.copy(window, self.conv_carry)

    def _prefill_output(self, o, z, T):
        """Recurrence output o -> block output [1, 1, T, dim]: gated RMSNorm, out projection, TP reduction (the tail of
        qwen36 TPGatedDeltaNet.forward_prefill, single-sequence path)."""
        tw, Nv, Dv = self.tw, self.Nv, self.Dv
        _L1 = ttnn.L1_MEMORY_CONFIG
        if self._gdn_fuse_out:
            n = ttnn.rms_norm(o, weight=tw["norm_w"], epsilon=1e-6, memory_config=_L1)
            ttnn.deallocate(o)
            n = ttnn.reshape(n, (1, Nv, T, Dv))
            n = ttnn.experimental.nlp_concat_heads(n, memory_config=_L1)
            out_f = ttnn.reshape(n, (1, T, self.value_dim_tp))
        else:
            out_n = ttnn.rms_norm(o, weight=tw["norm_w"], epsilon=1e-6, memory_config=_L1)
            ttnn.deallocate(o)
            out_f = ttnn.reshape(out_n, (1, T, self.value_dim_tp), memory_config=_L1)
            ttnn.deallocate(out_n)
        gated = qwen36_gdn._gate_mul(out_f, z, ttnn.DRAM_MEMORY_CONFIG, gate=self.out_gate)
        ttnn.deallocate(out_f)
        ttnn.deallocate(z)
        if self._fuse_out_mmrs_prefill:
            x_out = ttnn.reshape(gated, (1, 1, T, gated.shape[-1]))
            out = tpc.matmul_reduce_scatter_prefill(
                x_out, tw["out"], self.tt_ccl, self.cfg, self.args.ccl_topology(), self.args.tp, ttnn.float32
            )
            ttnn.deallocate(gated)
            return out
        partial = self._row_proj(gated, tw["out"])
        ttnn.deallocate(gated)
        partial = ttnn.reshape(partial, (1, 1, T, partial.shape[-1]))
        return tpc.tp_all_reduce(partial, self.mesh, self.tt_ccl, self.args)


@contextmanager
def _paused_users_hold(gdn):
    """The unfused decode recurrence (a qwen36 module function) with beta and g of paused users zeroed; the fused
    one is Qwen38GatedDeltaNet._recurrence_decode_fused."""
    saved = qwen36_gdn.recurrent_gated_delta_rule_decode_reordered_ttnn

    def held(q, k, v, beta, g, *args, **kwargs):
        beta, g = gdn._hold_paused(beta, g)
        return saved(q, k, v, beta, g, *args, **kwargs)

    qwen36_gdn.recurrent_gated_delta_rule_decode_reordered_ttnn = held
    try:
        yield
    finally:
        qwen36_gdn.recurrent_gated_delta_rule_decode_reordered_ttnn = saved


# One-hot row selection must reproduce the conv inputs exactly.
_EXACT = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)


# ------------------------------------------------------------------- verify pass over all rows (prefix scan)
# Written against an `ops` namespace (ttnn on the device; tests/test_gdn_verify_rows.py runs the same code on a torch
# stand-in) so the row arithmetic the device runs is the one the host tests check.


def conv_start_window(ops, live, ahead, select):
    """Each user's conv window at its selected slot: live K taps [1, users, C], ahead [A, users, C] (inputs 1 .. A of
    the last pass, one slot per index of dim 0), select [1, K * users, (K + A) * users] (gdn_slots.conv_selection_host)
    -> [K, users, C]: tap j of every user in [j]. One exact one-hot matmul (fp32 accumulation of one nonzero product).

    Slots and taps sit on dim 0 so every slice and concat of the window is tile-native: on the token dim (-2) they cut
    tiles at multiples of `users` rows, which ttnn runs through row-major (untilize, op, tilize) each time
    (2026-11-26, the verify pass's fixed cost). Two reshapes move between the layouts around the matmul."""
    K, users, C = len(live), live[0].shape[-2], live[0].shape[-1]
    source = ops.concat([*live, ahead], dim=0)  # [K + A, users, C]
    flat = ops.reshape(source, (1, source.shape[0] * users, C))  # rows s * users + b: the select matrix's columns
    if flat is not source:
        ops.deallocate(source)
    start = ops.matmul(select, flat, compute_kernel_config=_EXACT)
    ops.deallocate(flat)
    window = ops.reshape(start, (K, users, C))
    if window is not start:
        ops.deallocate(start)
    return window


def write_live_window(ops, window, live, users):
    """window [K, users, C] (tap j in [j]) -> the K live taps [1, users, C], in place: each tap one slice straight into
    its buffer (output_tensor; the result is the tap itself, not freed), not a slice and a copy (K ops less per layer
    and pass)."""
    C = window.shape[-1]
    for j, tap in enumerate(live):
        ops.slice(window, (j, 0, 0), (j + 1, users, C), output_tensor=tap)


def verify_keep_rows(ops, keep, taps, n):
    """A verify pass's held-user masks over its rows, from the step's keep (slots.DecodeKeep): the conv window's flag
    and 1 - flag for every tap ([K, users, 1], conv_verify_rows) and the gate for every input ([n * users, 1, 1],
    token-major, verify_rows_inputs). They depend on keep only: the model builds them once per pass
    (_verify_slot_masks) instead of once per GDN layer (3 concats less per layer) -> namespace conv, conv_hold, gate."""
    from types import SimpleNamespace

    return SimpleNamespace(
        conv=ops.concat([keep.conv] * taps, dim=0),
        conv_hold=ops.concat([keep.conv_hold] * taps, dim=0),
        gate=ops.concat([keep.gate] * n, dim=0),
    )


def conv_verify_rows(ops, live, ahead, select, qkv, taps, n, users, keep=None, memory_config=None, keep_rows=None):
    """The causal conv of a verify pass's n inputs per user in one go (Qwen38GatedDeltaNet.forward_verify_row with the
    prefix scan): qkv [1, n * users, C] token-major -> SiLU(conv) [n, users, C] (input t's users in [t]; the same rows
    token-major as [1, n * users, C], which verify_rows_inputs reshapes into).

    The start window is each user's slot (conv_start_window); E = [its taps 1 .. K - 1; the pass's inputs] holds the
    window after input t in [t .. t + K - 1], so tap j of every output row is one slice of E and the conv is the decode
    step's multiply + K - 1 mac chain over all rows at once: each element sees the same ops in the same order as in
    K - 1 + n window shifts of the per-token step. Writes the window after input 0 into live (held users: their start
    window, keep.conv / conv_hold as forward_decode_row's x * 1 + y * 0) and inputs 1 .. n - 1 into the first slots of
    ahead (slots past them keep stale inputs no sel can reach). Every slice / concat is on dim 0 (tile-native).
    keep_rows: verify_keep_rows of keep, built once per pass (default: built here and freed)."""
    K, C = len(live), qkv.shape[-1]
    start = conv_start_window(ops, live, ahead, select)  # [K, users, C]
    inputs = ops.reshape(qkv, (n, users, C))  # input t's users in [t]
    tail = ops.slice(start, (1, 0, 0), (K, users, C))  # taps 1 .. K - 1: inputs -K + 1 .. -1
    seq = ops.concat([tail, inputs], dim=0)  # E [K - 1 + n, users, C]
    ops.deallocate(tail)
    conv = None
    for j in range(K):
        x_j = ops.slice(seq, (j, 0, 0), (j + n, users, C))  # tap j of every input's window
        if conv is None:
            conv = ops.multiply(x_j, taps[0], memory_config=memory_config)
        else:
            acc = ops.mac(x_j, taps[j], conv)
            ops.deallocate(conv)
            conv = acc
        ops.deallocate(x_j)
    out = ops.silu(conv, memory_config=memory_config)
    ops.deallocate(conv)
    # The window after input 0. At n = 1 it is all of seq: a whole-range slice would share seq's buffer, which the
    # deallocate then frees (2026-11-26), so seq itself is the window.
    window = seq if n == 1 else ops.slice(seq, (0, 0, 0), (K, users, C))
    if window is not seq:
        ops.deallocate(seq)
    _commit_conv_window(ops, window, start, live, ahead, inputs, n, users, keep, keep_rows)
    ops.deallocate(start)
    if inputs is not qkv:
        ops.deallocate(inputs)
    return out


def _commit_conv_window(ops, window, start, live, ahead, inputs, n, users, keep, keep_rows):
    """The conv state after a verify pass (conv_verify_rows, conv_window_commit): window [K, users, C] (the window
    after input 0) into the live taps, held users' start window instead (keep.conv / conv_hold, x * 1 + y * 0), and
    inputs 1 .. n - 1 ([n, users, C]) into the first ahead slots. Frees window, not start or inputs."""
    K, C = len(live), inputs.shape[-1]
    if keep is not None:
        own_rows = keep_rows is None
        if own_rows:
            taken = ops.concat([keep.conv] * K, dim=0)
            held = ops.concat([keep.conv_hold] * K, dim=0)
        else:
            taken, held = keep_rows.conv, keep_rows.conv_hold
        new_part = ops.multiply(window, taken)
        old_part = ops.multiply(start, held)
        ops.deallocate(window)
        if own_rows:
            ops.deallocate(taken)
            ops.deallocate(held)
        window = ops.add(new_part, old_part)
        ops.deallocate(new_part)
        ops.deallocate(old_part)
    write_live_window(ops, window, live, users)
    ops.deallocate(window)
    if n > 1:
        A = ahead.shape[0]
        assert n - 1 <= A, f"{n - 1} ahead inputs, {A} ahead slots"
        if n - 1 == A:  # every ahead slot: one slice straight into ahead's buffer
            ops.slice(inputs, (1, 0, 0), (n, users, C), output_tensor=ahead)
        else:  # a shorter pass than the slots: the slots past its inputs stay as they are
            new = ops.slice(inputs, (1, 0, 0), (n, users, C))
            rest = ops.slice(ahead, (n - 1, 0, 0), (A, users, C))
            padded = ops.concat([new, rest], dim=0)
            for t in (new, rest):
                ops.deallocate(t)
            ops.copy(padded, ahead)
            ops.deallocate(padded)


def conv_window_commit(ops, live, ahead, select, qkv, n, users, keep=None, keep_rows=None):
    """conv_verify_rows' conv state work without the conv (QWEN38_VERIFY_GDN_ROWS_SCAN: gdn_rows_scan runs the conv):
    each user's start window at its slot (conv_start_window), then the same live taps and ahead slots as
    conv_verify_rows writes (_commit_conv_window; the window after input 0 is [start taps 1 .. K - 1; input 0]) ->
    start [K, users, C], the program's conv history (the caller frees it). Data moves and exact selects only, so the
    conv state is bitwise conv_verify_rows'."""
    K, C = len(live), qkv.shape[-1]
    start = conv_start_window(ops, live, ahead, select)
    inputs = ops.reshape(qkv, (n, users, C))  # input t's users in [t]
    tail = ops.slice(start, (1, 0, 0), (K, users, C))  # taps 1 .. K - 1
    # input 0; at n = 1 that is all of inputs (a whole-range slice would share its buffer, conv_verify_rows' note)
    first = inputs if n == 1 else ops.slice(inputs, (0, 0, 0), (1, users, C))
    window = ops.concat([tail, first], dim=0)  # the window after input 0
    ops.deallocate(tail)
    if first is not inputs:
        ops.deallocate(first)
    _commit_conv_window(ops, window, start, live, ahead, inputs, n, users, keep, keep_rows)
    if inputs is not qkv:
        ops.deallocate(inputs)
    return start


def verify_rows_inputs(
    ops, conv, beta_all, g_all, n, users, dims, gate=None, memory_config=None, gate_rows=None, cast_once=False
):
    """The recurrence inputs of all n inputs per user from the pass's conv output and gates, as the per-token step
    makes them (Qwen38GatedDeltaNet._verify_token_inputs) but over every row at once: conv [n, users, C] (conv_verify_rows;
    or [1, n * users, C], the same rows token-major), beta_all,
    g_all [1, n * users, Nv]; dims (Nk, Nv, Dk, Dv, key_dim); gate: keep.gate [users, 1, 1] (None: every user takes the
    step) -> fp32 q, k [n * users, 1, Nv, Dk], v [n * users, 1, Nv, Dv], beta, g [n * users, 1, Nv], token-major (the
    gdn_verify program's inputs). Held users get beta = g = 0 (the identity step) on every input. gate_rows: gate over
    every input already (verify_keep_rows' gate, once per pass; default: concatenated here).

    cast_once (TEN-151, QWEN38_VERIFY_GDN_CAST_ONCE): the conv output is cast to fp32 once, before q / k / v are cut
    and repeated, instead of q, k, v one by one after (the repeated q / k: rf times the values), and the held-user gate
    multiply writes beta and g as fp32 directly (beta's bf16 values times 0 / 1 are exact in fp32), so only beta of a
    pass without a gate is still cast. Bitwise the same inputs: a typecast is per element and exact (bf16 -> fp32), and
    the slices, reshapes and repeats only move values. 1 + (no gate) casts per GDN layer and pass instead of 5."""
    Nk, Nv, Dk, Dv, kd = dims
    rows, C = n * users, conv.shape[-1]
    if cast_once:
        return _verify_rows_inputs_cast_once(ops, conv, beta_all, g_all, n, users, dims, gate, memory_config, gate_rows)
    # Every row (ttnn.Shape takes no slice: tuple first); the channel slices are on the last dim (tile-aligned).
    lead = tuple(conv.shape)[:-1]
    q = ops.reshape(ops.slice(conv, (0, 0, 0), (*lead, kd)), (rows, Nk, Dk))
    k = ops.reshape(ops.slice(conv, (0, 0, kd), (*lead, 2 * kd)), (rows, Nk, Dk))
    v = ops.reshape(ops.slice(conv, (0, 0, 2 * kd), (*lead, C)), (rows, Nv, Dv))
    rf = Nv // Nk
    q = ops.reshape(ops.repeat_interleave(q, rf, dim=1), (rows, 1, Nv, Dk), memory_config=memory_config)
    k = ops.reshape(ops.repeat_interleave(k, rf, dim=1), (rows, 1, Nv, Dk), memory_config=memory_config)
    v = ops.reshape(v, (rows, 1, Nv, Dv), memory_config=memory_config)
    # Views of the caller's beta_all / g_all (which it frees): not freed here.
    beta = ops.reshape(beta_all, (rows, 1, Nv))
    g = ops.reshape(g_all, (rows, 1, Nv))
    owned = [q, k, v]
    if gate is not None or gate_rows is not None:
        own_rows = gate_rows is None
        if own_rows:
            gate_rows = ops.concat([gate] * n, dim=0)  # token-major: input t's users in rows t * users ..
        beta, g = (ops.multiply(x, gate_rows) for x in (beta, g))
        if own_rows:
            ops.deallocate(gate_rows)
        owned += [beta, g]
    out = [ops.typecast(x, ttnn.float32, memory_config=memory_config) for x in (q, k, v, beta, g)]
    for x in owned:
        ops.deallocate(x)
    return out


def _verify_rows_inputs_cast_once(ops, conv, beta_all, g_all, n, users, dims, gate, memory_config, gate_rows):
    """verify_rows_inputs with cast_once: the same fp32 q, k, v, beta, g with one typecast of the conv output."""
    Nk, Nv, Dk, Dv, kd = dims
    rows, C = n * users, conv.shape[-1]
    conv32 = ops.typecast(conv, ttnn.float32, memory_config=memory_config)  # exact, per element
    lead = tuple(conv32.shape)[:-1]
    q = ops.reshape(ops.slice(conv32, (0, 0, 0), (*lead, kd)), (rows, Nk, Dk))
    k = ops.reshape(ops.slice(conv32, (0, 0, kd), (*lead, 2 * kd)), (rows, Nk, Dk))
    v = ops.reshape(ops.slice(conv32, (0, 0, 2 * kd), (*lead, C)), (rows, Nv, Dv))
    ops.deallocate(conv32)  # the slices are copies
    rf = Nv // Nk
    q = ops.reshape(ops.repeat_interleave(q, rf, dim=1), (rows, 1, Nv, Dk), memory_config=memory_config)
    k = ops.reshape(ops.repeat_interleave(k, rf, dim=1), (rows, 1, Nv, Dk), memory_config=memory_config)
    v = ops.reshape(v, (rows, 1, Nv, Dv), memory_config=memory_config)
    # Views of the caller's beta_all / g_all (which it frees): replaced by new tensors before they are returned.
    beta = ops.reshape(beta_all, (rows, 1, Nv))
    g = ops.reshape(g_all, (rows, 1, Nv))
    if gate is not None or gate_rows is not None:
        own_rows = gate_rows is None
        if own_rows:
            gate_rows = ops.concat([gate] * n, dim=0)  # token-major: input t's users in rows t * users ..
        beta, g = (ops.multiply(x, gate_rows, dtype=ttnn.float32) for x in (beta, g))
        if own_rows:
            ops.deallocate(gate_rows)
    else:  # no gate: copies (the caller frees beta_all / g_all), cast as before
        beta, g = (ops.typecast(x, ttnn.float32, memory_config=memory_config) for x in (beta, g))
    return [q, k, v, beta, g]
