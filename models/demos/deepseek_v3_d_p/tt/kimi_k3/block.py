# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One Kimi-K3 decoder layer.

Not a `TtPrefillBlock` subclass, for three reasons that are structural rather than stylistic:
`TtPrefillBlock.__init__` builds `ttMLA` unconditionally, before its own `kv_only` early return, so
a KDA layer cannot decline it; its `forward` reads `self.mla.*` in six places; and it returns the
residual, which under AttnRes belongs to the walk. Overriding around all three is a parallel stack
wearing inheritance, so this is the parallel stack without it — the same arrangement
`models/demos/gpt_oss_d_p/tt/layer.py` and `models/demos/minimax_m3/tt/layer.py` already use.

What it does NOT re-implement: the MoE is built by `TtPrefillBlock._build_moe`, already a fully
parameterised staticmethod, and the KV pad-zero and migration ack come from `tt/kv_ack.py`, lifted
verbatim out of `TtPrefillBlock.forward` for exactly this. The norms, the FFN and the attention
modules are the shared ones. What is K3's is the shape of the layer: an injected attention that
answers `writes_kv`, and a residual it talks to rather than carries.
"""

from __future__ import annotations

import os
from typing import Optional

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tt.kimi_k3.attention import K3AttnContext
from models.demos.deepseek_v3_d_p.tt.kv_ack import send_layer_ack, zero_pad_and_ack
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.moe.tt_shared_expert import ACTIVATION_SILU
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_enabled
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_ffn import TtFfn
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock


class TtKimiK3Block(LightweightModule):
    """A layer that knows its own attention only through `writes_kv`.

    `attention` is built by the caller (`build_attention` in `attention.py`) because whether this
    layer is MLA or KDA is a property of the *schedule*, not of the block, and the schedule lives one
    level up. That is the whole of the hybrid handling: no `is_kda` anywhere below this line.
    """

    def __init__(
        self,
        mesh_device,
        config,
        model_cfg: type,
        state_dict: dict,
        layer_idx: int,
        local_idx: int,
        attention,
        seq_len: int,
        *,
        num_links: int = 1,
        topology=ttnn.Topology.Linear,
        sp_axis: int = 0,
        tp_axis: int = 1,
        is_balanced: bool = False,
        gate_fallback_mode=None,  # defaults to K3's own mode below
        weight_cache_path=None,
        kv_only: bool = False,
        dispatch_buffer_capacity_factor: int = 2,
        routed_expert_activations_dtype=ttnn.bfloat8_b,
        routed_expert_weights_dtype=ttnn.bfloat4_b,
        shared_expert_activations_dtype=ttnn.bfloat16,
        shared_expert_weights_dtype=ttnn.bfloat8_b,
        routing_use_l1_small_for_semaphores: bool = False,
        overlap_shared_expert_with_dispatch: bool = True,
        forward_chunks: int = 1,
        use_fused_rmsnorm: Optional[bool] = None,
        moe_impl: Optional[str] = None,  # tt/moe_impl.py: "block" (K3's default) / "ttmoe"
    ):
        super().__init__()
        # The attention and FFN norms as one fused distributed op (USE_FUSED_PREFILL_RMSNORM), as GLM-5.3 and K2.7;
        # PREFILL_FUSED_RMSNORM=0 opts out (a [RING,RING] seam stage, whose host cannot resolve every chip of the mesh).
        if use_fused_rmsnorm is None:
            use_fused_rmsnorm = (
                getattr(model_cfg, "USE_FUSED_PREFILL_RMSNORM", False)
                and is_blackhole()
                and os.environ.get("PREFILL_FUSED_RMSNORM", "1") != "0"
            )
        # Packed forward (forward_packed): `forward_chunks` chunks of `seq_len` tokens back to back. The
        # attention runs per live chunk. One FFN call retains the full packed shape even when MoE skips an empty tail.
        assert forward_chunks >= 1, f"forward_chunks must be positive, got {forward_chunks}"
        self.forward_chunks = forward_chunks
        self.mesh_device = mesh_device
        self.layer_idx = layer_idx
        self.local_idx = local_idx
        self.attention = attention
        self.kv_only = kv_only
        self.num_links = num_links
        self.is_moe = layer_idx >= model_cfg.NUM_DENSE_LAYERS

        emb_dim = config.hidden_size
        # Norms and the dense FFN reduce on the tensor axis only; MLA and MoE want both elements.
        # `ttnn.all_gather` takes ONE topology, so handing it the per-axis pair is a TypeError deep
        # inside the binding rather than anything that reads as a wiring mistake -- which is why
        # `TtPrefillBlock` stores the TP element under `self.topology` and this does the same.
        tp_topology = topology[tp_axis] if isinstance(topology, (tuple, list)) else topology
        self.topology = tp_topology
        self.tp_axis = tp_axis

        self.attn_norm = TtDistributedRmsNorm(
            mesh_device=mesh_device,
            emb_dim=emb_dim,
            torch_weight=state_dict.get("attn_norm_weight"),
            epsilon=config.rms_norm_eps,
            cluster_axis=tp_axis,
            num_links=num_links,
            topology=tp_topology,
            weight_cache_path=weight_cache_path,
            cache_name_prefix=f"layer_{layer_idx}.attn_norm",
            use_fused=use_fused_rmsnorm,
        )

        if kv_only:
            # Last layer of a chunk whose output nobody reads: attention and the KV write, nothing
            # after. The schedule guarantees this layer is MLA (a KDA layer writes no KV, so a
            # kv_only KDA layer would be a full recurrence thrown away) — see
            # KimiK3LayerSchedule.validate_kv_only_last_layer.
            return

        self.ffn_norm = TtDistributedRmsNorm(
            mesh_device=mesh_device,
            emb_dim=emb_dim,
            torch_weight=state_dict.get("ffn_norm_weight"),
            epsilon=config.rms_norm_eps,
            cluster_axis=tp_axis,
            num_links=num_links,
            topology=tp_topology,
            weight_cache_path=weight_cache_path,
            cache_name_prefix=f"layer_{layer_idx}.ffn_norm",
            use_fused=use_fused_rmsnorm,
        )

        self.moe_block = self.is_moe and moe_block_enabled(model_cfg, moe_impl)
        self.chunk_aligned_moe = (
            self.moe_block and forward_chunks > 1 and getattr(model_cfg, "CHUNK_ALIGNED_MOE", False)
        )
        if self.moe_block:
            # (the MoE block's C++ ops: router, shared expert, latent and routed experts in one call -
            # tt/moe_block/moe_block_ffn.py)
            from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockFfnOptions, TtMoEBlockFfn

            # (the routed experts from TtMoe's tensorbins in weight_cache_path, laid out for this mesh and SP axis)
            self.ffn = TtMoEBlockFfn(
                mesh_device,
                model_cfg,
                layer_idx,
                cache_path=weight_cache_path,
                options=MoEBlockFfnOptions(sp_axis=sp_axis, chunk_aligned=self.chunk_aligned_moe),
            )
        elif self.is_moe:
            # Kimi-K3 runs the device FP32 gate: one expert group, so there is no grouped-topk
            # fallback to prefer, and `KimiK3Adapter.default_gate_mode` names it. Defaulted here
            # rather than left None, which reaches TtMoEGatePrefill as a mode it cannot read.
            gate_mode = gate_fallback_mode if gate_fallback_mode is not None else GateComputeMode.DEVICE_FP32
            self.ffn = TtPrefillBlock._build_moe(
                mesh_device=mesh_device,
                model_cfg=model_cfg,
                config=config,
                state_dict=state_dict,
                seq_len=seq_len * forward_chunks,
                sp_axis=sp_axis,
                emb_dim=emb_dim,
                num_links=num_links,
                topology=topology,
                gate_fallback_mode=gate_mode,
                routed_expert_activations_dtype=routed_expert_activations_dtype,
                routed_expert_weights_dtype=routed_expert_weights_dtype,
                shared_expert_activations_dtype=shared_expert_activations_dtype,
                shared_expert_weights_dtype=shared_expert_weights_dtype,
                dispatch_buffer_capacity_factor=dispatch_buffer_capacity_factor,
                weight_cache_path=weight_cache_path,
                layer_idx=layer_idx,
                routing_use_l1_small_for_semaphores=routing_use_l1_small_for_semaphores,
                is_balanced=is_balanced,
                overlap_shared_expert_with_dispatch=overlap_shared_expert_with_dispatch,
            )
        else:
            # Layer 0 only, under first_k_dense_replace=1. K3 runs SiTU here, not SiLU (#53625).
            self.ffn = TtFfn(
                mesh_device=mesh_device,
                emb_dim=emb_dim,
                torch_weights=state_dict.get("ffn_weights"),
                num_links=num_links,
                topology=tp_topology,
                tp_axis=tp_axis,
                activations_dtype=shared_expert_activations_dtype,
                weights_dtype=shared_expert_weights_dtype,
                weight_cache_path=weight_cache_path,
                cache_name_prefix=f"layer_{layer_idx}.ffn",
                activation=getattr(model_cfg, "DENSE_FFN_ACTIVATION", ACTIVATION_SILU),
                situ_beta=getattr(model_cfg, "ACTIVATION_SITU_BETA", None),
                situ_linear_beta=getattr(model_cfg, "ACTIVATION_SITU_LINEAR_BETA", None),
                hidden_dim=config.intermediate_size,
                fuse_tp_collectives=getattr(model_cfg, "FUSE_DENSE_FFN_TP_COLLECTIVES", False),
            )
            if self.ffn.fuses_tp_collectives:
                # Over all forward_chunks chunks' rows at once.
                self.ffn.prepare_fused(seq_len * forward_chunks // mesh_device.shape[sp_axis])

    def set_trace_controller(self, controller):
        """Attach (or clear with None) a SubDeviceTraceController, so a ttnn trace captured over
        forward() is split at this block's sub-device boundaries: the MoE's shared-expert/dispatch
        overlap and, on a K3.1 DSA layer, sparse MLA's top-k / KV-gather overlap (as `TtPrefillBlock`).

        `forward` already reads `self._trace_controller` for the migration-ack site; without this
        setter it stayed unset and `TtPrefillRuntime._prepare_trace` failed outright on the model.
        """
        self._trace_controller = controller
        for part in (self.attention, getattr(self, "ffn", None)):
            if part is not None and hasattr(part, "set_trace_controller"):
                part.set_trace_controller(controller)

    def release_sub_device_managers(self):
        """Drop this block's overlap sub-device managers (MoE, and sparse MLA on a DSA layer) before mesh close."""
        for part in (self.attention, getattr(self, "ffn", None)):
            if part is not None and hasattr(part, "release_sub_device_manager"):
                part.release_sub_device_manager()

    def forward(
        self,
        residual,
        ctx: K3AttnContext,
        *,
        d2h_service=None,
        metadata_msg=None,
        on_layer_complete=None,
        actual_end: Optional[int] = None,
        actual_isl: Optional[int] = None,
        padding_side: str = "right",
        attn_input_tap=None,
    ) -> None:
        """One layer, folded into `residual`. Returns nothing — the stream holds the state.

        Order matches `TtPrefillBlock.forward` where it matters: the KV pad-zero and ack fire
        immediately after attention and *before* the residual write, so migration is told the layer
        is done as early as it was before.
        """
        hidden = residual.open(self.local_idx)
        if attn_input_tap is not None:
            attn_input_tap(self.local_idx, hidden)
        normed = self.attn_norm(hidden)
        seq_len_local = normed.shape[2]

        attn_out = self.attention.forward(normed, ctx)
        ttnn.deallocate(normed)

        if self.attention.writes_kv:
            zero_pad_and_ack(
                kvpe_cache=ctx.kvpe_cache,
                mesh_device=self.mesh_device,
                cache_layer_idx=ctx.cache_layer_idx,
                cache_user_id=ctx.cache_user_id,
                layer_num=self.attention.mla.layer_num,
                sp_factor=self.attention.sp_factor,
                sp_axis=self.attention.sp_axis,
                global_layer_idx=self.layer_idx,
                seq_len_local=seq_len_local,
                actual_end=actual_end,
                metadata=ctx.metadata,
                d2h_service=d2h_service,
                metadata_msg=metadata_msg,
                on_layer_complete=on_layer_complete,
                trace_controller=getattr(self, "_trace_controller", None),
                tp_axis=self.attention.mla.tp_shard_kv_axis,
            )
        elif d2h_service is not None or on_layer_complete is not None:
            assert d2h_service is None or metadata_msg is not None, "metadata_msg required when d2h_service is set"
            send_layer_ack(
                mesh_device=self.mesh_device,
                global_layer_idx=self.layer_idx,
                d2h_service=d2h_service,
                metadata_msg=metadata_msg,
                on_layer_complete=on_layer_complete,
                trace_controller=getattr(self, "_trace_controller", None),
            )

        if self.kv_only:
            # No FFN and no output. The walk's remaining sites simply go unconsumed; the caller
            # discards the stream rather than taking its model-level read.
            #
            # `attn_out` is None here whenever the attention is MLA: a kv_only ttMLA writes its KV
            # slab and returns nothing, because nothing downstream reads its output. That is the
            # normal case — the schedule guarantees a kv_only layer is MLA, since a kv_only KDA layer
            # would run a full recurrence and throw it away.
            if attn_out is not None:
                ttnn.deallocate(attn_out)
            residual.release(hidden)
            return

        residual.write(attn_out)
        residual.release(hidden)

        pre_ffn = residual.read()
        ffn_norm_out = self.ffn_norm(pre_ffn)
        ffn_out = self._ffn_path(ffn_norm_out, actual_isl=actual_isl, padding_side=padding_side, ctx=ctx)
        ttnn.deallocate(ffn_norm_out)
        residual.write(ffn_out)
        residual.release(pre_ffn)

    def forward_packed(
        self,
        residual,
        ctxs: list,
        empty: list,
        *,
        on_layer_complete=None,
        packed_padding_config=None,
        attn_input_tap=None,
        zero_pad: bool = False,
        d2h_service=None,
        ack_records: Optional[list] = None,
        residual_chunks: Optional[int] = None,
    ) -> None:
        """Fold a packed layer into the residual. Each SP chip holds consecutive chunk shards.
        ``residual_chunks`` is the number of shards retained in the residual, including a partial final shard.

        The attention (attn_norm, MLA with its KV write and pad-zero, or KDA with its slot's carry) runs once per
        non-empty chunk on that chunk's rows with that chunk's context. On K3.1 the MLA is Gated DSA: each chunk also
        writes its index keys to its slot of ``ctx.index_kv_cache`` and runs its own top-k over that slot's prefix
        (TtK3MlaAttention.forward, as in forward()), so nothing indexer-related crosses chunks. Both norms
        operate on the residual stream, which can hold just the live prefix. The FFN runs once at capacity.
        MoE can skip trailing chunks and uses ``packed_padding_config`` to exclude individual pad rows from routing.

        on_layer_complete: ``(global layer index, k)`` once per non-empty chunk k, after its attention (and, on an
            MLA layer, its KV write and pad-zero).
        empty: per chunk, whether it is empty. A traced forward runs every position below its active_chunks (an
            empty one there in a scratch slot) and passes the tail past it as empty.
        zero_pad: on an MLA layer, zero each chunk's KV pad window, acking only through d2h_service.
        d2h_service / ack_records: chunk position k sends its persistent 12 B record ``ack_records[k]`` after its
            attention (on an MLA layer, after its KV write and pad-zero).
        """
        n = len(ctxs)
        assert n == self.forward_chunks, f"{n} chunks for a block built for {self.forward_chunks}"
        assert len(empty) == n
        assert d2h_service is None or (ack_records is not None and len(ack_records) == n)
        hidden = residual.open(self.local_idx)
        if attn_input_tap is not None:
            attn_input_tap(self.local_idx, hidden)
        normed = self.attn_norm(hidden)
        count = n if residual_chunks is None else residual_chunks
        assert 1 <= count <= n and all(empty[count:])
        rows = normed.shape[2] // count
        assert rows * count == normed.shape[2], f"{normed.shape[2]} rows do not split into {count} chunks"
        width = normed.shape[-1]

        outs = []
        for k in range(count):
            ctx = ctxs[k]
            if empty[k]:
                outs.append(None)
                continue
            normed_k = normed if count == 1 else ttnn.slice(normed, (0, 0, k * rows, 0), (1, 1, (k + 1) * rows, width))
            out_k = self.attention.forward(normed_k, ctx)
            if normed_k is not normed:
                ttnn.deallocate(normed_k)
            ack = None if on_layer_complete is None else (lambda layer, _k=k: on_layer_complete(layer, _k))
            record = None if d2h_service is None else ack_records[k]
            if self.attention.writes_kv:
                zero_pad_and_ack(
                    kvpe_cache=ctx.kvpe_cache,
                    mesh_device=self.mesh_device,
                    cache_layer_idx=ctx.cache_layer_idx,
                    cache_user_id=ctx.cache_user_id,
                    layer_num=self.attention.mla.layer_num,
                    sp_factor=self.attention.sp_factor,
                    sp_axis=self.attention.sp_axis,
                    global_layer_idx=self.layer_idx,
                    seq_len_local=rows,
                    actual_end=ctx.actual_end,
                    metadata=ctx.metadata,
                    d2h_service=d2h_service,
                    metadata_msg=record,
                    on_layer_complete=ack,
                    trace_controller=getattr(self, "_trace_controller", None),
                    tp_axis=self.attention.mla.tp_shard_kv_axis,
                    zero_only=zero_pad and d2h_service is None,
                )
            elif d2h_service is not None or (ack is not None and not zero_pad):
                send_layer_ack(
                    mesh_device=self.mesh_device,
                    global_layer_idx=self.layer_idx,
                    d2h_service=d2h_service,
                    metadata_msg=record,
                    on_layer_complete=ack,
                    trace_controller=getattr(self, "_trace_controller", None),
                )
            outs.append(out_k)
        ttnn.deallocate(normed)

        if self.kv_only:
            for out in outs:
                if out is not None:
                    ttnn.deallocate(out)
            residual.release(hidden)
            return

        # An empty chunk adds zeros: its rows pass through the residual unchanged. One zero block per layer serves
        # every empty position, shaped like a real chunk's output (same rows, dtype and layout, so the concat is
        # uniform); validate_chunks guarantees a real one exists. The eager and the traced form (active_chunks) build
        # it the same way: zeros_like of a TILE bfloat16 device tensor at its own dtype is an on-device fill
        # (full_like_impl fills on the device for bfloat8_b, bfloat16 and float32 only; integer dtypes go through the
        # host), so a capture records it like any other op, and the warm pass of the same forward compiles its program.
        # Built only when a position is empty, so a full forward never reaches zeros_like.
        zero = None
        if any(out is None for out in outs):
            zero = ttnn.zeros_like(next(out for out in outs if out is not None))
            outs = [zero if out is None else out for out in outs]
        if count == 1:
            attn_out = outs[0]  # the one chunk is real: nothing to concatenate and no zero block
        else:
            attn_out = ttnn.concat(outs, dim=2)
            for out in outs:
                if out is not zero:
                    ttnn.deallocate(out)
            if zero is not None:
                ttnn.deallocate(zero)  # once, however many positions it filled
        residual.write(attn_out)
        residual.release(hidden)

        pre_ffn = residual.read()
        ffn_norm_out = self.ffn_norm(pre_ffn)
        # Only the FFN plan needs the capacity shape. Keep residuals, attention
        # assembly and both norms compact across layers, including on replay.
        if count < n:
            compact = ffn_norm_out
            ffn_norm_out = ttnn.pad(compact, [(0, 0), (0, 0), (0, (n - count) * rows), (0, 0)], 0.0)
            ttnn.deallocate(compact)
        ffn_out = self._ffn_path(
            ffn_norm_out,
            actual_isl=None,
            padding_side="right",
            ctx=None,
            packed=True,
            active_chunks=empty.count(False) if self.chunk_aligned_moe else None,
            packed_padding_config=packed_padding_config,
        )
        ttnn.deallocate(ffn_norm_out)
        if count < n:
            padded = ffn_out
            ffn_out = ttnn.slice(padded, (0, 0, 0, 0), (1, 1, count * rows, width))
            ttnn.deallocate(padded)
        residual.write(ffn_out)
        residual.release(pre_ffn)

    def _ffn_path(
        self,
        ffn_norm_out,
        *,
        actual_isl,
        padding_side,
        ctx,
        packed: bool = False,
        active_chunks: Optional[int] = None,
        packed_padding_config=None,
    ) -> ttnn.Tensor:
        """`ctx` is None for a packed forward (``packed``), which passes its MoE padding as ``packed_padding_config``
        instead of one chunk's bounds."""
        if self.moe_block:  # ([1, 1, rows/SP, H/TP] in and out; pad rows skipped by the block's own planner)
            if packed:
                assert packed_padding_config is not None, "MoE block: a packed forward takes its MoEBlockPacking"
                return self.ffn(
                    ffn_norm_out,
                    forward_chunks=self.forward_chunks,
                    active_chunks=active_chunks,
                    **packed_padding_config.ffn_kwargs(),
                )
            return self.ffn(
                ffn_norm_out,
                actual_isl=actual_isl,
                padding_side=padding_side,
                actual_start=ctx.actual_start,
                metadata=ctx.metadata,
            )
        if self.is_moe:
            if packed or ctx.metadata is not None:
                raise ValueError("Packed or device-metadata MoE forwards require the MoE block")
            # 4D TILE -> 3D -> MoE -> 3D -> 4D, matching TtPrefillBlock._moe_path exactly. TtMoe
            # returns `(out, intermediates)`, and the squeezed input is NOT freed here: upstream
            # does not free it either, and it is a view the op may still reference.
            moe_input = ttnn.squeeze(ffn_norm_out, dim=0)
            moe_out, _ = self.ffn(
                moe_input,
                return_intermediates=False,
                actual_isl=actual_isl,
                padding_side=padding_side,
                actual_start=ctx.actual_start,
                cache_user_id=ctx.cache_user_id,
            )
            return ttnn.unsqueeze(moe_out, dim=0)

        # Dense: gather to the full hidden dim, then TtFfn reduce-scatters internally — the same
        # collective pair the KDA attention above already uses. With fuse_tp_collectives TtFfn takes the
        # TP-sharded input and runs both collectives inside its matmuls.
        if self.mesh_device.shape[self.tp_axis] > 1 and not self.ffn.fuses_tp_collectives:
            gathered = ttnn.all_gather(
                ffn_norm_out, dim=-1, cluster_axis=self.tp_axis, num_links=self.num_links, topology=self.topology
            )
            out = self.ffn(gathered)
            ttnn.deallocate(gathered)
            return out
        return self.ffn(ffn_norm_out)
