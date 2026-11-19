# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Hy4-preview prefill block: ``TtPrefillBlock`` with the iHC residual (#65891) and its transformer.

HF ``HYV4DecoderLayer`` wraps each sublayer in an iHC site instead of a plain residual add::

    post, h = attn_hc(X);  X = post * self_attn(input_layernorm(h)) + X
    post, h = ffn_hc(X);   X = post * mlp(post_attention_layernorm(h)) + X

``X`` is the 4 residual streams, packed ``[1, 1, S / sp, 4 * H / tp]`` per chip (``tt/hy4/ihc.py``). Layer 0 receives
the embedding ``[1, 1, S / sp, H / tp]`` and expands it to 4 identical streams, as ``HYV4Model.forward`` does before
its first layer. Every sublayer module (norms, ttMLA with its indexer, MoE / dense FFN, the KV write and its ack) is
the parent's, called exactly as the parent calls it; only what happens to the residual around them differs. The MoE's
folded residual add is not used: iHC scales the sublayer output per stream before adding it.

A kv-only block (the last layer of a ``kv_only_last_layer`` transformer) runs the attention site's pre-mix only: its
KV and index keys are computed from the mixed stream, and no residual leaves it.

What leaves the last (non kv-only) block is the 4 streams, not a hidden state: HF collapses them with
``hc_head`` and then applies the final norm, neither of which prefill runs.

``PREFILL_HY4_IHC=0`` builds the plain GLM-5.3 residual instead (bring-up A/B only: outputs are then not Hy4's).
"""

from __future__ import annotations

import os
import time
from typing import Callable, Optional

from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt import tt_prefill_block as _base
from models.demos.deepseek_v3_d_p.tt.hy4.ihc import TtHy4Ihc, cache_complete, ihc_enabled, ihc_expand, load_site_weights
from models.demos.deepseek_v3_d_p.tt.kv_ack import zero_pad_and_ack
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache

IHC_ENV = "PREFILL_HY4_IHC"
# Dtype the streams travel in between sublayers: "fp32" (default) or "bf16" (what HF does with the BF16 checkpoint).
IHC_STREAM_DTYPE_ENV = "PREFILL_HY4_IHC_STREAM_DTYPE"
# Set on the HF config by TtHy4Runtime: the checkpoint dir iHC weights are read from when their cache is missing.
IHC_CHECKPOINT_ATTR = "hy4_ihc_checkpoint_dir"


def ihc_active(config) -> bool:
    """iHC is built: the model has it and the bring-up switch has not turned it off."""
    return ihc_enabled(config) and os.environ.get(IHC_ENV, "1") != "0"


def _stream_dtype():
    name = os.environ.get(IHC_STREAM_DTYPE_ENV, "fp32").lower()
    if name not in ("bf16", "fp32"):
        raise ValueError(f"{IHC_STREAM_DTYPE_ENV} must be bf16 or fp32, got {name!r}")
    return ttnn.bfloat16 if name == "bf16" else ttnn.float32


class TtHy4PrefillBlock(TtPrefillBlock):
    """``TtPrefillBlock`` whose residual is Hy4's 4 iHC streams."""

    def __init__(self, mesh_device, config, model_cfg, state_dict, layer_idx, *args, **kwargs):
        super().__init__(mesh_device, config, model_cfg, state_dict, layer_idx, *args, **kwargs)
        self.ihc_attn = self.ihc_mlp = None
        self.hc_mult = int(getattr(config, "hc_mult", 1))
        self.expands_embedding = False
        if not ihc_active(config):
            if ihc_enabled(config):
                logger.warning(f"Hy4 layer {layer_idx}: {IHC_ENV}=0, plain residual. Outputs are not Hy4's.")
            return
        self.expands_embedding = layer_idx == 0
        cache = kwargs.get("weight_cache_path")
        tp_axis = self.tp_axis
        tp = int(mesh_device.shape[tp_axis])
        given = (state_dict or {}).get("ihc_weights") or {}
        ckpt_dir = getattr(config, IHC_CHECKPOINT_ATTR, None)
        dtype = _stream_dtype()
        for site in ("attn",) if self.kv_only else ("attn", "mlp"):
            weights = given.get(site)
            if weights is None and not cache_complete(cache, layer_idx, site, tp, tp_axis):
                if not ckpt_dir:
                    raise RuntimeError(
                        f"Hy4 iHC layer {layer_idx} ({site}): not in the weight cache at {cache} and no checkpoint "
                        "to build it from (PREFILL_HF_MODEL / HY4_HF_MODEL)"
                    )
                weights = load_site_weights(ckpt_dir, layer_idx, site)
            setattr(
                self,
                f"ihc_{site}",
                TtHy4Ihc(
                    mesh_device,
                    config,
                    layer_idx=layer_idx,
                    site=site,
                    tp_axis=tp_axis,
                    num_links=self.num_links,
                    topology=self.topology,  # the TP-axis topology, as the dense-FFN all-gather uses
                    weights=weights,
                    weight_cache_path=cache,
                    stream_dtype=dtype,
                ),
            )

    def forward(
        self,
        x: ttnn.Tensor,
        rope_tensors: dict,
        kvpe_cache: MlaKvCache,
        cache_layer_idx: int = 0,
        return_kv_cache: bool = False,
        return_intermediates: bool = False,
        d2h_service=None,
        metadata_msg: Optional[ttnn.Tensor] = None,
        on_layer_complete: Optional[Callable[[int], None]] = None,
        on_layer_hidden: Optional[Callable[[int, ttnn.Tensor], None]] = None,
        actual_start: Optional[int] = None,
        actual_end: Optional[int] = None,
        cache_user_id: int = 0,
        return_kv_intermediates: bool = False,
        actual_isl: Optional[int] = None,
        padding_side: str = "right",
        indexer_indices: Optional[ttnn.Tensor] = None,
        return_indexer_indices: bool = False,
        index_kv_cache: Optional[ttnn.Tensor] = None,
        metadata: Optional[ttnn.Tensor] = None,
        ack_layer_idx: Optional[int] = None,
        ack_alias_layer_ids: tuple = (),
        force_kv_only: bool = False,
    ):
        """``TtPrefillBlock.forward`` with ``x`` the packed iHC streams ``[1, 1, S / sp, 4 * H / tp]`` (layer 0: the
        embedding ``[1, 1, S / sp, H / tp]``). Same arguments and return arity; the returned residual is the streams.
        The caller keeps ownership of the tensor it passed in, as with the parent."""
        if self.ihc_attn is None:
            return super().forward(
                x,
                rope_tensors,
                kvpe_cache,
                cache_layer_idx=cache_layer_idx,
                return_kv_cache=return_kv_cache,
                return_intermediates=return_intermediates,
                d2h_service=d2h_service,
                metadata_msg=metadata_msg,
                on_layer_complete=on_layer_complete,
                on_layer_hidden=on_layer_hidden,
                actual_start=actual_start,
                actual_end=actual_end,
                cache_user_id=cache_user_id,
                return_kv_intermediates=return_kv_intermediates,
                actual_isl=actual_isl,
                padding_side=padding_side,
                indexer_indices=indexer_indices,
                return_indexer_indices=return_indexer_indices,
                index_kv_cache=index_kv_cache,
                metadata=metadata,
                ack_layer_idx=ack_layer_idx,
                ack_alias_layer_ids=ack_alias_layer_ids,
                force_kv_only=force_kv_only,
            )
        kv_only = self.kv_only or force_kv_only
        _timing = _base._BLOCK_TIMING_ENABLED and not kv_only
        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            _t_start = time.perf_counter()

        # The parent leaves its input to the caller and returns a new tensor; keep that contract. `streams` below is
        # always this block's own tensor.
        if self.expands_embedding:
            streams = ihc_expand(x, self.hc_mult)
        else:
            streams = ttnn.clone(x)

        # --- Attention site ---
        h, attn_state = self.ihc_attn.hc_pre(streams)
        attn_norm_out = self.attn_norm(h)
        ttnn.deallocate(h)
        seq_len_local = attn_norm_out.shape[2]
        mla_out = self.mla.forward(
            attn_norm_out,
            rope_tensors,
            kvpe_cache,
            cache_layer_idx=cache_layer_idx,
            actual_start=actual_start,
            actual_end=actual_end,
            cache_user_id=cache_user_id,
            return_kv_intermediates=return_kv_intermediates,
            indexer_indices=indexer_indices,
            return_indexer_indices=return_indexer_indices,
            index_kv_cache=index_kv_cache,
            metadata=metadata,
            force_kv_only=kv_only,
        )
        kv_intermediates = None
        mla_indices = None
        if not kv_only:
            if return_kv_intermediates and return_indexer_indices:
                mla_out, kv_intermediates, mla_indices = mla_out
            elif return_kv_intermediates:
                mla_out, kv_intermediates = mla_out
            elif return_indexer_indices:
                mla_out, mla_indices = mla_out
        ttnn.deallocate(attn_norm_out)

        zero_pad_and_ack(
            kvpe_cache=kvpe_cache,
            mesh_device=self.mesh_device,
            cache_layer_idx=cache_layer_idx,
            cache_user_id=cache_user_id,
            layer_num=self.mla.layer_num,
            sp_factor=self.mla.sp_factor,
            sp_axis=self.mla.sp_axis,
            global_layer_idx=self.mla.layer_idx if ack_layer_idx is None else ack_layer_idx,
            seq_len_local=seq_len_local,
            actual_end=actual_end,
            metadata=metadata,
            d2h_service=d2h_service,
            metadata_msg=metadata_msg,
            on_layer_complete=on_layer_complete,
            trace_controller=getattr(self, "_trace_controller", None),
            tp_axis=self.mla.tp_shard_kv_axis,
            alias_layer_ids=ack_alias_layer_ids,
        )

        if kv_only:
            self.ihc_attn.release(streams, attn_state)
            ttnn.deallocate(streams)
            kv_cache = (
                ttMLA.kv_cache_to_host(kvpe_cache, self.mesh_device, sp_axis=self.mla.sp_axis)
                if return_kv_cache
                else None
            )
            if return_indexer_indices:
                return None, kv_cache, None
            return None, kv_cache

        streams = self.ihc_attn.hc_post(mla_out, streams, attn_state)
        ttnn.deallocate(mla_out)
        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            _t_mla = time.perf_counter()
        if return_kv_intermediates:
            kv_intermediates["post_mla_residual"] = ttnn.clone(streams)

        # --- FFN / MoE site ---
        h, mlp_state = self.ihc_mlp.hc_pre(streams)
        ffn_norm_out = self.ffn_norm(h)
        ttnn.deallocate(h)
        if return_kv_intermediates:
            kv_intermediates["post_attn_norm"] = ttnn.clone(ffn_norm_out)
        if self.is_moe:
            ffn_out = self._moe_path(
                ffn_norm_out,
                return_intermediates=return_intermediates,
                actual_isl=actual_isl,
                padding_side=padding_side,
                actual_start=actual_start,
                metadata=metadata,
                cache_user_id=cache_user_id,
                residual=None,  # iHC scales the output per stream before the add: no folded residual
            )
        else:
            ffn_out = self._dense_ffn_path(ffn_norm_out)
        ttnn.deallocate(ffn_norm_out)
        streams = self.ihc_mlp.hc_post(ffn_out, streams, mlp_state)
        ttnn.deallocate(ffn_out)
        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            _t_ffn = time.perf_counter()
            rec = _base._BLOCK_TIMINGS.setdefault(self.mla.layer_idx, {"mla": [], "ffn": []})
            rec["mla"].append(_t_mla - _t_start)
            rec["ffn"].append(_t_ffn - _t_mla)

        if on_layer_hidden is not None:
            on_layer_hidden(self.mla.layer_idx, streams)

        if return_kv_intermediates:
            if return_indexer_indices:
                return streams, kv_intermediates, mla_indices
            return streams, kv_intermediates
        kv_cache = (
            ttMLA.kv_cache_to_host(kvpe_cache, self.mesh_device, sp_axis=self.mla.sp_axis) if return_kv_cache else None
        )
        if return_indexer_indices:
            return streams, kv_cache, mla_indices
        return streams, kv_cache


class TtHy4Transformer(TtPrefillTransformer):
    """``TtPrefillTransformer`` over ``TtHy4PrefillBlock``: the residual between blocks is the 4 iHC streams."""

    BLOCK_CLS = TtHy4PrefillBlock
