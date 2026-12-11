# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gemma4 it-assistant drafter model (EAGLE / Multi-Token-Prediction).

The drafter is a tiny Gemma4 text model (4 layers, hidden 1024) that proposes K
candidate tokens from a single backbone position. Each step:

    inputs_embeds = cat(target_embed(last_token), last_hidden)       # [.., 2*backbone] (scaled embed)
    h = pre_projection(inputs_embeds)                                # [.., hidden]
    for layer in 4 decoder layers:                                   # cross-attend
        h = layer(h, kv = target's last {sliding,full} layer KV)     #   into target KV
    h = norm(h)
    logits      = lm_head(h)                                         # next draft token (argmax)
    next_hidden = post_projection(h)                                 # recurrent hidden

The decoder layers are ordinary ``Gemma4DecoderLayer``s (MoE disabled) run in
decode mode with ``is_kv_shared=True``: they compute only Q (the K/V weights are
synthesized as zeros and discarded) and the SDPA attends into the *target's* KV
cache for that layer type. ``position_ids`` and the target KV are held fixed
across the K drafter steps — matching HF's
``SinglePositionMultiTokenCandidateGenerator``.

Reference: transformers ``Gemma4AssistantForCausalLM.forward`` and
``generation/candidate_generator.py:SinglePositionMultiTokenCandidateGenerator``.

Constraints (first cut):
  * batch = 1
  * the target must use UNBOUNDED sliding KV caches (``bounded_sliding_kv_cache``
    off) so the drafter's cross-attention reads absolute cache positions without
    a circular-buffer modulo (the assistant attention config doesn't carry one).
"""

import os

import torch

import ttnn
from models.demos.gemma4.tt.attention import Gemma4AttentionConfig
from models.demos.gemma4.tt.ccl import ccl_allgather
from models.demos.gemma4.tt.decode_matmul import lm_head_out_block_w_config, lm_head_out_block_w_from_env
from models.demos.gemma4.tt.kv_pair_shard import KV_PAIR_SHARD_ENV, kv_pair_shard_enabled
from models.demos.gemma4.tt.layer import Gemma4DecoderLayer
from models.demos.gemma4.tt.rms_norm import RMSNorm
from models.demos.gemma4.utils.general_utils import get_cache_file_name
from models.demos.gemma4.utils.substate import substate


def _inject_zero_kv_weights(state_dict, text_args):
    """Add zero k_proj/v_proj and a unit k_norm for every assistant layer.

    The assistant checkpoint stores no K/V projections (its layers are all
    KV-shared), but ``Gemma4DecoderLayer``'s attention loader expects a full
    fused QKV. We inject zeros for the K/V columns (the split discards them under
    ``is_kv_shared=True``) and a unit k_norm so the loader's unconditional
    ``k_norm.weight`` read succeeds. Mutates and returns ``state_dict``.
    """
    hidden = text_args.hidden_size
    for i in range(text_args.num_hidden_layers):
        cfg = Gemma4AttentionConfig(text_args, i)
        kv_size = cfg.num_key_value_heads * cfg.head_dim
        prefix = f"model.layers.{i}.self_attn"
        if f"{prefix}.k_proj.weight" not in state_dict:
            state_dict[f"{prefix}.k_proj.weight"] = torch.zeros((kv_size, hidden), dtype=torch.bfloat16)
        # Sliding (non-global) layers load a separate v_proj; global layers tie V=K.
        if not cfg.use_kv_tying and f"{prefix}.v_proj.weight" not in state_dict:
            state_dict[f"{prefix}.v_proj.weight"] = torch.zeros((kv_size, hidden), dtype=torch.bfloat16)
        if f"{prefix}.k_norm.weight" not in state_dict:
            state_dict[f"{prefix}.k_norm.weight"] = torch.ones((cfg.head_dim,), dtype=torch.bfloat16)
    return state_dict


class Gemma4AssistantModel:
    def __init__(
        self,
        mesh_device,
        assistant_args,
        target_model,
        state_dict,
        ccl_manager,
        dtype=ttnn.bfloat16,
        tensor_cache_path=None,
        mesh_config=None,
        max_local_batch_size=1,
        bounded_sliding_kv_cache=False,
    ):
        self.mesh_device = mesh_device
        self.max_local_batch_size = max_local_batch_size
        self.args = assistant_args
        self.text_args = assistant_args.text_args
        self.target = target_model
        self.ccl_manager = ccl_manager
        self.mesh_config = mesh_config
        self.backbone_hidden_size = assistant_args.backbone_hidden_size
        self.hidden_size = self.text_args.hidden_size
        self.vocab_size = self.text_args.vocab_size
        self.layer_types = list(self.text_args.layer_types)

        if assistant_args.use_ordered_embeddings:
            raise NotImplementedError(
                "use_ordered_embeddings (centroid masked embedding) is not supported; "
                "31B/12B assistants set it False."
            )

        tp = mesh_config.tp if mesh_config else 1
        is_mesh = hasattr(mesh_device, "shape")
        replicate = ttnn.ReplicateTensorToMesh(mesh_device) if is_mesh else None

        # The drafter shares the target's per-layer-type RoPE caches (identical
        # head_dim / theta), so its Q is RoPE'd consistently with the cached K.
        self.rope_caches_2d = target_model.rope_caches_2d

        state_dict = _inject_zero_kv_weights(dict(state_dict), self.text_args)

        # Decoder layers (reuse the target's layer, MoE disabled, KV-shared).
        #
        # Bounded target KV: the drafter cross-attends into the TARGET's caches,
        # so when those sliding layers are a bounded ring the drafter's SDPA has
        # to wrap absolute positions the same way. Its attention configs pick up
        # cache_position_modulo from the same flag the target layers use (the
        # assistant's own sliding_window matches the target's -- 1024 for both
        # 12B and 31B -- so the ring size agrees). It still allocates NO KV of
        # its own: every layer runs is_kv_shared=True.
        self.layers = []
        for i in range(self.text_args.num_hidden_layers):
            layer = Gemma4DecoderLayer(
                mesh_device=mesh_device,
                hf_config=self.text_args,
                state_dict=state_dict,
                layer_idx=i,
                ccl_manager=ccl_manager,
                dtype=dtype,
                tensor_cache_path=f"{tensor_cache_path}/layer_{i}" if tensor_cache_path else None,
                mesh_config=mesh_config,
                max_seq_len=self.text_args.max_seq_len,
                max_local_batch_size=max_local_batch_size,
                bounded_sliding_kv_cache=bounded_sliding_kv_cache,
                # KV-shared layers: the 4-head decode path, no pair weights -- except under GEMMA4_KV_PAIR_SHARD,
                # where the target's global KV is split over each chip pair and only the pair view reads it
                sdpa_pair_split=kv_pair_shard_enabled(),
            )
            self.layers.append(layer)
        if kv_pair_shard_enabled():
            missing = [
                i
                for i, layer in enumerate(self.layers)
                if layer.self_attn.weights.is_global and layer.self_attn.weights.pair is None
            ]
            if missing:
                raise ValueError(
                    f"{KV_PAIR_SHARD_ENV}=1: the assistant's global layers {missing} have no pair view; their KV-shared "
                    "reads of the target's half-block caches would attend only this chip's half of the keys"
                )

        # Final norm (model.norm)
        self.norm = RMSNorm(
            mesh_device=mesh_device,
            hf_config=self.text_args,
            state_dict=substate(state_dict, "model.norm"),
            tensor_cache_path=f"{tensor_cache_path}/final_norm" if tensor_cache_path else None,
            mesh_config=mesh_config,
        )

        # pre_projection (2*backbone -> hidden) and post_projection (hidden ->
        # backbone) are small and kept replicated so hidden stays full-width
        # across TP (matching the layer norms / attention which expect full
        # hidden). lm_head (hidden -> vocab) is column-parallel on vocab and
        # all-gathered, mirroring the target.
        col_mapper = mesh_config.column_parallel(mesh_device) if tp > 1 else None

        def _linear(key, mapper, transpose=True, weight_dtype=None):
            w = state_dict.get(key)
            if w is None:
                return None
            wt = w.transpose(-2, -1) if transpose else w
            wt = wt.unsqueeze(0).unsqueeze(0)
            cache_key = key.replace(".", "_")
            if weight_dtype is not None and weight_dtype != dtype:
                cache_key += f"_{str(weight_dtype).split('.')[-1]}"  # its own cache entry: never the other dtype's
            return ttnn.as_tensor(
                wt,
                device=mesh_device,
                dtype=weight_dtype or dtype,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=mapper if mapper is not None else (replicate if is_mesh else None),
                cache_file_name=get_cache_file_name(tensor_cache_path, cache_key),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.pre_projection = _linear("pre_projection.weight", None)
        self.post_projection = _linear("post_projection.weight", None)
        # lm_head tied to the assistant's own embed_tokens when a separate
        # lm_head.weight isn't stored.
        lm_key = "lm_head.weight" if "lm_head.weight" in state_dict else "model.embed_tokens.weight"
        # The drafter's lm_head is the largest read of a draft step (the vocab projection, 500 MB per chip on the
        # 12B at TP4): GEMMA4_ASSISTANT_LM_HEAD_BFP8=1 keeps it in bfloat8_b (half the bytes; the drafts are
        # proposals the verify checks, so only the acceptance can move, which the parity test measures).
        lm_head_bfp8 = os.environ.get("GEMMA4_ASSISTANT_LM_HEAD_BFP8", "0") == "1"
        self.lm_head = _linear(lm_key, col_mapper, weight_dtype=ttnn.bfloat8_b if lm_head_bfp8 else None)
        if self.pre_projection is None or self.post_projection is None or self.lm_head is None:
            raise ValueError("Assistant checkpoint missing pre_projection / post_projection / lm_head weights")
        # GEMMA4_ASSISTANT_LM_HEAD_OUT_BLOCK_W (opt-in): fix out_block_w of the full-vocab lm_head, which otherwise runs
        # on ttnn's automatic config (decode_matmul.lm_head_out_block_w_config). Single chip only: at TP > 1 the head
        # is a vocab shard, a case this has not been measured on.
        self._lm_head_out_block_w = lm_head_out_block_w_from_env("GEMMA4_ASSISTANT_LM_HEAD_OUT_BLOCK_W")
        if self._lm_head_out_block_w is not None and tp > 1:
            raise ValueError(f"GEMMA4_ASSISTANT_LM_HEAD_OUT_BLOCK_W supports a single chip only (tp={tp})")
        self._lm_head_cfg = None
        # GEMMA4_ASSISTANT_LOGITS_L1=1 (opt-in): write the lm_head's logits (one tile row of the full vocab, 16 MiB in
        # bf16) to L1 instead of DRAM. It needs the explicit lm_head config: for an L1 output ttnn's automatic config
        # falls back to the plain multi-core matmul (no packer L1 accumulation), which changes the logits; the explicit
        # 1D config keeps the DRAM path's matmul and logits.
        self._logits_l1 = os.environ.get("GEMMA4_ASSISTANT_LOGITS_L1", "0") == "1"
        if self._logits_l1 and self._lm_head_out_block_w is None:
            raise ValueError("GEMMA4_ASSISTANT_LOGITS_L1=1 needs GEMMA4_ASSISTANT_LM_HEAD_OUT_BLOCK_W")

    def _lm_head_configs(self, x):
        """(program_config, compute_kernel_config) of the lm_head call: (None, None) = ttnn's automatic config."""
        if self._lm_head_out_block_w is None:
            return None, None
        if self._lm_head_cfg is None:
            self._lm_head_cfg = lm_head_out_block_w_config(
                self.mesh_device,
                k=int(self.lm_head.shape[-2]),
                n=int(self.lm_head.shape[-1]),
                out_block_w=self._lm_head_out_block_w,
                x_dtype=x.dtype,
                w_dtype=self.lm_head.dtype,
            )
        return self._lm_head_cfg

    def _raw_token_embed(self, token_tt):
        """Target token embedding of a single token id -> [1,1,1,backbone] TILE.

        Uses the *scaled* embedding (``embed_tokens`` = raw table * sqrt(hidden)).
        HF's ``embed_tokens`` is a ``Gemma4TextScaledWordEmbedding`` that applies
        the ``sqrt(hidden)`` normalizer inside its forward, so the drafter input
        ``cat(get_input_embeddings()(token), hidden)`` carries the *scaled*
        embedding. Feeding the unscaled table (~62x too small) starves the
        ``pre_projection`` token branch and collapses drafter acceptance
        (measured 0.19 unscaled -> 1.44 scaled, matching the HF reference).
        """
        emb = self.target.embed_tokens(token_tt)
        if len(emb.shape) == 3:
            emb = ttnn.unsqueeze_to_4D(emb)
        return ttnn.to_layout(emb, ttnn.TILE_LAYOUT)

    def prepare_rope(self, pos_uint32):
        """The RoPE rows of ``pos_uint32`` ([1, 32] uint32, one position per row) per layer type, gathered once
        for every ``step`` run at these positions: ``{layer_type: (cos, sin, scratch)}``.

        ``cos`` / ``sin`` are the ``[1, 1, 32, head_dim]`` TILE gathers the attention makes per layer otherwise
        (``decode_forward`` under ``rope_presliced``, the target model's own per-type hoist) and ``scratch`` the
        type's batch>1 RoPE workspace (``rope_prepared``: the transposed and head-repeated forms, built by the
        type's first layer and reused by the rest). Same values, fewer programs: a serving record drafts K tokens
        at one position per row, so one gather per type serves its K x 4 layer calls instead of two per layer per
        step. Freed by ``release_rope``.
        """
        prepared = {}
        for lt in self.layer_types:
            if lt in prepared:
                continue
            cos_2d, sin_2d = self.rope_caches_2d[lt]
            cos_pos = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_uint32, cos_2d, layout=ttnn.TILE_LAYOUT))
            sin_pos = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_uint32, sin_2d, layout=ttnn.TILE_LAYOUT))
            prepared[lt] = (cos_pos, sin_pos, {})
        return prepared

    @staticmethod
    def release_rope(prepared):
        """Free what ``prepare_rope`` gathered and what the steps built in its scratch (the target's order)."""
        for cos_pos, sin_pos, _scratch in prepared.values():
            cos_pos.deallocate(True)
            sin_pos.deallocate(True)
        for _cos, _sin, scratch in prepared.values():
            for pair in scratch.values():
                for t in pair:
                    t.deallocate(True)
            scratch.clear()

    def step(
        self,
        token_tt,
        target_hidden,
        shared_kv,
        page_tables,
        pos_uint32,
        pos_int32,
        return_logits=True,
        gather_logits=True,
        rope_prepared=None,
    ):
        """One drafter step.

        Args:
            token_tt: [1,1] uint32 last token id.
            target_hidden: [1,1,1,backbone] TILE — the recurrent hidden (target's
                last-token hidden on the first step, then this method's previous
                ``next_hidden``).
            shared_kv: {layer_type: [k_cache, v_cache]} target caches.
            page_tables: {layer_type: page_table} (or a single page_table reused
                for both types in the simple unbounded case).
            pos_uint32: [1,32] uint32 fixed position for RoPE lookup.
            pos_int32: [1] int32 fixed position for SDPA cur_pos.
            gather_logits: when False (TP > 1), return the chip's vocab slice ``[1, 1, rows, vocab / tp]``
                instead of the all-gathered logits (the serving records' sharded argmax).
            return_logits: when False, skip the lm_head + its TP all-gather and
                return ``(None, next_hidden)`` (used to isolate the lm_head/CCL
                cost in timing harnesses).
            rope_prepared: the RoPE rows of ``pos_uint32`` gathered once per
                layer type by ``prepare_rope`` (the serving records run K steps
                at one position per row); None gathers them per layer, as the
                attention does on its own.

        Returns:
            (logits [1,1,1,vocab], next_hidden [1,1,1,backbone]).
        """
        tok_embed = self._raw_token_embed(token_tt)
        inp = ttnn.concat([tok_embed, target_hidden], dim=-1)
        tok_embed.deallocate(True)

        h = ttnn.linear(inp, self.pre_projection)
        inp.deallocate(True)

        for i, layer in enumerate(self.layers):
            lt = self.layer_types[i]
            pt = page_tables[lt] if isinstance(page_tables, dict) else page_tables
            if rope_prepared is None:
                rope_kwargs = {"rope_mats": self.rope_caches_2d[lt]}
            else:
                cos_pos, sin_pos, scratch = rope_prepared[lt]
                rope_kwargs = {"rope_mats": (cos_pos, sin_pos), "rope_presliced": True, "rope_prepared": scratch}
            h = layer(
                h,
                position_idx=pos_uint32,
                page_table=pt,
                kv_cache=shared_kv[lt],
                is_decode=True,
                token_index=None,
                is_kv_shared=True,
                position_idx_cache=pos_int32,
                **rope_kwargs,
            )

        normed = self.norm.forward(h)
        h.deallocate(True)

        logits = None
        if return_logits:
            pc, ckc = self._lm_head_configs(normed)
            logits = ttnn.linear(
                normed,
                self.lm_head,
                program_config=pc,
                compute_kernel_config=ckc,
                memory_config=ttnn.L1_MEMORY_CONFIG if self._logits_l1 else None,
            )
            if gather_logits and self.mesh_config is not None and self.mesh_config.tp > 1:
                logits = ccl_allgather(logits, self.mesh_config, self.ccl_manager)

        next_hidden = ttnn.linear(normed, self.post_projection)
        normed.deallocate(True)
        return logits, next_hidden
