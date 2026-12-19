# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The all-device NemoChonk-Flash prefill model on the [SP, TP] = [8, 4] mesh: the hidden state stays on the device
from the embedding to the final norm, every block through ``run_block`` on the reference's own block graph.

    embed       tokens (natural order, PAD_ID past the prompt) -> per chip [1, 1, blk, 3 x H/TP] bf16: the SP row's
                positions (tt/layout.py), the TP column's hidden slice of the embedding copied into the 3 streams;
                pad rows zero
    layer(i)    the block's steps on their device modules (tt/norm, gdp, indexer, dsa_attention, residual, mlp, router,
                latent, experts); ``end`` (the server's actual_end) keeps pad rows out of the GDP state and zeroes them
                in the DSA records
    final_norm  the wide-residual readout + RMSNorm -> the full row [1, 1, blk, H] (tt/norm.py)
    logits      the LM head on chosen rows: output.weight vocab-sharded over the 32 chips, fp32 out

The state is the served cache (tt/kv_cache.py, the prefill adapter's allocate_kv_cache; the model allocates a one-slot
one when it runs alone): the DSA layers' key / value (bfp8) and index_key (bf16) caches, ND-sharded [1, 1, 32, width]
ROUND_ROBIN_1D in DRAM, and the GDP layers' gdp_state (fp32) / conv_state (bf16) per slot with their bf16 snapshot
exports. Every write is in place, so the KV address table stays valid. A TtModelState is one slot's view.
"""

from __future__ import annotations

import time
import types

import torch

import ttnn

from ..reference._bringup_interface import Ctx, run_block
from . import layout
from .gdp import compute_config

PAD_ID = 0xFFFFFFFF  # the engine's pad token past actual_end

# The wide-residual read norms: step -> (sublayer, reader logit, norm weight) under the sublayer prefix ("attn": the
# attention sublayer, "ffn": the FFN sublayer of a dense layer, the attention sublayer otherwise;
# reference/model.py:_load_layer).
READS = {
    "attn_norm": ("attn", "attention_connection.reader.read_logit", "attention_norm.weight"),
    "ffn_norm": ("ffn", "ffn_connection.reader.read_logit", "ffn_norm.weight"),
    "shortcut_norm": ("attn", "shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm.weight"),
}

# The wide-residual writes: step -> (sublayer, connection).
WRITES = {
    "attn_residual": ("attn", "attention_connection"),
    "ffn_residual": ("ffn", "ffn_connection"),
}

GDP_NAMES = (
    "wq.weight",
    "wk.weight",
    "wv.weight",
    "wo_gate.weight",
    "w_decay.weight",
    "w_beta.weight",
    "q_conv1d.weight",
    "k_conv1d.weight",
    "v_conv1d.weight",
    "decay.A_log",
    "decay.dt_bias",
    "o_norm.weight",
    "wo.weight",
)
INDEXER_NAMES = (
    "q_input_norm.weight",
    "q_input_norm.bias",
    "wq_b.weight",
    "wk.weight",
    "k_norm.weight",
    "k_norm.bias",
    "weights_proj.weight",
)


def sublayer_prefix(cfg, layer: int, which: str) -> str:
    mi, fi = cfg["block_sublayer_indices"][layer]
    dense = cfg["ffn_layer_types"][layer] == "dense"
    return f"layers.{fi if which == 'ffn' and dense else mi}."


def is_gdp(cfg, layer: int) -> bool:
    return cfg["layer_types"][layer] == "linear_attention"


def build_module(mesh, ck, layer: int, step: str, chunk: int, max_seq: int, cache=None):
    """The device module of one block step of ``layer`` (weights from the checkpoint ``ck``). ``cache``: the layer's
    served cache (tt/kv_cache.py: {key, value, index_key} or the GDP slot states); None: the module allocates its own.
    """
    c = ck.config
    if step in WRITES:
        from .residual import TtWideWrite

        which, conn = WRITES[step]
        ft = c["ffn_layer_types"][layer]
        assert step != "ffn_residual" or ft in ("dense", "moe"), f"layer {layer}: no FFN"
        p = sublayer_prefix(c, layer, which) + conn + ".writer."
        return TtWideWrite(
            mesh, ck[p + "write_logit"], ck[p + "discount.retention_logit"], c["wide_residual_max_forget"]
        )
    if step in READS:
        from .norm import TtWideRead

        which, logit, weight = READS[step]
        p = sublayer_prefix(c, layer, which)
        return TtWideRead(mesh, ck[p + logit], ck[p + weight], c["rms_norm_eps"])
    if step in ("mlp", "shared_mlp"):
        from .mlp import TtDenseMlp

        # the MoE layer's shared clamped-ReLU^2 expert is the dense MLP's module on the shared weights
        if step == "mlp":
            assert c["ffn_layer_types"][layer] == "dense", f"layer {layer}: no dense mlp"
            p = sublayer_prefix(c, layer, "ffn") + "ffn.ffn."
        else:
            assert c["ffn_layer_types"][layer] == "moe", f"layer {layer}: no shared expert"
            p = sublayer_prefix(c, layer, "attn") + "shared_experts."
        return TtDenseMlp(mesh, ck[p + "w1.weight"], ck[p + "w2.weight"], c["activation_tanh_clamp_scale"])
    if step == "indexer":
        from .indexer import TtDsaIndexer

        assert not is_gdp(c, layer), f"layer {layer}: no DSA indexer"
        p = sublayer_prefix(c, layer, "attn") + "attention.indexer."
        return TtDsaIndexer(
            mesh, c, {n: ck[p + n] for n in INDEXER_NAMES}, chunk, max_seq, cache=cache and cache["index_key"]
        )
    if step == "attention":
        p = sublayer_prefix(c, layer, "attn") + "attention."
        if is_gdp(c, layer):
            from .gdp import TtGdpAttention

            return TtGdpAttention(mesh, c, {n: ck[p + n] for n in GDP_NAMES}, chunk, states=cache)
        from .dsa_attention import TtDsaAttention

        names = ("wq.weight", "wk.weight", "wv.weight", "wo.weight")
        kv = cache or {}
        return TtDsaAttention(
            mesh, c, {n: ck[p + n] for n in names}, chunk, max_seq, key=kv.get("key"), value=kv.get("value")
        )
    if step == "router":
        from .router import TtRouter

        assert c["ffn_layer_types"][layer] == "moe", f"layer {layer}: no MoE router"
        assert c["scoring_func"] == "sigmoid" and c["norm_topk_prob"], "only NORMALIZED_SIGMOID routing"
        p = sublayer_prefix(c, layer, "attn")
        return TtRouter(
            mesh,
            ck[p + "gate.weight"],
            ck[p + "router_biases"],
            c["num_experts_per_tok"],
            c["routed_scaling_factor"],
            c["router_bias_space"],
        )
    if step == "latent_down":
        from .latent import TtLatentDown

        assert c["ffn_layer_types"][layer] == "moe", f"layer {layer}: no latent MoE"
        return TtLatentDown(mesh, ck[sublayer_prefix(c, layer, "attn") + "routed_expert_down_proj.weight"])
    if step == "latent_up":
        from .latent import TtLatentUp

        assert c["ffn_layer_types"][layer] == "moe", f"layer {layer}: no latent MoE"
        p = sublayer_prefix(c, layer, "attn")
        return TtLatentUp(
            mesh, ck[p + "routed_expert_norm.weight"], ck[p + "routed_expert_up_proj.weight"], c["rms_norm_eps"]
        )
    if step == "experts":
        from .experts import TtRoutedExperts

        assert c["ffn_layer_types"][layer] == "moe", f"layer {layer}: no routed experts"
        return TtRoutedExperts(mesh, ck, sublayer_prefix(c, layer, "attn"))
    raise NotImplementedError(f"no device module for step {step!r}")


def block_graph(cfg, layer: int):
    """The reference's block graph of ``layer`` (reference/model.py:block_graph, which reads only the config)."""
    from ..reference.model import NemoChonkReference

    return NemoChonkReference.block_graph(types.SimpleNamespace(cfg=cfg, _graphs={}), layer)


class TtBlock:
    """One layer's steps on the device, run by ``run_block`` on the reference's graph. Each step is fn(ctx, *inputs);
    ctx.start / ctx.extra["end"] are the chunk's start and actual_end."""

    def __init__(self, mesh, ck, layer: int, chunk: int, max_seq: int, cache=None):
        self.layer = layer
        self.steps = block_graph(ck.config, layer)
        stateful = ("attention", "indexer")
        self.mods = {
            s.name: build_module(mesh, ck, layer, s.name, chunk, max_seq, cache if s.name in stateful else None)
            for s in self.steps
        }
        m = self.mods
        self.fns = {}
        for s in self.steps:
            mod = m[s.name]
            if s.name in READS or s.name in ("mlp", "shared_mlp", "latent_down", "latent_up", "router"):
                self.fns[s.name] = lambda ctx, x, mod=mod: mod(x)
            elif s.name in WRITES:
                self.fns[s.name] = lambda ctx, h, *u, mod=mod: mod(h, *u)
            elif s.name == "experts":
                self.fns[s.name] = lambda ctx, z, r, mod=mod: mod(z, *r)
            elif s.name == "indexer":
                self.fns[s.name] = lambda ctx, x, mod=mod: mod(x, ctx.start, ctx.extra["end"])
            elif s.name == "attention" and "indexer" in m:
                self.fns[s.name] = lambda ctx, x, top, mod=mod: mod(x, top, ctx.start, ctx.extra["end"])
            elif s.name == "attention":
                self.fns[s.name] = lambda ctx, x, mod=mod: mod(x, ctx.start, ctx.extra["end"])
            else:
                raise NotImplementedError(f"layer {layer}: no device step {s.name!r}")

    @property
    def gdp(self):
        return None if "indexer" in self.mods else self.mods["attention"]

    def set_slot(self, slot: int) -> None:
        """The cache slot the stateful steps read and write."""
        for name in ("attention", "indexer"):
            if name in self.mods:
                self.mods[name].slot = slot

    def __call__(self, ctx: Ctx, h: ttnn.Tensor) -> ttnn.Tensor:
        made = []
        out = run_block(self.steps, lambda n: self.fns[n], ctx, h, rec=lambda name, t: made.append((name, t)))
        for name, t in made:  # every boundary but the block's input and output
            if name in ("in", "out"):
                continue
            for x in t if isinstance(t, tuple) else (t,):
                ttnn.deallocate(x)
        return out


class TtModelState:
    """The served cache of one slot: the modules' DSA caches and GDP states (module docstring)."""

    def __init__(self, model, max_seq: int, slot: int = 0):
        self.model, self.max_seq, self.slot = model, max_seq, slot

    def _blk(self, layer: int):
        blk = self.model.blocks[layer]
        blk.set_slot(self.slot)
        return blk

    def formats(self) -> dict:
        out = {}
        for i in self.model.blocks:
            for name, t in self._caches(self._blk(i)).items():
                out[name] = t.dtype
        return out

    def _caches(self, blk) -> dict:
        if blk.gdp is not None:
            st = blk.gdp.state
            return {"gdp_state": st.gdp, "conv_state": st.conv}
        return {
            "key": blk.mods["attention"].key,
            "value": blk.mods["attention"].value,
            "index_key": blk.mods["indexer"].cache,
        }

    def cache(self, layer: int) -> dict:
        """{name: the device tensor} of ``layer``'s state."""
        return self._caches(self._blk(layer))

    def to_torch(self, layer: int, length: int) -> dict:
        """The reference's names and layouts: key / value / index_key rows [0, length); gdp_state [40, 64, 128] and
        conv_state [28160, 3] as they stand."""
        blk = self._blk(layer)
        if blk.gdp is not None:
            return blk.gdp.state.to_torch()
        att = blk.mods["attention"]
        return {
            "key": att.cache_to_torch("key", length),
            "value": att.cache_to_torch("value", length),
            "index_key": blk.mods["indexer"].index_key_to_torch(length),
        }

    def load_prefix(self, layer: int, tensors: dict, length: int) -> None:
        """A golden state as of position ``length`` (the next chunk's start)."""
        blk = self._blk(layer)
        if blk.gdp is not None:
            blk.gdp.load_state(tensors, length)
            return
        blk.mods["indexer"].load_state(tensors, length)
        blk.mods["attention"].load_state(tensors, length)

    def free(self) -> None:
        pass  # the buffers are the served cache's (reset by the next new_state)


class TtNemoChonkModel:
    def __init__(self, mesh, ck, layers, chunk: int, max_seq: int, lm_head: bool = True, caches=None):
        """``caches``: the served cache (tt/kv_cache.py:allocate, the prefill adapter's); None allocates one slot."""
        t0 = time.time()
        c = ck.config
        self.mesh, self.chunk, self.max_seq = mesh, chunk, max_seq
        self.sp, self.tp = tuple(mesh.shape)
        self.blk = chunk // self.sp
        self.H, self.S = c["hidden_size"], c["num_residual_streams"]
        self.V = c["vocab_size"]
        self.layers = list(layers)
        dram = ttnn.DRAM_MEMORY_CONFIG
        shape = tuple(mesh.shape)

        # embedding: the TP column's hidden slice of every row, ROW_MAJOR bf16 (ttnn.embedding's table)
        emb = ck["tok_embeddings.weight"]
        assert emb.shape == (self.V, self.H)
        self.emb = ttnn.from_torch(
            emb.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=dram,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(None, 1)),
        )
        del emb
        from .norm import TtWideRead
        from .positions import RowOffsets

        self.offsets = RowOffsets(mesh, chunk)
        self.readout = TtWideRead(mesh, ck["wide_residual_readout.read_logit"], ck["norm.weight"], c["rms_norm_eps"])
        if caches is None:
            from .kv_cache import allocate

            caches = allocate(mesh, c, self.layers, chunk, max_seq, slots=1)
        self.caches = caches

        def layer_cache(i):
            return caches.dsa[i] if i in caches.dsa else caches.gdp[i]

        self.blocks = {i: TtBlock(mesh, ck, i, chunk, max_seq, layer_cache(i)) for i in self.layers}
        self.head = None
        if lm_head:
            w = ck["output.weight"]  # [V, H]
            per = self.V // self.sp
            t = w.t().reshape(self.H, self.sp, per).permute(1, 0, 2).unsqueeze(1).contiguous()  # [sp, 1, H, V / sp]
            self.head = ttnn.from_torch(
                t,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=dram,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(0, 3)),
            )  # chip (r, c): vocab [r V/sp + c V/(sp tp), ...)
            del w, t
            self.head_cfg = compute_config(mesh, "HiFi4", True)
        self.load_seconds = time.time() - t0

    # ---------------------------------------------------------------- serving entry points
    def new_state(self, max_seq: int, slot: int = 0) -> TtModelState:
        """A new sequence on ``slot``: its GDP states zero; the DSA caches (every slot) zero."""
        assert max_seq <= self.max_seq and max_seq % self.chunk == 0, (max_seq, self.max_seq, self.chunk)
        for blk in self.blocks.values():
            blk.set_slot(slot)
            if blk.gdp is not None:
                blk.gdp.reset()
            else:
                blk.mods["indexer"].reset()
                blk.mods["attention"].reset()
        return TtModelState(self, max_seq, slot)

    def embed(self, tokens, start: int = 0) -> ttnn.Tensor:
        """One chunk of tokens (natural order, PAD_ID past the prompt) at absolute ``start`` -> the residual."""
        t = torch.as_tensor(tokens).to(torch.int64).reshape(-1)
        assert t.numel() == self.chunk, f"{t.numel()} tokens, the chunk is {self.chunk}"
        real = t < self.V
        n = int(real.sum())
        assert bool(real[:n].all()), "pad tokens only past the prompt"
        ids = torch.where(real, t, torch.zeros_like(t))[layout.sp_order(start, self.chunk, self.sp)]
        dev = ttnn.from_torch(
            ids.to(torch.int32).reshape(self.sp, self.blk),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, None)),
        )
        return self._embed(dev, start, n)

    def embed_device(self, ids: ttnn.Tensor, start: int, n: int) -> ttnn.Tensor:
        """The engine's chunk input (per chip [1, 1, blk] uint32 ROW_MAJOR, the SP row's positions, PAD_ID past the
        prompt) with n real tokens at absolute ``start`` -> the residual; ``ids`` is not freed."""
        dram = ttnn.DRAM_MEMORY_CONFIG
        t = ttnn.to_layout(ttnn.reshape(ids, (1, self.blk)), ttnn.TILE_LAYOUT, memory_config=dram)
        # PAD_ID is past the vocab: fold it into range (the row is zeroed as pad by _embed)
        if self.V & (self.V - 1) == 0:
            m = ttnn.bitwise_and(t, self.V - 1, memory_config=dram)
        else:
            m = ttnn.minimum(t, self.V - 1, memory_config=dram)
        ttnn.deallocate(t)
        rm = ttnn.to_layout(m, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(m)
        return self._embed(rm, start, n)

    def _embed(self, ids: ttnn.Tensor, start: int, n: int) -> ttnn.Tensor:
        """ids per chip [1, blk] uint32 (no pad ids) -> [1, 1, blk, S x H/TP] bf16, rows past n zero."""
        dram = ttnn.DRAM_MEMORY_CONFIG
        e = ttnn.embedding(ids, self.emb, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        ttnn.deallocate(ids)
        e = ttnn.reshape(e, (1, 1, self.blk, self.H // self.tp))
        valid = self.offsets.valid(start, n, ttnn.bfloat16)
        if valid is not None:
            em = ttnn.multiply(e, valid, memory_config=dram)
            ttnn.deallocate(e)
            ttnn.deallocate(valid)
            e = em
        out = ttnn.concat([e] * self.S, dim=3, memory_config=dram)
        ttnn.deallocate(e)
        return out

    def layer(self, i: int, h: ttnn.Tensor, start: int, state: TtModelState, end: int | None = None) -> ttnn.Tensor:
        end = start + self.chunk if end is None else end
        assert start < end <= start + self.chunk and end <= state.max_seq, (start, end, state.max_seq)
        ctx = Ctx(i, start, self.chunk, state=state, extra={"end": end})
        blk = self.blocks[i]
        blk.set_slot(state.slot)
        return blk(ctx, h)

    def final_norm(self, h: ttnn.Tensor) -> ttnn.Tensor:
        return self.readout(h)

    def logits(self, hidden: ttnn.Tensor, rows) -> torch.Tensor:
        """fp32 logits [len(rows), V] of the final hidden's chunk rows ``rows``."""
        assert self.head is not None, "built with lm_head=False"
        x = self.to_host(hidden)[torch.as_tensor(rows).long()]
        n = x.shape[0]
        npad = -(-n // 32) * 32
        xp = torch.zeros(1, 1, npad, self.H)
        xp[0, 0, :n] = x
        xd = ttnn.from_torch(
            xp.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        lg = ttnn.linear(
            xd,
            self.head,
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.head_cfg,
        )
        ttnn.deallocate(xd)
        out = ttnn.to_torch(
            lg, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, 3))
        )
        ttnn.deallocate(lg)
        return out[:, 0, :n].permute(1, 0, 2).reshape(n, self.V).float()

    # ---------------------------------------------------------------- harness boundary
    def from_host(self, h: torch.Tensor, start: int = 0) -> ttnn.Tensor:
        return layout.residual_to_device(self.mesh, h, start, self.S)

    def to_host(self, t: ttnn.Tensor, start: int = 0) -> torch.Tensor:
        """The residual -> reference [T * S, H]; a full row (final_norm) -> [T, H]."""
        if t.shape[-1] == self.H:
            return layout.full_row_to_host(self.mesh, t, start)
        return layout.residual_to_host(self.mesh, t, start, self.S)

    def free(self, t: ttnn.Tensor) -> None:
        ttnn.deallocate(t)

    def sync(self) -> None:
        ttnn.synchronize_device(self.mesh)
