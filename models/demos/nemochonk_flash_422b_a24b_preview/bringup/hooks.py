# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Bring-up hooks for nemochonk_flash_422b_a24b_preview: the framework reaches the model only through these functions.

Device side (implement stages): device_component, device_model, and optionally device_params. The CPU side
(reference, tokenizer, hf_model, hf_layers) is in reference_hooks.py, the reference stage's.
The block-graph contract is in reference/_bringup_interface.py (vendored, do not edit). This package never imports
the framework (bringup_fw); the framework's lint fails it if it does.
"""

# The wide-residual read norms: step -> (reader logit, norm weight) under the sublayer prefix ("attn": the attention
# sublayer, "ffn": the FFN sublayer of a dense layer, the attention sublayer otherwise; reference/model.py:_load_layer).
_READS = {
    "attn_norm": ("attn", "attention_connection.reader.read_logit", "attention_norm.weight"),
    "ffn_norm": ("ffn", "ffn_connection.reader.read_logit", "ffn_norm.weight"),
    "shortcut_norm": ("attn", "shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm.weight"),
}

# The wide-residual writes: step -> (sublayer, connection); the dense FFN's (h_mid, mlp_out) only.
_WRITES = {
    "attn_residual": ("attn", "attention_connection"),
    "ffn_residual": ("ffn", "ffn_connection"),
}


def _checkpoint(spec):
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import Checkpoint

    return Checkpoint(str(spec.get("paths.hf")))


def _sublayer_prefix(cfg, layer: int, which: str) -> str:
    mi, fi = cfg["block_sublayer_indices"][layer]
    dense = cfg["ffn_layer_types"][layer] == "dense"
    return f"layers.{fi if which == 'ffn' and dense else mi}."


class _Boundary:
    """fn(dctx, h) for the harness: reference [T * S, H] -> device residual -> module -> [T, H] in chunk order."""

    def __init__(self, mesh, module, streams: int):
        self.mesh, self.module, self.streams = mesh, module, streams

    def __call__(self, dctx, h):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import layout

        x = layout.residual_to_device(self.mesh, h, dctx.start, self.streams)
        out = self.module(x)
        return layout.full_row_to_host(self.mesh, out, dctx.start)


class _WriteBoundary:
    """fn(dctx, h, u) for a residual write: reference [T * S, H] and [T, H] -> device -> module -> [T * S, H]."""

    def __init__(self, mesh, module, streams: int):
        self.mesh, self.module, self.streams = mesh, module, streams

    def __call__(self, dctx, h, u):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import layout

        hd = layout.residual_to_device(self.mesh, h, dctx.start, self.streams)
        ud = layout.col_split_to_device(self.mesh, u, dctx.start)
        out = self.module(hd, ud)
        ttnn_free(hd)
        ttnn_free(ud)
        host = layout.residual_to_host(self.mesh, out, dctx.start, self.streams)
        ttnn_free(out)
        return host


class _MoeWriteBoundary:
    """fn(dctx, h, r, s) for an MoE layer's ffn_residual: reference [T * S, H], routed_out and shared_out [T, H] ->
    device (the two column split) -> module -> [T * S, H]."""

    def __init__(self, mesh, module, streams: int):
        self.mesh, self.module, self.streams = mesh, module, streams

    def __call__(self, dctx, h, r, s):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import layout

        hd = layout.residual_to_device(self.mesh, h, dctx.start, self.streams)
        rd = layout.col_split_to_device(self.mesh, r, dctx.start)
        sd = layout.col_split_to_device(self.mesh, s, dctx.start)
        out = self.module(hd, rd, sd)
        for t in (hd, rd, sd):
            ttnn_free(t)
        host = layout.residual_to_host(self.mesh, out, dctx.start, self.streams)
        ttnn_free(out)
        return host


class _RowBoundary:
    """fn(dctx, x) for a stateless step on a norm output: the reference [T, H] full row -> device -> module -> its
    column-split [T, H] output in chunk order."""

    def __init__(self, mesh, module):
        self.mesh, self.module = mesh, module

    def __call__(self, dctx, x):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import layout

        xd = layout.full_row_to_device(self.mesh, x, dctx.start)
        out = self.module(xd)
        ttnn_free(xd)
        host = layout.col_split_to_host(self.mesh, out, dctx.start)
        ttnn_free(out)
        return host


class _FullRowBoundary:
    """fn(dctx, x) for a stateless step whose output is a full row: the reference [T, H] full row -> device ->
    module -> its [T, W] output (identical on the TP chips of an SP row) in chunk order."""

    def __init__(self, mesh, module):
        self.mesh, self.module = mesh, module

    def __call__(self, dctx, x):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import layout

        xd = layout.full_row_to_device(self.mesh, x, dctx.start)
        out = self.module(xd)
        ttnn_free(xd)
        host = layout.full_row_to_host(self.mesh, out, dctx.start)
        ttnn_free(out)
        return host


class _StatefulBoundary:
    """fn(dctx, x) for a stateful step: the reference [T, H] full row -> device; the state as of dctx's prefix (the
    zero state at start 0) -> device; the module; its [T, H] output in chunk order. The state after the chunk stays
    on the module (module.state)."""

    def __init__(self, mesh, module):
        self.mesh, self.module = mesh, module

    def __call__(self, dctx, x):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import layout

        xd = layout.full_row_to_device(self.mesh, x, dctx.start)
        if dctx.start == 0:
            self.module.reset()
        else:
            self.module.load_state(dctx.extra["state_prefix"])
        out = self.module(xd, dctx.start)
        ttnn_free(xd)
        host = layout.col_split_to_host(self.mesh, out, dctx.start)
        ttnn_free(out)
        return host


class _IndexerBoundary:
    """fn(dctx, x) for the DSA indexer: the reference [T, H] attn_norm full row -> device; the index_key cache as of
    dctx's prefix (zeros at start 0); the module; its per-chip top-k rows -> [T, topk] int32 in chunk order (-1 pads).
    The cache after the chunk stays on the module (module.cache)."""

    def __init__(self, mesh, module):
        self.mesh, self.module = mesh, module

    def __call__(self, dctx, x):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import indexer, layout

        xd = layout.full_row_to_device(self.mesh, x, dctx.start)
        if dctx.start == 0:
            self.module.reset()
        else:
            self.module.load_state(dctx.extra["state_prefix"], dctx.start)
        out = self.module(xd, dctx.start)
        ttnn_free(xd)
        host = indexer.topk_to_host(self.mesh, out, dctx.start)
        ttnn_free(out)
        return host


class _SparseAttnBoundary:
    """fn(dctx, x, top) for the DSA sparse MQA: the reference [T, H] attn_norm full row and [T, topk] top-k (chunk
    order, -1 pads) -> device (per chip the SP row's rows / the chip's 160 top-k rows); the key / value caches as of
    dctx's prefix (zeros at start 0); the module; its column-split [T, H] output in chunk order. The caches after the
    chunk stay on the module (module.key / module.value)."""

    def __init__(self, mesh, module):
        self.mesh, self.module = mesh, module

    def __call__(self, dctx, x, top):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import dsa_attention, layout

        xd = layout.full_row_to_device(self.mesh, x, dctx.start)
        td = dsa_attention.topk_to_device(self.mesh, top, dctx.start)
        if dctx.start == 0:
            self.module.reset()
        else:
            self.module.load_state(dctx.extra["state_prefix"], dctx.start)
        out = self.module(xd, td, dctx.start)
        ttnn_free(xd)
        ttnn_free(td)
        host = layout.col_split_to_host(self.mesh, out, dctx.start)
        ttnn_free(out)
        return host


class _RouterBoundary:
    """fn(dctx, sc) for the MoE router: the reference [T, H] shortcut_norm full row -> device; the module's per-chip
    ids / weights [blk, k] -> the reference's dense routing weights [T, E] fp32 in chunk order."""

    def __init__(self, mesh, module, experts: int):
        self.mesh, self.module, self.experts = mesh, module, experts

    def __call__(self, dctx, x):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import layout, router

        xd = layout.full_row_to_device(self.mesh, x, dctx.start)
        ids, wt = self.module(xd)
        ttnn_free(xd)
        host = router.router_to_host(self.mesh, ids, wt, dctx.start, self.experts)
        ttnn_free(ids)
        ttnn_free(wt)
        return host


class _ExpertsBoundary:
    """fn(dctx, z, r) for the routed experts: the reference [T, L] latent full row and [T, E] dense routing weights ->
    device (z per SP row replicated over TP; r as the router's per-chip ids / weights [blk, k]); the module; its
    [T, L] fp32 full latent row in chunk order."""

    def __init__(self, mesh, module, top_k: int):
        self.mesh, self.module, self.top_k = mesh, module, top_k

    def __call__(self, dctx, z, r):
        from models.demos.nemochonk_flash_422b_a24b_preview.tt import experts, layout

        zd = layout.full_row_to_device(self.mesh, z, dctx.start)
        ids, wt = experts.routing_to_device(self.mesh, r, dctx.start, self.top_k)
        out = self.module(zd, ids, wt)
        for t in (zd, ids, wt):
            ttnn_free(t)
        host = layout.full_row_to_host(self.mesh, out, dctx.start)
        ttnn_free(out)
        return host


def ttnn_free(t) -> None:
    import ttnn

    ttnn.deallocate(t)


def device_component(mesh, spec, layer, step):
    if step in _WRITES:
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.residual import TtWideWrite

        ck = _checkpoint(spec)
        which, conn = _WRITES[step]
        moe = step == "ffn_residual" and ck.config["ffn_layer_types"][layer] == "moe"
        assert step != "ffn_residual" or moe or ck.config["ffn_layer_types"][layer] == "dense", f"layer {layer}: no FFN"
        p = _sublayer_prefix(ck.config, layer, which) + conn + ".writer."
        mod = TtWideWrite(
            mesh, ck[p + "write_logit"], ck[p + "discount.retention_logit"], ck.config["wide_residual_max_forget"]
        )
        if moe:
            return _MoeWriteBoundary(mesh, mod, ck.config["num_residual_streams"])
        return _WriteBoundary(mesh, mod, ck.config["num_residual_streams"])
    if step in _READS:
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.norm import TtWideRead

        ck = _checkpoint(spec)
        which, logit, weight = _READS[step]
        p = _sublayer_prefix(ck.config, layer, which)
        mod = TtWideRead(mesh, ck[p + logit], ck[p + weight], ck.config["rms_norm_eps"])
        return _Boundary(mesh, mod, ck.config["num_residual_streams"])
    if step == "mlp":
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.mlp import TtDenseMlp

        ck = _checkpoint(spec)
        assert ck.config["ffn_layer_types"][layer] == "dense", f"layer {layer}: no dense mlp"
        p = _sublayer_prefix(ck.config, layer, "ffn") + "ffn.ffn."
        mod = TtDenseMlp(mesh, ck[p + "w1.weight"], ck[p + "w2.weight"], ck.config["activation_tanh_clamp_scale"])
        return _RowBoundary(mesh, mod)
    if step == "shared_mlp":
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.mlp import TtDenseMlp

        # the MoE layer's shared clamped-ReLU^2 expert: the dense MLP's module on the shared weights (7168 / 4 per column)
        ck = _checkpoint(spec)
        assert ck.config["ffn_layer_types"][layer] == "moe", f"layer {layer}: no shared expert"
        p = _sublayer_prefix(ck.config, layer, "attn") + "shared_experts."
        mod = TtDenseMlp(mesh, ck[p + "w1.weight"], ck[p + "w2.weight"], ck.config["activation_tanh_clamp_scale"])
        return _RowBoundary(mesh, mod)
    if step == "indexer":
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.indexer import TtDsaIndexer

        ck = _checkpoint(spec)
        assert ck.config["layer_types"][layer] != "linear_attention", f"layer {layer}: no DSA indexer"
        p = _sublayer_prefix(ck.config, layer, "attn") + "attention.indexer."
        names = (
            "q_input_norm.weight",
            "q_input_norm.bias",
            "wq_b.weight",
            "wk.weight",
            "k_norm.weight",
            "k_norm.bias",
            "weights_proj.weight",
        )
        mod = TtDsaIndexer(
            mesh,
            ck.config,
            {n: ck[p + n] for n in names},
            int(spec.get("target.chunk")),
            int(spec.get("target.seq")),
        )
        return _IndexerBoundary(mesh, mod)
    if step == "attention":
        ck = _checkpoint(spec)
        if ck.config["layer_types"][layer] == "linear_attention":
            from models.demos.nemochonk_flash_422b_a24b_preview.tt.gdp import TtGdpAttention

            p = _sublayer_prefix(ck.config, layer, "attn") + "attention."
            names = (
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
            mod = TtGdpAttention(mesh, ck.config, {n: ck[p + n] for n in names}, int(spec.get("target.chunk")))
            return _StatefulBoundary(mesh, mod)
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.dsa_attention import TtDsaAttention

        p = _sublayer_prefix(ck.config, layer, "attn") + "attention."
        names = ("wq.weight", "wk.weight", "wv.weight", "wo.weight")
        mod = TtDsaAttention(
            mesh,
            ck.config,
            {n: ck[p + n] for n in names},
            int(spec.get("target.chunk")),
            int(spec.get("target.seq")),
        )
        return _SparseAttnBoundary(mesh, mod)
    if step == "router":
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.router import TtRouter

        ck = _checkpoint(spec)
        c = ck.config
        assert c["ffn_layer_types"][layer] == "moe", f"layer {layer}: no MoE router"
        assert c["scoring_func"] == "sigmoid" and c["norm_topk_prob"], "only NORMALIZED_SIGMOID routing"
        p = _sublayer_prefix(c, layer, "attn")
        mod = TtRouter(
            mesh,
            ck[p + "gate.weight"],
            ck[p + "router_biases"],
            c["num_experts_per_tok"],
            c["routed_scaling_factor"],
            c["router_bias_space"],
        )
        return _RouterBoundary(mesh, mod, c["n_routed_experts"])
    if step == "latent_down":
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.latent import TtLatentDown

        ck = _checkpoint(spec)
        assert ck.config["ffn_layer_types"][layer] == "moe", f"layer {layer}: no latent MoE"
        p = _sublayer_prefix(ck.config, layer, "attn")
        mod = TtLatentDown(mesh, ck[p + "routed_expert_down_proj.weight"])
        return _FullRowBoundary(mesh, mod)
    if step == "latent_up":
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.latent import TtLatentUp

        ck = _checkpoint(spec)
        assert ck.config["ffn_layer_types"][layer] == "moe", f"layer {layer}: no latent MoE"
        p = _sublayer_prefix(ck.config, layer, "attn")
        mod = TtLatentUp(
            mesh, ck[p + "routed_expert_norm.weight"], ck[p + "routed_expert_up_proj.weight"], ck.config["rms_norm_eps"]
        )
        return _RowBoundary(mesh, mod)
    if step == "experts":
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.experts import TtRoutedExperts

        ck = _checkpoint(spec)
        assert ck.config["ffn_layer_types"][layer] == "moe", f"layer {layer}: no routed experts"
        mod = TtRoutedExperts(mesh, ck, _sublayer_prefix(ck.config, layer, "attn"))
        return _ExpertsBoundary(mesh, mod, ck.config["num_experts_per_tok"])
    raise NotImplementedError(f"implement stage: no device module for {step} yet")


def device_model(mesh, spec, layers, lm_head=True):
    raise NotImplementedError("assemble stage: no device model yet")
