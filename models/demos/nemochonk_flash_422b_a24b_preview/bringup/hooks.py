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


def device_component(mesh, spec, layer, step):
    if step in _READS:
        from models.demos.nemochonk_flash_422b_a24b_preview.tt.norm import TtWideRead

        ck = _checkpoint(spec)
        which, logit, weight = _READS[step]
        p = _sublayer_prefix(ck.config, layer, which)
        mod = TtWideRead(mesh, ck[p + logit], ck[p + weight], ck.config["rms_norm_eps"])
        return _Boundary(mesh, mod, ck.config["num_residual_streams"])
    raise NotImplementedError(f"implement stage: no device module for {step} yet")


def device_model(mesh, spec, layers, lm_head=True):
    raise NotImplementedError("assemble stage: no device model yet")
