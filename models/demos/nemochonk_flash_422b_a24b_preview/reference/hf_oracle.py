# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Optional adapter for a trusted local checkpoint with the Transformers modeling module.

The native consolidated checkpoint does not ship this optional implementation.
Only use this adapter after reviewing the local Python modules.
The stock loader cannot hold the model: dequantized it is 845 GB. Built on the meta device, its parameters are taken
straight from the consolidated shards (its parameter names are the checkpoint's): float tensors in the requested
dtype, the MXFP4 routed experts as their uint8 bytes, which the modeling code dequantizes per expert when used. The
full model in bf16 is then about 250 GB.

``num_layers`` truncates the model to its first N decoder layers (hybrid_layer_pattern cut before decoder layer N).
The modeling code builds its decoder layers anew on every access of ``decoder_layers``; the loaded model caches them
once, so forward hooks registered on ``hf_layers(model)`` see the forward's own layers.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from .weights import Checkpoint

TRUNCATED_FIELDS = (
    "layer_types",
    "ffn_layer_types",
    "block_sublayer_indices",
    "indexer_types",
    "index_topk_pattern",
    "num_hidden_layers",
    "num_sublayers",
    "first_k_dense_replace",
)


def modeling_class(path: str):
    if not (Path(path) / "modeling_mistral_large5.py").is_file():
        raise FileNotFoundError("Missing local modeling_mistral_large5.py for optional parity check")
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module("modeling_mistral_large5.MistralLarge5ForCausalLM", path)


def config(path: str, num_layers: int | None):
    from transformers import AutoConfig

    if not num_layers:
        return AutoConfig.from_pretrained(path, trust_remote_code=True)
    raw = json.loads((Path(path) / "config.json").read_text())
    if num_layers >= raw["num_hidden_layers"]:
        return AutoConfig.from_pretrained(path, trust_remote_code=True)
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cut = raw["block_sublayer_indices"][num_layers][0]  # first sublayer of decoder layer N
    trunc = {k: v for k, v in raw.items() if k not in TRUNCATED_FIELDS}
    trunc["hybrid_layer_pattern"] = raw["hybrid_layer_pattern"][:cut]
    cfg_cls = get_class_from_dynamic_module("configuration_mistral_large5.MistralLarge5Config", path)
    cfg = cfg_cls.from_dict(trunc)
    assert cfg.num_hidden_layers == num_layers, (cfg.num_hidden_layers, num_layers)
    assert cfg.layer_types == raw["layer_types"][:num_layers]
    assert cfg.ffn_layer_types == raw["ffn_layer_types"][:num_layers]
    assert cfg.block_sublayer_indices == raw["block_sublayer_indices"][:num_layers]
    assert cfg.indexer_types == raw["indexer_types"][:num_layers]
    return cfg


def _cached(cls):
    class Cached(cls):
        @property
        def decoder_layers(self):
            if "_decoder_layers" not in self.__dict__:
                self.__dict__["_decoder_layers"] = cls.decoder_layers.fget(self)
            return self.__dict__["_decoder_layers"]

    Cached.__name__ = cls.__name__
    return Cached


def load(path: str, num_layers: int | None, dtype: torch.dtype):
    cls = _cached(modeling_class(path))
    cfg = config(path, num_layers)
    with torch.device("meta"):
        model = cls(cfg)
    ckpt = Checkpoint(path)
    for name, p in list(model.named_parameters()):
        t = ckpt[name]
        if p.dtype == torch.uint8 or not t.is_floating_point():
            pass
        elif name.endswith(("router_biases", "qscale_weight")):
            t = t.float()  # _keep_in_fp32_modules_strict
        else:
            t = t.to(dtype)
        if tuple(t.shape) != tuple(p.shape):
            raise ValueError(f"{name}: checkpoint {tuple(t.shape)} vs model {tuple(p.shape)}")
        mod_name, _, pname = name.rpartition(".")
        mod = model.get_submodule(mod_name)
        mod._parameters[pname] = nn.Parameter(t, requires_grad=False)
    leftover = [n for n, b in model.named_buffers() if b.is_meta]
    if leftover:
        raise RuntimeError(f"buffers left on meta: {leftover[:4]}")
    ckpt.close()
    return model.eval()


def decoder_layers(model) -> list:
    return model.decoder_layers
