# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA (Low-Rank Adaptation) utilities for Qwen3 fine-tuning.

PEFT-style mixin pattern (mirrors HuggingFace PEFT BaseTunerLayer):

  inject_adapter_in_model(model, lora_config)

traverses the module tree and replaces every attribute whose name appears
in lora_config["targets"] with an appropriate LoRA wrapper:

  LinearLayer            → LoRALinearProjection       (single-device)
  ColumnParallelLinear   → LoRAColumnParallelLinear    (tensor-parallel)
  RowParallelLinear      → LoRARowParallelLinear       (tensor-parallel)

Each wrapper stores the original layer as ``self.base_layer`` and
computes:  out = base_layer(x) + lora_B(lora_A(x)) * scaling

Call AFTER loading pretrained weights:
  load_weights_from_hf(model, state_dict, config)
  inject_adapter_in_model(model, lora_config)

All LoRA weights are always explicitly initialized regardless of the
global empty_init context, because they have no corresponding pretrained
weights to load.
"""

import math
import warnings

import torch
import ttml
from ttml.modules import AbstractModuleBase, Parameter
from ttml.modules.lora import lora_b_layout

from ttml.models.qwen3.weights import torch_to_ttml
from .tensor_utils import (
    get_tp_size,
    tp_axis_name,
    make_dist_replicated_weight,
    make_dist_replicated_zeros,
    make_dist_sharded_weight,
    make_dist_sharded_zeros,
)

# Canonical LoRA target attribute names, as they appear on the (fused-KV) Qwen3
# attention/MLP modules. K and V share a single fused ``kv_proj`` projection, so
# the injectable attribute is ``kv_proj`` (there are no ``k_proj``/``v_proj``
# submodules anymore -- see model_qwen3_distributed.py / ttml.models.qwen3.attention).
LORA_TARGETS_ALL = [
    "q_proj",
    "kv_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Deprecated back-compat aliases: users / scripts may still pass the pre-fusion
# ``k_proj`` / ``v_proj`` names. Both map to the single fused ``kv_proj`` so
# "train K and V" keeps working. ``normalize_lora_targets`` applies this mapping,
# de-dupes, and emits a DeprecationWarning.
_LORA_TARGET_ALIASES = {
    "k_proj": "kv_proj",
    "v_proj": "kv_proj",
}

# Removal date advertised in the DeprecationWarning, matching the tt-metal
# convention of giving deprecated arguments an explicit removal deadline.
_LORA_TARGET_ALIAS_REMOVAL_DATE = "2027-01-29"

# Names accepted on the CLI: canonical targets plus the deprecated aliases.
LORA_TARGETS_ACCEPTED = LORA_TARGETS_ALL + list(_LORA_TARGET_ALIASES)


def normalize_lora_targets(targets):
    """Map any ``k_proj``/``v_proj`` aliases to the fused ``kv_proj`` and de-dupe.

    Order is preserved (first occurrence wins) so error messages / logs stay
    stable. Unknown names are passed through unchanged for the caller to validate.
    Aliases still resolve, but emit a ``DeprecationWarning``.
    """
    out = []
    deprecated = []
    for t in targets:
        canon = _LORA_TARGET_ALIASES.get(t, t)
        if canon != t and t not in deprecated:
            deprecated.append(t)
        if canon not in out:
            out.append(canon)
    if deprecated:
        warnings.warn(
            f"LoRA target(s) {', '.join(deprecated)} are deprecated: Qwen3 attention fuses K and V "
            f"into a single projection, so pass 'kv_proj' instead. "
            f"Removal by {_LORA_TARGET_ALIAS_REMOVAL_DATE}.",
            DeprecationWarning,
            stacklevel=2,
        )
    return out


# =====================================================================
# PEFT-style LoRA wrapper modules
# =====================================================================


class LoRALinearProjection(AbstractModuleBase):
    """LoRA wrapper for single-device LinearLayer.

    Forward: base_layer(x) + lora_B(lora_A(x)) * scaling
    Dimensions inferred from base_layer.weight shape (1, 1, out, in).
    """

    def __init__(self, base_layer, rank: int, alpha: float):
        super().__init__()
        self.base_layer = base_layer
        w_shape = base_layer.weight.tensor.shape()
        in_features = w_shape[-1]
        out_features = w_shape[-2]
        self.scaling = alpha / rank
        self.lora_A = Parameter(torch_to_ttml(torch.randn(1, 1, rank, in_features) * (1.0 / math.sqrt(rank))))
        self.lora_B = Parameter(torch_to_ttml(torch.zeros(1, 1, out_features, rank)))
        self.lora_B.checkpoint_layout = lora_b_layout(base_layer.weight)

    def forward(self, x):
        base_out = self.base_layer(x)
        h = ttml.ops.linear.linear(x, self.lora_A.tensor, None)
        lora_out = ttml.ops.linear.linear(h, self.lora_B.tensor, None)
        if self.scaling != 1.0:
            lora_out = lora_out * self.scaling
        return ttml.ops.binary.add(base_out, lora_out)


class LoRAColumnParallelLinear(AbstractModuleBase):
    """LoRA wrapper for ColumnParallelLinear (tensor-parallel).

    lora_A: replicated  (1, 1, rank, in_features)
    lora_B: column-sharded on dim 2  (1, 1, out_features/tp, rank) per device

    A single broadcast is performed for both the base and LoRA paths.
    Dimensions inferred from base_layer.weight per-device shape.
    """

    def __init__(self, base_layer, rank: int, alpha: float):
        super().__init__()
        self.base_layer = base_layer
        self.shard_dim = base_layer.shard_dim
        w_shape = base_layer.weight.tensor.shape()
        in_features = w_shape[-1]
        out_features = w_shape[-2] * get_tp_size(self.shard_dim)
        self.scaling = alpha / rank
        self.lora_A = Parameter(make_dist_replicated_weight((1, 1, rank, in_features), std=1.0 / math.sqrt(rank)))
        self.lora_B = Parameter(make_dist_sharded_zeros((1, 1, out_features, rank), 2, self.shard_dim))
        # On a fused base layer (kv_proj) lora_B's rows follow the same per-shard order as the base output's.
        self.lora_B.checkpoint_layout = lora_b_layout(base_layer.weight)
        if get_tp_size(self.shard_dim) > 1:
            # Its output feeds only this device's rows of lora_B, so its gradient is a partial sum across tp.
            ttml.parallel.mark_partial(self.lora_A, tp_axis_name(self.shard_dim))

    def forward(self, x):
        x_b = ttml.ops.distributed.broadcast(x, self.shard_dim)
        bias_t = self.base_layer.col_bias.tensor if self.base_layer.col_bias is not None else None
        base_out = ttml.ops.linear.linear(x_b, self.base_layer.weight.tensor, bias_t)
        h = ttml.ops.linear.linear(x_b, self.lora_A.tensor, None)
        lora_out = ttml.ops.linear.linear(h, self.lora_B.tensor, None)
        if self.scaling != 1.0:
            lora_out = lora_out * self.scaling
        return ttml.ops.binary.add(base_out, lora_out)


class LoRARowParallelLinear(AbstractModuleBase):
    """LoRA wrapper for RowParallelLinear (tensor-parallel, input_is_parallel=True).

    lora_A: row-sharded on dim 3  (1, 1, rank, in_features/tp) per device
    lora_B: replicated  (1, 1, out_features, rank)

    Input is already scattered. Partial lora_A products are all-reduced before lora_B.
    Dimensions inferred from base_layer.weight per-device shape.
    """

    def __init__(self, base_layer, rank: int, alpha: float):
        super().__init__()
        self.base_layer = base_layer
        self.shard_dim = base_layer.shard_dim
        w_shape = base_layer.weight.tensor.shape()
        out_features = w_shape[-2]
        in_features = w_shape[-1] * get_tp_size(self.shard_dim)
        self.scaling = alpha / rank
        self.lora_A = Parameter(
            make_dist_sharded_weight((1, 1, rank, in_features), 3, self.shard_dim, std=1.0 / math.sqrt(rank))
        )
        self.lora_B = Parameter(make_dist_replicated_zeros((1, 1, out_features, rank)))
        self.lora_B.checkpoint_layout = lora_b_layout(base_layer.weight)

    def forward(self, x):
        base_out = self.base_layer(x)
        h = ttml.ops.linear.linear(x, self.lora_A.tensor, None)
        h = ttml.ops.distributed.all_reduce(h, True, self.shard_dim)
        lora_out = ttml.ops.linear.linear(h, self.lora_B.tensor, None)
        if self.scaling != 1.0:
            lora_out = lora_out * self.scaling
        return ttml.ops.binary.add(base_out, lora_out)


# =====================================================================
# PEFT-style adapter injection
# =====================================================================


def _make_lora_wrapper(module, rank: int, alpha: float):
    """Create the appropriate LoRA wrapper for the given base module."""
    cls_name = type(module).__name__
    if cls_name == "LinearLayer":
        return LoRALinearProjection(module, rank, alpha)
    elif cls_name == "ColumnParallelLinear":
        return LoRAColumnParallelLinear(module, rank, alpha)
    elif cls_name == "RowParallelLinear":
        return LoRARowParallelLinear(module, rank, alpha)
    else:
        raise ValueError(
            f"Cannot inject LoRA into module type '{cls_name}'. "
            f"Supported: LinearLayer, ColumnParallelLinear, RowParallelLinear"
        )


def inject_adapter_in_model(model, lora_config: dict):
    """Replace target linear layers with LoRA wrappers (PEFT mixin pattern).

    Traverses the model tree and replaces every sub-module whose attribute
    name appears in ``lora_config["targets"]`` with an appropriate LoRA
    wrapper.  The wrapper stores the original layer as ``self.base_layer``
    and computes::

        out = base_layer(x) + lora_B(lora_A(x)) * scaling

    Must be called AFTER loading pretrained weights.  LoRA parameters are
    initialized fresh (A ~ N(0, 1/r), B = 0) so the initial LoRA
    contribution is exactly zero — identical starting point to the base model.

    Trainable parameters can be selected by filtering for ``"lora"`` in
    the parameter path returned by ``model.parameters()``.

    Args:
        model:       ttml model (Qwen3ForCausalLM or DistributedQwen3ForCausalLM).
        lora_config: dict with keys:
                       ``targets`` – list of module names, e.g. ``["q_proj", "kv_proj"]``
                                     (``k_proj``/``v_proj`` are deprecated aliases for
                                     the fused ``kv_proj``; normalize via
                                     ``normalize_lora_targets`` before injection)
                       ``rank``    – LoRA rank *r*
                       ``alpha``   – LoRA scaling alpha (default: rank → scaling = 1.0)

    Returns:
        The model, modified in-place.
    """
    from ttml.modules import Parameter as TtmlParameter, ModuleList

    targets = set(lora_config.get("targets", []))
    rank = lora_config["rank"]
    alpha = lora_config.get("alpha", rank)

    def _inject(module):
        module_vars = vars(module) if hasattr(module, "__dict__") else {}
        for name, child in list(module_vars.items()):
            if name.startswith("_") or isinstance(child, TtmlParameter):
                continue
            if isinstance(child, ModuleList):
                for i in range(len(child)):
                    _inject(child[i])
            elif hasattr(child, "forward"):
                if name in targets:
                    setattr(module, name, _make_lora_wrapper(child, rank, alpha))
                else:
                    _inject(child)

    _inject(model)
    return model
