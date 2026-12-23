# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np

import ttnn
import ttml

from ttml.parallel import mark_partial, partial_axes

from .linear import (
    ColumnParallelLinear,
    LinearLayer,
    RowParallelLinear,
    gather_features,
    replicate_for_tp,
    shard_features,
    sum_tp_partials,
)
from .module_base import AbstractModuleBase, ModuleDict, ModuleList
from .parameter import Parameter
from _ttml.modules import RunMode


class _SumGradAcrossTP(ttml.autograd.Function):
    """Identity forward, all-reduce (sum) of the gradient across the TP axis in backward.

    A column-parallel LoRA keeps ``lora_A`` replicated while ``lora_B`` is
    column-sharded, so each TP rank's ``dA`` only covers its output columns.
    Summing across TP keeps every rank's ``lora_A`` bit-identical across steps.
    """

    @staticmethod
    def forward(ctx, input, cluster_axis):
        ctx.cluster_axis = cluster_axis
        return input.get_value()

    @staticmethod
    def backward(ctx, grad_output):
        return ttml.core.distributed.all_reduce(grad_output, cluster_axis=ctx.cluster_axis)


@dataclass
class LoraConfig:
    """Configuration for LoRA (Low-Rank Adaptation) injection.

    Attributes:
        rank: Rank of the low-rank decomposition (A and B matrices).
        alpha: Scaling numerator.  The effective scaling factor is
            ``alpha / sqrt(rank)`` when *use_rslora* is ``True``, else
            ``alpha / rank``.
        target_modules: List of regex patterns matched against fully-qualified
            module names.  Matching linear layers are replaced with their LoRA
            counterparts.
        use_rslora: Use rank-stabilized LoRA scaling (``alpha / sqrt(rank)``)
            instead of the original ``alpha / rank``.
        is_bias_trainable: If ``True``, bias parameters in matched layers remain
            trainable after injection.
        trainable_modules: List of name substrings; any parameter whose path
            contains one of these substrings is unfrozen after injection.  This
            is useful for keeping specific non-LoRA parameters trainable
            (e.g. layer norms).
        lora_dropout: Dropout probability applied to the LoRA input during
            training. If that input is replicated on one mesh axis and sharded
            on another, all devices share one mask and a warning is logged
            once (#55947).
    """

    rank: int = 8
    alpha: float = 16.0
    target_modules: list[str] = field(default_factory=list)
    use_rslora: bool = False
    is_bias_trainable: bool = False
    trainable_modules: list[str] = field(default_factory=list)
    lora_dropout: float = 0.0
    verbose: bool = False


def _create_lora_A(in_features: int, rank: int, mapper=None):
    """Initialize LoRA A (down-projection) with kaiming uniform, shape (1, 1, rank, in_features)."""
    bound = 1.0 / np.sqrt(in_features)
    weight_np = np.random.uniform(
        low=-bound,
        high=bound,
        size=(1, 1, rank, in_features),
    ).astype(np.float32)
    return ttml.autograd.Tensor.from_numpy(weight_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)


def _create_lora_B(rank: int, out_features: int, mapper=None):
    """Initialize LoRA B (up-projection) with zeros, shape (1, 1, out_features, rank)."""
    weight_np = np.zeros((1, 1, out_features, rank), dtype=np.float32)
    return ttml.autograd.Tensor.from_numpy(weight_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)


def lora_b_layout(base_weight: Parameter) -> dict:
    """The checkpoint layout declarations of ``base_weight`` that describe its output rows (dim 2): a fused segment
    order and a padded vocab's logical extent. lora_B's rows add onto those rows shard by shard, so lora_B is laid out
    the same way and needs the same declarations to reshard across TP sizes."""
    declared = getattr(base_weight, "checkpoint_layout", None) or {}
    return {kind: value for kind, value in declared.items() if int(value[0]) in (2, -2)}


def lora_a_layout(base_weight: Parameter) -> dict:
    """The checkpoint layout declarations of ``base_weight`` that describe its input columns (dim 3), such as a fused
    segment order. Under row parallelism lora_A's columns are split like those columns, so it needs the same
    declarations to reshard across TP sizes."""
    declared = getattr(base_weight, "checkpoint_layout", None) or {}
    return {kind: value for kind, value in declared.items() if int(value[0]) in (3, -1)}


class LoraLinear(AbstractModuleBase):
    """LinearLayer with frozen base weights and a trainable low-rank path.

    Computes: linear(x, weight, bias) + linear(linear(x, lora_A), lora_B) * scaling
    """

    def __init__(self, base_layer: LinearLayer, config: LoraConfig):
        super().__init__()

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features

        self.dropout_prob = config.lora_dropout
        self.scaling = config.alpha / math.sqrt(config.rank) if config.use_rslora else config.alpha / config.rank

        self.weight = base_layer.weight
        self.bias = base_layer.bias

        # Freeze weights
        self.weight.tensor.set_requires_grad(False)
        if self.bias is not None:
            self.bias.tensor.set_requires_grad(config.is_bias_trainable)

        self.lora_A = Parameter(_create_lora_A(self.in_features, config.rank))
        self.lora_B = Parameter(_create_lora_B(config.rank, self.out_features))
        self.lora_B.checkpoint_layout = lora_b_layout(self.weight)
        for axis_name in partial_axes(self.weight.tensor):
            mark_partial(self.lora_A, axis_name)
            mark_partial(self.lora_B, axis_name)
        self._adapters_disabled = False

    def forward(self, x):
        bias = self.bias.tensor if self.bias is not None else None
        base = ttml.ops.linear.linear(x, self.weight.tensor, bias)
        if self._adapters_disabled:
            return base
        lora_input = x
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            lora_input = ttml.ops.dropout.dropout(x, self.dropout_prob)
        h = ttml.ops.linear.linear(lora_input, self.lora_A.tensor, None)
        lora_update = ttml.ops.linear.linear(h, self.lora_B.tensor, None)
        return base + lora_update * self.scaling


class LoraColumnParallelLinear(AbstractModuleBase):
    """ColumnParallelLinear with frozen base weights and a trainable low-rank path.

    lora_A is replicated (full in_features).
    lora_B is column-sharded on dim 2 (out_features split across TP devices).
    """

    def __init__(self, base_layer: ColumnParallelLinear, config: LoraConfig):
        super().__init__()

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.gather_output = base_layer.gather_output
        self.sequence_parallel = base_layer.sequence_parallel
        self.replicate_input = base_layer.replicate_input
        self.axis_name = base_layer.axis_name
        self.cluster_axis = base_layer.cluster_axis

        self.dropout_prob = config.lora_dropout
        self.scaling = config.alpha / math.sqrt(config.rank) if config.use_rslora else config.alpha / config.rank

        self.weight = base_layer.weight
        self.bias = base_layer.bias

        # Freeze weights
        self.weight.tensor.set_requires_grad(False)
        if self.bias is not None:
            self.bias.tensor.set_requires_grad(config.is_bias_trainable)

        self.lora_A = Parameter(_create_lora_A(self.in_features, config.rank))
        # Its output feeds only this rank's rows of lora_B, so its gradient is a partial sum across tp.
        mark_partial(self.lora_A, self.axis_name)
        lora_B_mapper = ttml.mesh().axis_mapper(self.axis_name, tdim=2)
        self.lora_B = Parameter(_create_lora_B(config.rank, self.out_features, mapper=lora_B_mapper))
        # On a fused base layer lora_B's rows are in the same per-shard [Q_d | K_d | V_d] order as the base output's.
        self.lora_B.checkpoint_layout = lora_b_layout(self.weight)
        self._adapters_disabled = False

    def forward(self, x):
        bias_t = self.bias.tensor if self.bias is not None else None
        if self.replicate_input:
            x = replicate_for_tp(x, self.cluster_axis, self.sequence_parallel)
        base = ttml.ops.linear.linear(x, self.weight.tensor, bias_t)
        if self.gather_output:
            base = gather_features(base, self.cluster_axis)
        if self._adapters_disabled:
            return base
        # lora_A is replicated so it operates on the full input; lora_B is
        # column-sharded, producing a sharded update that must be gathered
        # whenever the base path is gathered.
        lora_input = x
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            lora_input = ttml.ops.dropout.dropout(x, self.dropout_prob)
        lora_A = _SumGradAcrossTP.apply(self.lora_A.tensor, self.cluster_axis)
        h = ttml.ops.linear.linear(lora_input, lora_A, None)
        lora_update = ttml.ops.linear.linear(h, self.lora_B.tensor, None)
        if self.gather_output:
            lora_update = gather_features(lora_update, self.cluster_axis)
        return base + lora_update * self.scaling


class LoraRowParallelLinear(AbstractModuleBase):
    """RowParallelLinear with frozen base weights and a trainable low-rank path.

    lora_A is row-sharded on dim 3 (in_features split across TP devices).
    lora_B is replicated (full out_features).
    """

    def __init__(self, base_layer: RowParallelLinear, config: LoraConfig):
        super().__init__()

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.sequence_parallel = base_layer.sequence_parallel
        self.axis_name = base_layer.axis_name
        self.cluster_axis = base_layer.cluster_axis

        self.dropout_prob = config.lora_dropout
        self.scaling = config.alpha / math.sqrt(config.rank) if config.use_rslora else config.alpha / config.rank

        self.weight = base_layer.weight
        self.bias = base_layer.bias

        # Freeze weights
        self.weight.tensor.set_requires_grad(False)
        if self.bias is not None:
            self.bias.tensor.set_requires_grad(config.is_bias_trainable)

        lora_A_mapper = ttml.mesh().axis_mapper(self.axis_name, tdim=3)
        self.lora_A = Parameter(_create_lora_A(self.in_features, config.rank, mapper=lora_A_mapper))
        self.lora_A.checkpoint_layout = lora_a_layout(self.weight)
        self.lora_B = Parameter(_create_lora_B(config.rank, self.out_features))
        self.lora_B.checkpoint_layout = lora_b_layout(self.weight)
        if self.sequence_parallel:
            # It multiplies the sequence-sharded sum, so like the base bias it sees only this rank's tokens.
            mark_partial(self.lora_B, self.axis_name)
        self._adapters_disabled = False

    def forward(self, x):
        x = shard_features(x, self.cluster_axis)
        base = ttml.ops.linear.linear(x, self.weight.tensor, None)
        base = sum_tp_partials(base, self.cluster_axis, self.sequence_parallel)
        if self.bias is not None:
            base = ttml.ops.binary.add(base, self.bias.tensor)
        if self._adapters_disabled:
            return base
        # lora_A is row-sharded (each device sees a slice of in_features), so its partial
        # projections are summed exactly like the base path's before the replicated lora_B.
        lora_input = x
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            lora_input = ttml.ops.dropout.dropout(x, self.dropout_prob)
        h = ttml.ops.linear.linear(lora_input, self.lora_A.tensor, None)
        h = sum_tp_partials(h, self.cluster_axis, self.sequence_parallel)
        lora_update = ttml.ops.linear.linear(h, self.lora_B.tensor, None)
        return base + lora_update * self.scaling


_LORA_MODULE_MAP: dict[type, type] = {
    ColumnParallelLinear: LoraColumnParallelLinear,
    RowParallelLinear: LoraRowParallelLinear,
    LinearLayer: LoraLinear,
}


def merge_lora_weight(layer: AbstractModuleBase) -> ttnn.Tensor:
    """Compute effective merged weight ``W + scaling * (lora_B @ lora_A)`` on device without mutating ``layer.weight``.

    Used for exporting adapted policy weights to external rollout engines while
    leaving the trainer's frozen base weights intact (preserving exact
    ``disable_adapters()`` KL-to-base regularization).
    """
    base_w = layer.weight.tensor.get_value()
    a_val = layer.lora_A.tensor.get_value()
    b_val = layer.lora_B.tensor.get_value()
    if a_val.dtype != base_w.dtype:
        a_val = ttnn.typecast(a_val, base_w.dtype)
    if b_val.dtype != base_w.dtype:
        b_val = ttnn.typecast(b_val, base_w.dtype)
    delta = ttnn.matmul(b_val, a_val)
    if layer.scaling != 1.0:
        delta = ttnn.multiply(delta, float(layer.scaling))
    return ttnn.add(base_w, delta)


class LoraModel(AbstractModuleBase):
    """Wraps a model, freezes its parameters, and injects LoRA adapters.

    Linear layers whose fully-qualified name matches any pattern in
    ``config.target_modules`` are replaced with their LoRA counterpart via
    ``_LORA_MODULE_MAP`` (``LinearLayer`` -> ``LoraLinear``,
    ``ColumnParallelLinear`` -> ``LoraColumnParallelLinear``, etc.).
    """

    def __init__(self, model: AbstractModuleBase, config: LoraConfig) -> None:
        super().__init__()
        self.model = model
        self.lora_config = config
        self._lora_layers: list[AbstractModuleBase] = []
        verbose = config.verbose

        if verbose and not config.target_modules:
            print("[LoRA] target_modules is empty. No injection will occur.")

        if verbose:
            print(
                f"[LoRA] Config: rank={config.rank}, alpha={config.alpha}, "
                f"targets={config.target_modules}, dropout={config.lora_dropout}, "
                f"use_rslora={config.use_rslora}, is_bias_trainable={config.is_bias_trainable}"
            )

        if verbose:
            print("[LoRA] Freezing weights")
        for _, tensor in model.named_parameters():
            tensor.set_requires_grad(False)

        patterns = [re.compile(p) for p in config.target_modules]
        injected = self._inject(model, "", patterns, config)
        self.injected_modules: list[str] = list(injected)
        if verbose:
            print("[LoRA] Injecting LoRA")
            for name in injected:
                print(f"  - {name}")

        unmatched = [p.pattern for p in patterns if not any(p.search(name) for name in injected)]
        if unmatched:
            raise ValueError(f"[LoRA] target_modules pattern(s) matched no LinearLayer in the model: {unmatched}")

        if config.trainable_modules:
            self._unfreeze_trainable(model, config.trainable_modules)

        if verbose:
            unfrozen = [name for name, t in model.parameters().items() if t.get_requires_grad()]
            print("[LoRA] Unfreezing weights:")
            for name in unfrozen:
                print(f"  - {name}")

    def _inject(
        self,
        module: AbstractModuleBase,
        prefix: str,
        patterns: list[re.Pattern],
        config: LoraConfig,
    ) -> list[str]:
        """Recursively replace matching linear layers with their LoRA wrappers.

        ModuleList and ModuleDict require index/key-based assignment instead of
        ``setattr`` because their ``__setitem__`` maintains internal bookkeeping.
        """
        injected: list[str] = []
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name

            if any(p.search(full_name) for p in patterns):
                lora_cls = _LORA_MODULE_MAP.get(type(child))
                if lora_cls is None:
                    raise RuntimeError(
                        f"Cannot apply LoRA to '{full_name}': "
                        f"'{type(child).__name__}' is not a supported layer type. "
                        f"Supported: {', '.join(cls.__name__ for cls in _LORA_MODULE_MAP)}"
                    )
                lora_layer = lora_cls(child, config)
                self._lora_layers.append(lora_layer)

                if isinstance(module, ModuleList):
                    module[int(name)] = lora_layer
                elif isinstance(module, ModuleDict):
                    module[name] = lora_layer
                else:
                    setattr(module, name, lora_layer)
                injected.append(full_name)
            elif isinstance(child, AbstractModuleBase):
                injected.extend(self._inject(child, full_name, patterns, config))
        return injected

    @contextlib.contextmanager
    def disable_adapters(self) -> Iterator[None]:
        """Temporarily bypass all LoRA adapter branches so forward runs the frozen base model.

        Zero extra VRAM for reference/base log-probs (e.g. GRPO KL-to-base).
        Re-entrant: nested calls restore each layer's prior state on exit.
        """
        prev = [layer._adapters_disabled for layer in self._lora_layers]
        for layer in self._lora_layers:
            layer._adapters_disabled = True
        try:
            yield
        finally:
            for layer, was_disabled in zip(self._lora_layers, prev):
                layer._adapters_disabled = was_disabled

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            model = self.__dict__.get("model")
            if model is not None:
                return getattr(model, name)
            raise

    @staticmethod
    def _unfreeze_trainable(model: AbstractModuleBase, trainable_modules: list[str]) -> None:
        """Unfreeze parameters whose full path starts with any of the given prefixes."""
        for param_path, tensor in model.parameters().items():
            if any(prefix in param_path for prefix in trainable_modules):
                tensor.set_requires_grad(True)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.model(*args, **kwargs)
