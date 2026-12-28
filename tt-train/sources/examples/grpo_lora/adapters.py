# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Install rank-16 LoRA factors on a TP Llama, and read them and the AdamW moments back as checkpoint tensors.

Every adapted projection keeps its own A and B factor, fused projections included, so the checkpoint holds the
same independent factors a reference implementation would train. ``install`` returns the map from a trainable
parameter's path in the model to its ``(checkpoint key, mesh axis)``; ``export`` and ``optimizer`` take that map.
"""

import numpy as np
import torch
import ttml
import ttnn
from ttml.common.utils import unpermute_proj_rows
from ttml.modules import AbstractModuleBase, ColumnParallelLinear, Parameter, RowParallelLinear
from ttml.modules.linear import replicate_for_tp
from ttml.modules.lora import LoraConfig, LoraRowParallelLinear
from ttml.parallel import mark_partial

from .checkpoint import SETTINGS, moments

# One attention and one MLP projection of each block is row parallel, the other two are fused column projections.
BRANCHES = [
    ("attention", "qkv_linear", "qkv", ("q", "k", "v")),
    ("attention", "out_linear", "o", ("o",)),
    ("mlp", "w_gate_up", "ff", ("gate", "up")),
    ("mlp", "w2", "down", ("down",)),
]
FACTORS_PER_BLOCK = 14


class Join(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, *xs):
        ctx.widths = [x.shape()[-1] for x in xs]
        return ttnn.concat([x.get_value() for x in xs], dim=3)

    @staticmethod
    def backward(ctx, dy):
        result = []
        start = 0
        for n in ctx.widths:
            result.append(ttnn.slice(dy, [0, 0, 0, start], [*list(dy.shape)[:3], start + n]))
            start += n
        return tuple(result)


def host_array(value, name):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    arr = np.asarray(value, dtype=np.float32)
    if name.endswith(".q.b"):
        arr = unpermute_proj_rows(arr, 32)
    elif name.endswith(".k.b"):
        arr = unpermute_proj_rows(arr, 8)
    return np.ascontiguousarray(arr[None, None, :, :])


def upload_factor(value, name, dim, train=True):
    mapper = ttml.mesh().axis_mapper("tp", tdim=dim) if dim is not None else None
    t = ttml.autograd.Tensor.from_numpy(host_array(value, name), ttnn.Layout.TILE, ttnn.DataType.FLOAT32, mapper)
    t.set_requires_grad(train)
    return t


class FusedColumns(AbstractModuleBase):
    """Keep independent A and B parameters for each branch of a fused column projection."""

    def __init__(self, base, names, weights):
        super().__init__()
        if not isinstance(base, ColumnParallelLinear) or base.sequence_parallel or base.bias is not None:
            raise ValueError("Expected a bias-free column projection with replicated sequences")
        self.base = base
        self.labels = [name.split(".")[-1] for name in names]
        for name, label in zip(names, self.labels, strict=True):
            a = Parameter(upload_factor(weights[name + ".a"], name + ".a", None))
            b = Parameter(upload_factor(weights[name + ".b"], name + ".b", 2))
            mark_partial(a, "tp")
            setattr(self, label + "_a", a)
            setattr(self, label + "_b", b)

    def forward(self, x):
        x = replicate_for_tp(x, self.base.cluster_axis, False)
        linear = ttml.ops.linear.linear
        base = linear(x, self.base.weight.tensor, None)
        branches = []
        for label in self.labels:
            h = linear(x, getattr(self, label + "_a").tensor, None)
            branches.append(linear(h, getattr(self, label + "_b").tensor, None))
        return base + Join.apply(*branches)


def row_projection(base, name, weights):
    if not isinstance(base, RowParallelLinear) or base.sequence_parallel or base.bias is not None:
        raise ValueError("Expected a bias-free row projection with replicated sequences")
    rank = weights[name + ".a"].shape[0]
    if weights[name + ".b"].shape[1] != rank:
        raise ValueError("Inconsistent LoRA rank")
    # alpha == rank keeps the adapter unscaled, as the fused branches above are.
    op = LoraRowParallelLinear(base, LoraConfig(rank=rank, alpha=float(rank)))
    op.lora_A = Parameter(upload_factor(weights[name + ".a"], name + ".a", 3))
    op.lora_B = Parameter(upload_factor(weights[name + ".b"], name + ".b", None))
    return op


def install(model, weights):
    """Replace every adapted projection with its LoRA form and return the factor map."""
    for p in model.parameters().values():
        p.set_requires_grad(False)
    mapping = {}
    for i, block in enumerate(model.blocks):
        for path, attr, group, branches in BRANCHES:
            owner = getattr(block, path)
            names = [f"layers.{i}.{group}.lora.{p}" for p in branches]
            base = getattr(owner, attr)
            prefix = f"Llama/blocks/{i}/{path}/{attr}/"
            if len(branches) == 1:
                op = row_projection(base, names[0], weights)
                mapping[prefix + "lora_A"] = (names[0] + ".a", 3)
                mapping[prefix + "lora_B"] = (names[0] + ".b", None)
            else:
                op = FusedColumns(base, names, weights)
                for p, name in zip(branches, names, strict=True):
                    mapping[prefix + p + "_a"] = (name + ".a", None)
                    mapping[prefix + p + "_b"] = (name + ".b", 2)
            setattr(owner, attr, op)
    trainable = {name for name, p in model.parameters().items() if p.get_requires_grad()}
    expected = FACTORS_PER_BLOCK * len(model.blocks)
    assert len(trainable) == len(mapping) == expected and trainable == mapping.keys()
    assert set(weights) == {k for k, d in mapping.values()}
    model.train()
    return mapping


def optimizer(model, mapping, learning_rate, checkpoint=None):
    """AdamW over the installed factors, with the checkpoint's moments when it holds any.

    The moments are read by factor name, never by the order either dictionary iterates in: see ``checkpoint``.
    """
    config = ttml.optimizers.AdamWConfig.make(
        learning_rate, *SETTINGS["betas"], SETTINGS["eps"], SETTINGS["weight_decay"]
    )
    opt = ttml.optimizers.AdamW(model.parameters(), config)
    if checkpoint is None:
        return opt
    states = moments(checkpoint, list(checkpoint["weights"]))
    assert len(states) == len(mapping)
    target = opt.get_state_dict()
    target["steps"] = checkpoint["step"]
    for moment in ("exp_avg", "exp_avg_sq"):
        assert set(target[moment]) == set(mapping)
        for name, (key, dim) in mapping.items():
            target[moment][name] = upload_factor(states[key][moment], key, dim, train=False)
    opt.set_state_dict(target)
    assert opt.get_state_dict()["steps"] == checkpoint["step"]
    return opt


def restore_rows(array, key):
    heads = 32 if key.endswith(".q.b") else 8 if key.endswith(".k.b") else None
    if heads:
        return array.reshape(heads, 32, 2, -1).transpose(1, 2).reshape(array.shape)
    return array


def assemble(shards, key, dim, shape, dp, tp):
    """Require all replicas to agree before forming the checkpoint tensor."""
    if shards.ndim != 4 or shards.shape[:2] != (dp * tp, 1):
        raise ValueError(f"Unexpected mesh layout for {key}: {shards.shape}")
    unique = 1 if dim is None else tp
    replicas = shards.reshape(-1, unique, *shards.shape[2:])
    if not torch.equal(replicas, replicas[:1].expand_as(replicas)):
        raise ValueError(f"Replica mismatch for {key}")
    pieces = replicas[0]
    if dim == 3:
        pieces = pieces.transpose(0, 1)
    elif dim not in (None, 2):
        raise ValueError(f"Invalid tensor parallel axis for {key}")
    m, n = shards.shape[2:]
    actual = (m, n * tp) if dim == 3 else (m * unique, n)
    if actual != tuple(shape):
        raise ValueError(f"Unexpected shape for {key}: {actual}, expected {shape}")
    value = restore_rows(pieces.reshape(actual), key)
    if not torch.isfinite(value).all():
        raise ValueError(f"Nonfinite tensor for {key}")
    # The checkpoint must not retain storage for replicated shards.
    return value.clone(memory_format=torch.contiguous_format)


def export(model, mapping, templates, tensors=None):
    """Read each factor across the mesh with a bounded number of transfers in flight."""
    params = model.parameters() if tensors is None else tensors
    dp, tp = ttml.mesh().shape
    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttnn.concat_mesh_to_tensor_composer(device, 0)
    entries = list(mapping.items())
    ordered = {}
    for start in range(0, len(entries), 16):
        pending = []
        try:
            for name, (key, dim) in entries[start : start + 16]:
                value = params[name].get_value(ttml.autograd.PreferredPrecision.NATIVE)
                host = ttnn.from_device(value, blocking=False)
                pending.append((key, dim, host))
        finally:
            ttnn.synchronize_device(device)
        for key, dim, host in pending:
            shards = ttnn.to_torch(host, mesh_composer=composer).float()
            ordered[key] = assemble(shards, key, dim, templates[key].shape, dp, tp)
    return {key: ordered[key] for key in templates}
