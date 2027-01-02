# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The live state: every tensor a model and optimizer hold, with its label, its layout declaration and its names.

Keys are ``model/<fqn>`` for parameters, with ``<fqn>`` the name ``module.parameters()`` surfaces (slash-joined from
the root module's name), ``model/<fqn>`` for buffers likewise (``named_buffers()``, a DeepSeek MoE's expert bias say),
and ``optimizer/<state path>/<fqn>`` for optimizer state tensors. Scalars in the optimizer state (steps, learning
rates, flags) are collected separately and stored in the index.

Topology labels are read from the live tensors and trusted. The one fact a label cannot carry, how a fused
projection orders its segments, comes from the declaration the fusing layer put on its ``Parameter``
(``checkpoint_layout``); the vocab padding likewise. Tied weights are detected by object identity: every Python
attribute path that reaches the same tensor is recorded as a live key, so a destination that surfaces the other name
still resolves the entry.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from math import prod
from typing import Any

import ml_dtypes
import numpy as np
import ttnn

import ttml
from ttml.fsdp import _ShardedState, fsdp_axis_of
from ttml.modules.parameter import Parameter

from ._errors import CheckpointError, LayoutError, LazyParameterError, MissingKeyError, TopologyError
from ._index import Entry, alias_map
from ._layouts import DECLARATIONS, Identity, Segments, Transform, declared_transform, fused_declaration
from ._planner import TensorInfo
from ._topology import Label, Placement, global_shape, tp_split

NATIVE = ttml.autograd.PreferredPrecision.NATIVE
MODEL_PREFIX = "model/"

DTYPE_NAMES = {
    ttnn.DataType.BFLOAT16: "BF16",
    ttnn.DataType.FLOAT32: "F32",
    ttnn.DataType.UINT32: "U32",
    ttnn.DataType.INT32: "I32",
    ttnn.DataType.UINT16: "U16",
    ttnn.DataType.UINT8: "U8",
    ttnn.DataType.INT8: "I8",
}
TTNN_DTYPES = {name: dtype for dtype, name in DTYPE_NAMES.items()}
# numpy carriers of the raw bytes (bfloat16 travels as uint16; nothing is ever converted).
NUMPY_CARRIERS = {
    "BF16": np.uint16,
    "F32": np.float32,
    "U32": np.uint32,
    "I32": np.int32,
    "U16": np.uint16,
    "U8": np.uint8,
    "I8": np.int8,
}
# Logical numpy dtypes returned to callers (differs from NUMPY_CARRIERS for dtypes without PEP 3118 buffer support).
LOGICAL_DTYPES = {**NUMPY_CARRIERS, "BF16": ml_dtypes.bfloat16}

# A module name with qkv, kv, gate_up or fused as a whole underscore-separated part (kv_linear, qkv_proj, w_qkv,
# gate_up_proj), but not DeepSeek's head-major wkv_a/wkv_b, which reshard correctly without a declaration.
_FUSION_HINT = re.compile(r"(?:^|_)(qkv|kv|gate_up|fused)(?:_|$)", re.IGNORECASE)


@dataclass
class LiveTensor:
    """One live tensor: its key, the autograd tensor that holds it, and what the planner needs to know."""

    key: str
    tensor: Any  # ttml.autograd.Tensor
    info: TensorInfo
    # The name suggests a fused projection (kv_linear, qkv_proj, ...), for the parameter or the optimizer state of one.
    fused_name: bool = False


def label_of(value) -> Label:
    """The topology label of a ttnn tensor as a ``Label``, shard dims normalized against the tensor's rank."""
    topology = value.tensor_topology()
    # TODO(awliu-TT): #62347 - map a partial-sum placement to a "partial" Placement once tensor placements carry one;
    # until then every placement that is not a shard is read as a replicate.
    placements = [
        Placement.shard(p.dim) if isinstance(p, ttnn.PlacementShard) else Placement.replicate()
        for p in topology.placements()
    ]
    return Label.normalized(
        placements,
        list(topology.distribution_shape()),
        [tuple(c) for c in topology.mesh_coords()],
        rank=len(value.shape),
    )


def dtype_name(value) -> str:
    try:
        return DTYPE_NAMES[value.dtype]
    except KeyError:
        raise CheckpointError(
            f"tensor dtype {value.dtype} cannot be checkpointed (supported: {sorted(TTNN_DTYPES)})"
        ) from None


def layout_name(value) -> str:
    return "TILE" if value.layout == ttnn.TILE_LAYOUT else "ROW_MAJOR"


def _root_name(model, params) -> str:
    for name in params:
        return name.split("/", 1)[0]
    return type(model).__name__


def _named_modules(model):
    """The Python module tree of ``model``; a C++-bound model (no ``named_modules``) exposes none."""
    walk = getattr(model, "named_modules", None)
    return walk() if walk is not None else ()


def _named_buffers(model):
    """The Python module tree's buffers; a C++-bound model exposes none."""
    walk = getattr(model, "named_buffers", None)
    return walk() if walk is not None else ()


def _cpp_bound_params(model, params) -> list[str]:
    """The names of the parameters held by C++-bound modules: the whole model when the model itself is C++-bound,
    else the parameters under a child that has no Python attributes. Such parameters cannot carry a Python layout
    declaration."""
    if getattr(model, "named_modules", None) is None:
        return list(params)
    root = _root_name(model, params)
    prefixes = [
        "/".join([root, path.replace(".", "/")])
        for path, module in model.named_modules()
        if path and getattr(module, "__dict__", None) is None
    ]
    return [name for name in params if any(name.startswith(prefix + "/") for prefix in prefixes)]


def _python_parameters(model, params) -> tuple[dict[int, list[str]], dict[int, dict]]:
    """Walk the Python module tree. For every materialized ``Parameter`` reachable from ``model``, the fully
    qualified names it is reachable under (the C++ naming, ``Root/path/attr``) and its ``checkpoint_layout``
    declaration, both keyed by the identity of the autograd tensor."""
    root = _root_name(model, params)
    names: dict[int, list[str]] = {}
    declarations: dict[int, dict] = {}
    for path, module in _named_modules(model):
        # A C++-bound child module has no Python attributes (and no __dict__); its parameters still reach the
        # checkpoint through model.parameters(), just without Python declarations.
        for attr, value in getattr(module, "__dict__", {}).items():
            if not isinstance(value, Parameter):
                continue
            fqn = "/".join([root] + ([path.replace(".", "/")] if path else []) + [attr])
            if value.is_lazy:
                raise LazyParameterError(f"{fqn} has not been materialized; call ttml.materialize_module first")
            tensor = value.peek_tensor()
            names.setdefault(id(tensor), []).append(fqn)
            declaration = getattr(value, "checkpoint_layout", None)
            if declaration:
                unknown = sorted(set(declaration) - set(DECLARATIONS))
                if unknown:
                    raise LayoutError(
                        f"{fqn}: checkpoint_layout declares {unknown}; the declarations are 'fused' (dim, ((name, "
                        f"size), ...)) and 'logical_extent' (dim, logical rows)"
                    )
                declarations[id(tensor)] = dict(declaration)
    return names, declarations


def _grouped_buffers(model, root: str) -> list[tuple[str, Any, tuple[str, ...]]]:
    """Group ``_named_buffers(model)`` by object identity while keeping buffer references alive."""
    names: dict[int, list[str]] = {}
    tensors: dict[int, Any] = {}
    for name, tensor in _named_buffers(model):  # the autograd tensors the Buffer wrappers registered
        tensors[id(tensor)] = tensor
        names.setdefault(id(tensor), []).append(f"{MODEL_PREFIX}{root}/{name.replace('.', '/')}")
    return [(keys[0], tensors[ident], tuple(sorted(set(keys)))) for ident, keys in names.items()]


def collect_model_names(model, *, include_buffers: bool = False) -> tuple[tuple[str, ...], dict[str, str]]:
    """Collect parameter names and tied-alias map without resharding FSDP or reading device buffers.

    Raises ``LazyParameterError`` if any parameter is unmaterialized. Returns ``(param_names, name_to_primary)`` where
    ``param_names`` lists ``role == "param"`` FQNs (in ``model.parameters()`` order) and ``name_to_primary`` maps every
    primary name and tied alias (plus buffers when ``include_buffers=True``) to its primary FQN.
    """
    raw_params = model.parameters()
    py_names, _ = _python_parameters(model, raw_params)
    param_names = tuple(raw_params)
    entries: list[tuple[str, tuple[str, ...], str]] = [
        (
            f"{MODEL_PREFIX}{fqn}",
            tuple(sorted({f"{MODEL_PREFIX}{fqn}", *(f"{MODEL_PREFIX}{n}" for n in py_names.get(id(t), []))})),
            fqn,
        )
        for fqn, t in raw_params.items()
    ]
    if include_buffers:
        root = _root_name(model, raw_params)
        for primary_key, _, live_keys in _grouped_buffers(model, root):
            entries.append((primary_key, live_keys, primary_key[len(MODEL_PREFIX) :]))
    return param_names, alias_map(entries, MODEL_PREFIX)


def _module_name(key: str) -> str:
    return key.rsplit("/", 2)[-2] if key.count("/") >= 2 else key


def is_fused_name(key: str) -> bool:
    """Whether ``key``'s module name suggests a fused projection (``kv_linear``, ``qkv_proj``, ``gate_up_proj``)."""
    return bool(_FUSION_HINT.search(_module_name(key)))


def _lint_fusion(key: str, split: tuple[int, ...], declaration: dict) -> None:
    """A TP-sharded weight that looks fused by name but declares no segments loads silently wrong across TP sizes.

    ``split`` is the weight's TP split (``tp_split``), which leaves out its FSDP axis: FSDP splits rows that are
    already in canonical order, so an FSDP-only model's fused-looking weights are fine."""
    if "fused" in declaration:
        return
    shards = split[2] if len(split) > 2 else 1  # a tensor of rank below 3 has no dim 2
    if shards <= 1:
        return
    if is_fused_name(key):
        warnings.warn(
            f"{key} is sharded on dim 2 across {shards} devices and its name suggests a fused projection, but it "
            f"declares no fused_segments; a checkpoint of it reshards correctly only between equal TP sizes",
            stacklevel=3,
        )


def collect_model(model) -> list[LiveTensor]:
    """Every parameter of ``model`` as a ``LiveTensor``, in ``parameters()`` order, then every buffer (role
    ``"buffer"``, identity layout) in ``named_buffers()`` order."""
    params = model.parameters()
    names, declarations = _python_parameters(model, params)
    cpp_bound = _cpp_bound_params(model, params)
    if cpp_bound:
        warnings.warn(
            f"{len(cpp_bound)} of {len(params)} parameters (such as {cpp_bound[0]}) belong to C++-bound modules, which "
            f"cannot declare fused or padded layouts: a checkpoint of them restores correctly only onto the same TP size "
            f"it was saved at",
            stacklevel=3,
        )
    live: list[LiveTensor] = []
    for fqn, tensor in params.items():
        value = tensor.get_value(NATIVE)
        key = f"{MODEL_PREFIX}{fqn}"
        label = label_of(value)
        local_shape = tuple(int(n) for n in value.shape)
        declaration = declarations.get(id(tensor), {})
        fused = fused_declaration(declaration["fused"], len(local_shape), key) if "fused" in declaration else None
        split = tp_split(label, fsdp_axis_of(tensor), len(local_shape))
        transform = declared_transform(
            global_shape(label, local_shape),
            label,
            fused=fused,
            logical_extent=declaration.get("logical_extent"),
            key=key,
            split=split,
        )
        _lint_fusion(key, split, declaration)
        live_keys = tuple(sorted({key, *(f"{MODEL_PREFIX}{n}" for n in names.get(id(tensor), []))}))
        info = TensorInfo(
            key,
            "param",
            dtype_name(value),
            layout_name(value),
            label,
            local_shape,
            transform,
            live_keys,
            tp_split=split,
            fused=fused,
        )
        fused_name = is_fused_name(key)
        live.append(LiveTensor(key, tensor, info, fused_name=fused_name))
    live.extend(_collect_buffers(model, _root_name(model, params)))
    return live


def frozen_param_names(live: list[LiveTensor]) -> set[str]:
    """The bare FQNs (without ``MODEL_PREFIX``, including tied aliases) of parameters in ``live`` that do not require
    a gradient."""
    names: set[str] = set()
    for lt in live:
        if lt.info.role == "param" and not lt.tensor.get_requires_grad():
            for key in (lt.key, *lt.info.live_keys):
                if key.startswith(MODEL_PREFIX):
                    names.add(key[len(MODEL_PREFIX) :])
    return names


def filter_trainable_scalars(scalars: dict[str, Any], excluded: set[str]) -> dict[str, Any]:
    """Drop ``excluded`` parameter names from structural param-group member lists in ``scalars``."""
    if not excluded:
        return scalars
    filtered: dict[str, Any] = {}
    for key, value in scalars.items():
        if is_structural_scalar(key) and isinstance(value, str):
            filtered[key] = "\n".join(n for n in value.split("\n") if n and n not in excluded)
        else:
            filtered[key] = value
    return filtered


def only_trainable(live: list[LiveTensor]) -> list[LiveTensor]:
    """The parameters in ``live`` that require a gradient, every buffer, and the optimizer state of those parameters:
    what a run that freezes some parameters (a LoRA run's base) changes, so all that ``save`` and ``load`` need with
    ``trainable_only``. A buffer is kept because training updates it without the optimizer. Optimizer state whose
    parameter was excluded (e.g. an optimizer built before freezing) is dropped too."""
    frozen_keys = {lt.key for lt in live if lt.info.role == "param" and not lt.tensor.get_requires_grad()}
    return [
        lt
        for lt in live
        if (lt.info.role != "param" or lt.tensor.get_requires_grad())
        and (lt.info.role != "optimizer_state" or lt.info.param_ref not in frozen_keys)
    ]


def _collect_buffers(model, root: str) -> list[LiveTensor]:
    """Buffers are state a training step updates without the optimizer (a MoE's load-balancing bias): saved and
    loaded like parameters, under role ``"buffer"``. A buffer reachable under several names is one entry."""
    live: list[LiveTensor] = []
    for primary_key, tensor, live_keys in _grouped_buffers(model, root):
        value = tensor.get_value(NATIVE)
        label = label_of(value)
        local_shape = tuple(int(n) for n in value.shape)
        info = TensorInfo(
            primary_key,
            "buffer",
            dtype_name(value),
            layout_name(value),
            label,
            local_shape,
            Identity(),
            live_keys,
            tp_split=tp_split(label, None, len(local_shape)),
        )
        live.append(LiveTensor(primary_key, tensor, info))
    return live


def collect_optimizer(optimizer, params: list[LiveTensor]) -> tuple[list[LiveTensor], dict[str, Any]]:
    """Every tensor of the optimizer's state dict as a ``LiveTensor``, and its scalars.

    A state tensor keyed by a parameter name inherits that parameter's transform and live names; its per-device and
    global shapes must match the parameter's, the invariant every optimizer keeps (state is created as zeros of its
    parameter): a per-device mismatch means the optimizer was created before the model was sharded, a global one that
    the state is laid out over the mesh unlike its parameter.
    """
    by_fqn = {lt.key[len(MODEL_PREFIX) :]: lt for lt in params if lt.info.role == "param"}
    live: list[LiveTensor] = []
    scalars: dict[str, Any] = {}

    def walk(node, path: tuple[str, ...]) -> None:
        if isinstance(node, ttml.NamedParameters):
            for fqn, tensor in node.items():
                value = tensor.get_value(NATIVE)
                key = "optimizer/" + "/".join(path + (fqn,))
                label = label_of(value)
                local_shape = tuple(int(n) for n in value.shape)
                param = by_fqn.get(fqn)
                if param is None:
                    warnings.warn(
                        f"{key} is not keyed by a parameter of the model; saved with an identity layout", stacklevel=3
                    )
                    transform, live_keys, ref, fsdp_axis, fused_name = Identity(), (key,), None, None, False
                    fused = None
                else:
                    if local_shape != param.info.local_shape:
                        raise CheckpointError(
                            f"{key} is {list(local_shape)} per device but its parameter {param.key} is "
                            f"{list(param.info.local_shape)}; was the optimizer created before the model was sharded?"
                        )
                    # Equal per-device shapes still allow a moment labelled Replicate on the parameter's TP axis: save
                    # would write one device's piece as the whole moment and load would put it on every device.
                    if global_shape(label, local_shape) != param.info.global_shape:
                        raise CheckpointError(
                            f"{key} is {list(global_shape(label, local_shape))} over the mesh but its parameter "
                            f"{param.key} is {list(param.info.global_shape)}: it is not sharded as its parameter is"
                        )
                    transform = param.info.transform
                    prefix = "optimizer/" + "/".join(path) + "/"
                    live_keys = tuple(sorted(prefix + n[len(MODEL_PREFIX) :] for n in param.info.live_keys))
                    ref = param.key
                    fsdp_axis = fsdp_axis_of(param.tensor)  # the moments are sharded like their parameter
                    fused_name = param.fused_name
                    fused = param.info.fused  # the moments hold their parameter's segments in its row order
                info = TensorInfo(
                    key,
                    "optimizer_state",
                    dtype_name(value),
                    layout_name(value),
                    label,
                    local_shape,
                    transform,
                    live_keys,
                    ref,
                    path,
                    tp_split=tp_split(label, fsdp_axis, len(local_shape)),
                    fused=fused,
                )
                live.append(LiveTensor(key, tensor, info, fused_name=fused_name))
        elif isinstance(node, dict):
            for name, child in node.items():
                walk(child, path + (str(name),))
        elif isinstance(node, (bool, int, float, str)):
            scalars["optimizer/" + "/".join(path)] = node
        else:
            raise CheckpointError(f"optimizer state at {'/'.join(path)} has unsupported type {type(node).__name__}")

    walk(optimizer.get_state_dict(), ())
    return live, scalars


def _undescribed_split(transform: Transform, split: tuple[int, ...]) -> tuple[int, ...]:
    """The TP split of a fused-looking weight that its layout does not describe: none when its transform reorders
    segments (a declared fusion), else the TP split itself."""
    return (1,) * len(split) if isinstance(transform, Segments) else tuple(split)


def check_canonical_fusion(key: str, transform: Transform, split: tuple[int, ...], *, fused_name: bool) -> None:
    """Refuse to convert an undeclared TP-sharded fused projection to or from canonical order.

    A canonical array has segments in canonical order ([Q; K; V]), whereas a TP-sharded fused weight without
    ``fused_segments`` has per-shard interleaved rows ([Q_0; K_0; V_0; Q_1; ...]) that ``Identity`` leaves in device
    order. FSDP-only sharding has ``split`` of all ones and passes; a declared ``Segments`` transform has nothing
    undescribed and passes."""
    if not fused_name:
        return
    undescribed = _undescribed_split(transform, split)
    if any(n > 1 for n in undescribed):
        raise LayoutError(
            f"{key}: its name suggests a fused projection with an undescribed TP split of {list(undescribed)} per "
            f"dim; canonical conversion requires fused_segments where the layer is built"
        )


def check_fused_segments_match(live: LiveTensor, entry: Entry) -> None:
    """Refuse to load a fused weight whose rows would land under the wrong segment.

    When either side declares segments (``FusedSegments``), both must declare the same names, sizes and order on the
    same dim: the planner maps rows through each side's own transform, so it would otherwise copy canonical rows
    ``[k; v]`` into a weight that declares ``(v, k)`` without a word. When neither does, a weight whose name suggests a
    fused projection must leave the same TP split undescribed at save (recorded in the index) and at load: under TP its
    rows are in a per-shard order ([Q_0 K_0 V_0 Q_1 ...]) that nothing describes, and the planner copies them as they
    are, which is right only when the two splits agree. FSDP's split never counts, since it splits rows already in
    canonical order."""
    saved, wanted = entry.fused, live.info.fused
    if saved is None and wanted is None:
        if not live.fused_name:
            return
        before = _undescribed_split(entry.transform, entry.tp_split)
        after = _undescribed_split(live.info.transform, live.info.tp_split)
        if before != after:
            raise LayoutError(
                f"{live.key}: its name suggests a fused projection, but neither the checkpoint nor the live model "
                f"declares its segments: the checkpoint leaves a TP split of {list(before)} per dim undescribed and the "
                f"live model {list(after)}, so its segments would be scrambled. Declare fused_segments where the layer "
                f"is built, or load at the TP size it was saved at"
            )
        return
    if saved == wanted:
        return
    if saved is None:
        raise LayoutError(
            f"{live.key}: the live model declares the fused segments {wanted.describe()}, but the checkpoint records "
            f"none for it, so which of its rows hold which segment is unknown"
        )
    if wanted is None:
        raise LayoutError(
            f"{live.key}: the checkpoint holds the fused segments {saved.describe()}, but the live model declares "
            f"none; declare fused_segments where the layer is built"
        )
    raise LayoutError(
        f"{live.key}: the checkpoint holds the fused segments {saved.describe()}, but the live model declares "
        f"{wanted.describe()}; the fused layout changed since the save, and loading would put rows under the wrong "
        f"segment"
    )


def check_param_groups(optimizer, scalars: dict[str, Any], strict: bool, *, excluded: set[str] = frozenset()) -> None:
    """The live optimizer's param groups must fit the checkpoint's: the same number of groups, and every live member
    of a group (excluding ``excluded``, e.g. frozen parameters under ``trainable_only``) among the checkpoint's members
    of that group. The checkpoint records each group's members over every rank of the saving world (a rank of a
    multi-mesh world holds only its own), so one rank's optimizer may hold fewer (under ``strict``,
    ``check_member_union`` then requires the ranks to hold every one between them), while a param in another group, or
    one the checkpoint never saw, is refused. Checked before any tensor is placed, so a mismatch leaves the model and
    optimizer untouched.

    A checkpoint without optimizer scalars was saved without an optimizer. A strict load refuses it when the live
    optimizer records param groups: an optimizer whose state is scalars only (SGD without momentum, say) would
    otherwise restore nothing without a word. A non-strict load has nothing to check."""
    state = optimizer.get_state_dict()
    live_count = state.get("num_param_groups")
    saved_count = scalars.get("optimizer/num_param_groups")
    if saved_count is None:
        if strict and live_count is not None:
            raise MissingKeyError(
                "the checkpoint holds no optimizer state (no optimizer/num_param_groups); load it with optimizer=None, "
                "or with strict=False to keep the live optimizer's state"
            )
        return
    if live_count is not None and int(saved_count) != int(live_count):
        raise CheckpointError(
            f"the checkpoint has {saved_count} optimizer param groups, the live optimizer {live_count}"
        )
    for group in range(int(saved_count)):
        name = f"param_groups.{group}.params"
        saved, live_members = scalars.get("optimizer/" + name), state.get(name)
        if saved is None or live_members is None:
            lacking = " and ".join(
                side
                for side, members in (("the checkpoint", saved), ("the live optimizer", live_members))
                if members is None
            )
            warnings.warn(
                f"optimizer param group {group}: {lacking} records no member list, so the group's params cannot be "
                f"checked; if they differ, the group's options (learning rate, weight decay, ...) apply to other params",
                stacklevel=3,
            )
            continue
        saved_set = {n for n in saved.split("\n") if n}
        live_set = {n for n in live_members.split("\n") if n and n not in excluded}
        extra = live_set - saved_set
        if extra:
            raise CheckpointError(
                f"optimizer param group {group} holds params the checkpoint's group {group} does not: "
                f"{sorted(extra)[:3]}; build the optimizer with the same param groups"
            )


def live_group_members(optimizer, *, excluded: set[str] = frozenset()) -> dict[str, list[str]]:
    """The live optimizer's members per param group (the group's index as a string), excluding ``excluded``, for
    ``check_member_union``; a group without a member list is left out."""
    state = optimizer.get_state_dict()
    members: dict[str, list[str]] = {}
    for group in range(int(state.get("num_param_groups") or 0)):
        names = state.get(f"param_groups.{group}.params")
        if names is not None:
            members[str(group)] = sorted(n for n in names.split("\n") if n and n not in excluded)
    return members


def check_member_union(scalars: dict[str, Any], live_by_rank: list[dict[str, list[str]]]) -> None:
    """Under ``strict``: the ranks' live members of each param group, together, must be the checkpoint's members of
    that group. A param the checkpoint's group holds and no rank's optimizer holds would otherwise stop being trained
    without a word when the optimizer keeps no per-parameter state (SGD without momentum), since no state tensor of
    it is left over for ``strict`` to refuse. ``live_by_rank`` holds each rank's ``live_group_members``; on one process
    that is its own, and the members must equal the checkpoint's."""
    for group in range(int(scalars.get("optimizer/num_param_groups") or 0)):
        saved = scalars.get(f"optimizer/param_groups.{group}.params")
        lists = [live[str(group)] for live in live_by_rank if str(group) in live]
        if saved is None or not lists:  # no member list to compare: check_param_groups warned
            continue
        missing = {n for n in saved.split("\n") if n} - set().union(*lists)
        if missing:
            raise CheckpointError(
                f"optimizer param group {group}: the checkpoint's group holds params no rank's optimizer holds: "
                f"{sorted(missing)[:3]}; build the optimizer with the same param groups, or load with strict=False"
            )


def is_structural_scalar(key: str) -> bool:
    """A scalar that describes the optimizer's own structure rather than its progress: the parameter names of a
    param group. It is never written back (each rank's optimizer keeps its own list, which on a multi-mesh world
    holds only that rank's parameters); ``check_param_groups`` checks it against the checkpoint's list, the union over
    the saving ranks, before anything is placed."""
    return bool(_PARAM_GROUP_MEMBERS.search(key))


_PARAM_GROUP_MEMBERS = re.compile(r"(^|/)param_groups\.\d+\.params$")


def restore_scalars(optimizer, scalars: dict[str, Any]) -> list[str]:
    """Put the checkpoint's scalars into the optimizer's state dict and re-install it; returns the keys applied.
    Structural scalars (``is_structural_scalar``) keep the live optimizer's own value."""
    if not scalars:
        return []
    state = optimizer.get_state_dict()
    applied: list[str] = []

    def walk(node: dict, path: tuple[str, ...]) -> None:
        for name in list(node):
            child = node[name]
            key = "optimizer/" + "/".join(path + (str(name),))
            if isinstance(child, dict):
                walk(child, path + (str(name),))
            elif is_structural_scalar(key):
                continue
            elif isinstance(child, (bool, int, float, str)) and key in scalars:
                node[name] = bool(scalars[key]) if isinstance(child, bool) else type(child)(scalars[key])
                applied.append(key)

    walk(state, ())
    optimizer.set_state_dict(state)
    return applied


def reshard_fsdp_modules(model) -> list[Any]:
    """Reshard every FSDP module of ``model`` and return their states. A module left gathered by a forward with
    ``reshard_after_forward=False`` holds the full weight while its moments are shards, and its cached shard would
    overwrite whatever is loaded into it at the next backward. Resharding is always safe: ``reshard()`` does nothing to
    a sharded module, and the next forward or backward gathers it again as it does under
    ``reshard_after_forward=True``."""
    states = []
    for _, module in _named_modules(model):
        state = getattr(module, "_fsdp_state", None)
        if state is None:
            continue
        states.append(state)
        module.reshard()  # installed by fully_shard
    return states


def check_fsdp_resharded(model) -> None:
    """Refuse a model with any FSDP module still gathered (``_ShardedState.UNSHARDED``).

    Pure-read APIs such as ``canonical_parameters`` can be called on a subset of ranks, so they must not silently
    reshard (freeing device buffers on one rank alone diverges allocations on a shared mesh)."""
    gathered = []
    for name, module in _named_modules(model):
        state = getattr(module, "_fsdp_state", None)
        if state is None:
            continue
        if state.sharded_state != _ShardedState.SHARDED:
            gathered.append(name or type(module).__name__)
    if gathered:
        raise CheckpointError(
            f"FSDP module(s) {gathered} are still gathered (UNSHARDED); call module.reshard() on every rank "
            f"before calling canonical_parameters()"
        )


def logical_bytes(view: np.ndarray, sizes: tuple[int, ...], itemsize: int) -> np.ndarray:
    """The row-major logical bytes of a shard from its host buffer.

    A row-major host tensor holds exactly its logical bytes: converting to row-major on the host strips the tile
    padding. A buffer of any other size has a padding or sharding this code does not know the layout of, so it is
    refused rather than sliced by a guessed stride."""
    expected = prod(sizes) * itemsize
    if view.nbytes != expected:
        raise CheckpointError(
            f"host buffer of {view.nbytes} bytes is not the {expected} bytes of a {list(sizes)} shard of itemsize "
            f"{itemsize}; its host layout is padded or sharded in a way checkpointing does not handle"
        )
    return view


def check_threads(threads: int | None) -> None:
    if threads is not None and int(threads) < 1:
        raise ValueError(f"threads must be at least 1, got {threads}")


def mesh_device():
    return ttml.autograd.AutoContext.get_instance().get_device()


def local_coords() -> list[tuple[int, ...]]:
    """The mesh coordinates this process holds: every coordinate on a single-host mesh, this host's devices of a
    multi-host mesh. get_local_mesh_coord_range is their bounding box, which also holds other hosts' devices when this
    host's do not form a box, so each coordinate is checked."""
    view = mesh_device().get_view()
    return [tuple(int(x) for x in c) for c in view.get_local_mesh_coord_range() if view.is_local(c)]


def mesh_id() -> int:
    """The id the control plane gave this process's mesh; a plain single-host mesh reports 0."""
    return int(mesh_device().get_system_mesh_id())


def mesh_holding() -> tuple[int, int, int]:
    """This process's mesh id, the mesh's device count and how many of its devices this process holds."""
    return mesh_id(), prod(int(n) for n in mesh_device().shape), len(local_coords())


def rank_record(rank: int, world_rank: int) -> dict:
    """This process's entry of the world record: its ranks, mesh id, the global mesh shape and axis names, and
    the coordinates it holds."""
    device = mesh_device()
    mesh = ttml.maybe_mesh()
    shape = list(mesh.shape) if mesh is not None else list(device.shape)
    axis_names = list(mesh.axis_names) if mesh is not None else [f"_{i}" for i in range(len(shape))]
    return {
        "rank": int(rank),
        "world_rank": int(world_rank),
        "mesh_id": mesh_id(),
        "shape": shape,
        "axis_names": axis_names,
        "local_coords": [list(c) for c in local_coords()],
    }


def check_label_unchanged(live: LiveTensor, when: str) -> None:
    label = label_of(live.tensor.get_value(NATIVE))
    if label != live.info.label:
        raise TopologyError(f"{live.key}: topology label changed {when}: {live.info.label} -> {label}")
