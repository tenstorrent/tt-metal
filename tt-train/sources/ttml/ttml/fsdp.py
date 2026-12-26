# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""torch-style FSDP for TTML.

``fully_shard(module, ...)`` wraps a module in-place so its parameters are
sharded across a mesh axis (by default ``"fsdp"``, kept distinct from the
DDP axis ``"dp"`` so both can coexist on a 2D mesh for hybrid sharded data
parallel). On every forward the module's own parameters are all-gathered,
the original forward runs against the full weights, and on backward the
gradients are reduce-scattered back to shards. Each wrapper has an
``autograd_callback`` node on its forward output (fires as backward-pre,
re-gathers weights and sets aside the gradient shard a previous micro-batch
left) and on its forward input (fires as backward-post, reduce-scatters
grads, adds the set-aside shard and reshards). Accumulated gradients stay
sharded between micro-batches.

Intended usage (PyTorch FSDP2-style root):

    for block in model.blocks:
        ttml.fsdp.fully_shard(block)
    ttml.fsdp.fully_shard(model)  # root: wraps only params NOT owned by a block

Hybrid FSDP + DDP (HSDP) on a 2D mesh ``[D, F]`` with axes
``("dp", "fsdp")``:

    # fully_shard uses axis "fsdp" (default). sync_gradients all-reduces
    # DDP-replicated shards across the "dp" axis; FSDP-sharded params are
    # skipped on the "fsdp" axis (already reduce-scattered in backward-post)
    # but still reduced on the "dp" axis to average across DP replicas.
    # ttml.sync_gradients skips, per parameter, any axis its value is
    # sharded on (backward-post reinstalls the Shard-labelled shard), which
    # is what makes the same single call cover pure DDP, pure FSDP, and HSDP.

Contract:
    * Call ``fully_shard`` BEFORE ``create_optimizer`` so optimizer state
      (``zeros_like(param)``) is sized for the sharded weights.
    * The mesh axis must have the same name on every rank; auto-mode defaults
      to ``"fsdp"``, set up via ``ttml.open_device_mesh`` with that axis name.
    * Non-eltwise optimizers like Muon cannot be used with FSDP-managed
      parameters yet (guarded inside the Muon constructor).
"""

from __future__ import annotations

import re
import warnings
from enum import Enum
from typing import Any, Callable, List, Literal, Optional, Sequence, Tuple, Union

import ttnn

import ttml
from ttml.modules import AbstractModuleBase
from ttml.modules.parameter import Parameter, TensorMetadata, replace_lazy_mapper
from ttml.parallel import partial_axes

# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


class _ShardedState(Enum):
    """Current placement of the managed parameters held by an FSDPState."""

    SHARDED = 0
    UNSHARDED = 1


def _label_partial_axes_replicated(param_tensor: Any, grad: Any) -> None:
    """Label ``grad`` Replicate on the mesh axes its parameter is marked partial on (``ttml.parallel.mark_partial``)."""
    mesh = ttml.mesh()
    axes = [mesh.axis_index(name) for name in partial_axes(param_tensor) if mesh.has_axis(name)]
    if not axes:
        return
    placements = ttml.core.distributed.placements_per_axis(grad)
    for axis in axes:
        placements[axis] = ttnn.PlacementReplicate()
    ttml.core.distributed.set_placements_per_axis(grad, placements)


def _is_fsdp_wrapped_module(module: Any) -> bool:
    return getattr(module, "_fsdp_state", False) and module._fsdp_state is not None


def _get_placements(autograd_tensor: Any) -> List[Any]:
    """Return the tensor's placement on each mesh axis; see :attr:`ttml.Sharding.placements`."""
    return ttml.Sharding.from_tensor(autograd_tensor).placements


def _is_shard(placement: Any) -> bool:
    return isinstance(placement, ttnn.PlacementShard)


def _sharded_tensor_dims(placements: Optional[List[Any]]) -> set:
    """Return the set of tensor dims already sharded on SOME mesh axis."""
    if placements is None:
        return set()
    return {p.dim for p in placements if _is_shard(p)}


def _per_axis_placements(placements: Optional[List[Any]], mesh_shape: Sequence[int], what: str) -> List[Any]:
    """``placements`` per mesh axis; a collapsed ``{N}, [placement]`` is that placement on every axis of size > 1."""
    if placements is None:
        return [ttnn.PlacementReplicate()] * len(mesh_shape)
    if len(placements) == len(mesh_shape):
        return list(placements)
    if len(placements) == 1:
        return [placements[0] if size > 1 else ttnn.PlacementReplicate() for size in mesh_shape]
    raise RuntimeError(
        f"FSDP: {what} has {len(placements)} placements for a {len(mesh_shape)}-axis mesh (placements={placements}). "
        f"Create the parameter with a mapper that has one placement per mesh axis (ttnn.create_mesh_mapper / "
        f"mesh.axis_mapper)."
    )


def _already_fsdp_sharded(placements: Optional[List[Any]], axis_index: int, mesh_shape: Sequence[int]) -> bool:
    return _is_shard(_per_axis_placements(placements, mesh_shape, "parameter topology")[axis_index])


# ---------------------------------------------------------------------------
# FSDPState: per-module state + hooks
# ---------------------------------------------------------------------------


class FSDPState:
    """State holder for a single FSDP shard group.

    One instance lives on the wrapped module as ``module._fsdp_state``. It owns
    the list of parameters that belong to this shard group (i.e. parameters
    registered under this module but NOT already managed by a nested
    FSDPState), and runs pre/post forward/backward hooks against them.
    """

    def __init__(
        self,
        module: AbstractModuleBase,
        mesh_axis: str,
        reshard_after_forward: bool,
        reduce_dtype: Optional[ttnn.DataType],
    ) -> None:
        self.module = module
        self.mesh_axis_name = mesh_axis

        mesh = ttml.mesh()
        self.axis_index = mesh.axis_index(mesh_axis)
        self.axis_size = mesh.axis_size(mesh_axis)
        self.reduce_dtype = reduce_dtype

        self.reshard_after_forward = reshard_after_forward
        self.sharded_state = _ShardedState.SHARDED

        # Each entry: ``(parameter, shard_dim)`` where ``parameter`` is the
        # Python :class:`~ttml.modules.parameter.Parameter` wrapper. Hooks
        # go through ``parameter.peek_tensor()`` — for eager-wrapped models
        # that's the autograd tensor at fully_shard time; for lazy-wrapped
        # ones it resolves after :func:`ttml.materialize_module` runs. Order
        # is stable across unshard/reshard so reducing/gathering pairs line up.
        self.managed: List[Tuple[Parameter, int]] = []

        # Params kept replicated by ``replicate=``: name -> the patterns that matched it.
        # ``ttml.sync_gradients`` averages their grads.
        self.replicated: dict[str, List[str]] = {}

        # id(autograd_tensor) -> cached sharded ttnn::Tensor, populated lazily
        # during the first pre-forward and reused across forwards to avoid a
        # host roundtrip on every reshard.
        self._cached_shards: dict[int, Any] = {}

        # Index into ``managed`` -> the gradient shard a previous micro-batch
        # left, set aside by ``backward_pre`` and added back by ``backward_post``.
        self._accumulated: dict[int, Any] = {}
        # Between ``backward_pre`` and ``backward_post``. A module with several
        # tensor outputs fires ``backward_pre`` once per output; the gradients
        # are set aside at the first. A backward that raises in between leaves
        # both behind; ``drop_unfinished_backward`` clears them.
        self._in_backward = False

        # Dotted names of the linear weights that stay sharded in the forward
        # (``fused_linear=True``): their layer gathers them inside its matmul.
        self.fused_linear: List[str] = []

        # Per-forward stack of ``id(parameter)`` sets for fused weights read via ``Parameter.tensor``.
        self._forward_whole_weights: List[set[int]] = []

    # -- managed-param management --------------------------------------------

    def add_managed_param(self, parameter: Parameter, shard_dim: int) -> None:
        self.managed.append((parameter, shard_dim))

    # -- forward hooks -------------------------------------------------------

    def pre_forward(self) -> None:
        """Gather sharded parameters into their full form (idempotent).

        Fused linear weights stay sharded: their layer's forward gathers them
        inside its matmul.
        """
        if self.sharded_state == _ShardedState.UNSHARDED:
            return
        self._gather_all_params(skip_fused=True)
        self.sharded_state = _ShardedState.UNSHARDED

    def unshard(self) -> None:
        """Gather every managed parameter, fused linear weights included (idempotent)."""
        self._gather_all_params()
        self.sharded_state = _ShardedState.UNSHARDED

    def post_forward(self) -> None:
        """Optionally reshard back to local slice, dropping the full copy.

        If reshard_after_forward is False we simply stay UNSHARDED, and
        backward_pre will see that and not re-gather.
        """
        if not self.reshard_after_forward:
            return
        if self.sharded_state == _ShardedState.SHARDED:
            return
        self._reshard_all_params()
        self.sharded_state = _ShardedState.SHARDED

    # -- backward hooks (fired via autograd_callback) ------------------------

    def backward_pre(self, whole_weights: frozenset[int] = frozenset()) -> None:
        """Called right before the module's internal backward closures run.

        Two responsibilities:

        1. If ``reshard_after_forward`` swapped back to sharded shape between
           forward-post and the backward entering this module, re-gather the
           managed weights. The autograd closures captured a ``weight``
           TensorPtr that at forward time held the gathered value, and their
           ``add_grad`` calls will pass grads of gathered shape into it, so
           ``m_value`` must be gathered for ``add_grad``'s shape check to
           pass. If ``reshard_after_forward`` was False, the module is
           already UNSHARDED and the param gather is skipped.

        2. Gradient accumulation: a managed param whose ``m_grad`` is already
           initialised holds the mean shard a previous micro-batch's
           ``backward_post`` left. That shard is set aside and the grad
           dropped, so the closures build a new gathered-shape grad, and
           ``backward_post`` adds the shard back. Accumulated grads stay
           sharded: no collective is spent on them.
        """
        if self._in_backward:
            return
        # Fused linear weights stay shards: their backward gathers them inside its matmul and leaves a
        # shard-shaped grad (``ttml.ops.linear.sharded_weight_linear``). Ones that this forward invocation
        # read gathered (``whole_weights``) are gathered like the rest. So are all of them when the gradients
        # are reduced in fp32: the fused reduce-scatter sums in bf16, so backward_post reduces their grads.
        fp32_reduce = ttml.core.distributed.resolve_reduce_dtype(self.reduce_dtype) == ttnn.DataType.FLOAT32
        self._gather_all_params(skip_fused=not fp32_reduce, whole_weights=whole_weights)
        self.sharded_state = _ShardedState.UNSHARDED
        self._in_backward = True
        self._set_aside_accumulated_grads()

    def backward_post(self) -> None:
        """Called after all of the module's internal backward closures have run.

        At this point every managed parameter has its ``.grad`` populated at
        gathered shape. We restore the sharded m_value and free the gathered
        weight first, then reduce-scatter each grad into a shard-shaped grad,
        free the gathered grad, and install the shard (``set_grad``'s shape
        check then sees the shard-shaped m_value). A sum in fp32 installs an
        fp32 shard. A shard ``backward_pre`` set aside is installed again and
        the new one added to it with ``add_grad``, which sums the way every
        gradient accumulation does (in fp32 when the set-aside shard is fp32
        or the stored reduce dtype is ``FLOAT32``); a parameter this backward
        didn't reach just gets it back.

        Without a ``reduce_dtype`` from ``fully_shard``, the sum takes the one
        ``create_optimizer`` stored from the training config, read here as the
        DDP sync reads it: this hook first runs in the first backward, after the
        optimizer exists.
        """
        reduce_dtype = ttml.core.distributed.resolve_reduce_dtype(self.reduce_dtype)
        for index, (parameter, shard_dim) in enumerate(self.managed):
            param_tensor = parameter.peek_tensor()
            if not getattr(parameter, "_fsdp_gathered", False):
                # A fused linear weight: its backward ran on the shard and left a shard-shaped grad.
                if param_tensor.is_grad_initialized():
                    _label_partial_axes_replicated(param_tensor, param_tensor.get_grad())
                continue
            # Swap m_value back to the cached shard and free the gathered
            # weight before the grad's reduce-scatter, the peak of this hook:
            # nothing reads the weight from here on, and set_value doesn't
            # check shapes. Freed explicitly, since Python GC may keep the
            # full-size buffer around for too long. Every managed parameter
            # was gathered in backward_pre, so one this backward didn't reach
            # is swapped back too.
            self._reshard_param(parameter)
            accumulated = self._accumulated.pop(index, None)
            if not param_tensor.is_grad_initialized():
                if accumulated is not None:
                    param_tensor.set_grad(accumulated)
                continue

            # The gathered grad is still installed until set_grad below, but
            # nothing reads it after the reduce-scatter's input is made: the
            # fp32 cast when the sum runs in fp32 (the scatter half of
            # core::distributed::synchronize_tensor's fp32 route, written here
            # because FSDP keeps the shard), the grad itself otherwise.
            gathered_grad = param_tensor.get_grad()
            _label_partial_axes_replicated(param_tensor, gathered_grad)
            grad_dtype = gathered_grad.dtype
            to_reduce = gathered_grad
            if reduce_dtype == ttnn.DataType.FLOAT32 and grad_dtype != ttnn.DataType.FLOAT32:
                to_reduce = ttnn.typecast(gathered_grad, ttnn.DataType.FLOAT32)
                ttnn.deallocate(gathered_grad)
            summed = ttml.core.distributed.reduce_scatter(to_reduce, shard_dim, self.axis_index)
            ttnn.deallocate(to_reduce)
            # Mean-reduction: divide by axis_size for the per-shard average, as a
            # DDP all-reduce would. The mean keeps the sum's dtype.
            reduced = ttnn.multiply(summed, 1.0 / float(self.axis_size), dtype=summed.dtype)
            ttnn.deallocate(summed)
            if accumulated is None:
                param_tensor.set_grad(reduced)
            else:
                param_tensor.set_grad(accumulated)
                param_tensor.add_grad(reduced)
            # Free the summed shards before the next parameter's reduce-scatter. Not with ttnn.deallocate:
            # without accumulation ``reduced`` is the installed grad.
            del accumulated, reduced

        self._in_backward = False
        self.sharded_state = _ShardedState.SHARDED

    def drop_unfinished_backward(self) -> None:
        """Forget the set-aside shards and the in-backward flag of a backward that raised before ``backward_post``.

        Called by every forward outside a backward, where neither can belong to a backward still running. Otherwise
        the next ``backward_post`` would add the stale shards to the new gradient, also after ``zero_grad()``, which
        doesn't reach them.
        """
        if not self._in_backward:
            return
        self._in_backward = False
        self._accumulated.clear()
        self._reshard_all_params()
        self.sharded_state = _ShardedState.SHARDED

    # -- low-level helpers ---------------------------------------------------

    def _gather_all_params(self, skip_fused: bool = False, whole_weights: frozenset[int] = frozenset()) -> None:
        """All-gather each managed param's value and swap it into the TensorPtr.

        Params that already hold their gathered value are left alone, and with
        ``skip_fused`` so are the fused linear weights unless listed in
        ``whole_weights`` (weights read through ``Parameter.tensor`` during the
        corresponding forward invocation).

        Does NOT touch ``m_grad``: grads are set aside in
        ``_set_aside_accumulated_grads`` and reduced in ``backward_post``.
        """
        for parameter, shard_dim in self.managed:
            if skip_fused and getattr(parameter, "_fsdp_fused_forward", False) and id(parameter) not in whole_weights:
                continue
            self._gather_param(parameter, shard_dim)

    def _gather_param(self, parameter: Parameter, shard_dim: int) -> None:
        """All-gather one managed param's value into its TensorPtr, unless it holds the gathered value already."""
        if getattr(parameter, "_fsdp_gathered", False):
            return
        param_tensor = parameter.peek_tensor()
        # Cache the shard as stored (NATIVE), so restoring it keeps the parameter's dtype. Gather the bf16 view:
        # forward and backward read it anyway, and it is half the bytes of an fp32 shard.
        self._cached_shards[id(param_tensor)] = param_tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        gathered = ttml.core.distributed.all_gather(param_tensor.get_value(), shard_dim, self.axis_index)
        param_tensor.set_value(gathered)
        parameter._fsdp_gathered = True

    def _gather_on_read(self, parameter: Parameter, shard_dim: int) -> None:
        """Gather a fused linear weight read via ``Parameter.tensor`` and record it for this forward's backward."""
        if self._forward_whole_weights:
            self._gather_param(parameter, shard_dim)
            if ttml.autograd.AutoContext.get_instance().get_gradient_mode() == ttml.autograd.GradMode.ENABLED:
                self._forward_whole_weights[-1].add(id(parameter))
            return
        if getattr(parameter, "_fsdp_gathered", False):
            return
        raise RuntimeError(
            "FSDP: cannot gather a fused linear weight through Parameter.tensor outside its owning "
            "fully_shard wrapper's forward; call the owning module's forward or unshard() it first."
        )

    def _set_aside_accumulated_grads(self) -> None:
        """Move each managed param's ``m_grad`` left by a prior micro-batch's
        ``backward_post`` (a shard) into ``_accumulated``, leaving the grad
        uninitialised for the closures' ``add_grad``."""
        for index, (parameter, _shard_dim) in enumerate(self.managed):
            param_tensor = parameter.peek_tensor()
            if not param_tensor.is_grad_initialized():
                continue
            if not getattr(parameter, "_fsdp_gathered", False):
                # A fused linear weight that stays a shard through this backward: so does its grad.
                continue
            self._accumulated[index] = param_tensor.get_grad()
            param_tensor.reset_grad()

    def _reshard_all_params(self) -> None:
        """Swap managed params back to their cached shard tensors."""
        for parameter, _shard_dim in self.managed:
            if not getattr(parameter, "_fsdp_gathered", False):
                continue
            self._reshard_param(parameter)

    def _reshard_param(self, parameter: Parameter) -> None:
        """Swap a gathered param back to its cached shard and free the gathered value."""
        param_tensor = parameter.peek_tensor()
        shard = self._cached_shards.get(id(param_tensor))
        if shard is None:
            raise RuntimeError("FSDP: managed parameter has no cached shard. This should never happen.")
        gathered = param_tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        param_tensor.set_value(shard)
        parameter._fsdp_gathered = False
        ttnn.deallocate(gathered)


# ---------------------------------------------------------------------------
# Auto shard-dim selection
# ---------------------------------------------------------------------------


def _is_tile_aligned_shard(shape: List[int], dim: int, axis_size: int) -> bool:
    """Whether ``shape[dim]`` splits over ``axis_size`` devices into whole tiles (else CCLs go composite)."""
    if shape[dim] % axis_size != 0:
        return False
    if dim < len(shape) - 2:
        return True
    return (shape[dim] // axis_size) % ttnn.TILE_SIZE == 0


def _pick_shard_dim_from_shape(
    shape: List[int],
    already_sharded: set,
    axis_index: int,
    axis_size: int,
) -> Optional[int]:
    """Shape-only core of :func:`_auto_shard_dim_for_param`, shared by eager and lazy paths."""
    rank = len(shape)
    if rank < 1:
        return None

    # Placements may count dims from the end (``Shard(-1)``); compare as non-negative dims.
    taken = {d % rank for d in already_sharded}
    candidates = []
    if rank >= 2:
        candidates.append(rank - 2)
    candidates.append(rank - 1)
    candidates = [c for c in candidates if c not in taken and shape[c] != 1]
    if not candidates:
        return None

    for cand in candidates:
        if _is_tile_aligned_shard(shape, cand, axis_size):
            return cand
    for cand in candidates:
        if shape[cand] % axis_size == 0:
            return cand
    return candidates[0]


def _placements_from_mapper(mapper: Any) -> Optional[List[Any]]:
    """The placements backing a ``CppTensorToMesh``, or ``None`` for no mapper (replicated).

    The mapper is the ``ttnn.CppTensorToMesh`` returned by
    ``ttml.mesh().axis_mapper(...)`` / ``ttnn.create_mesh_mapper(...)``. C++
    binds ``TensorToMesh::config()`` so we can introspect the original
    ``MeshMapperConfig.placements`` without a side channel on
    :class:`TensorMetadata`.
    """
    if mapper is None:
        return None
    return list(mapper.config().placements)


def _param_shape(parameter: Parameter) -> List[int]:
    """Shape of a Parameter — works for both lazy (``TensorMetadata.shape``)
    and materialized (``autograd_tensor.shape()``) wrappers."""
    inner = parameter.peek_tensor()
    if isinstance(inner, TensorMetadata):
        return list(inner.shape)
    return list(inner.shape())


def _param_placements(parameter: Parameter) -> Optional[List[Any]]:
    inner = parameter.peek_tensor()
    if isinstance(inner, TensorMetadata):
        return _placements_from_mapper(inner.mapper)
    return _get_placements(inner)


def _auto_shard_dim_for_param(parameter: Parameter, axis_index: int, axis_size: int) -> Optional[int]:
    """Pick a shard dim for ``parameter``, or return ``None`` to skip it.

    Rules (shared between lazy and eager paths):
      1. Candidates are ``rank - 2`` (second-to-last dim, ``O`` in TTML's ``[1,1,O,I]``),
         then ``rank - 1`` (last dim), minus dims of size 1 or already sharded on
         another mesh axis (e.g. TP).
      2. Prefer whole-tile shards, then an even split, then the first candidate.
      3. No candidate: return ``None`` and the caller skips the parameter.
         Divisibility is enforced by the caller.

    "Already sharded on another mesh axis" is read from
    ``parameter.tensor.tensor_topology().placements()`` in the eager case and
    from ``parameter.peek_tensor().mapper.config().placements`` in the lazy
    case — same logical question, different source depending on whether the
    tensor exists yet.
    """
    already_sharded = _sharded_tensor_dims(_param_placements(parameter))
    return _pick_shard_dim_from_shape(_param_shape(parameter), already_sharded, axis_index, axis_size)


# Warn once per (shape, dim, axis_size): e.g. Qwen3-32B has 128 identical q/k-norm weights.
_warned_misaligned: set = set()


def _warn_misaligned_shard(rel_name: str, shape: List[int], dim: int, axis_size: int) -> None:
    key = (tuple(shape), dim, axis_size)
    if key in _warned_misaligned:
        return
    _warned_misaligned.add(key)
    warnings.warn(
        f"FSDP: {rel_name!r} {shape} has sub-tile shards on dim {dim}; "
        f"its CCLs will use the slower composite path. Reported once per shape, shard dim, and axis size.",
        stacklevel=3,
    )


# ---------------------------------------------------------------------------
# Parameter collection: FSDP2 root semantics
# ---------------------------------------------------------------------------


def _root_owned_modules(module: AbstractModuleBase):
    """Yield ``(dotted_name, submodule)`` for ``module`` and every submodule of it that no nested
    ``fully_shard``-wrapped submodule owns."""
    fsdp_modules: set = set()
    fsdp_prefixes: List[str] = []
    for name, child in module.named_modules():
        if child is module:
            continue
        if _is_fsdp_wrapped_module(child):
            fsdp_modules.add(id(child))
            fsdp_prefixes.append(name + ".")

    for prefix, mod in module.named_modules():
        # Skip the wrapped sub-module roots themselves AND any of their
        # descendants. ``fsdp_prefixes`` items end in ".", so descendant paths
        # like "blocks.0.attention" startswith "blocks.0." (excluded) but
        # sibling paths like "blocks.10..." don't startswith "blocks.1.".
        if id(mod) in fsdp_modules:
            continue
        if any(prefix.startswith(p) for p in fsdp_prefixes):
            continue
        yield prefix, mod


def _collect_root_param_wrappers(module: AbstractModuleBase) -> List[Tuple[List[str], Parameter]]:
    """Return ``[(dotted_names, Parameter), ...]`` for every Python
    :class:`~ttml.modules.parameter.Parameter` owned by ``module`` but NOT by
    any nested ``fully_shard``-wrapped submodule.

    Walking Python ``Parameter`` wrappers (rather than C++-registered autograd
    tensors via ``module.named_parameters()``) lets the same code handle both
    eager and lazy models: lazy params aren't C++-registered until
    :func:`ttml.materialize_module` runs, so ``named_parameters()`` returns
    nothing for them. ``Parameter.tensor`` then resolves to the autograd
    tensor in either case (raising for still-lazy ones, which we never hold
    past materialize time).

    Dedup is by ``Parameter`` identity, so weight-tied references (one
    ``Parameter`` referenced under multiple attribute names) count once;
    ``dotted_names`` lists every such alias visible to ``module``.
    Implicitly assumes every parameter the model owns is exposed via a Python
    ``Parameter`` wrapper — true for every model in ``ttml.models``.
    """
    names_by_id: dict[int, List[str]] = {}
    out: List[Tuple[List[str], Parameter]] = []
    for prefix, mod in _root_owned_modules(module):
        for attr_name, val in list(mod.__dict__.items()):
            if not isinstance(val, Parameter):
                continue
            full_name = f"{prefix}.{attr_name}" if prefix else attr_name
            if id(val) in names_by_id:
                names_by_id[id(val)].append(full_name)
                continue
            names_by_id[id(val)] = [full_name]
            out.append((names_by_id[id(val)], val))
    return out


# ---------------------------------------------------------------------------
# Sharding: replicated → local shard (stays on device via reduce_scatter trick)
# ---------------------------------------------------------------------------


def _shard_replicated_param(
    autograd_tensor: Any,
    shard_dim: int,
    axis_index: int,
    axis_size: int,
) -> Any:
    """Reshape a tensor's distribution to add Shard{shard_dim} on the FSDP axis,
    preserving any existing sharding on other mesh axes (e.g. TP).

    Approach: aggregate the tensor's data to host via a multi-axis composer,
    then redistribute with a new mapper whose placements are the original
    placements with the FSDP axis swapped from Replicate to Shard{shard_dim}.
    # TODO: This is very slow. Need lazy init to shard once on creation,
    # or at least a device-side slice-per-device op.

    Returns the new ttnn tensor (the caller is responsible for swapping it
    into the autograd::Tensor via ``set_value``).
    """
    device = ttml.autograd.AutoContext.get_instance().get_device()
    mesh_shape = ttml.mesh().shape

    placements = _per_axis_placements(_get_placements(autograd_tensor), mesh_shape, "parameter topology")

    # Build a multi-axis composer that gathers the tensor onto host:
    #   - For each Shard{tdim} axis, concat along tdim (gather the shards).
    #   - For each Replicate axis, all shards along it are identical; the
    #     composer doesn't have a "Replicate" placement, just a concat dim
    #     per axis. We pick any tensor dim NOT already taken by another
    #     axis and slice the resulting duplicates off afterwards.
    # MeshComposerConfig requires every concat dim to be UNIQUE, so we
    # build the assignment carefully: sharded axes claim their tdim first,
    # then replicate axes get successive unused dims.
    rank = autograd_tensor.get_rank()
    original_shape = list(autograd_tensor.shape())
    sharded_tensor_dims = {p.dim for p in placements if isinstance(p, ttnn.PlacementShard)}
    available_for_replicate = [d for d in range(rank) if d not in sharded_tensor_dims]

    composer_dims: List[int] = []
    replicate_dims_used: List[Tuple[int, int]] = []  # (tensor_dim, original_size)
    next_replicate_idx = 0
    for placement in placements:
        if isinstance(placement, ttnn.PlacementShard):
            composer_dims.append(placement.dim)
        else:
            if next_replicate_idx >= len(available_for_replicate):
                raise RuntimeError(
                    f"FSDP: tensor of rank {rank} has too many Replicate mesh "
                    f"axes to assign unique compose dims (placements={placements}, "
                    f"mesh_shape={list(mesh_shape)}). The fix is to add a "
                    f"slice-per-device op so we don't need to roundtrip via host."
                )
            d = available_for_replicate[next_replicate_idx]
            composer_dims.append(d)
            replicate_dims_used.append((d, original_shape[d]))
            next_replicate_idx += 1

    composer = ttnn.create_mesh_composer(device, ttnn.MeshComposerConfig(composer_dims))
    full_np = autograd_tensor.to_numpy(composer=composer)

    if replicate_dims_used:
        # Each replicate axis stacked the tensor mesh_shape[axis] times along
        # its assigned dim. Slice each stacking dim back to the original size
        # to recover one canonical copy. (Sharded axes don't need slicing —
        # concat across N shards along a dim of (size/N) gives back size.)
        slicer: List[Any] = [slice(None)] * full_np.ndim
        for tensor_dim, original_size in replicate_dims_used:
            slicer[tensor_dim] = slice(0, original_size)
        full_np = full_np[tuple(slicer)]

    # New placements: keep existing sharding on every other axis (e.g. TP),
    # install Shard{shard_dim} on the FSDP axis. fully_shard's pre-call
    # check already verified that ``placements[axis_index]`` was Replicate.
    new_placements = list(placements)
    if new_placements[axis_index] != ttnn.PlacementReplicate():
        raise RuntimeError(
            f"FSDP: tensor of rank {rank} is already sharded on axis {axis_index} (placements={placements})."
        )
    new_placements[axis_index] = ttnn.PlacementShard(shard_dim)
    new_mapper = ttnn.create_mesh_mapper(device, ttnn.MeshMapperConfig(new_placements))

    # Redistribute in the dtype the parameter is stored in. to_numpy gave a
    # float32 array; from_numpy converts it back during host→device.
    new_at = ttml.autograd.Tensor.from_numpy(full_np, ttnn.Layout.TILE, autograd_tensor.dtype(), new_mapper)
    return new_at.get_value(ttml.autograd.PreferredPrecision.NATIVE)


def _shard_lazy_param(
    parameter: Parameter,
    shard_dim: int,
    axis_index: int,
    mesh_shape: Sequence[int],
) -> None:
    """Install ``Shard{shard_dim}`` on the FSDP axis of a *lazy* parameter's mapper.

    Replaces the parameter's :class:`TensorMetadata` mapper with a fresh one
    whose placements equal the existing placements (e.g. TP's
    ``Shard{2}/Shard{3}`` on the ``"tp"`` axis, read back via
    ``mapper.config().placements``) plus ``Shard{shard_dim}`` on the FSDP
    axis. When :func:`ttml.materialize_module` later runs, the parameter is
    allocated already FSDP-sharded — never going through the full-tensor host
    roundtrip the eager :func:`_shard_replicated_param` does, and never
    holding the gathered tensor in DRAM.
    """
    meta = parameter.peek_tensor()
    assert isinstance(meta, TensorMetadata)

    # Existing placements (from TP-aware modules' mappers), or all-Replicate
    # when the param has no explicit mapper.
    new_placements: List[Any] = _per_axis_placements(_placements_from_mapper(meta.mapper), mesh_shape, "lazy mapper")

    if isinstance(new_placements[axis_index], ttnn.PlacementShard):
        raise RuntimeError(
            f"FSDP: lazy parameter is already sharded on mesh axis {axis_index} "
            f"(placements={new_placements}). FSDP cannot layer a second shard "
            f"on the same axis."
        )
    new_placements[axis_index] = ttnn.PlacementShard(shard_dim)

    device = ttml.autograd.AutoContext.get_instance().get_device()
    new_mapper = ttnn.create_mesh_mapper(device, ttnn.MeshMapperConfig(new_placements))
    replace_lazy_mapper(parameter, new_mapper)


def _shard_eager_param(
    parameter: Parameter,
    shard_dim: int,
    axis_index: int,
    axis_size: int,
    mesh_axis_name: str,
    mesh_shape: Sequence[int],
) -> None:
    """Eager-path counterpart to :func:`_shard_lazy_param`.

    Host-roundtrips ``parameter.tensor`` via :func:`_shard_replicated_param`
    and swaps the result into the autograd tensor in place. Errors if the
    tensor is already sharded on the FSDP axis (e.g. if some upstream code
    layered TP onto this same axis).
    """
    param_tensor = parameter.peek_tensor()
    placements = _get_placements(param_tensor)
    if _already_fsdp_sharded(placements, axis_index, mesh_shape):
        raise RuntimeError(
            f"Parameter is already sharded on mesh axis {mesh_axis_name!r} "
            f"(placements={placements}). FSDP cannot layer a second shard on "
            f"the same axis."
        )
    sharded = _shard_replicated_param(param_tensor, shard_dim, axis_index, axis_size)
    param_tensor.set_value(sharded)


# ---------------------------------------------------------------------------
# Forward monkey-patching
# ---------------------------------------------------------------------------


def _wrap_forward(module: AbstractModuleBase) -> None:
    """Replace ``module.forward`` with an FSDP-aware version (idempotent guard).

    The wrapped forward:
      0. Outside a backward, calls ``drop_unfinished_backward``: what a
         backward that raised left behind must not reach the next one.
      1. Calls ``pre_forward`` (unshard managed params).
      2. Wraps the first tensor argument in ``autograd_callback`` whose
         callback is ``backward_post`` — fires late in backward topo order.
      3. Calls the original forward.
      4. Wraps the autograd::Tensor return in another ``autograd_callback``
         whose callback is ``backward_pre`` — fires early in backward.
      5. Calls ``post_forward`` (optional reshard), except in a recompute: a
         forward run with gradients enabled while a backward is in progress,
         as the memory-efficient runner's gradient checkpointing runs one.
         The module's backward follows it at once, so the weights stay
         gathered for it and ``backward_pre`` finds them gathered: two
         all-gathers per parameter per micro-batch instead of three.
    """
    state: FSDPState = module._fsdp_state  # set by fully_shard before us
    original_forward = module.forward

    def new_forward(*args, **kwargs):
        context = ttml.autograd.AutoContext.get_instance()
        in_backward = context.is_backward_in_progress()
        recompute = in_backward and context.get_gradient_mode() == ttml.autograd.GradMode.ENABLED
        if not in_backward:
            state.drop_unfinished_backward()
        state.pre_forward()  # Unshard managed params.

        # TODO: This is quite hacky. We should probably redesign the autograd graph
        # to support this properly.
        # Wrap the first autograd.Tensor we find; the backward_post callback
        # will fire AFTER all the module's internal backward closures have run.
        new_args = list(args)
        wrapped_input = False
        for idx, arg in enumerate(new_args):
            if isinstance(arg, ttml.autograd.Tensor):
                new_args[idx] = ttml.autograd.callback(arg, state.backward_post)
                wrapped_input = True
                break
        if not wrapped_input:
            for key, value in kwargs.items():
                if isinstance(value, ttml.autograd.Tensor):
                    kwargs[key] = ttml.autograd.callback(value, state.backward_post)
                    wrapped_input = True
                    break

        if not wrapped_input:
            raise RuntimeError("No input tensor found to wrap with backward_post callback.")

        whole_weights: set[int] = set()
        state._forward_whole_weights.append(whole_weights)
        try:
            out = original_forward(*new_args, **kwargs)
        finally:
            state._forward_whole_weights.pop()

        captured_whole = frozenset(whole_weights)

        def _backward_pre() -> None:
            state.backward_pre(captured_whole)

        # Wrap the output so backward_pre fires BEFORE internal bwd closures.
        if isinstance(out, ttml.autograd.Tensor):
            out = ttml.autograd.callback(out, _backward_pre)
        elif isinstance(out, tuple):
            out = tuple(
                ttml.autograd.callback(o, _backward_pre) if isinstance(o, ttml.autograd.Tensor) else o for o in out
            )

        if not recompute:
            state.post_forward()
        return out

    module.forward = new_forward


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fully_shard(
    module: AbstractModuleBase,
    shard_dim: Union[int, Literal["auto"]] = "auto",
    mesh_axis: str = "fsdp",
    reshard_after_forward: bool = True,
    replicate: Sequence[str] = (),
    *,
    reduce_dtype: Optional[ttnn.DataType] = None,
    fused_linear: bool = False,
) -> AbstractModuleBase:
    """Wrap ``module`` with torch-style FSDP in place.

    Parameters directly owned by ``module`` (and by its non-FSDP descendants)
    are sharded along ``mesh_axis``; nested ``fully_shard``-ed submodules are
    left alone (they handle their own shard group).

    Args:
        module: An ``AbstractModuleBase`` instance to wrap.
        shard_dim: Tensor dim to shard along, or ``"auto"`` (default).
            Auto picks ``rank-2`` or ``rank-1`` (second-to-last or last dim),
            preferring whole-tile shards and skipping dims of size 1 or already
            sharded by another mesh axis (e.g. TP).
            Parameters with no usable dim, or whose chosen dim isn't divisible by the
            axis size, stay replicated with a warning. Parameters whose shards aren't
            whole tiles are still sharded, with one warning per shape, shard dim
            and axis size.
        mesh_axis: Name of the mesh axis to shard across. Defaults to ``"fsdp"``
        reshard_after_forward: If ``True`` (default), the module's weights
            are resharded between forward and backward (after forward) to keep peak memory
            low; the backward-pre callback re-gathers just in time. If ``False``, weights stay gathered.
            # TODO: Try this on the last block
        replicate: Regex patterns of parameters to keep replicated instead of sharding,
            for params too small to shard into whole tiles. Each is searched for
            (``re.search``) in the parameter's dotted names relative to ``module``; a
            tied parameter matches if any of its names does.
            Raises if a matched parameter is already sharded on
            ``mesh_axis``.
        reduce_dtype: The dtype the gradients are reduce-scattered in, as ``ttml.sync_gradients`` takes it:
            ``ttnn.DataType.FLOAT32`` sums and averages in fp32 and keeps the mean shard in fp32.
            During backward it holds an fp32 copy of each gathered gradient plus the reduce-scatter's working buffer,
            allocated in that fp32 dtype at the input's size (twice that on a line): about 12 bytes per gathered
            element on a line, against 6 for the bf16 sum. ``None``
            takes the training config's ``precision.reduce_dtype`` that ``create_optimizer`` stores
            (``AutoContext.get_gradient_reduce_dtype``), read when the backward hook runs, as ``ttml.sync_gradients``
            does; with no default stored either, it sums in each gradient's own dtype. A value passed here applies to
            the parameters this call shards and wins over the stored one.
        fused_linear: If ``True``, the weights of ``LinearLayer``, ``RowParallelLinear`` and
            ``ColumnParallelLinear`` modules stay sharded in the forward and in the backward, and
            the layer gathers them over fabric while its matmuls run
            (``ttml.ops.linear.sharded_weight_linear``) instead of FSDP gathering them first. The
            layer's backward also reduce-scatters such a weight's gradient back to shards. A weight
            that another mesh axis shards on its other dim (TP) qualifies: each device gathers
            along ``mesh_axis`` only. Other weights, and linear weights the op cannot take
            (shards that aren't whole tiles; tied weights), are gathered before the forward as
            usual.
    Returns:
        ``module`` (modified in place).
    """
    ttml.core.distributed.check_reduce_dtype(reduce_dtype)
    if _is_fsdp_wrapped_module(module):
        raise RuntimeError(f"Module {module.get_name()!r} already wrapped with fully_shard.")
    replicate_res = _compile_replicate_patterns(replicate)

    mesh = ttml.mesh()
    if not mesh.has_axis(mesh_axis):
        raise RuntimeError(f"Mesh has no axis named {mesh_axis!r}; available: {mesh.axis_names}. ")

    axis_size = mesh.axis_size(mesh_axis)
    axis_index = mesh.axis_index(mesh_axis)
    if axis_size <= 1:
        # No sharding possible/needed. Don't wrap; behaves like an identity.
        warnings.warn(
            f"fully_shard called with axis {mesh_axis!r} of size {axis_size}; " "leaving module unchanged.",
            stacklevel=2,
        )
        return module

    state = FSDPState(
        module, mesh_axis=mesh_axis, reshard_after_forward=reshard_after_forward, reduce_dtype=reduce_dtype
    )
    module._fsdp_state = state

    mesh_shape = mesh.shape
    linear_weights = _linear_layer_weights(module) if fused_linear else set()

    # Walk Python ``Parameter`` wrappers (one collector for both eager and
    # lazy models — see ``_collect_root_param_wrappers``). For each, decide
    # the shard dim from shape + existing placements, then dispatch to either
    # ``_shard_lazy_param`` (rewrites the mapper so materialize allocates
    # already-sharded — required for ~70B models) or ``_shard_eager_param``
    # (host-roundtrips the materialized tensor).
    for names, parameter in _collect_root_param_wrappers(module):
        rel_name = names[0]
        # Already claimed by another wrapper (e.g. tied weight sharded or
        # kept replicated by an inner block's FSDPState).
        if getattr(parameter, "_fsdp_managed", False) or getattr(parameter, "_fsdp_replicated", False):
            continue
        # Match every alias of a tied parameter, not just the first-seen one.
        matched = _matching_replicate_patterns(names, replicate_res)
        if matched:
            if _already_fsdp_sharded(_param_placements(parameter), axis_index, mesh_shape):
                raise RuntimeError(
                    f"replicate: parameter {rel_name!r} (matched by {matched}) is already sharded on mesh "
                    f"axis {mesh_axis!r}, so it cannot be kept replicated on it."
                )
            state.replicated[rel_name] = matched
            # Claims the parameter so outer wrappers don't shard it through another alias.
            parameter._fsdp_replicated = True
            continue

        shape = _param_shape(parameter)
        if shard_dim == "auto":
            chosen = _auto_shard_dim_for_param(parameter, axis_index, axis_size)
        else:
            rank = len(shape)
            chosen = int(shard_dim)
            if chosen < 0:
                chosen = rank + chosen
            if not 0 <= chosen < rank:
                raise RuntimeError(
                    f"Invalid shard_dim {shard_dim!r} for parameter {rel_name!r} "
                    f"(rank {rank}): normalized dim {chosen} is out of range "
                    f"[0, {rank})."
                )

        if chosen is None:
            warnings.warn(
                f"Skipping FSDP sharding for parameter {rel_name!r} "
                f"(shape {shape}): no suitable shard dim could be auto-selected.",
                stacklevel=2,
            )
            continue
        if shape[chosen] % axis_size != 0:
            warnings.warn(
                f"Skipping FSDP sharding for parameter {rel_name!r} "
                f"(shape {shape}): chosen dim {chosen} has size {shape[chosen]} "
                f"which is not divisible by FSDP axis size {axis_size}.",
                stacklevel=2,
            )
            continue
        tile_aligned = _is_tile_aligned_shard(shape, chosen, axis_size)
        if not tile_aligned:
            _warn_misaligned_shard(rel_name, shape, chosen, axis_size)

        if isinstance(parameter.peek_tensor(), TensorMetadata):
            _shard_lazy_param(parameter, chosen, axis_index, mesh_shape)
        else:
            _shard_eager_param(parameter, chosen, axis_index, axis_size, mesh_axis, mesh_shape)

        state.add_managed_param(parameter, chosen)
        _mark_fsdp_managed(parameter, chosen, axis_index)
        if id(parameter) in linear_weights and _mark_fused_linear_weight(
            parameter, state, names, shape, chosen, tile_aligned
        ):
            state.fused_linear.append(rel_name)

    _wrap_forward(module)

    # Expose convenience handles.
    def _unshard() -> None:
        state.unshard()

    def _reshard() -> None:
        # Manual reshard outside the training loop; safe only when no grads in flight.
        # No early return when SHARDED: a fused linear weight may have been gathered by a read since.
        state._reshard_all_params()
        state.sharded_state = _ShardedState.SHARDED

    module.unshard = _unshard  # type: ignore[attr-defined]
    module.reshard = _reshard  # type: ignore[attr-defined]

    return module


def _mark_fsdp_managed(parameter: Parameter, shard_dim: int, axis_index: int) -> None:
    """Tag a Parameter wrapper as FSDP-managed and mirror the marker to its
    underlying autograd tensor.

    The wrapper-side marker is used by ``fully_shard``'s own dedup (so a
    second pass can skip already-managed wrappers, e.g. tied weights). The
    tensor-side marker is what downstream infra — the Muon guard,
    ``ttml.fsdp.is_fsdp_managed`` — looks at, since it iterates
    ``model.parameters()`` (autograd tensors).

    For eager wraps the autograd tensor exists already and the mirror runs
    immediately. For lazy wraps the tensor doesn't exist yet, so the mirror
    is deferred via :meth:`Parameter.add_post_materialize_callback`; it fires
    inside :func:`ttml.materialize_module` right after the tensor is bound.
    Either way, ``materialize_module`` itself stays FSDP-agnostic — the
    FSDP-specific logic lives entirely in this file.
    """
    parameter._fsdp_managed = True
    parameter._fsdp_shard_dim = int(shard_dim)
    parameter._fsdp_axis = int(axis_index)

    def _mirror_to_tensor(p: Parameter) -> None:
        t = p.peek_tensor()
        t._fsdp_managed = True
        t._fsdp_shard_dim = int(shard_dim)
        t._fsdp_axis = int(axis_index)

    parameter.add_post_materialize_callback(_mirror_to_tensor)


def _linear_layer_weights(module: AbstractModuleBase) -> set:
    """ids of the weight ``Parameter`` of every ``LinearLayer``, ``RowParallelLinear`` and ``ColumnParallelLinear``
    that ``module`` owns outside nested ``fully_shard``-wrapped submodules."""
    from ttml.modules.linear import ColumnParallelLinear, LinearLayer, RowParallelLinear

    return {
        id(mod.weight)
        for _, mod in _root_owned_modules(module)
        if type(mod) in (LinearLayer, RowParallelLinear, ColumnParallelLinear)
    }


def _mark_fused_linear_weight(
    parameter: Parameter,
    state: FSDPState,
    names: List[str],
    shape: List[int],
    shard_dim: int,
    tile_aligned: bool,
) -> bool:
    """Mark a linear layer's weight for ``sharded_weight_linear`` if the op can take it; return whether it did.

    A weight of a ``LinearLayer``, a ``RowParallelLinear`` or a ``ColumnParallelLinear`` qualifies if
    this ``fully_shard`` call sharded it along its output features (dim -2) or its input features (dim -1) into
    whole tiles, it is a matrix (leading dims 1), and no other attribute refers to it. The forward hooks then leave
    it sharded and the layer gathers it inside its matmul, along the dim recorded in ``_fsdp_fused_dim``.

    Another mesh axis may shard the weight too, on the other dim: FSDP never picks a dim another axis holds. Under
    TP x FSDP, TP holds the input features of a ``RowParallelLinear``, so FSDP shards its output features, and TP
    holds the output features of a ``ColumnParallelLinear``, so FSDP shards its input features. Either way every
    device gathers its TP shard along the FSDP axis.

    Code that reads such a weight through ``Parameter.tensor`` instead of calling the layer (a fused MLP op, for
    one) still gets the whole weight: the read gathers it, its backward runs on the whole weight too, and the next
    reshard puts the shard back.
    """
    if len(names) != 1 or not tile_aligned:
        return False
    if shard_dim < len(shape) - 2 or any(size != 1 for size in shape[:-2]):
        return False
    parameter._fsdp_fused_forward = True
    parameter._fsdp_fused_dim = shard_dim - len(shape)
    parameter._pre_tensor_access = lambda p, shard_dim=shard_dim: state._gather_on_read(p, shard_dim)
    return True


def fused_linear_parameters(module: AbstractModuleBase) -> List[str]:
    """Dotted names (relative to ``module``) of the linear weights ``fused_linear=True`` left to their layers."""
    out: List[str] = []
    for name, child in module.named_modules():
        if _is_fsdp_wrapped_module(child):
            out.extend(f"{name}.{param}" if name else param for param in child._fsdp_state.fused_linear)
    return sorted(out)


def _compile_replicate_patterns(patterns: Sequence[str], what: str = "replicate") -> List[re.Pattern]:
    """Compile ``replicate`` patterns, raising if they aren't a list of usable regex strings.

    A pattern that matches the empty string (e.g. ``""`` or ``"q_norm|"``) matches every name, which
    would keep the whole model replicated, so it is rejected. ``what`` names the setting in errors.
    """
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise TypeError(f"{what} must be a list of regex patterns, got {patterns!r}")
    compiled = []
    for p in patterns:
        if not isinstance(p, str):
            raise TypeError(f"{what} patterns must be strings, got {p!r}")
        try:
            pattern = re.compile(p)
        except re.error as e:
            raise ValueError(f"{what}: invalid pattern {p!r}: {e}") from e
        if pattern.search(""):
            raise ValueError(f"{what}: pattern {p!r} matches the empty string, so it would match every parameter")
        compiled.append(pattern)
    return compiled


def _matching_replicate_patterns(names: Union[str, Sequence[str]], patterns: Sequence[re.Pattern]) -> List[str]:
    """Return the patterns found by ``re.search`` in ``names`` (one name, or all aliases of a tied parameter)."""
    if isinstance(names, str):
        names = [names]
    return [p.pattern for p in patterns if any(p.search(n) for n in names)]


def replicated_parameters(module: AbstractModuleBase) -> dict[str, List[str]]:
    """Return ``{name: matching patterns}`` for every parameter ``replicate=`` kept replicated under ``module``."""
    out: dict[str, List[str]] = {}
    for prefix, mod in module.named_modules():
        if _is_fsdp_wrapped_module(mod):
            for name, patterns in mod._fsdp_state.replicated.items():
                out[f"{prefix}.{name}" if prefix else name] = list(patterns)
    return out


def unmatched_replicate_patterns(module: AbstractModuleBase, patterns: Sequence[str]) -> List[str]:
    """Return the ``patterns`` that kept no parameter under ``module`` replicated."""
    if not any(_is_fsdp_wrapped_module(mod) for _, mod in module.named_modules()):
        return []
    matched = {p for ps in replicated_parameters(module).values() for p in ps}
    return [p for p in patterns if p not in matched]


def is_fsdp_managed(param_tensor: Any) -> bool:
    """Return True if ``param_tensor`` was sharded by an ``fully_shard`` call."""
    if getattr(param_tensor, "_fsdp_managed", False):
        return True
    return False


def fsdp_axis_of(param_tensor: Any) -> Optional[int]:
    """Mesh axis index on which this parameter is FSDP-sharded, or None."""
    if hasattr(param_tensor, "_fsdp_axis"):
        return int(param_tensor._fsdp_axis)
    return None


__all__ = [
    "fully_shard",
    "FSDPState",
    "is_fsdp_managed",
    "replicated_parameters",
    "unmatched_replicate_patterns",
    "fused_linear_parameters",
    "fsdp_axis_of",
]
