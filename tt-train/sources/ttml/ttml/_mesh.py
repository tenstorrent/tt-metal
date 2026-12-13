# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import functools, operator, os, re, warnings
from typing import Iterable
import ttnn
import ttml
from .parallel import partial_axes


def prod(x: Iterable[int]) -> int:
    return functools.reduce(operator.mul, x, 1)


class Mesh:
    """Named multi-dimensional device mesh.

    Maps a flat set of devices onto a logical grid where each axis has a name
    (e.g. ``("dp", "tp")``).  Axis names are used throughout the TP/DP stack to
    look up shard dimensions, communicate across the correct device subset, etc.
    """

    shape: tuple[int, ...]
    axis_names: tuple[str, ...]
    _axis_map: dict[str, int]

    def __init__(self, shape: tuple[int, ...], axis_names: tuple[str, ...]):
        if len(shape) != len(axis_names):
            raise ValueError("each axis in a mesh must have an assigned name")

        self.shape = shape
        self.axis_names = axis_names
        self._axis_map = {name: i for i, name in enumerate(axis_names)}

    def num_devices(self) -> int:
        return prod(self.shape)

    def has_axis(self, name: str) -> bool:
        return name in self._axis_map

    def axis_size(self, name: str) -> int:
        return self.shape[self.axis_index(name)]

    def axis_index(self, name: str) -> int:
        if not name in self._axis_map:
            msg = (
                f"Mesh has no axis named '{name}'.\n"
                + f"  Shape: {self.shape}\n"
                + f"  Axis names: {self.axis_names}\n"
            )
            raise RuntimeError(msg)
        return self._axis_map[name]

    def axis_mapper(self, name: str, tdim: int) -> ttnn.CppTensorToMesh:
        """Return a mapper that shards a tensor along ``tdim`` across the named mesh axis.

        The mapper is passed to ``Tensor.from_numpy`` (or an initializer's ``mapper``
        kwarg) so that each device in the mesh receives the appropriate slice of the
        full tensor.
        """
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        cluster_axis = self.axis_index(name)
        return ttml.core.distributed.shard_tensor_to_mesh_mapper(dev, tdim, cluster_axis)

    def axis_mapper_config(self, name: str, tdim: int) -> ttnn.MeshMapperConfig:
        """Return a MeshMapperConfig that shards along ``tdim`` across the named mesh axis."""
        cluster_axis = self.axis_index(name)
        placements = [ttnn.PlacementReplicate() for _ in self.shape]
        placements[cluster_axis] = ttnn.PlacementShard(tdim)
        return ttnn.MeshMapperConfig(placements)


# Mirrors get_max_dimensions_for_architecture() in tt_metal/fabric/mesh_graph_descriptor.cpp
_ARCH_MAX_DIMS = {"WORMHOLE_B0": 2, "BLACKHOLE": 3}


def _validate_mgd(mesh: Mesh) -> None:
    """Validate that the requested Mesh is consistent with the Mesh Graph Descriptor (MGD) file.

    Three checks are performed:
      1. dims — the MGD device_topology dims must match ``mesh.shape`` exactly.
      2. arch — the mesh dimensionality must not exceed the architecture's maximum.
      3. topology — any axis named ``"dp"`` must use RING topology in the MGD.
    """
    mgd_path = os.environ.get("TT_MESH_GRAPH_DESC_PATH")
    if not mgd_path:
        print("WARNING: TT_MESH_GRAPH_DESC_PATH not set, skipping MGD validation")
        return
    if not os.path.isfile(mgd_path):
        print(f"WARNING: MGD file not found: {mgd_path}, skipping validation")
        return

    with open(mgd_path) as f:
        content = f.read()

    # Multi-host MGDs have multiple mesh_descriptors blocks; per-mesh dims don't
    # represent the full cluster topology, so validation would be misleading.
    mesh_descriptor_count = content.count("mesh_descriptors {")
    if mesh_descriptor_count > 1:
        print(
            f"WARNING: MGD file has {mesh_descriptor_count} mesh_descriptors "
            f"(multi-host config); per-mesh validation not supported, skipping."
        )
        return

    dims_match = re.search(r"device_topology\s*\{[^}]*dims\s*:\s*\[\s*([\d\s,]+)\]", content)
    if not dims_match:
        print(f"WARNING: Could not parse dims from MGD file: {mgd_path}")
        return

    mgd_dims = [int(d) for d in (d.strip() for d in dims_match.group(1).split(",")) if d]
    if list(mgd_dims) != list(mesh.shape):
        raise RuntimeError(
            f"Mesh shape mismatch!\n"
            f"  Requested mesh shape: {list(mesh.shape)}\n"
            f"  MGD device_topology dims: {mgd_dims}\n"
            f"Please ensure your mesh dimensions match the MGD file."
        )

    arch_match = re.search(r"\barch\s*:\s*(\w+)", content)
    if arch_match:
        arch = arch_match.group(1)
        max_dims = _ARCH_MAX_DIMS.get(arch)
        if max_dims is not None and len(mesh.shape) > max_dims:
            raise RuntimeError(
                f"Mesh has {len(mesh.shape)} dimensions but arch {arch} "
                f"supports at most {max_dims}.\n"
                f"  Mesh shape: {list(mesh.shape)}\n"
                f"  MGD file: {mgd_path}"
            )

    types_match = re.search(r"device_topology\s*\{[^}]*dim_types\s*:\s*\[\s*([A-Z_,\s]+)\]", content)
    if types_match:
        dim_types = [t for t in (t.strip() for t in types_match.group(1).split(",")) if t]
        if len(dim_types) != len(mgd_dims):
            raise RuntimeError(
                f"Malformed MGD: dim_types has {len(dim_types)} entries "
                f"but dims has {len(mgd_dims)}.\n"
                f"  MGD file: {mgd_path}"
            )

    print(f"MGD validated: dims={mgd_dims}, file={mgd_path}")


_mesh: Mesh | None = None


def open_device_mesh(
    mesh: tuple[int, ...] | Mesh, device_ids: tuple[int, ...] | None = None, num_command_queues: int = 1
):
    """Initialize the global device mesh and open the underlying TT devices.

    When more than one device is requested the MGD file is validated and the
    TT-Fabric interconnect is enabled.  A plain tuple is accepted for backward
    compatibility and converted into a ``Mesh`` with anonymous axis names.

    If ``enable_fabric`` succeeds but the subsequent ``open_device`` raises
    (e.g. the bundled MGD doesn't match the physical topology, the fabric
    topology mapper can't satisfy pinnings, etc.), we roll back the
    process-global fabric config before re-raising. Otherwise a fixture that
    catches the exception and ``pytest.skip``s would leave fabric armed for
    the rest of the process and poison every subsequent implicit single-device
    open.
    """
    if not isinstance(mesh, Mesh):
        mesh = Mesh(mesh, tuple(f"_{i}" for i in range(len(mesh))))
    if device_ids is None:
        device_ids = ()

    fabric_enabled = False
    if mesh.num_devices() > 1:
        _validate_mgd(mesh)
        ttml.core.distributed.enable_fabric(mesh.num_devices())
        fabric_enabled = True

    try:
        ttml.autograd.AutoContext.get_instance().open_device(list(mesh.shape), list(device_ids), num_command_queues)
    except BaseException:
        if fabric_enabled:
            try:
                ttml.core.distributed.disable_fabric()
            except Exception:
                # Best-effort cleanup; never mask the original exception.
                pass
        raise

    global _mesh
    _mesh = mesh


def close_device_mesh() -> None:
    """Tear down the global device mesh opened by :func:`open_device_mesh`.

    Reverses, in opposite order, the state ``open_device_mesh`` installs:

      1. ``_mesh = mesh``            -> ``_mesh = None`` (this function)
      2. ``AutoContext.open_device`` -> ``AutoContext.close_device``
      3. ``enable_fabric``           -> ``disable_fabric``

    Steps 2 and 3 are both handled by a single ``close_device()`` call:
    ``AutoContext::close_device`` drops the ``MeshDevice`` *and* calls
    ``disable_fabric()`` (see auto_context.cpp), which is exactly the
    process-global fabric config ``open_device_mesh`` arms via
    ``enable_fabric`` for multi-device meshes. That call is idempotent — it is
    safe when no device is open and when fabric was never enabled (a
    single-device mesh) — so this function needs no bookkeeping of what open
    actually did, and is itself safe to call repeatedly or when nothing is
    open.
    """
    global _mesh
    try:
        ttml.autograd.AutoContext.get_instance().close_device()
    finally:
        _mesh = None


def maybe_mesh() -> Mesh | None:
    """Return the active device mesh, or ``None`` if no mesh has been opened."""
    global _mesh
    return _mesh


def mesh() -> Mesh:
    """Return the active device mesh, raising ``RuntimeError`` if none is open."""
    global _mesh
    if _mesh is None:
        msg = (
            "Device mesh is not initialized.\n"
            + "Use ttml.open_device_mesh(ttml.Mesh(shape, axis_names)) "
            + "to initialize the mesh.\n"
        )
        raise RuntimeError(msg)
    return _mesh


def sync_gradients(
    parameters, axis_names: tuple[str, ...] | None = None, *, reduce_dtype: ttnn.DataType | None = None
) -> None:
    """Turn each device's local gradient into the global one; call once per step.

    ``reduce_dtype`` applies to both sums, as :func:`average_gradients` and :func:`sum_partial_gradients` take it.
    Under ``FLOAT32``, a partial gradient stays in fp32 between the two sums, so it is rounded back to its own dtype
    only once.
    """
    if axis_names is not None:
        warnings.warn(
            "sync_gradients(axis_names=...) is deprecated: call sync_gradients(parameters), which averages over 'dp', "
            "'fsdp' and 'cp' and sums the gradients marked partial (ttml.parallel.mark_partial)",
            DeprecationWarning,
            stacklevel=2,
        )
    widened = []
    m = maybe_mesh()
    if axis_names is None:
        _check_cp_axis(m)
    if m is not None and ttml.core.distributed.resolve_reduce_dtype(reduce_dtype) == ttnn.DataType.FLOAT32:
        for _, param in parameters.items():
            if not param.is_grad_initialized() or not _partial_axis_indices(m, param):
                continue
            grad = param.get_grad()
            if grad.dtype != ttnn.DataType.FLOAT32:
                widened.append((param, grad.dtype))
                param.set_grad(ttnn.typecast(grad, ttnn.DataType.FLOAT32))
    average_gradients(
        parameters, axis_names=("dp", "fsdp", "cp") if axis_names is None else axis_names, reduce_dtype=reduce_dtype
    )
    sum_partial_gradients(parameters, reduce_dtype=reduce_dtype)
    for param, dtype in widened:
        param.set_grad(ttnn.typecast(param.get_grad(), dtype))


def context_parallel_axis() -> int | None:
    """The parallelism context's CP mesh axis, or None when CP is off."""
    ctx = ttml.autograd.AutoContext.get_instance()
    if not ctx.is_parallelism_context_initialized() or not ctx.get_parallelism_context().is_cp_enabled():
        return None
    return ctx.get_parallelism_context().get_cp_axis()


def _check_cp_axis(m: Mesh | None) -> None:
    cp_axis = context_parallel_axis()
    if cp_axis is None:
        return
    if m is None or not m.has_axis("cp") or m.axis_index("cp") != cp_axis:
        raise ValueError(
            f"sync_gradients averages over the mesh axis named 'cp', but context parallelism runs on mesh axis "
            f"{cp_axis}: open the mesh with ttml.open_device_mesh and name axis {cp_axis} 'cp'"
        )


def average_gradients(parameters, axis_names: tuple[str, ...], *, reduce_dtype: ttnn.DataType | None = None) -> None:
    """Average parameter gradients across one or more mesh axes.

    For each parameter with an initialized gradient, the grad is all-reduced
    (summed) across every axis in ``axis_names`` and then divided by the
    product of those axis sizes, leaving each device with the mean grad.

    Axes listed in ``axis_names`` but not present on the active mesh, or of
    size 1, are silently skipped. If none are left (or ``axis_names`` is
    empty, or no mesh is open), the function is a no-op. TP is not averaged:
    sharded parameters already hold per-shard-correct grads, and a replicated
    parameter whose grad is partial across TP is marked with
    ``ttml.parallel.mark_partial`` and summed by ``sum_partial_gradients``.

    The sum is ``ttml.core.distributed.synchronize_gradients`` along the listed
    axes, which skips, for each parameter, any axis its value is sharded on.
    That covers ``ttml.fsdp.fully_shard``: its backward hook reduce-scatters the
    grad into shard shape and reinstalls the Shard-labelled shard as the value.
    It also covers a parameter sharded on a listed axis by its own label (MoE
    experts placed on "dp", say): each rank holds a different slice, so
    averaging would mix unrelated parameters.

    Args:
        parameters: A ``NamedParameters`` mapping (e.g. ``model.parameters()``).
        axis_names: Tuple of mesh axis names to reduce over.
        reduce_dtype: The dtype the gradients are summed in, as ``ttml.core.distributed.synchronize_tensor`` takes
            it: ``ttnn.DataType.FLOAT32`` sums in fp32 and casts the mean back to the gradient's dtype. ``None`` takes
            the training config's ``precision.reduce_dtype``, which ``create_optimizer`` stores
            (``AutoContext.get_gradient_reduce_dtype``); with no default set either, it sums in each gradient's own
            dtype.
    """
    ttml.core.distributed.check_reduce_dtype(reduce_dtype)
    m = maybe_mesh()
    if m is None or not axis_names:
        return

    # A collective over a size-1 axis is an error, not a no-op: sync_gradients always names "dp", "fsdp" and "cp".
    axes = [m.axis_index(name) for name in axis_names if m.has_axis(name) and m.axis_size(name) > 1]
    if not axes:
        return
    ttml.core.distributed.synchronize_gradients(parameters, axes, reduce_dtype=reduce_dtype)


def sum_partial_gradients(parameters, *, reduce_dtype: ttnn.DataType | None = None) -> None:
    """Sum each gradient across the mesh axes its parameter is marked partial on (``ttml.parallel.mark_partial``).

    Axes the mesh lacks, or of size 1, are skipped. ``reduce_dtype`` is the dtype the sum runs in, as
    :func:`average_gradients` takes it; the sum is written back in the gradient's own dtype.

    Args:
        parameters: A ``NamedParameters`` mapping (e.g. ``model.parameters()``).
    """
    reduce_dtype = ttml.core.distributed.resolve_reduce_dtype(reduce_dtype)
    m = maybe_mesh()
    if m is None:
        return

    for _, param in parameters.items():
        if not param.is_grad_initialized():
            continue
        axes = _partial_axis_indices(m, param)
        if not axes:
            continue
        grad = param.get_grad()
        grad_dtype = grad.dtype
        if reduce_dtype == ttnn.DataType.FLOAT32 and grad_dtype != ttnn.DataType.FLOAT32:
            grad = ttnn.typecast(grad, ttnn.DataType.FLOAT32)
        for axis in axes:
            grad = ttml.core.distributed.all_reduce(grad, cluster_axis=axis)
        if grad.dtype != grad_dtype:
            grad = ttnn.typecast(grad, grad_dtype)
        param.set_grad(grad)


def _partial_axis_indices(m: Mesh, param) -> list[int]:
    """Indices of the axes (of size > 1) that ``param``'s gradient is partial on, sorted: every process must issue the
    collectives in the same order, and set iteration order differs between processes."""
    return sorted(m.axis_index(name) for name in partial_axes(param) if m.has_axis(name) and m.axis_size(name) > 1)
