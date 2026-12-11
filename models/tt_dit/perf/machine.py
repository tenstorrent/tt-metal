# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Detecting the machine, checking it against a `machine_spec`, and opening the mesh a spec asks for."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .spec import is_tt_machine


class MachineMismatch(RuntimeError):
    """The config cannot run here. Raised before any device is opened."""


def detect() -> dict[str, Any]:
    """The arch, cluster type and system mesh shape, without opening a device."""
    ttnn = _ttnn_runtime()
    if ttnn is None:
        raise MachineMismatch("no ttnn runtime on this host; a Tenstorrent machine_spec cannot run here")

    return {
        "arch": ttnn.get_arch_name(),
        "cluster_type": str(ttnn.cluster.get_cluster_type()),
        "system_mesh_shape": tuple(ttnn._ttnn.multi_device.SystemMeshDescriptor().shape()),
        "distributed": bool(ttnn.using_distributed_env()),
    }


def check(machine_spec: dict[str, Any], detected: dict[str, Any] | None = None) -> dict[str, Any]:
    """Raise `MachineMismatch` unless this machine can run `machine_spec`; return what was detected."""
    if not is_tt_machine(machine_spec):
        return {"arch": machine_spec["arch"]}
    detected = detect() if detected is None else detected
    if detected["arch"] != machine_spec["arch"]:
        raise MachineMismatch(
            f"{machine_spec['name']} needs arch {machine_spec['arch']}, this machine is {detected['arch']}"
        )
    want = tuple(machine_spec["mesh_shape"])
    have = tuple(detected["system_mesh_shape"])
    want_size, have_size = _size(want), _size(have)
    if want_size > have_size:
        raise MachineMismatch(
            f"{machine_spec['name']} needs a {want} mesh ({want_size} devices), the system mesh is {have} "
            f"({have_size} devices)"
        )
    return detected


def check_mesh(machine_spec: dict[str, Any], mesh_device: Any) -> dict[str, Any]:
    """For a mesh opened by someone else (pytest): its arch and shape must be the spec's."""
    import ttnn

    arch, shape = ttnn.get_arch_name(), tuple(mesh_device.shape)
    if arch != machine_spec["arch"] or shape != tuple(machine_spec["mesh_shape"]):
        raise MachineMismatch(
            f"{machine_spec['name']} needs a {machine_spec['arch']} {tuple(machine_spec['mesh_shape'])} mesh, "
            f"got a {arch} {shape} mesh"
        )
    return {"arch": arch, "mesh_shape": shape}


def _size(shape: tuple[int, ...]) -> int:
    size = 1
    for dim in shape:
        size *= dim
    return size


@contextmanager
def open_mesh(mesh_shape: tuple[int, int], device_params: dict[str, Any]) -> Iterator[Any]:
    """Open `mesh_shape` with `device_params` the way the `mesh_device` pytest fixture does, and close it.

    Fabric setup is delegated to the repo-root conftest helpers so the two paths cannot drift. Run the
    tool from the repo root (`python -m models.tt_dit.tools.model_perf`) so `conftest` is importable.
    """
    import ttnn
    from conftest import reset_fabric, set_fabric  # repo-root conftest.py
    from tt_py_test_utils_common.device_params import get_updated_device_params

    params = get_updated_device_params(dict(device_params))
    params.pop("require_exact_physical_num_devices", None)
    fabric_config = params.pop("fabric_config", None)
    fabric_tensix_config = params.pop("fabric_tensix_config", None)
    reliability_mode = params.pop("reliability_mode", None)
    fabric_manager = params.pop("fabric_manager", None)
    fabric_router_config = params.pop("fabric_router_config", None)
    set_fabric(fabric_config, reliability_mode, fabric_tensix_config, fabric_manager, fabric_router_config)

    shape = ttnn.MeshShape(*mesh_shape)
    system_shape = ttnn._ttnn.multi_device.SystemMeshDescriptor().shape()
    # As in conftest: on an all-PCIe system a smaller fabric mesh opens as a submesh of the full one.
    open_as_submesh = (
        fabric_config
        and not ttnn.using_distributed_env()
        and ttnn.get_num_pcie_devices() == ttnn.get_num_devices()
        and shape.mesh_size() < system_shape.mesh_size()
        and shape.dims() == system_shape.dims()
        and all(shape[i] <= system_shape[i] for i in range(shape.dims()))
    )
    if open_as_submesh:
        parent = ttnn.open_mesh_device(mesh_shape=system_shape, **params)
        mesh_device = parent.create_submesh(shape)
    else:
        parent = mesh_device = ttnn.open_mesh_device(mesh_shape=shape, **params)
    try:
        yield mesh_device
    finally:
        for submesh in mesh_device.get_submeshes():
            ttnn.close_mesh_device(submesh)
        if parent is not mesh_device:
            ttnn.close_mesh_device(mesh_device)
        ttnn.close_mesh_device(parent)
        reset_fabric(fabric_config)


def _ttnn_runtime():
    """ttnn if its runtime is available, else None (a host without a ttnn build, e.g. CPU-only specs)."""
    try:
        import ttnn
    except ImportError:
        return None
    return ttnn if hasattr(ttnn, "using_distributed_env") else None


def is_rank_zero() -> bool:
    ttnn = _ttnn_runtime()
    if ttnn is None:
        return True
    return not ttnn.distributed_context_is_initialized() or int(ttnn.distributed_context_get_rank()) == 0


def is_multihost() -> bool:
    """More than one process in the distributed context: rank 0 cannot open its chips on its own."""
    ttnn = _ttnn_runtime()
    return (
        ttnn is not None
        and bool(ttnn.distributed_context_is_initialized())
        and int(ttnn.distributed_context_get_size()) > 1
    )


def barrier() -> None:
    ttnn = _ttnn_runtime()
    if ttnn is not None and ttnn.using_distributed_env():
        ttnn.distributed_context_barrier()
