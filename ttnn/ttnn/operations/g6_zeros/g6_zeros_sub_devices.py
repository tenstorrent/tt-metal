# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which Tensix cores a g6_zeros program may use while a sub-device manager is loaded (Refinement 8).

A program that runs while a custom sub-device manager is loaded must sit on ONE sub-device
(fd_mesh_command_queue: "Programs must be executed on a single sub-device"). The C++ device knows the loaded
sub-devices (`get_sub_device_ids()`, `worker_cores(TENSIX, id)`), but this build binds neither to Python. So the
Python side records them as they pass through the only Python entry points that create and load a manager:

  * ``ttnn.SubDevice`` becomes a thin subclass that remembers the core range sets it was built from (the bound
    class exposes no getter for them);
  * ``MeshDevice.create_sub_device_manager`` records manager id -> per-sub-device Tensix cores;
  * ``load_sub_device_manager`` / ``clear_loaded_sub_device_manager`` / ``remove_sub_device_manager`` keep the
    per-device "loaded" state current.

Every wrapper delegates to the bound method unchanged, so behaviour for every other caller is identical. The query
``allowed_writer_cores(device)`` returns None when no custom manager is loaded (the default manager is one
sub-device spanning the whole grid: nothing changes), else the Tensix cores of the first sub-device that has any
(sub-device 0 -- the one ttnn ops default to), as (x, y) tuples in row-major order. A manager this module never saw
created (made before the wrappers were installed, or from C++) reads as "not loaded" -- the pre-Refinement-8
behaviour -- since its cores are unknown.
"""

from __future__ import annotations

import ttnn

_BoundSubDevice = getattr(ttnn.SubDevice, "_g6_bound", ttnn.SubDevice)

# The state lives on the MeshDevice class, not in this module: ttnn's op loader may import this file under two
# module names (``g6_zeros.…`` and ``ttnn.operations.g6_zeros.…``), and both copies must read the one state the
# installed wrappers update.
#   loaded:   id(device) -> (device, manager id object) of the loaded custom manager
#   managers: (manager id object, per-sub-device Tensix cores as row-major (x, y) tuples, or None if unknown);
#             a list, not a dict: SubDeviceManagerId has identity equality only
if not hasattr(ttnn.MeshDevice, "_g6_zeros_sub_device_state"):
    ttnn.MeshDevice._g6_zeros_sub_device_state = {"loaded": {}, "managers": []}
_LOADED = ttnn.MeshDevice._g6_zeros_sub_device_state["loaded"]
_MANAGERS = ttnn.MeshDevice._g6_zeros_sub_device_state["managers"]


def _tensix_cores(sub_device):
    core_sets = getattr(sub_device, "_g6_core_sets", None)
    if not core_sets:
        return None
    cores = {(c.x, c.y) for c in ttnn.corerange_to_cores(core_sets[0], row_wise=True)}
    return tuple(sorted(cores, key=lambda p: (p[1], p[0])))


def _lookup(manager_id):
    for mid, cores in _MANAGERS:
        if mid is manager_id:
            return cores
    return None


class SubDevice(_BoundSubDevice):
    """ttnn.SubDevice that remembers its core range sets (index 0 = Tensix), so g6_zeros can read them back."""

    _g6_bound = _BoundSubDevice

    def __init__(self, cores, *args, **kwargs):
        super().__init__(cores, *args, **kwargs)
        self._g6_core_sets = list(cores)


def _install():
    MeshDevice = ttnn.MeshDevice
    if getattr(MeshDevice, "_g6_zeros_sub_device_tracking", False):
        return
    create = MeshDevice.create_sub_device_manager
    load = MeshDevice.load_sub_device_manager
    clear = MeshDevice.clear_loaded_sub_device_manager
    remove = MeshDevice.remove_sub_device_manager

    def create_sub_device_manager(self, sub_devices, local_l1_size):
        manager_id = create(self, sub_devices, local_l1_size)
        per_sub_device = tuple(_tensix_cores(s) for s in sub_devices)
        _MANAGERS.append((manager_id, None if any(c is None for c in per_sub_device) else per_sub_device))
        return manager_id

    def load_sub_device_manager(self, sub_device_manager_id):
        result = load(self, sub_device_manager_id)
        _LOADED[id(self)] = (self, sub_device_manager_id)
        return result

    def clear_loaded_sub_device_manager(self):
        result = clear(self)
        _LOADED.pop(id(self), None)
        return result

    def remove_sub_device_manager(self, sub_device_manager_id):
        result = remove(self, sub_device_manager_id)
        _MANAGERS[:] = [(m, c) for m, c in _MANAGERS if m is not sub_device_manager_id]
        return result

    for f, bound in (
        (create_sub_device_manager, create),
        (load_sub_device_manager, load),
        (clear_loaded_sub_device_manager, clear),
        (remove_sub_device_manager, remove),
    ):
        f.__doc__ = bound.__doc__
        setattr(MeshDevice, f.__name__, f)
    MeshDevice._g6_zeros_sub_device_tracking = True
    if not getattr(ttnn.SubDevice, "_g6_bound", None):
        ttnn.SubDevice = SubDevice


_install()


def allowed_writer_cores(device):
    """None without a loaded custom manager; else the row-major Tensix cores of the first sub-device with any."""
    if not _LOADED:
        return None
    loaded = _LOADED.get(id(device))
    if loaded is None or loaded[0] is not device:
        return None
    per_sub_device = _lookup(loaded[1])
    if per_sub_device is None:
        return None
    for cores in per_sub_device:
        if cores:
            return cores
    return None
