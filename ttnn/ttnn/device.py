# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import contextlib
import functools
from typing import Optional, List

import ttnn
from loguru import logger
from ttnn._deprecation import warn_deprecated

_OPEN_IN_ENV = (
    "ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[device_id], env=env) with a ttnn.MetalEnv"
)


# TODO: Device = ttnn._ttnn.Device
Device = ttnn._ttnn.multi_device.MeshDevice
DispatchCoreType = ttnn._ttnn.device.DispatchCoreType
DispatchCoreAxis = ttnn._ttnn.device.DispatchCoreAxis
_DispatchCoreConfig = ttnn._ttnn.device.DispatchCoreConfig
Arch = ttnn._ttnn.device.Arch
DEFAULT_L1_SMALL_SIZE = ttnn._ttnn.device.DEFAULT_L1_SMALL_SIZE
DEFAULT_TRACE_REGION_SIZE = ttnn._ttnn.device.DEFAULT_TRACE_REGION_SIZE
get_max_worker_l1_unreserved_size = ttnn._ttnn.device.get_max_worker_l1_unreserved_size
get_dram_alignment = ttnn._ttnn.device.get_dram_alignment
get_l1_alignment = ttnn._ttnn.device.get_l1_alignment
get_optimal_dram_bank_to_logical_worker_assignment = (
    ttnn._ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment
)
enable_asynchronous_slow_dispatch = ttnn._ttnn.device.enable_asynchronous_slow_dispatch
disable_asynchronous_slow_dispatch = ttnn._ttnn.device.disable_asynchronous_slow_dispatch
is_asynchronous_slow_dispatch_enabled = ttnn._ttnn.device.is_asynchronous_slow_dispatch_enabled


class DispatchCoreConfig(_DispatchCoreConfig):
    def __init__(
        self,
        type: Optional[DispatchCoreType] = None,
        axis: Optional[DispatchCoreAxis] = None,
        fabric_tensix_config=None,
    ):
        """Dispatch core config for the process-default context: unset fields are resolved against it.

        For a mesh opened in a MetalEnv, pass ``dispatch_core_type`` and ``dispatch_core_axis`` to
        ``ttnn.open_mesh_device(env=env)`` instead, and read the resolved values from ``mesh.dispatch_core_config``.

        .. deprecated:: 0.86
           Pass ``dispatch_core_type`` and ``dispatch_core_axis`` to ``ttnn.open_mesh_device(env=env)`` instead.
        """
        warn_deprecated(
            "ttnn.DispatchCoreConfig",
            "the dispatch_core_type and dispatch_core_axis arguments of ttnn.open_mesh_device(env=env)",
        )
        resolved_config = ttnn._ttnn.device.create_dispatch_core_config(
            type=type, axis=axis, fabric_tensix_config=fabric_tensix_config
        )
        super().__init__(resolved_config.type, resolved_config.axis)


def _open_device(*args, **kwargs):
    # Fetch the matmul config model if it was turned on but isn't there yet (ttnn/ttnn/matmul_model/__init__.py)
    ttnn.matmul_model.download_if_enabled()
    return ttnn._ttnn.device.open_device(*args, **kwargs)


@functools.wraps(ttnn._ttnn.device.open_device)
def open_device(*args, **kwargs):
    warn_deprecated("ttnn.open_device", _OPEN_IN_ENV)
    return _open_device(*args, **kwargs)


init_device_compute_kernel_config = ttnn._ttnn.operations.core.init_device_compute_kernel_config


def close_device(device: "ttnn.device.Device"):
    """
    Close the device and remove it from the device cache.

    Args:
        device (ttnn.device.Device): The device to close.

    Returns:
        `None`: the device is closed.

    Example:
        >>> device_id = 0
        >>> device = ttnn.open_device(device_id = device_id)
        >>> success = ttnn.close_device(device)
        Closing device 0

    """
    # Try to synchronize first, but don't let failures prevent device close.
    # If synchronize fails (e.g., due to device timeout/hang), we still need
    # to close the device to release handles and allow subsequent operations.
    try:
        synchronize_device(device)
    except Exception:
        logger.exception("close_device: synchronize_device failed. Continuing with device close.")

    ttnn._ttnn.device.close_device(device)


synchronize_device = ttnn._ttnn.device.synchronize_device
is_trace_capture_active = ttnn._ttnn.device.is_trace_capture_active
SetRootDir = ttnn._ttnn.device.SetRootDir
GetDefaultDevice = ttnn._ttnn.device.GetDefaultDevice
SetDefaultDevice = ttnn._ttnn.device.SetDefaultDevice
GetPCIeDeviceID = ttnn._ttnn.device.GetPCIeDeviceID


def GetNumPCIeDevices() -> int:
    """Returns the number of PCIe-connected devices in the process-default context.

    .. deprecated:: 0.86
       Use ``ttnn.MetalEnv.get_num_pcie_devices`` instead.
    """
    warn_deprecated("ttnn.GetNumPCIeDevices", "ttnn.MetalEnv.get_num_pcie_devices")
    return ttnn._ttnn.device.GetNumPCIeDevices()


def is_wormhole_b0(device=None):
    if device is not None:
        return device.arch() == ttnn._ttnn.device.Arch.WORMHOLE_B0
    ARCH_NAME = ttnn._ttnn.device.get_arch_name()
    return "wormhole_b0" in ARCH_NAME


def is_blackhole(device=None):
    if device is not None:
        return device.arch() == ttnn._ttnn.device.Arch.BLACKHOLE
    ARCH_NAME = ttnn._ttnn.device.get_arch_name()
    return "blackhole" in ARCH_NAME


def CreateDevice(
    device_id: int,
    num_command_queues: int = 1,
    l1_small_size: int = ttnn._ttnn.device.DEFAULT_L1_SMALL_SIZE,
    trace_region_size: int = ttnn._ttnn.device.DEFAULT_TRACE_REGION_SIZE,
    dispatch_core_config: DispatchCoreConfig = None,
    *,
    worker_l1_size: int = ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE,
):
    """Creates the unit mesh of device ``device_id`` in the process-default context.

    .. deprecated:: 0.86
       Use ``ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[device_id], env=env)`` instead.
    """
    warn_deprecated("ttnn.CreateDevice", _OPEN_IN_ENV)
    return ttnn._ttnn.device.CreateDevice(
        device_id,
        num_command_queues,
        l1_small_size,
        trace_region_size,
        dispatch_core_config,
        worker_l1_size=worker_l1_size,
    )


def CreateDevices(
    device_ids: List[int],
    num_command_queues: int = 1,
    l1_small_size: int = ttnn._ttnn.device.DEFAULT_L1_SMALL_SIZE,
    trace_region_size: int = ttnn._ttnn.device.DEFAULT_TRACE_REGION_SIZE,
    dispatch_core_config: DispatchCoreConfig = None,
    *,
    worker_l1_size: int = ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE,
):
    """Creates the unit meshes of devices ``device_ids`` in the process-default context.

    .. deprecated:: 0.86
       Use ``ttnn.open_mesh_device(..., env=env)`` with a ``ttnn.MetalEnv``, and its ``create_submeshes``, instead.
    """
    warn_deprecated(
        "ttnn.CreateDevices",
        "ttnn.open_mesh_device(mesh_shape, physical_device_ids=device_ids, env=env) with a ttnn.MetalEnv",
    )
    return ttnn._ttnn.device.CreateDevices(
        device_ids,
        num_command_queues,
        l1_small_size,
        trace_region_size,
        dispatch_core_config,
        worker_l1_size=worker_l1_size,
    )


CloseDevice = ttnn._ttnn.device.CloseDevice
CloseDevices = ttnn._ttnn.device.CloseDevices


def ReadDeviceProfiler(device):
    ttnn._ttnn.device.ReadDeviceProfiler(device)


def GetNumAvailableDevices() -> int:
    """Returns the number of devices in the process-default context.

    .. deprecated:: 0.86
       Use ``ttnn.MetalEnv.get_num_available_devices`` instead.
    """
    warn_deprecated("ttnn.GetNumAvailableDevices", "ttnn.MetalEnv.get_num_available_devices")
    return ttnn._ttnn.device.GetNumAvailableDevices()


ClearKernelCache = ttnn._ttnn.device.ClearKernelCache
GetOperationTimeoutSeconds = ttnn._ttnn.device.GetOperationTimeoutSeconds
SetOperationTimeoutSeconds = ttnn._ttnn.device.SetOperationTimeoutSeconds
EnableMemoryReports = ttnn._ttnn.device.EnableMemoryReports
DisableMemoryReports = ttnn._ttnn.device.DisableMemoryReports
DeallocateBuffers = ttnn._ttnn.device.deallocate_buffers


def manage_device(device_id: int) -> "contextlib.AbstractContextManager[ttnn.device.Device]":
    """
    Context manager for opening and closing a device.

    Args:
        device_id (int): The device ID to open.

    Returns:
        ttnn.device.Device: the opened device. The device will be closed automatically when the block is exited, even if an error occurs.

    Example:
        >>> with manage_device(device_id=0) as device:
            >>> # Perform operations with the device
            >>> tensor = ttnn.zeros((2, 3), device=device)
            >>> print(tensor)
        ttnn.Tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    .. deprecated:: 0.86
       Use ``ttnn.create_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[device_id], env=env)`` instead.
    """
    # Warns here rather than in the generator, which runs from contextlib's frames instead of the caller's.
    warn_deprecated(
        "ttnn.manage_device",
        "ttnn.create_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[device_id], env=env) with a ttnn.MetalEnv",
    )
    return _manage_device(device_id)


@contextlib.contextmanager
def _manage_device(device_id: int):
    device = _open_device(device_id=device_id)
    try:
        yield device
    finally:
        close_device(device)


get_dispatch_core_axis = ttnn._ttnn.device.get_dispatch_core_axis
initialize_fast_dispatch = ttnn._ttnn.device.initialize_fast_dispatch
terminate_fast_dispatch = ttnn._ttnn.device.terminate_fast_dispatch


@contextlib.contextmanager
def setup_fast_dispatch(device, *, allow_destructive=False):
    """
    Context manager that enables Fast Dispatch for the duration of the block.
    The device must have been opened in Slow Dispatch mode (e.g. TT_METAL_SLOW_DISPATCH_MODE=1).
    On exit, Fast Dispatch is terminated and the device returns to Slow Dispatch.

    Entering refuses, before any firmware is written, if an L1 or L1_SMALL
    allocation is resident on a core that Fast Dispatch will claim: dispatch
    cores may not hold L1 allocations while Fast Dispatch is active.

    Limitations:
        - Any interleaved L1 buffer resident when the session opens is refused,
          whatever its size: its pages are spread over every L1 bank.
        - A non-default sub-device manager still loaded on any view over an
          active chip is refused, even with allow_destructive: the check sees
          only the default manager's allocations. Sub-device managers aren't
          supported with manual Fast Dispatch; loading one inside the block
          raises.
        - Every active device must be MMIO-attached; otherwise entering raises
          before Fast Dispatch is enabled.

    Args:
        device: The device to enable Fast Dispatch on.
        allow_destructive: If True, proceed with a warning instead of refusing.
            The resident L1 may be corrupted.

    Yields:
        None: Use the device inside the block; it is in Fast Dispatch mode.

    Example:
        >>> mesh_device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
        >>> with ttnn.device.setup_fast_dispatch(mesh_device):
        ...     # issue writes or other FD operations
        ...     pass
        >>> # FD terminated; device is back in Slow Dispatch
    """
    initialize_fast_dispatch(device, allow_destructive=allow_destructive)
    try:
        yield
    finally:
        terminate_fast_dispatch(device)


def dump_device_memory_state(device, prefix=""):
    ttnn._ttnn.device.DumpDeviceMemoryState(device, prefix)


def get_memory_view(device, buffer_type):
    return ttnn._ttnn.device.GetMemoryView(device, buffer_type)


def get_allocator_base_address(device, buffer_type):
    """Return the lowest address (bytes) of the given allocator region.

    For ``ttnn.BufferType.L1`` this is the worker-L1 unreserved base; combined
    with the per-bank L1 size from :func:`get_memory_view`, callers can derive
    the absolute L1 top address used by the device-side allocator.
    """
    return ttnn._ttnn.device.GetAllocatorBaseAddress(device, buffer_type)


def experimental_get_l1_occupied_ranges(mesh_device, device_coord, core=None):
    """Occupied L1 ``(start, end)`` ranges on ``core`` of one mesh device, or a dict over every L1-bank core.

    Covers lockstep, per-core and persistent L1; requires the HYBRID allocator.
    """
    if core is None:
        return ttnn._ttnn.device.ExperimentalGetL1OccupiedRanges(mesh_device, device_coord)
    return ttnn._ttnn.device.ExperimentalGetL1OccupiedRanges(mesh_device, device_coord, core)


SubDevice = ttnn._ttnn.device.SubDevice
SubDeviceId = ttnn._ttnn.device.SubDeviceId
SubDeviceManagerId = ttnn._ttnn.device.SubDeviceManagerId

# Real-time profiler callbacks (experimental)
ProgramRealtimeRecord = ttnn._ttnn.device.ProgramRealtimeRecord
ProgramRealtimeRecordBatch = ttnn._ttnn.device.ProgramRealtimeRecordBatch
RegisterProgramRealtimeProfilerCallback = ttnn._ttnn.device.RegisterProgramRealtimeProfilerCallback
UnregisterProgramRealtimeProfilerCallback = ttnn._ttnn.device.UnregisterProgramRealtimeProfilerCallback
IsProgramRealtimeProfilerActive = ttnn._ttnn.device.IsProgramRealtimeProfilerActive

__all__ = [
    "ProgramRealtimeRecord",
    "ProgramRealtimeRecordBatch",
    "RegisterProgramRealtimeProfilerCallback",
    "UnregisterProgramRealtimeProfilerCallback",
    "IsProgramRealtimeProfilerActive",
]
