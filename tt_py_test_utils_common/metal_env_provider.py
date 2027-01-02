# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The MetalEnv that test fixtures open devices in."""

import builtins
import contextlib
import dataclasses
import gc
import os
import sys
import tempfile
import threading
import traceback
from typing import Any, Optional


def _snapshot_router_config(router_config):
    if router_config is None:
        return None
    if hasattr(router_config, "max_packet_payload_size_bytes"):
        return ("FabricRouterConfig", router_config.max_packet_payload_size_bytes)
    return router_config


def _materialize_router_config(snapshot):
    if isinstance(snapshot, tuple) and len(snapshot) == 2 and snapshot[0] == "FabricRouterConfig":
        import ttnn

        config = ttnn.FabricRouterConfig()
        config.max_packet_payload_size_bytes = snapshot[1]
        return config
    return snapshot


@dataclasses.dataclass(frozen=True)
class FabricRequest:
    """The arguments of ttnn.MetalEnv.configure_fabric that a test asks for."""

    config: Any
    reliability_mode: Any
    fabric_tensix_config: Any
    fabric_udm_mode: Any
    fabric_manager_mode: Any
    router_config: dataclasses.InitVar[Any] = None
    num_planes: Optional[int] = None
    router_config_snapshot: Any = dataclasses.field(init=False)

    def __post_init__(self, router_config):
        object.__setattr__(self, "router_config_snapshot", _snapshot_router_config(router_config))

    def apply(self, env):
        kwargs = dict(
            reliability_mode=self.reliability_mode,
            num_planes=self.num_planes,
            fabric_tensix_config=self.fabric_tensix_config,
            fabric_udm_mode=self.fabric_udm_mode,
            fabric_manager_mode=self.fabric_manager_mode,
        )
        if self.router_config_snapshot is not None:
            kwargs["router_config"] = _materialize_router_config(self.router_config_snapshot)
        env.configure_fabric(self.config, **kwargs)


def fabric_request(
    config,
    reliability_mode=None,
    fabric_tensix_config=None,
    fabric_manager_mode=None,
    router_config=None,
    fabric_udm_mode=None,
    num_planes=None,
) -> Optional[FabricRequest]:
    """A FabricRequest with the defaults of the device fixtures, or None when fabric stays disabled."""
    import ttnn

    if config is None or config == ttnn.FabricConfig.DISABLED:
        return None
    return FabricRequest(
        config=config,
        reliability_mode=ttnn.FabricReliabilityMode.STRICT_INIT if reliability_mode is None else reliability_mode,
        fabric_tensix_config=(
            ttnn.FabricTensixConfig.DISABLED if fabric_tensix_config is None else fabric_tensix_config
        ),
        fabric_udm_mode=ttnn.FabricUDMMode.DISABLED if fabric_udm_mode is None else fabric_udm_mode,
        fabric_manager_mode=ttnn.FabricManagerMode.DEFAULT if fabric_manager_mode is None else fabric_manager_mode,
        router_config=router_config,
        num_planes=num_planes,
    )


HYBRID_ALLOCATOR_ENV = "TT_METAL_ALLOCATOR_MODE_HYBRID"


def _exception_group_types():
    builtin_group = getattr(builtins, "BaseExceptionGroup", None)
    if builtin_group is not None:
        return (builtin_group,)
    try:
        import exceptiongroup
    except ImportError:
        return ()
    return (exceptiongroup.BaseExceptionGroup,)


_EXCEPTION_GROUP_TYPES = _exception_group_types()


def _clear_last_failure_frames():
    """Clears the frames of the failure pytest keeps in sys.last_value until the next test runs, and of the exceptions
    chained to it. They can hold the env, or a mesh, which keeps its env alive."""
    pending = [getattr(sys, "last_value", None)]
    pending_tracebacks = [getattr(sys, "last_traceback", None)]
    seen = set()
    while pending:
        exception = pending.pop()
        if exception is None or id(exception) in seen:
            continue
        seen.add(id(exception))
        pending_tracebacks.append(exception.__traceback__)
        pending.append(exception.__cause__)
        pending.append(exception.__context__)
        if isinstance(exception, _EXCEPTION_GROUP_TYPES):
            pending.extend(exception.exceptions)
    for tb in pending_tracebacks:
        traceback.clear_frames(tb)
        # Clearing a frame leaves the locals dict that formatting the failure read; reading f_locals again drops the
        # cleared names from it.
        while tb is not None:
            tb.tb_frame.f_locals
            tb = tb.tb_next


class MetalEnvProvider:
    """Hands out the MetalEnv that test fixtures open devices in, shared by consecutive tests.

    A MetalEnv fixes its fabric configuration when its first mesh opens, and its allocator mode
    (TT_METAL_ALLOCATOR_MODE_HYBRID) when it is created, so a request for a different fabric configuration, or after
    that variable changed, gets a new MetalEnv. Only one physical MetalEnv may exist in a process, so the previous one
    is dropped first. A mesh, submesh or device tensor that a test still holds keeps it alive, and then creating the
    new one raises instead of waiting on the device lock.
    """

    def __init__(self, mock_cluster_desc_path: Optional[str] = None):
        self._mock_cluster_desc_path = mock_cluster_desc_path
        self._env = None
        self._fabric = None
        self._hybrid_allocator = None

    def env(self, fabric: Optional[FabricRequest] = None):
        """The MetalEnv with fabric configured as ``fabric``, or disabled when it is None."""
        hybrid_allocator = os.environ.get(HYBRID_ALLOCATOR_ENV)
        if self._env is not None and self._fabric == fabric and self._hybrid_allocator == hybrid_allocator:
            return self._env
        self.release()
        import ttnn

        env = ttnn.MetalEnv(mock_cluster_desc_path=self._mock_cluster_desc_path)
        if fabric is not None:
            fabric.apply(env)
        # Reading the system mesh before any mesh opens makes the env own its MetalContext for its whole life,
        # avoiding tearing down and recreating the MetalContext between consecutive meshes in the same env.
        ttnn._ttnn.multi_device.SystemMeshDescriptor(env)
        self._env, self._fabric, self._hybrid_allocator = env, fabric, hybrid_allocator
        return env

    @property
    def active_env(self):
        """The currently live MetalEnv, or None if none has been created yet."""
        return self._env

    def current(self, fabric: Optional[FabricRequest] = None):
        """The MetalEnv in use, whatever its fabric configuration, for queries that do not depend on fabric.

        When no MetalEnv exists yet, creates one with ``fabric`` so a subsequent device fixture requesting that fabric
        can reuse it without an extra cluster startup.
        """
        return self._env if self._env is not None else self.env(fabric)

    def release(self):
        self._env = None
        self._fabric = None
        self._hybrid_allocator = None
        _clear_last_failure_frames()
        # A mesh left in a reference cycle (a test's frame or traceback, for example) keeps the env alive until the
        # cycle collector frees it.
        gc.collect()


_shared_provider: Optional[MetalEnvProvider] = None


def shared_provider() -> MetalEnvProvider:
    """The MetalEnvProvider of this process, which the metal_env_provider fixture of a migrated test tree hands out.

    Code that runs before any fixture, such as parametrization at collection, reads the MetalEnv from it too, so the
    tests reuse that MetalEnv instead of opening the cluster again."""
    global _shared_provider
    if _shared_provider is None:
        _shared_provider = MetalEnvProvider()
    return _shared_provider


def get_num_pcie_devices(env=None):
    import ttnn

    return ttnn.get_num_pcie_devices() if env is None else env.get_num_pcie_devices()


def get_cluster_type(env=None):
    import ttnn

    return ttnn.cluster.get_cluster_type() if env is None else env.get_cluster_type()


_TMPDIR_LOCK = threading.Lock()


def serialize_cluster_descriptor(env=None, *, ttnn_module=None):
    if env is not None:
        return env.serialize_cluster_descriptor()
    if ttnn_module is None:
        import ttnn as ttnn_module

    return ttnn_module.cluster.serialize_cluster_descriptor()


@contextlib.contextmanager
def serialized_cluster_descriptor(env=None, *, ttnn_module=None):
    """Serialize the cluster descriptor into an isolated temp directory, yield its path, and clean up on exit."""
    with tempfile.TemporaryDirectory(prefix="tt_cluster_desc_") as tmp_dir:
        with _TMPDIR_LOCK:
            prev_tmpdir = os.environ.get("TMPDIR")
            os.environ["TMPDIR"] = tmp_dir
            try:
                path = serialize_cluster_descriptor(env, ttnn_module=ttnn_module)
            finally:
                if prev_tmpdir is None:
                    os.environ.pop("TMPDIR", None)
                else:
                    os.environ["TMPDIR"] = prev_tmpdir
        yield path


# TODO: Remove this when TG clusters are deprecated.
def is_tg_cluster(env=None):
    import ttnn

    return get_cluster_type(env) == ttnn.cluster.ClusterType.TG


def first_available_tg_device(env=None):
    assert is_tg_cluster(env)
    # The id of the first user exposed device for a TG cluster is 4
    return 4


def open_single_device(metal_env_provider, device_id, device_params):
    """Opens the device of the device fixtures. Returns it with the PCIe device ids to reset if the test fails."""
    import ttnn
    from tt_py_test_utils_common.device_params import get_updated_device_params

    env = None if metal_env_provider is None else metal_env_provider.env()
    # On a TG system, target the first user exposed device, not device 0 (one of the 4 gateway devices).
    if is_tg_cluster(env) and not device_id:
        device_id = first_available_tg_device(env)

    updated_device_params = get_updated_device_params(device_params, env)
    if env is None:
        pci_ids = [ttnn.GetPCIeDeviceID(device_id)]
        return ttnn.CreateDevice(device_id=device_id, **updated_device_params), pci_ids

    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[device_id], env=env, **updated_device_params
    )
    # MetalEnv has no query for the PCIe device behind a remote chip, so a remote chip resets every PCIe device.
    # Assumes UMD numbers PCIe-attached chips 0..num_pcie - 1.
    num_pcie = env.get_num_pcie_devices()
    pci_ids = [device_id] if device_id < num_pcie else list(range(num_pcie))
    return device, pci_ids
