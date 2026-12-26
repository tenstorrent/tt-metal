# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The few ttnn names vllm-tt-plugin calls, without a device. Put this directory on PYTHONPATH only to serve the
stand-in backend (serve/fake_backend.py) on a machine whose boards must stay free."""

from enum import Enum


class FabricConfig(Enum):
    DISABLED = 0
    FABRIC_1D = 1
    FABRIC_1D_RING = 2
    FABRIC_2D = 3
    FABRIC_2D_TORUS_XY = 4


class FabricReliabilityMode(Enum):
    STRICT_INIT = 0
    RELAXED_INIT = 1


class DispatchCoreAxis(Enum):
    ROW = 0
    COL = 1


class DispatchCoreConfig:
    def __init__(self, axis=None):
        self.axis = axis


class MeshShape(tuple):
    def __new__(cls, *dims):
        return super().__new__(cls, dims)


class MeshDevice:
    def __init__(self, shape):
        self.shape = shape

    def get_num_devices(self):
        return self.shape[0] * self.shape[1]

    def get_device_ids(self):
        return list(range(self.get_num_devices()))

    def get_submeshes(self):
        return []


class ClusterType(Enum):
    P300_X2 = 0
    GALAXY = 1
    BLACKHOLE_GALAXY = 2


class cluster:
    ClusterType = ClusterType

    @staticmethod
    def get_cluster_type():
        return ClusterType.P300_X2


TILE_SIZE = 32


def get_arch_name():
    return "blackhole"


def get_num_devices():
    return 4


def using_distributed_env():
    return False


def open_mesh_device(mesh_shape, **_):
    return MeshDevice(tuple(mesh_shape))


def close_mesh_device(_):
    pass


def set_fabric_config(*_, **__):
    pass


def SetDefaultDevice(_):
    pass


def ReadDeviceProfiler(_):
    pass
