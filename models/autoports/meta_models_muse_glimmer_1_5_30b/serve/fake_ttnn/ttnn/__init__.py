# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A `ttnn` with no device behind it: the TT plugin's whole serving path on the host, for the stand-in model.

Importing the real ttnn opens the boards, which other jobs share. With this folder's parent first on PYTHONPATH the
vLLM server, the plugin and the adapter run without touching them (serve/launch.sh --standin; serve/hostonly.py for
tests). It answers only what the plugin calls; anything else is an AttributeError, never a silent success.
"""
from enum import Enum

IS_FAKE = True


class FabricConfig(Enum):
    DISABLED = 0
    FABRIC_1D = 1
    FABRIC_1D_RING = 2
    FABRIC_2D = 3
    FABRIC_2D_TORUS_XY = 4
    CUSTOM = 5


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


def get_arch_name():
    return "blackhole"


def get_num_devices():
    return 4


def using_distributed_env():
    return False


def set_fabric_config(*args, **kwargs):
    pass


def open_mesh_device(shape, **kwargs):
    return MeshDevice(shape)


def close_mesh_device(mesh):
    pass


def ReadDeviceProfiler(mesh):
    pass


def SetDefaultDevice(device):
    pass


def event_synchronize(event):
    event.wait()
