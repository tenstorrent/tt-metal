"""Device-free `ttnn` stand-in for running the vLLM server with serving/stub_adapter.py.

Put serving/fake_ttnn first on PYTHONPATH (stub_serve.sh does). It extends the plugin's own host-stub
(vllm-tt-plugin/tests/host-stubs/ttnn) with a fake 1x4 mesh so TTWorker.init_device "opens" four chips that
do not exist. It never touches /dev/tenstorrent. Do not use it with any real model.
"""
import importlib.util
import os

_HOST_STUB = os.environ.get(
    "TT_HOST_STUB_TTNN", "/home/ttuser/bringup-nemochonk-claude/vllm-tt-plugin/tests/host-stubs/ttnn/__init__.py"
)
_spec = importlib.util.spec_from_file_location("_tt_host_stub_ttnn", _HOST_STUB)
_stub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stub)
globals().update({k: v for k, v in vars(_stub).items() if not k.startswith("__")})

FAKE_MESH_DEVICES = int(os.environ.get("TT_FAKE_MESH_DEVICES", "4"))
TILE_SIZE = 32
IS_FAKE_TTNN = True


class FakeMesh(MeshDevice):  # noqa: F821
    def __init__(self, n):
        self._n = n

    def get_num_devices(self):
        return self._n

    def get_submeshes(self):
        return []

    def shape(self):
        return (1, self._n)

    def __repr__(self):
        return f"FakeMesh(1x{self._n})"


def get_arch_name():
    return "blackhole"


def get_num_devices():
    return FAKE_MESH_DEVICES


def using_distributed_env():
    return False


def open_mesh_device(mesh_shape=None, **kwargs):
    return FakeMesh(FAKE_MESH_DEVICES)


def close_mesh_device(mesh):
    return None


def set_fabric_config(*args, **kwargs):
    return None


def SetDefaultDevice(*args, **kwargs):
    return None


def ReadDeviceProfiler(*args, **kwargs):
    return None


def event_synchronize(*args, **kwargs):
    return None


class _Cluster:
    ClusterType = ClusterType  # noqa: F821
    get_cluster_type = staticmethod(lambda: ClusterType.P150_X2)  # noqa: F821
    serialize_cluster_descriptor = staticmethod(lambda: "")


cluster = _Cluster()
