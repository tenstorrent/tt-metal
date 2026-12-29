# Temporary: the optimised layer untraced, for the device profiler.
import pytest
import ttnn
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices
from tests.ttnn.nightly.unit_tests.operations.experimental.deepseek_prefill.test_moe_layer_perf import Layer


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_moe_layer_profile(mesh_device, device_params):
    layer = Layer(mesh_device, 7264)
    for _ in range(3):
        layer.layer(layer.x, pack_x=True, pack_routing=True, overlap=True, fuse_back=3)
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
