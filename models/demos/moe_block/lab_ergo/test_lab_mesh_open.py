import os, pytest, ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params, fabric2d_device_params
P = torus_x_device_params() if os.environ.get("E6_FAB", "x") == "x" else fabric2d_device_params()
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [P], indirect=True)
def test_open(mesh_device):
    print("MESH OPEN", tuple(mesh_device.shape), os.environ.get("TT_MESH_GRAPH_DESC_PATH"))
