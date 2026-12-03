import pytest, ttnn
@pytest.mark.parametrize("device_params", [{"dispatch_core_type": ttnn.DispatchCoreType.ETH}, {"dispatch_core_axis": ttnn.DispatchCoreAxis.ROW}], indirect=True, ids=["eth", "row"])
def test_grid(device):
    g = device.compute_with_storage_grid_size()
    print(f"GRID {g.x}x{g.y}")
