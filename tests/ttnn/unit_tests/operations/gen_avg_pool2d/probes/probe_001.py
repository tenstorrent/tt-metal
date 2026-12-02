import torch, ttnn, sys

sys.path.insert(0, ".")
from eval.golden_tests.gen_avg_pool2d.helpers import create_ttnn_input_tensor

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
print("grid", g.x, g.y)
for shape, dt, lay, ml, form in [
    ((1, 56, 56, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "flat"),
    ((1, 56, 56, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.TensorMemoryLayout.BLOCK_SHARDED, "flat"),
    ((1, 1, 49, 2048), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "nhwc"),
]:
    t = create_ttnn_input_tensor(
        torch.randn(shape), dev, dtype=dt, layout=lay, memory_layout=ml, buffer_type=ttnn.BufferType.L1, input_form=form
    )
    ss = t.memory_config().shard_spec
    print(t.shape, ss.grid, ss.shape, ss.orientation, t.buffer_page_size(), t.buffer_aligned_page_size())
ttnn.close_device(dev)
