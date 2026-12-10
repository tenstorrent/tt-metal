# Debug: the pressured wide ROW_MAJOR x4 call (pinned test falls_back_when_free_l1_holds_no_slot).
import torch, ttnn
import ttnn.operations.gen_repeat.gen_repeat_program_descriptor as PD
from ttnn.operations.gen_repeat import gen_repeat

d = ttnn.open_device(device_id=0)
info = ttnn._ttnn.reports.get_device_info(d)
width = (info.cb_limit // (8 * 4)) // 32 * 32
x = torch.rand(1, 1, 4, width).to(torch.bfloat16)
xt = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)
slot = 2 * width * 4
head = 3 * slot // 4
tiles_per_bank = (info.cb_limit - head) // (32 * 32 * 2)
res = ttnn.allocate_tensor_on_device(
    ttnn.Shape([1, 1, 32 * tiles_per_bank, 32 * info.l1_num_banks]),
    ttnn.bfloat16,
    ttnn.TILE_LAYOUT,
    d,
    ttnn.L1_MEMORY_CONFIG,
)
print(
    "DBG headroom",
    res.buffer_address() - info.address_at_first_l1_cb_buffer,
    "live",
    PD._live_cb_budget(xt, [1, 1, 4, width], [1, 1, 1, 4]),
)
out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4, width * 4]), xt.dtype, xt.layout, d, xt.memory_config())
try:
    p = PD._make_page_plan(xt, out, [1, 1, 4, width], [1, 1, 1, 4])
    print("DBG plan", p.write_reps, p.buffer_depth, p.slot_bytes, p.block_pages)
    o = gen_repeat(xt, [1, 1, 1, 4])
    print("DBG eq", torch.equal(ttnn.to_torch(o), x.repeat(1, 1, 1, 4)))
except Exception as e:
    print("DBG err", e)
ttnn.close_device(d)
