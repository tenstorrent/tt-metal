# Debug: why the pressured wide ROW_MAJOR x4 plan does not widen on write.
import torch, ttnn
import ttnn.operations.gen_repeat.gen_repeat_program_descriptor as PD

d = ttnn.open_device(device_id=0)
info = ttnn._ttnn.reports.get_device_info(d)
width = (info.cb_limit // (8 * 4)) // 32 * 32
xt = ttnn.from_torch(torch.rand(1, 1, 4, width).to(torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=d)
print("DBG", xt.memory_config().buffer_type, width, info.cb_limit, info.address_at_first_l1_cb_buffer)
print("DBG live", PD._live_cb_budget(xt, [1, 1, 4, width], [1, 1, 1, 4]))
print("DBG bufs", [(str(b.buffer_type), b.address) for b in ttnn._ttnn.reports.get_buffers(d)][:5])
out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4, width * 4]), xt.dtype, xt.layout, d, xt.memory_config())
p = PD._make_page_plan(xt, out, [1, 1, 4, width], [1, 1, 1, 4])
print("DBG plan", p.write_reps, p.buffer_depth, p.slot_bytes, p.x_page_bytes, p.out_row_pages, p.rep_w)
ttnn.close_device(d)
