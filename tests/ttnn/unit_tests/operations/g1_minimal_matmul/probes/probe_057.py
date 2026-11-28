import torch, ttnn
from ttnn.operations.g1_minimal_matmul.perf_experiments.b_coop_rounds.gmm import (
    g1_minimal_matmul_program_descriptor as PD,
)

PD.COOP_C = 1
dev = ttnn.open_device(device_id=0)
a = ttnn.from_torch(torch.zeros(1, 512, 5120), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
b = ttnn.from_torch(torch.zeros(5120, 8704), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
out = ttnn.from_torch(
    torch.zeros(1, 512, 8704),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
d = PD.create_program_descriptor(a, b, out, cfg)
print("PR sems", [(s.id) for s in d.semaphores])
for k in d.kernels:
    if "reader" in k.kernel_source:
        print("PR named", list(k.named_compile_time_args))
        print("PR defines", [x for x in k.defines if "COOP" in x[0] or "LINE" in x[0]])
        rt = k.runtime_args
        for x, y in [(0, 0), (0, 1), (3, 7)]:
            try:
                args = list(rt[x][y])
                print("PR rt", x, y, len(args), args[:60])
            except Exception as e:
                print("PR rt err", x, y, e)
        break
ttnn.close_device(dev)
