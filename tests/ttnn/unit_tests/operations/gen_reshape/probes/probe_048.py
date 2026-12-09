import torch, ttnn
import sys, ttnn.operations.gen_reshape

G = sys.modules["ttnn.operations.gen_reshape.gen_reshape"]
dev = ttnn.open_device(device_id=0)
fn = ttnn._ttnn.operations.data_movement.reshape_force_native
HOG = 16


def hog_leaving(free):
    v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    p = (v.largest_contiguous_bytes_free_per_bank - free) // HOG
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape((p * v.num_banks, HOG // 2)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
    )


def native_runs(x, out, free):
    h = hog_leaving(free)
    try:
        dev.clear_program_cache()
        ttnn.deallocate(fn(x, out, memory_config=ttnn.DRAM_MEMORY_CONFIG))
        return True
    except RuntimeError as e:
        return False
    finally:
        ttnn.deallocate(h)


v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print(
    "R12 base",
    ttnn._ttnn.device.GetAllocatorBaseAddress(dev, ttnn.BufferType.L1),
    "free",
    v.largest_contiguous_bytes_free_per_bank,
    "banks",
    v.num_banks,
)
for name, i, o, dt, lay in [
    ("tile_rows", [1, 256, 4096], [1, 256, 32, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ("mapped", [1, 1, 32, 100], [1, 1, 100, 32], ttnn.float32, ttnn.TILE_LAYOUT),
    ("lcm", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.float32, ttnn.TILE_LAYOUT),
    ("rm", [64, 97], [97, 64], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
]:
    x = ttnn.from_torch(torch.rand(i).to(torch.bfloat16), dtype=dt, layout=lay, device=dev)
    lo, hi = 0, 32 * 1024
    while hi - lo > HOG:
        m = (lo + hi) // 2 // HOG * HOG
        if native_runs(x, o, m):
            hi = m
        else:
            lo = m
    G._active_l1_budget = 10**9
    G.L1_OP_BUDGET_SAVE = G.L1_OP_BUDGET
    # measure op's minimal plan: budget = huge but force block_atoms=1
    G.MAX_BLOCK_ATOMS = 1
    try:
        req = G._resolve_request(x, o, None)
        out_mc = G._output_memory_config(x, tuple(o), ttnn.DRAM_MEMORY_CONFIG)
        plan = G._plan_for(x, req, out_mc, G._worker_cores(dev))
        need = plan.l1_bytes_per_core
        print(
            "R12",
            name,
            "native edge",
            hi,
            "op one-atom plan bytes",
            need,
            plan.regime,
            "block",
            plan.block_atoms,
            "stage",
            plan.stage_slot_bytes,
            "image",
            plan.image_slot_bytes,
            "plan",
            plan.plan_bytes,
        )
    finally:
        G.MAX_BLOCK_ATOMS = None
        G._active_l1_budget = None
    # does op run at native edge if budget unconstrained by margin?
    h = hog_leaving(hi)
    vv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    print("R12", name, "free at edge", vv.largest_contiguous_bytes_free_per_bank)
    ttnn.deallocate(h)
ttnn.close_device(dev)
