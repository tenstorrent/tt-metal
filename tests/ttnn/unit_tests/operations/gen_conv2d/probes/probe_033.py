import ttnn, torch

for l1s in (0, 32768):
    d = ttnn.open_device(device_id=0, l1_small_size=l1s)
    print("l1_small", l1s)
    print(" unreserved", ttnn.get_max_worker_l1_unreserved_size())
    print(" base L1", ttnn.get_allocator_base_address(d, ttnn.BufferType.L1))
    print(" base L1_SMALL", ttnn.get_allocator_base_address(d, ttnn.BufferType.L1_SMALL))
    mv = ttnn.get_memory_view(d, ttnn.BufferType.L1)
    print(
        " mv",
        mv.num_banks,
        mv.total_bytes_per_bank,
        mv.total_bytes_allocated_per_bank,
        mv.largest_contiguous_bytes_free_per_bank,
    )
    print(" attrs", [a for a in dir(mv) if not a.startswith("_")])
    t = ttnn.from_torch(
        torch.zeros(1, 1, 64 * 64, 64), dtype=ttnn.bfloat16, device=d, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    mv = ttnn.get_memory_view(d, ttnn.BufferType.L1)
    print(" after", mv.total_bytes_allocated_per_bank, mv.largest_contiguous_bytes_free_per_bank, t.buffer_address())
    bt = mv.block_table
    print(" bt", type(bt), bt if not hasattr(bt, "__len__") else list(bt)[:6])
    mvs = ttnn.get_memory_view(d, ttnn.BufferType.L1_SMALL)
    print(" small", mvs.total_bytes_per_bank, list(mvs.block_table)[:3])
    print(" dev", [a for a in dir(d) if "l1" in a.lower() or "low" in a.lower()])
    ttnn.close_device(d)
