import torch, ttnn

device = ttnn.open_device(device_id=0)
l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)


def ids(b, B):
    return ttnn.Tensor(torch.randint(0, B, (1, 1, 1, b)), ttnn.uint32).to(device, l1)


def show(tag, t):
    print(
        "PROBE",
        tag,
        "shape",
        t.shape,
        "padded",
        t.padded_shape,
        t.dtype,
        t.layout,
        "mc",
        t.memory_config(),
        "pg",
        t.buffer_page_size(),
        t.buffer_aligned_page_size(),
    )


try:
    bi = ids(2, 4)
    show("ids", bi)
    a = ttnn.from_torch(
        torch.rand(4, 1, 20, 24, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    b = ttnn.from_torch(
        torch.rand(2, 1, 20, 24, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    show("tile_default_out", ttnn.indexed_fill(bi, a, b))
    # width sharded RM
    ws = ttnn.create_sharded_memory_config(
        shape=(4, 1, 64, 128), core_grid=ttnn.CoreGrid(y=2, x=2), strategy=ttnn.ShardStrategy.WIDTH
    )
    a = ttnn.from_torch(
        torch.rand(4, 1, 64, 128, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ws,
    )
    show("ws_rm_in", a)
    b = ttnn.from_torch(
        torch.rand(2, 1, 64, 128, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=l1,
    )
    show("ws_rm_out_none", ttnn.indexed_fill(bi, a, b))
    pass
    # nd sharded RM
    gs = device.compute_with_storage_grid_size()
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gs.x - 1, gs.y - 1))])
    nd = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([1, 1, 32, 32]), grid))
    a = ttnn.from_torch(
        torch.rand(4, 1, 32, 32, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=nd,
    )
    show("nd_rm_in", a)
    show(
        "nd_rm_out_none",
        ttnn.indexed_fill(
            bi,
            a,
            ttnn.from_torch(
                torch.rand(2, 1, 32, 32, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=l1,
            ),
        ),
    )
    # specless
    for ml in [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ]:
        a = ttnn.from_torch(
            torch.rand(2, 1, 32, 64, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=l1,
        )
        b = ttnn.from_torch(
            torch.rand(1, 1, 32, 64, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=l1,
        )
        show(
            f"specless_{ml}",
            ttnn.indexed_fill(ids(1, 2), a, b, memory_config=ttnn.MemoryConfig(ml, ttnn.BufferType.L1)),
        )
    # dim=3 RM, dim=2 tile
    a = ttnn.from_torch(
        torch.rand(2, 3, 4, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    b = ttnn.from_torch(
        torch.rand(2, 3, 4, 8, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    show("dim3_tile", ttnn.indexed_fill(ids(8, 64), a, b, dim=3))
    print(
        "PROBE gridsize",
        gs,
        "dram align",
        ttnn.get_dram_alignment(),
        "l1 align",
        ttnn.get_l1_alignment() if hasattr(ttnn, "get_l1_alignment") else None,
    )
    print("PROBE cache entries", device.num_program_cache_entries())
    for t in [1]:
        try:
            ttnn.indexed_fill(bi, a, b, dim=4)
        except Exception as e:
            print("PROBE oob", type(e).__name__, str(e)[:300])
    # ids rank1
    try:
        r = ttnn.indexed_fill(
            ttnn.from_torch(
                torch.tensor([1, 0], dtype=torch.int64).to(torch.uint32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
            ),
            ttnn.from_torch(
                torch.rand(4, 1, 1, 32, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                device=device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            ),
            ttnn.from_torch(
                torch.rand(2, 1, 1, 32, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                device=device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            ),
        )
        show("ids_rank1", r)
    except Exception as e:
        print("PROBE ids_rank1", type(e).__name__, str(e)[:300])
finally:
    ttnn.close_device(device)
