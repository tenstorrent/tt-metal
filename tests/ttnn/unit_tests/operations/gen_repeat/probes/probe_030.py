import torch, ttnn
from ttnn.operations.gen_repeat import gen_repeat

dev = ttnn.open_device(device_id=0)
for tname, tile in [("16x16", ttnn.Tile([16, 16])), ("T32", ttnn.Tile([32, 32], transpose_tile=True))]:
    for reps, omc in [
        ([1, 1, 2, 1], None),
        ([1, 1, 1, 2], None),
        ([1, 2, 1, 1], ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG),
        ([1, 1, 3, 1], ttnn.DRAM_MEMORY_CONFIG),
    ]:
        x = torch.rand(1, 1, 128, 64, dtype=torch.bfloat16)
        mc = (
            ttnn.create_sharded_memory_config(
                shape=(128, 64),
                core_grid=ttnn.CoreGrid(x=4, y=1),
                strategy=ttnn.ShardStrategy.HEIGHT,
                use_height_and_width_as_shard_shape=False,
            )
            if False
            else ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
                    (32, 64),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            )
        )
        try:
            xt = ttnn.from_torch(
                x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, tile=tile, memory_config=mc
            )
            o = gen_repeat(xt, reps, memory_config=omc)
            print(
                "R",
                tname,
                reps,
                omc is not None,
                torch.equal(ttnn.to_torch(o), x.repeat(*reps)),
                o.memory_config().memory_layout,
                o.tile.tile_shape,
            )
        except Exception as e:
            print("R", tname, reps, "ERR", type(e).__name__, str(e).splitlines()[0][:150])
ttnn.close_device(dev)
