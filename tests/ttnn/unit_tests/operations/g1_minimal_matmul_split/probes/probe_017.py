import ttnn, itertools
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

device = ttnn.open_device(device_id=0)
F = {"HiFi2": ttnn.MathFidelity.HiFi2, "HiFi4": ttnn.MathFidelity.HiFi4, "LoFi": ttnn.MathFidelity.LoFi}
shapes = [
    (512, 5120, 8704),
    (2048, 5120, 8704),
    (512, 4096, 4096),
    (1024, 4096, 4096),
    (4096, 4096, 4096),
    (2048, 3072, 3072),
    (1024, 2048, 8192),
    (2048, 2048, 2048),
    (8192, 4096, 64 * 32),
    (1024, 6144, 9216),
    (2048, 1536, 5120),
    (512, 8192, 4096),
    (4096, 1536, 5120),
    (9472, 5120, 3456),
    (384, 1536, 1024),
    (2048, 3072, 128 * 3),
]
for (M, K, N), bdt, epi, fid in itertools.product(
    shapes, [ttnn.bfloat16, ttnn.bfloat4_b], ["none", "bias", "swiglu"], ["HiFi2", "LoFi"]
):
    if N % 3:
        chunks = 1
    else:
        chunks = 3
    try:
        a = ttnn.allocate_tensor_on_device(ttnn.Shape([1, M, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
        b = ttnn.allocate_tensor_on_device(ttnn.Shape([K, N]), bdt, ttnn.TILE_LAYOUT, device)
        no = N // 2 if epi == "swiglu" else N
        ch = chunks if (no // chunks) % 32 == 0 else 1
        outs = [
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, M, no // ch]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
            for _ in range(ch)
        ]
        row = (
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
            if epi == "bias"
            else None
        )
        geom, grid, blk, _ = pd.plan(a, b, outs, True, device, epilogue=epi, row=row, math_fidelity=F[fid])
        mode = pd.operand_mode(geom, grid, blk)
        split = pd.r1a_split(geom, grid, blk)
        rn = pd.none_raw_walk(geom, grid, blk)
        ramp = pd.k_head_ramp(
            blk,
            mode,
            geom.epilogue,
            split=split,
            none_raw=rn and pd.NONE_RAW_WALK_RAMP and not pd.r1a_prefetch(geom, grid, blk),
        )
        nb = -(-grid.core_m_tiles // blk.block_m_tiles) * -(-grid.core_n_tiles // blk.block_n_tiles)
        if ramp[0] and nb > 1:
            print(
                f"P {M}x{K}x{N} {bdt} {epi} {fid}: {pd.regime(geom,grid,blk)} split={split} raw_none={rn} ramp={ramp} nb={nb} bk={blk.block_k_tiles} nkb={blk.num_k_blocks} last={blk.last_block_k_tiles} sb={blk.sb_h}x{blk.sb_w} place={grid.placement}",
                flush=True,
            )
        for t in [a, b, *outs] + ([row] if row is not None else []):
            ttnn.deallocate(t)
    except Exception as e:
        print(f"P {M}x{K}x{N} {epi} ERR {str(e)[:80]}")
ttnn.close_device(device)
