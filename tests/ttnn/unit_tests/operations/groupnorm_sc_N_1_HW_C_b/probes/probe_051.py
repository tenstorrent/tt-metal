# R13 sweep: rel-RMS of ours vs native use_welford=True per path and mean (std 1), fp64 reference of the quantized input.
# Path selection: env R13_PATHS (comma-separated indices), means: env R13_MEANS.
import os, torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b, TUNING_OVERRIDES
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config

dev = ttnn.open_device(device_id=0)
BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
EPS = 1e-5


def rel(a, e):
    d = a.double() - e.double()
    return (d.pow(2).mean().sqrt() / e.double().std()).item()


def pcc(a, e):
    return torch.corrcoef(torch.stack([a.double().flatten(), e.double().flatten()]))[0, 1].item()


def ref(x, G, g, b):
    o = torch.nn.functional.group_norm(
        x.double().squeeze(1).permute(0, 2, 1), G, weight=g.double(), bias=b.double(), eps=EPS
    )
    return o.permute(0, 2, 1).unsqueeze(1)


def to_t(t):
    return t if isinstance(t, torch.Tensor) else ttnn.to_torch(t)


def native_dram(x, G, g, b, dtype=BF16):
    N, _, HW, C = x.shape
    grid = ttnn.determine_expected_group_norm_dram_grid_size(
        device=dev, num_channels=C, num_groups=G, input_nhw=N * HW, num_batches=N
    )
    [tg, tb], mask = ttnn.dram_group_norm_params_from_torch([g, b], C, G, dev, core_grid=grid, return_mask=True)
    xr = ttnn.from_torch(x, dtype=dtype, layout=RM, device=dev, memory_config=DRAM)
    xt = ttnn.tilize_with_zero_padding(xr, use_multicore=True)
    o = ttnn.group_norm(
        xt,
        num_groups=G,
        epsilon=EPS,
        input_mask=mask,
        weight=tg,
        bias=tb,
        memory_config=DRAM,
        inplace=False,
        use_welford=True,
    )
    return ttnn.to_torch(o).float()


def native_sharded(x, G, g, b, gx, gy, layout, inplace):
    N, _, HW, C = x.shape
    grid = ttnn.CoreGrid(y=gy, x=gx)
    m = ttnn.from_torch(
        to_t(ttnn.create_group_norm_input_mask(C, G, grid.y)), dtype=B8, layout=TILE, device=dev, memory_config=DRAM
    )
    gt = ttnn.from_torch(
        to_t(ttnn.create_group_norm_weight_bias_rm(g, C, grid.y)), dtype=BF16, layout=RM, device=dev, memory_config=DRAM
    )
    bt = ttnn.from_torch(
        to_t(ttnn.create_group_norm_weight_bias_rm(b, C, grid.y)), dtype=BF16, layout=RM, device=dev, memory_config=DRAM
    )
    sg = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    spec = ttnn.ShardSpec(sg, [N * HW // grid.x, C // grid.y], ttnn.ShardOrientation.COL_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)
    xt = ttnn.to_memory_config(ttnn.from_torch(x, dtype=BF16, layout=layout, device=dev, memory_config=DRAM), mc)
    o = ttnn.group_norm(
        xt,
        num_groups=G,
        epsilon=EPS,
        input_mask=m,
        weight=gt,
        bias=bt,
        memory_config=mc,
        core_grid=grid,
        inplace=inplace,
        use_welford=True,
    )
    return ttnn.to_torch(o).float()


def ours(x, G, g, b, *, dtype=BF16, layout=TILE, mem=DRAM, grid=None, in_place=False, tuning=None):
    C = x.shape[-1]
    tg = ttnn.from_torch(g.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=dev, memory_config=DRAM)
    tb = ttnn.from_torch(b.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=dev, memory_config=DRAM)
    if grid is not None:
        mem = block_shard_memory_config(tuple(x.shape), grid, layout=layout, dtype=dtype, device=dev)
    xt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=dev, memory_config=mem)
    saved = dict(TUNING_OVERRIDES)
    TUNING_OVERRIDES.update(tuning or {})
    try:
        o = groupnorm_sc_N_1_HW_C_b(xt, G, gamma=tg, beta=tb, eps=EPS, in_place=in_place)
    finally:
        TUNING_OVERRIDES.clear()
        TUNING_OVERRIDES.update(saved)
    return ttnn.to_torch(o).float()


def quant(x, dtype):
    if dtype == F32:
        return x.float()
    if dtype == B8:
        return ttnn.to_torch(ttnn.from_torch(x.float(), dtype=B8, layout=TILE)).float()
    return x.to(torch.bfloat16).float()


def b8_round(y):
    return ttnn.to_torch(ttnn.from_torch(y.float(), dtype=B8, layout=TILE)).float()


PATHS = [
    (
        "sharded RM ip 4096x640 G32 8x8",
        (1, 1, 4096, 640),
        32,
        dict(layout=RM, grid=(8, 8), in_place=True),
        lambda x, g, b: native_sharded(x, 32, g, b, 8, 8, RM, True),
    ),
    ("DRAM TILE 512x768 G32", (1, 1, 512, 768), 32, dict(), lambda x, g, b: native_dram(x, 32, g, b)),
    (
        "sharded TILE 16384x512 G32 8x8",
        (1, 1, 16384, 512),
        32,
        dict(grid=(8, 8)),
        lambda x, g, b: native_sharded(x, 32, g, b, 8, 8, TILE, False),
    ),
    (
        "ragged sharded TILE 1024x1280 G32 8x7",
        (1, 1, 1024, 1280),
        32,
        dict(grid=(8, 7)),
        lambda x, g, b: native_dram(x, 32, g, b),
    ),
    (
        "ragged sharded RM 4096x640 G32 6x8",
        (1, 1, 4096, 640),
        32,
        dict(layout=RM, grid=(6, 8)),
        lambda x, g, b: native_dram(x, 32, g, b),
    ),
    ("L1-interleaved TILE 512x768 G32", (1, 1, 512, 768), 32, dict(mem=L1), lambda x, g, b: native_dram(x, 32, g, b)),
    (
        "DRAM stream TILE 4096x320 G32 (K=0)",
        (1, 1, 4096, 320),
        32,
        dict(tuning=dict(max_resident_chunks=0, chunk_tiles_target=10)),
        lambda x, g, b: native_dram(x, 32, g, b),
    ),
    ("hw non-aligned DRAM TILE 200x1024 G32", (1, 1, 200, 1024), 32, dict(), lambda x, g, b: native_dram(x, 32, g, b)),
    (
        "bf8b DRAM TILE 512x768 G32",
        (1, 1, 512, 768),
        32,
        dict(dtype=B8),
        lambda x, g, b: b8_round(native_dram(x, 32, g, b)),
    ),
    (
        "fp32 DRAM TILE 512x768 G32",
        (1, 1, 512, 768),
        32,
        dict(dtype=F32),
        lambda x, g, b: native_dram(x, 32, g, b, F32),
    ),
]
sel = [int(i) for i in os.environ.get("R13_PATHS", ",".join(str(i) for i in range(len(PATHS)))).split(",")]
MEANS = [float(m) for m in os.environ.get("R13_MEANS", "0,1,10,30,100,1000").split(",")]
try:
    for i in sel:
        name, shape, G, kw, nat = PATHS[i]
        C = shape[-1]
        torch.manual_seed(1)
        g = torch.randn(C).to(torch.bfloat16)
        b = torch.randn(C).to(torch.bfloat16)
        dtype = kw.get("dtype", BF16)
        for mean in MEANS:
            torch.manual_seed(0)
            x = quant(torch.randn(shape) + mean, dtype)
            xin = x if dtype == F32 else x.to(torch.bfloat16)
            e = ref(x, G, g, b)
            try:
                yo = ours(x if dtype == B8 else xin, G, g, b, **kw)
                ro, po = rel(yo, e), pcc(yo, e)
            except Exception as ex:
                print("ERR ours", name, mean, repr(ex)[:300], flush=True)
                continue
            try:
                rn = rel(nat(xin, g, b), e)
            except Exception as ex:
                rn = float("nan")
                print("ERR native", name, mean, repr(ex)[:300], flush=True)
            print(f"ROW {name} | {mean:g} | {ro:.5f} | {rn:.5f} | {ro / rn:.3f} | {po:.6f}", flush=True)
finally:
    ttnn.close_device(dev)
