import torch, ttnn

dev = ttnn.open_device(device_id=0)


def desc(t):
    s = f"shape={tuple(t.shape)} pad={tuple(t.padded_shape)} dt={t.dtype} lay={t.layout} st={t.storage_type()}"
    if ttnn.is_tensor_storage_on_device(t):
        mc = t.memory_config()
        s += f" mc={mc}"
    return s


def call(name, fn):
    try:
        r = fn()
        print("OK", name, desc(r))
        return r
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).split("\n")[0][:200])


torch.manual_seed(0)
x = torch.randn(64, 64, dtype=torch.bfloat16)
t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
r = call("INT_MAX", lambda: ttnn.triu(t, diagonal=2**31 - 1))
print("  INTMAX allzero", bool((ttnn.to_torch(r) == 0).all()), "allkeep", torch.equal(ttnn.to_torch(r), x))
for d in [2**31 - 64, 2**31 - 65, 2**31 - 100, 2**30]:
    r = ttnn.triu(t, diagonal=d)
    g = ttnn.to_torch(r)
    print("  d", d, "allzero", bool((g == 0).all()), "allkeep", torch.equal(g, x))
call("d=-2^31-1", lambda: ttnn.triu(t, diagonal=-(2**31) - 1))
call("d positional", lambda: ttnn.triu(t, 1))
call("d float", lambda: ttnn.triu(t, diagonal=1.0))
call("d bool", lambda: ttnn.triu(t, diagonal=True))
call("d None", lambda: ttnn.triu(t, diagonal=None))
call("input_tensor kw", lambda: ttnn.triu(input_tensor=t, diagonal=1))
call("mc None", lambda: ttnn.triu(t, diagonal=1, memory_config=None))
call("mc L1", lambda: ttnn.triu(t, diagonal=1, memory_config=ttnn.L1_MEMORY_CONFIG))
tl1 = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
call("in L1", lambda: ttnn.triu(tl1, diagonal=1))
call("in L1 mc DRAM", lambda: ttnn.triu(tl1, diagonal=1, memory_config=ttnn.DRAM_MEMORY_CONFIG))
# host input
th = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
call("host tile", lambda: ttnn.triu(th, diagonal=1))
thr = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
call("host rm", lambda: ttnn.triu(thr, diagonal=1))
call("torch input", lambda: ttnn.triu(x, diagonal=1))
# sharded
xs = torch.randn(1, 1, 256, 128, dtype=torch.bfloat16)
for strat in [ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK]:
    grid = {
        ttnn.ShardStrategy.HEIGHT: ttnn.CoreGrid(y=1, x=8),
        ttnn.ShardStrategy.WIDTH: ttnn.CoreGrid(y=1, x=4),
        ttnn.ShardStrategy.BLOCK: ttnn.CoreGrid(y=2, x=4),
    }[strat]
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        try:
            smc = ttnn.create_sharded_memory_config(
                xs.shape, core_grid=grid, strategy=strat, use_height_and_width_as_shard_shape=False
            )
            ts = ttnn.from_torch(xs, dtype=ttnn.bfloat16, layout=lay, device=dev, memory_config=smc)
        except Exception as e:
            print("ERR create", strat, lay, str(e)[:100])
            continue
        r = call(f"sharded in {strat} {lay}", lambda: ttnn.triu(ts, diagonal=1))
        if r is not None:
            print("  match", torch.equal(ttnn.to_torch(r), torch.triu(xs, 1)))
        r = call(
            f"sharded in {strat} {lay} mc DRAM",
            lambda: ttnn.triu(ts, diagonal=1, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        )
        td = ttnn.from_torch(xs, dtype=ttnn.bfloat16, layout=lay, device=dev)
        r = call(f"interleaved in {lay} mc sharded {strat}", lambda: ttnn.triu(td, diagonal=1, memory_config=smc))
        if r is not None:
            print("  match", torch.equal(ttnn.to_torch(r), torch.triu(xs, 1)))
# special values
xv = torch.tensor(
    [[-1.0, float("nan"), float("inf"), -0.0] + [1.0] * 28] * 32, dtype=torch.bfloat16
).T.contiguous()  # column vector of specials in rows
tv = ttnn.from_torch(xv, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
g = ttnn.to_torch(ttnn.triu(tv, diagonal=5))
print(
    "  specials below diag col0 rows0..3 after d=5:",
    g[0:4, 0].tolist(),
    "signbit",
    torch.signbit(g[0:4, 0].float()).tolist(),
)
xi = torch.randint(-100, 100, (32, 32), dtype=torch.int32)
ti = ttnn.from_torch(xi, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=dev)
gi = ttnn.to_torch(ttnn.triu(ti, diagonal=0))
print("  int32 match", torch.equal(gi, torch.triu(xi)))
xf = torch.randn(32, 32) * 1e30
tf = ttnn.from_torch(xf, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
gf = ttnn.to_torch(ttnn.triu(tf, diagonal=0))
print(
    "  f32 bit match",
    torch.equal(gf.view(torch.int32), torch.triu(xf).view(torch.int32)),
    torch.equal(gf, torch.triu(xf)),
)
xu = torch.randint(0, 2**31 - 1, (32, 32), dtype=torch.int64)
tu = ttnn.from_torch(xu, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=dev)
gu = ttnn.to_torch(ttnn.triu(tu, diagonal=0))
print("  u32 match", torch.equal(gu.to(torch.int64), torch.triu(xu)))
# 1D values
x1 = torch.randn(70, dtype=torch.bfloat16)
for lay in [ttnn.TILE_LAYOUT]:
    t1 = ttnn.from_torch(x1, dtype=ttnn.bfloat16, layout=lay, device=dev)
    for d in [0, 3, -5, 40, 70, 100]:
        g1 = ttnn.to_torch(ttnn.triu(t1, diagonal=d))
        ref = x1.clone()
        ref[: max(0, min(70, d))] = 0
        print("  1D d", d, "shape", tuple(g1.shape), "match_rowtriu", torch.equal(g1, ref))
