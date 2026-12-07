import torch, ttnn

dev = ttnn.open_device(device_id=0)
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


def info(t):
    return f"shape={list(t.shape)} pad={list(t.padded_shape)} dt={t.dtype} lay={t.layout} mc={t.memory_config().memory_layout},{t.memory_config().buffer_type} st={t.storage_type()}"


def run(name, shape, ss, dim, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=DRAM, **kw):
    try:
        tdt = (
            torch.float32
            if dtype in (ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b)
            else (torch.int32 if dtype in (ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8) else torch.bfloat16)
        )
        x = (torch.randn(shape) * 10).to(tdt) if tdt.is_floating_point else torch.randint(0, 100, shape, dtype=tdt)
        xt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=dev, memory_config=mc)
        outs = ttnn.split(xt, ss, dim, **kw)
        ref = torch.split(x, ss, dim)
        ok = all(torch.equal(ttnn.to_torch(o).to(tdt), r) for o, r in zip(outs, ref)) and len(outs) == len(ref)
        print(f"OK {name}: n={len(outs)} eq={ok} out0 {info(outs[0])} out-1 {info(outs[-1])}")
    except Exception as e:
        print(f"ERR {name}: {type(e).__name__}: {str(e).splitlines()[0][:200]}")


run("rank1 tile", [64], 32, 0)
run("rank1 rm", [64], 16, 0, layout=ttnn.ROW_MAJOR_LAYOUT)
run("rank2 nonalign w tile", [128, 100], 50, -1)
run("rank2 nonalign h tile", [100, 128], 50, 0)
run("rank2 padded h", [100, 128], 64, -1)
run("rank3 rm", [3, 4, 8], 2, 1, layout=ttnn.ROW_MAJOR_LAYOUT)
run("rank5", [1, 2, 3, 32, 64], 32, -1)
run("rank6", [1, 2, 1, 3, 32, 64], 32, 2)
run("fp32 tile", [64, 64], 32, -1, dtype=ttnn.float32)
run("bfp8 tile", [64, 64], 32, -1, dtype=ttnn.bfloat8_b)
run("bfp8 nonalign", [64, 64], 16, -1, dtype=ttnn.bfloat8_b)
run("bfp4 tile", [64, 64], 32, -1, dtype=ttnn.bfloat4_b)
run("int32 tile", [64, 64], 32, -1, dtype=ttnn.int32)
run("uint32 tile", [64, 64], 32, -1, dtype=ttnn.uint32)
run("uint16 tile", [64, 64], 32, -1, dtype=ttnn.uint16)
run("uint8 tile", [64, 64], 32, -1, dtype=ttnn.uint8)
run("uint8 rm", [64, 64], 16, -1, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT)
run("int32 rm nonal", [64, 65], 13, -1, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
run("list", [64, 96], [32, 64], -1)
run("list rm", [5, 7], [3, 4], -1, layout=ttnn.ROW_MAJOR_LAYOUT)
run("list zero", [64, 64], [0, 64], -1)
run("tuple", [64, 96], (32, 64), -1)
run("zero dim", [0, 64], 32, -1)
run("zero split dim", [64, 0], 32, -1)
run("ss zero", [64, 64], 0, -1)
run("ss neg", [64, 64], -1, -1)
run("dim oob", [64, 64], 32, 2)
run("dim oob neg", [64, 64], 32, -3)
run("ss>N", [64, 64], 100, -1)
run("mc kw L1", [64, 64], 32, -1, memory_config=L1)
run("dim kw", [64, 64], 32, 0)
run("float ss", [64, 64], 32.0, -1)
try:
    xt = ttnn.from_torch(torch.randn(64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    o = ttnn.split(xt, 32, -1)
    print("host input:", [info(t) for t in o][:1])
except Exception as e:
    print("ERR host", type(e).__name__, str(e).splitlines()[0][:200])
try:
    xt = ttnn.from_torch(torch.randn(64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    o = ttnn.split(input_tensor=xt, split_size=32, dim=-1)
    print("all kw ok", len(o))
except Exception as e:
    print("ERR allkw", type(e).__name__, str(e).splitlines()[0][:200])
try:
    o = ttnn.split(xt, 32, -1, DRAM)
    print("mc positional ok", len(o))
except Exception as e:
    print("ERR mcpos", type(e).__name__, str(e).splitlines()[0][:200])
for kwn in ["output_tensor", "optional_tensor", "out", "output_tensors", "optional_output_tensors"]:
    try:
        pre = [
            ttnn.from_torch(torch.zeros(64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            for _ in range(2)
        ]
        o = ttnn.split(xt, 32, -1, **{kwn: pre})
        print("kw", kwn, "ok", len(o), o[0].buffer_address() == pre[0].buffer_address())
    except Exception as e:
        print("ERR kw", kwn, type(e).__name__, str(e).splitlines()[0][:200])
try:
    o = ttnn.split(xt, 32, -1, queue_id=0)
    print("queue_id ok")
except Exception as e:
    print("ERR qid", type(e).__name__, str(e).splitlines()[0][:200])
ttnn.close_device(dev)
