import sys, torch, ttnn
from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding as G

dev = ttnn.open_device(device_id=0)


def bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def cmp(name, t, **kw):
    try:
        s = ttnn.tilize_with_zero_padding(t, **kw)
    except Exception as e:
        s = e
    try:
        g = G(t, **kw)
    except Exception as e:
        g = e
    if isinstance(s, Exception) or isinstance(g, Exception):
        ok = (
            isinstance(s, Exception)
            and isinstance(g, Exception)
            and (type(s) == type(g) or (isinstance(s, RuntimeError) and isinstance(g, RuntimeError)))
        )
        print(
            "OK " if ok else "ERR",
            name,
            "stock:",
            type(s).__name__,
            "ours:",
            type(g).__name__,
            str(g).splitlines()[:6] if isinstance(g, Exception) else "",
        )
        return
    meta_s = (tuple(s.shape), tuple(s.padded_shape), s.dtype, s.layout, s.memory_config())
    meta_g = (tuple(g.shape), tuple(g.padded_shape), g.dtype, g.layout, g.memory_config())
    vs = s.cpu().to_torch_with_padded_shape()
    vg = g.cpu().to_torch_with_padded_shape()
    same = vs.shape == vg.shape and torch.equal(bits(vs), bits(vg))
    extra = ""
    if not same and vs.shape == vg.shape:
        d = bits(vs) != bits(vg)
        idx = d.nonzero()[0].tolist()
        extra = f"n_diff={int(d.sum())}/{d.numel()} first {idx} stock={vs[tuple(idx)].item()} ours={vg[tuple(idx)].item()} in={ttnn.to_torch(t).reshape(vs.shape[:-2]+(-1,)) if False else ''}"
    print(
        "OK " if (same and meta_s == meta_g) else "BAD",
        name,
        "" if meta_s == meta_g else f"meta {meta_s[:3]} vs {meta_g[:3]}",
        "" if same else extra,
    )


torch.manual_seed(0)


def mk(shape, dt, mc=ttnn.DRAM_MEMORY_CONFIG):
    if dt in (ttnn.int32, ttnn.uint32, ttnn.uint16):
        x = torch.randint(0, 30000, shape).to(torch.int32)
    else:
        x = torch.randn(shape) * 100
    return ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)


exec(open("/tmp/g6probe/conv2.py").read())
ttnn.close_device(dev)
