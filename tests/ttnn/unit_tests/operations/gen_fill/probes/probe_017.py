import struct, torch, ttnn
from ttnn.operations.gen_fill import gen_fill

FMIN = 1.1754943508222875e-38


def f32(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


vals = [
    0.0,
    -0.0,
    1e-45,
    -1e-45,
    5e-324,
    -5e-324,
    1e-40,
    -1e-40,
    1e-39,
    -1e-39,
    1e-38,
    -1e-38,
    f32(0x007FFFFF),
    -f32(0x007FFFFF),
    f32(0x00800000),
    -f32(0x00800000),
    f32(0x00800001),
    -f32(0x00800001),
    FMIN * (1 - 1e-9),
    -FMIN * (1 - 1e-9),
    FMIN * (1 - 2**-25),
    FMIN * (1 - 2**-26),
    FMIN * (1 - 2**-30),
    -FMIN * (1 - 2**-30),
    FMIN * (1 + 1e-9),
    f32(0x00810000),
    f32(0x0080FFFF),
    f32(0x00808000),
    f32(0x00807FFF),
    f32(0x00018000),
    1.0,
    -1.5,
    3.4e38,
]
dev = ttnn.open_device(device_id=0)
for dt, tdt in [
    (ttnn.float32, torch.float32),
    (ttnn.bfloat16, torch.bfloat16),
    (ttnn.int32, torch.int32),
    (ttnn.uint32, torch.int32),
    (ttnn.uint16, torch.int32),
]:
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        x = ttnn.from_torch(torch.zeros(1, 1, 32, 64, dtype=tdt), dtype=dt, layout=lay, device=dev)
        nd = 0
        for v in vals:
            try:
                s = ttnn.to_torch(ttnn.fill(x, v))
                g = ttnn.to_torch(gen_fill(x, v))
            except Exception as e:
                print("ROW", dt, lay, v, "EXC", type(e).__name__, str(e)[:80])
                continue
            iv = torch.int32 if s.element_size() == 4 else torch.int16
            sb = s.flatten()[0:1].view(iv).item() & (0xFFFFFFFF if iv == torch.int32 else 0xFFFF)
            gb = g.flatten()[0:1].view(iv).item() & (0xFFFFFFFF if iv == torch.int32 else 0xFFFF)
            uni = torch.equal(s.view(iv), s.flatten()[0].expand(s.shape).contiguous().view(iv))
            if dt in (ttnn.float32, ttnn.bfloat16) or sb != gb:
                print(
                    "ROW" if sb == gb else "DIFF",
                    str(dt)[-8:],
                    str(lay)[-4:],
                    repr(v),
                    hex(struct.unpack("<I", struct.pack("<f", v))[0]) if abs(v) < 3.5e38 else "",
                    "stock",
                    hex(sb),
                    "op",
                    hex(gb),
                    "uniform" if uni else "NONUNIFORM",
                )
            nd += sb != gb
        print("SUMMARY", dt, lay, nd)
ttnn.close_device(dev)
