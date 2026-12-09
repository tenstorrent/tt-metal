import torch, ttnn, traceback
from ttnn.operations.gen_clone import gen_clone

dev = ttnn.open_device(device_id=0)
D = {
    "f32": ttnn.float32,
    "bf16": ttnn.bfloat16,
    "bf8": ttnn.bfloat8_b,
    "bf4": ttnn.bfloat4_b,
    "i32": ttnn.int32,
    "u32": ttnn.uint32,
    "u16": ttnn.uint16,
    "u8": ttnn.uint8,
}


def make(dt, layout, shape=(2, 64, 96)):
    if dt in (ttnn.int32,):
        t = torch.randint(-100, 100, shape, dtype=torch.int32)
    elif dt in (ttnn.uint32, ttnn.uint16, ttnn.uint8):
        t = torch.randint(0, 200, shape, dtype=torch.int32)
    else:
        t = torch.randn(shape)
    return ttnn.from_torch(t, dtype=dt, layout=layout, device=dev)


for layout in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
    for ni, di in D.items():
        try:
            x = make(di, layout)
        except Exception as e:
            print(f"FORM {layout} {ni}: cannot build")
            continue
        for no, do in [("None", None)] + list(D.items()):
            try:
                ref = ttnn.to_torch(ttnn.clone(x, dtype=do))
            except Exception as e:
                st = "stock-refuses"
                try:
                    gen_clone(x, dtype=do)
                    g = "g6-ok"
                except Exception as e2:
                    g = "g6-refuses:" + str(e2).split("\n")[0][:80]
                print(f"FORM {layout} {ni}->{no}: {st} / {g}")
                continue
            try:
                out = ttnn.to_torch(gen_clone(x, dtype=do))
                eq = (
                    torch.equal(out.to(ref.dtype), ref)
                    if out.dtype == ref.dtype
                    else torch.equal(out.float(), ref.float())
                )
                ne = (out.float() != ref.float()).sum().item()
                print(f"FORM {layout} {ni}->{no}: stock-ok / g6 {'EQUAL' if eq else 'DIFF '+str(ne)}")
            except Exception as e:
                print(f"FORM {layout} {ni}->{no}: stock-ok / g6-FAIL {str(e).splitlines()[0][:120]}")
print("SUM done")
ttnn.close_device(dev)
