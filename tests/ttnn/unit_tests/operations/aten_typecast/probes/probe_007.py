import torch, ttnn
from ttnn.operations.aten_typecast import aten_typecast

device = ttnn.open_device(device_id=0)


def run(x, src, dst, hold_src, hold_dst):
    tx = ttnn.from_torch(x.to(hold_src[0]), dtype=hold_src[1], layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.to_torch(aten_typecast(tx, src=src, dst=dst)).reshape(x.shape)
    exp = x.to(torch.float8_e4m3fn).to(hold_dst)
    same = (out == exp) | (torch.isnan(out) & torch.isnan(exp))
    nan_as_inf = torch.isinf(out) & torch.isnan(exp)
    other = ~same & ~nan_as_inf
    print(
        "RES",
        src,
        dst,
        "bad",
        int((~same).sum()),
        "nan->inf",
        int(nan_as_inf.sum()),
        "other",
        int(other.sum()),
        "of",
        x.numel(),
    )
    bad = other.flatten().nonzero().flatten()
    for i in bad[:8].tolist():
        print("RES   ", x.flatten()[i].item(), "got", out.flatten()[i].item(), "torch", exp.flatten()[i].item())
    return out


try:
    allbf = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(256, 256)
    run(allbf, "bfloat16", "float8_e4m3fn", (torch.bfloat16, ttnn.bfloat16), torch.bfloat16)
    # NaN through rne_bf16 (f32 -> bf16) and copy (bf16 -> bf16): does the Float16_b pack keep NaN?
    x = torch.full((32, 32), float("nan"))
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    print("RES f32->bf16 NaN:", ttnn.to_torch(aten_typecast(tx, src="float32", dst="bfloat16")).flatten()[:2])
    print("RES f32->f32 NaN:", ttnn.to_torch(aten_typecast(tx, src="float32", dst="float32")).flatten()[:2])
    xb = x.to(torch.bfloat16)
    txb = ttnn.from_torch(xb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    print("RES bf16->bf16 NaN:", ttnn.to_torch(aten_typecast(txb, src="bfloat16", dst="bfloat16")).flatten()[:2])
    print("RES bf16->f32 NaN:", ttnn.to_torch(aten_typecast(txb, src="bfloat16", dst="float32")).flatten()[:2])
finally:
    ttnn.close_device(device)
