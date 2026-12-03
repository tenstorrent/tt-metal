import torch, ttnn
from ttnn.operations.aten_typecast import aten_typecast

device = ttnn.open_device(device_id=0)
try:
    pats = [
        0x7FC00000,
        0x7F810000,
        0x7FFF0000,
        0xFFC00000,
        0x7F800000,
        0x7F7F0000,
        0x7F800001,
        0x7FBF0000,
        0x7FC10000,
        0xFF810000,
    ]
    sp = [p - (1 << 32) if p >= 1 << 31 else p for p in pats]
    x = torch.tensor(sp, dtype=torch.int32).view(torch.float32)
    xx = x.repeat(103)[:1024].reshape(32, 32)
    tx = ttnn.from_torch(xx, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    # check the input arrived intact
    back = ttnn.to_torch(tx).flatten()[:10].view(torch.int32)
    print("RES in   ", [hex(v & 0xFFFFFFFF) for v in back.tolist()])
    o = ttnn.to_torch(aten_typecast(tx, src="float32", dst="bfloat16")).flatten()[:10].view(torch.int16)
    print("RES f32->bf16", [hex(v & 0xFFFF) for v in o.tolist()])
    o = ttnn.to_torch(aten_typecast(tx, src="float32", dst="float32")).flatten()[:10].view(torch.int32)
    print("RES f32->f32 ", [hex(v & 0xFFFFFFFF) for v in o.tolist()])
    # bf16 holder: does from_torch / to_torch keep a bf16 NaN at all (host round trip)?
    xb = x.to(torch.bfloat16).repeat(103)[:1024].reshape(32, 32)
    print("RES bf16 host", [hex(v & 0xFFFF) for v in xb.flatten()[:10].view(torch.int16).tolist()])
    txb = ttnn.from_torch(xb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    print("RES bf16 dev rt", [hex(v & 0xFFFF) for v in ttnn.to_torch(txb).flatten()[:10].view(torch.int16).tolist()])
    o = ttnn.to_torch(aten_typecast(txb, src="bfloat16", dst="bfloat16")).flatten()[:10].view(torch.int16)
    print("RES bf16->bf16", [hex(v & 0xFFFF) for v in o.tolist()])
    o = ttnn.to_torch(aten_typecast(txb, src="bfloat16", dst="float32")).flatten()[:10].view(torch.int32)
    print("RES bf16->f32 ", [hex(v & 0xFFFFFFFF) for v in o.tolist()])
finally:
    ttnn.close_device(device)
