import torch, ttnn, importlib

pd = importlib.import_module("ttnn.operations.gen_typecast.gen_typecast_program_descriptor")
mod = importlib.import_module("ttnn.operations.gen_typecast.gen_typecast")
dev = ttnn.open_device(device_id=0)
orig = pd._compute_config
x = torch.randint(0, 65535, (1, 1, 64, 64), dtype=torch.int32)
tx = ttnn.from_torch(x, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=dev)
ref = x.float().bfloat16()
for name, fp32, u2d in [
    ("cur", None, None),
    ("fp32 noU2D", True, False),
    ("16b U2D", False, True),
    ("16b noU2D", False, False),
]:

    def cfg(i, o, fp32=fp32, u2d=u2d):
        c = orig(i, o)
        if fp32 is not None:
            c.fp32_dest_acc_en = fp32
            modes = [ttnn.UnpackToDestMode.Default] * 64
            if u2d:
                modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
            c.unpack_to_dest_mode = modes
        return c

    pd._compute_config = cfg
    mod._PROGRAM_CACHE.clear()
    try:
        for od in (ttnn.bfloat16, ttnn.float32, ttnn.int32):
            y = ttnn.to_torch(mod.gen_typecast(tx, od))
            r = x.float().bfloat16().float() if od == ttnn.bfloat16 else x.float()
            print(
                "P:",
                name,
                od,
                "maxdiff",
                (y.float() - r.float()).abs().max().item(),
                y.flatten()[:4].tolist(),
                x.flatten()[:4].tolist(),
            )
    except Exception as e:
        print("P:", name, "ERR", str(e)[:200])
nt = ttnn.to_torch(ttnn.typecast(tx, ttnn.bfloat16))
print("P: native maxdiff", (nt.float() - ref.float()).abs().max().item())
ttnn.close_device(dev)
