# Precision probe for prefill building blocks: least-squares gain and PCC of rms_norm / typecast / matmul vs fp32.
import torch

import ttnn

GOLD = "/home/ttuser/bringup-gemma4-12b-p150/work/goldens/short/agentic"
dev = ttnn.open_device(device_id=0)
D = ttnn.DRAM_MEMORY_CONFIG


def stats(tt, ref):
    tt, ref = tt.double().flatten(), ref.double().flatten()
    g = float(tt @ ref / (ref @ ref))
    a, b = tt - tt.mean(), ref - ref.mean()
    return f"gain {g:.5f} pcc {float(a @ b / (a.norm() * b.norm())):.6f}"


def tor(t):
    return ttnn.to_torch(t).float()


g5 = torch.load(f"{GOLD}/layer_05.pt", weights_only=False)["intermediates"]
kraw = g5["k_raw"]  # [474, 1, 512]
ref_v = g5["v_after_norm"]
x = torch.zeros(1, 1, 512, 512)
x[0, 0, :474] = kraw[:, 0]
refn = torch.zeros(1, 1, 512, 512)
refn[0, 0, :474] = ref_v[:, 0]
for acc in (True, False):
    for fid in (ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2):
        for legacy in (False, True):
            for indt in (ttnn.bfloat16, ttnn.float32):
                cfg = ttnn.init_device_compute_kernel_config(
                    dev.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=acc, packer_l1_acc=False
                )
                pc = ttnn.LayerNormDefaultProgramConfig(legacy_reduction=legacy)
                xt = ttnn.from_torch(x, dtype=indt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
                try:
                    y = ttnn.rms_norm(xt, epsilon=1e-6, compute_kernel_config=cfg, program_config=pc, memory_config=D)
                    y8 = ttnn.typecast(ttnn.typecast(y, ttnn.bfloat16), ttnn.bfloat8_b)
                    print(
                        f"rms_norm in={indt} acc={acc} fid={fid} legacy={legacy}: {stats(tor(y)[0,0,:474], refn[0,0,:474])}"
                        f" | ->bfp8 {stats(tor(y8)[0,0,:474], refn[0,0,:474])}",
                        flush=True,
                    )
                except Exception as e:
                    print("fail", indt, acc, fid, legacy, str(e)[:200], flush=True)
# bfp8 typecast of the fp32 reference itself (rounding bias)
r8 = ttnn.typecast(ttnn.from_torch(refn, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), ttnn.bfloat8_b)
print("typecast(ref bf16 -> bfp8):", stats(tor(r8)[0, 0, :474], refn[0, 0, :474]))
rb = ttnn.from_torch(refn, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
print("host from_torch(ref -> bfp8):", stats(tor(rb)[0, 0, :474], refn[0, 0, :474]))
rb16 = ttnn.from_torch(refn, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
print("host ref -> bf16:", stats(tor(rb16)[0, 0, :474], refn[0, 0, :474]))
ttnn.close_device(dev)
