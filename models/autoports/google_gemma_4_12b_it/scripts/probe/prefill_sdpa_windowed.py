# Full-attention layer (16 q heads, 1 KV head, hd 512): paged chunked SDPA vs plain causal SDPA over a contiguous
# K/V with the windowed q offset (GQA K/V chains). Q chunk of S rows at offset c0, keys 0..c0+S-1. Time + agreement.
import os
import time

import torch

import ttnn

dev = ttnn.open_device(device_id=0)
grid = dev.compute_with_storage_grid_size()
D = ttnn.DRAM_MEMORY_CONFIG
S = int(os.environ.get("S", "4096"))
hd, bs = 512, 128
cfg = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=False,
    fp32_dest_acc_en=False,
    packer_l1_acc=False,
)


def timeit(fn, reps=3):
    o = fn()
    ttnn.synchronize_device(dev)
    t = time.perf_counter()
    for _ in range(reps):
        o.deallocate()
        o = fn()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / reps, o


for c0 in [int(x) for x in os.environ.get("STARTS", "0,28672").split(",")]:
    Sk = c0 + S
    torch.manual_seed(0)
    kt = torch.randn(1, 1, Sk, hd)
    vt = torch.randn(1, 1, Sk, hd)
    q = ttnn.from_torch(torch.randn(1, 16, S, hd) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    Kp = ttnn.from_torch(kt.reshape(Sk // bs, 1, bs, hd), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    Vp = ttnn.from_torch(vt.reshape(Sk // bs, 1, bs, hd), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    Kc = ttnn.from_torch(kt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    Vc = ttnn.from_torch(vt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    pt = ttnn.from_torch(
        torch.arange(Sk // bs, dtype=torch.int32)[None], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
    )
    cu = ttnn.from_torch(
        torch.tensor([0, Sk], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
    )
    keys = sum(p + 1 for p in range(c0, c0 + S))
    floor = 2 * 16 * keys * hd / 32768 * 32 / (110 * 1350e6)
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=grid, q_chunk_size=128, k_chunk_size=128, exp_approx_mode=False
    )
    t1, o1 = timeit(
        lambda: ttnn.transformer.chunked_scaled_dot_product_attention(
            q, Kp, Vp, pt, c0, scale=1.0, program_config=pc, compute_kernel_config=cfg, memory_config=D
        )
    )
    print(f"c0={c0} S={S}: floor {floor * 1e3:.2f} ms | paged chunked q128 k128: {t1 * 1e3:.2f} ms", flush=True)
    r1 = ttnn.to_torch(o1).float()
    for qc, kc in [(128, 128), (128, 256), (256, 128), (256, 256), (128, 512)]:
        pcw = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid, q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=False
        )
        try:
            t2, o2 = timeit(
                lambda: ttnn.transformer.scaled_dot_product_attention(
                    q,
                    Kc,
                    Vc,
                    is_causal=True,
                    scale=1.0,
                    cu_window_seqlens=cu,
                    windowed_q_token_offset=c0,
                    program_config=pcw,
                    compute_kernel_config=cfg,
                    memory_config=D,
                )
            )
            r2 = ttnn.to_torch(o2).float()
            d = float((r2 - r1).abs().max())
            print(
                f"   windowed plain q{qc} k{kc}: {t2 * 1e3:.2f} ms (util {floor / t2:.3f}) max|d| vs paged {d:.4f}",
                flush=True,
            )
            o2.deallocate()
        except Exception as e:
            print(f"   windowed plain q{qc} k{kc}: FAIL {str(e).splitlines()[0][:200]}", flush=True)
    for qc, kc in [(256, 64), (256, 32), (512, 32), (256, 128)]:
        if c0 % qc or c0 % kc:
            continue
        pcc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid, q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=False
        )
        try:
            t3, o3 = timeit(
                lambda: ttnn.transformer.chunked_scaled_dot_product_attention(
                    q, Kp, Vp, pt, c0, scale=1.0, program_config=pcc, compute_kernel_config=cfg, memory_config=D
                )
            )
            print(f"   paged chunked q{qc} k{kc}: {t3 * 1e3:.2f} ms", flush=True)
            o3.deallocate()
        except Exception as e:
            print(f"   paged chunked q{qc} k{kc}: FAIL {str(e).splitlines()[0][:200]}", flush=True)
    for t in (q, Kp, Vp, Kc, Vc, pt, cu, o1):
        t.deallocate()
ttnn.close_device(dev)
