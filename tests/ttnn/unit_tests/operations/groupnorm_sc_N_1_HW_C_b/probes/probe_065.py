# R13 debug: the regressed golden fp32 cell family, plain (R13 combine) vs exact (hi/lo) - golden inputs (seed base 0).
import math, zlib, torch, ttnn
import eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers as H
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import TUNING_OVERRIDES
cap = {}
def capture(out, expected, **kw):
    cap["a"] = ttnn.to_torch(out).float(); cap["e"] = expected.float()
H.check_output = capture
H.check_placement = lambda *a, **k: None
dev = ttnn.open_device(device_id=0)
try:
    for layout_s, layout in [("ROW_MAJOR", ttnn.ROW_MAJOR_LAYOUT), ("TILE", ttnn.TILE_LAYOUT)]:
        for out_mem in ["L1_INTERLEAVED", "default"]:
            sid = (f"test_op[1x1x32x128_g4-affine=gamma_only-affine_dtype=BFLOAT8_B-affine_layout=TILE-alignment=tile_aligned"
                   f"-dtype=FLOAT32-in_buffer=DRAM-in_place=False-layout={layout_s}-memory_layout=INTERLEAVED-out_mem={out_mem}-shard_fit=none]")
            res = []
            for exact in [False, None]:
                torch.manual_seed(zlib.crc32(f"0:{sid}".encode()))
                TUNING_OVERRIDES["exact_moments"] = exact
                H.run_groupnorm_sc_N_1_HW_C(((1, 1, 32, 128), 4), dtype=ttnn.float32, layout=layout, affine="gamma_only",
                    affine_dtype=ttnn.bfloat8_b, affine_layout=ttnn.TILE_LAYOUT, device=dev, out_mem=out_mem)
                a, e = cap["a"], cap["e"]
                d = (a - e).double()
                rms = math.sqrt(d.pow(2).mean().item()) / e.std().item()
                res.append(rms)
            TUNING_OVERRIDES["exact_moments"] = None
            print(f"CELL layout={layout_s} out_mem={out_mem}: rel RMS plain {res[0]:.5f}  exact {res[1]:.5f}  (bar 0.01)")
finally:
    ttnn.close_device(dev)
