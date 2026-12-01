# R13 debug: which plans change when GATHER_ROWS_PER_CORE 1 -> 2 (L1 fit / K_alloc / chunk) over golden + unit shapes.
import ttnn
import ttnn.operations.groupnorm_sc_N_1_HW_C_b.groupnorm_sc_N_1_HW_C_b_program_descriptor as pd
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.feature_spec import INPUTS
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config

device = ttnn.open_device(device_id=0)

class Fake:
    def __init__(s, shape, dtype, layout): s.shape, s.dtype, s.layout = shape, dtype, layout
    def device(s): return device
    def is_sharded(s): return False

def plan(t, G, fmt, gr, **kw):
    pd.GATHER_ROWS_PER_CORE = gr
    try:
        p = pd.plan_or_raise(t, G, has_gamma=True, has_beta=True, fmt=fmt, **kw)
        return (p.gx, p.h, p.R, p.K_alloc, p.stream, p.out_writer_chunks, p.footprint, p.l1_budget)
    except NotImplementedError as e:
        return "INFEASIBLE"

entries = list(INPUTS) + [((2, 1, 4096, 2112), 1), ((1,1,4096,2048),1), ((2,1,4096,2112),32)]
diffs = 0; n = 0
try:
    for e in entries:
        shape, G = e[0], e[1]
        place = e[2] if len(e) > 2 else None
        for dt in (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b):
            for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
                if dt == ttnn.bfloat8_b and lay == ttnn.ROW_MAJOR_LAYOUT: continue
                for aff in (ttnn.float32, ttnn.bfloat16):
                    fmt = pd.Formats(in_dtype=dt, aff_dtype=aff, aff_tile=True)
                    variants = []
                    if place is None:
                        t = Fake(shape, dt, lay)
                        variants = [("dram", t, {}), ("dram-outL1", t, {"out_l1": True})]
                    elif place == "L1":
                        continue  # small shapes; L1 inputs
                    else:
                        if dt == ttnn.bfloat8_b: continue
                        try:
                            mc = block_shard_memory_config(shape, place, layout=lay, dtype=dt, device=device)
                            t = ttnn.zeros(shape, dtype=dt, layout=lay, device=device, memory_config=mc)
                        except Exception as ex:
                            continue
                        variants = [("shard", t, {}), ("shard-ip", t, {"in_place": True})]
                    for name, t, kw in variants:
                        a = plan(t, G, fmt, 1, **kw); b = plan(t, G, fmt, 2, **kw)
                        n += 1
                        if a == "INFEASIBLE" and b == "INFEASIBLE": continue
                        ka = a[:6] if a != "INFEASIBLE" else a
                        kb = b[:6] if b != "INFEASIBLE" else b
                        ra = a[2] if a != "INFEASIBLE" else None; rb = b[2] if b != "INFEASIBLE" else None
                        ka2 = (ka[0], ka[1], ka[3], ka[4], ka[5]) if ka != "INFEASIBLE" else ka
                        kb2 = (kb[0], kb[1], kb[3], kb[4], kb[5]) if kb != "INFEASIBLE" else kb
                        if ka2 != kb2:
                            diffs += 1
                            print("DIFF", shape, G, place, dt, lay, aff, name, "g1=", a, "g2=", b)
finally:
    ttnn.close_device(device)
print("checked", n, "diffs", diffs)
