# R13 debug: which plans change when GATHER_ROWS_PER_CORE 1 -> 2 (L1 fit / K_alloc / chunk) over golden + unit shapes,
# every affine format (bf8b / bf16 / fp32, TILE / RM). Sharded entries use real shard tensors.
import torch, ttnn
import ttnn.operations.groupnorm_sc_N_1_HW_C_b.groupnorm_sc_N_1_HW_C_b_program_descriptor as pd
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.feature_spec import INPUTS
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config

device = ttnn.open_device(device_id=0)
g = device.compute_with_storage_grid_size(); print("grid", g.x, g.y)

class Fake:
    def __init__(s, shape, dtype, layout): s.shape, s.dtype, s.layout = shape, dtype, layout
    def device(s): return device
    def is_sharded(s): return False

def plan(t, G, fmt, gr, **kw):
    pd.GATHER_ROWS_PER_CORE = gr
    try:
        p = pd.plan_or_raise(t, G, has_gamma=True, has_beta=True, fmt=fmt, **kw)
        return (p.gx, p.h, p.K_alloc, p.stream, p.out_writer_chunks, p.ops_path, p.R, p.footprint, p.l1_budget)
    except NotImplementedError as e:
        return "INFEASIBLE"

entries = list(INPUTS) + [((2, 1, 4096, 2112), 1), ((2, 1, 1024, 2080), 1), ((2, 1, 1024, 2080), 4)]
diffs = 0; n = 0; nshard = 0
affs = [(ttnn.bfloat8_b, True), (ttnn.bfloat16, True), (ttnn.bfloat16, False), (ttnn.float32, True), (ttnn.float32, False)]
try:
    for e in entries:
        shape, G = e[0], e[1]
        place = e[2] if len(e) > 2 else None
        if place == "L1": continue
        for dt in (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b):
            for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
                if dt == ttnn.bfloat8_b and lay == ttnn.ROW_MAJOR_LAYOUT: continue
                t = None
                if place is None:
                    t = Fake(shape, dt, lay); variants = [("dram", {}), ("dram-outL1", {"out_l1": True})]
                else:
                    if dt == ttnn.bfloat8_b: continue
                    try:
                        mc = block_shard_memory_config(shape, place, layout=lay, dtype=dt, device=device)
                        t = ttnn.from_torch(torch.zeros(shape), dtype=dt, layout=lay, device=device, memory_config=mc)
                        nshard += 1
                    except Exception as ex:
                        continue
                    variants = [("shard", {}), ("shard-ip", {"in_place": True})]
                for aff, at in affs:
                    fmt = pd.Formats(in_dtype=dt, aff_dtype=aff, aff_tile=at)
                    for name, kw in variants:
                        a = plan(t, G, fmt, 1, **kw); b = plan(t, G, fmt, 2, **kw)
                        n += 1
                        ka = a if a == "INFEASIBLE" else a[:6]
                        kb = b if b == "INFEASIBLE" else b[:6]
                        if ka != kb:
                            diffs += 1
                            print("DIFF", shape, G, place, dt, lay, aff, at, name, "g1=", a, "g2=", b)
                if place is not None:
                    t.deallocate()
finally:
    ttnn.close_device(device)
print("checked", n, "sharded tensors", nshard, "diffs", diffs)
