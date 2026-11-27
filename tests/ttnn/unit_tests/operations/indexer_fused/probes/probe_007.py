import ttnn
from ttnn.operations.indexer_fused import indexer_fused_program_descriptor as pd
from eval.golden_tests.indexer_fused.topology import FABRIC_CONFIG

ttnn.set_fabric_config(FABRIC_CONFIG)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 2))
try:
    free = ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    print("BUDGET free", free, "budget", free - pd.L1_RESERVE)
    dt = {
        "act": ttnn.bfloat16,
        "qr": ttnn.bfloat16,
        "weight": ttnn.bfloat8_b,
        "wp": ttnn.bfloat16,
        "affine": ttnn.bfloat16,
    }

    class P:
        pass

    for rope in (False, True):
        p = P()
        p.Rb = 40
        p.C = 4 if rope else 2
        p.rope = rope
        p.rope_rows = 8
        for kb in (1, 2, 4, 8):
            t = pd._q_cbs(p, kb, dt, ttnn.float32)
            print("Q", rope, kb, pd._cb_bytes(t), [(i, pages * (ps or ttnn.tile_size(d))) for i, d, pages, ps in t])
finally:
    ttnn.close_mesh_device(mesh)
