"""Embedding role: X[b, s] = table[tok[b]] for the 3 streams, exact (bf16 -> fp32).

    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_embed B H
"""
import sys
import traceback

import torch
import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.embed import Embed, SlotTable, embedding_table
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.program import FusedProgram
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.decode import slot_table
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.hub import D, HubPlan, ResidualState


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    H = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    torch.manual_seed(0)
    V = 1024
    W = torch.randn(V, D).bfloat16()
    mesh = fmesh.open_mesh()
    try:
        cores = [ttnn.CoreCoord(4 + i % 6, i // 6) for i in range(H)]
        plan = HubPlan(mesh, B, cores)
        state = ResidualState(plan)
        state.write_x(torch.full((B, 3, D), 7.0))
        table = embedding_table(mesh, W)
        ok = True
        for trial in range(2):
            ids = torch.randint(0, V, (B,), dtype=torch.int32)
            if B > 1 and trial == 1:
                ids[1] = -1
            tok = ttnn.from_torch(ids.reshape(1, B), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            # with the per-step GDP slot table: row 1 inactive in trial 1 (pos -1) -> dummy slot B
            pos = torch.arange(B, dtype=torch.int32) + 7
            if B > 1 and trial == 1:
                pos[1] = -1
            pos_t = ttnn.from_torch(pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            tab = slot_table(mesh, [999] * 32)
            prog = FusedProgram(mesh, "embed")
            Embed(prog, state, table, tok).role()
            SlotTable(prog, ttnn.CoreCoord(10, 9), pos_t, tab, B, B).role()
            prog.enable_trace()
            prog.run()
            ttnn.synchronize_device(mesh)
            got = ttnn.to_torch(ttnn.get_device_tensors(tab)[0]).reshape(-1).to(torch.int64)
            exp = torch.tensor([b if (b < B and pos[b] >= 0) else B for b in range(32)])
            ok &= bool(torch.equal(got, exp))
            print(f"RES B={B} trial {trial} slot table {'ok' if torch.equal(got, exp) else 'WRONG'} {got[:B + 1].tolist()}",
                  flush=True)
            ref = W[ids.clamp_min(0).long()].float()
            for chip in range(mesh.shape[1]):
                X = state.read_x(chip)
                err = max(float((X[:, s] - ref).abs().max()) for s in range(3))
                ok &= err == 0
                print(f"RES B={B} H={H} trial {trial} chip {chip} max|err| {err:.3g}", flush=True)
        print(f"RES embed {'PASS' if ok else 'FAIL'}", flush=True)
    except Exception:
        traceback.print_exc()
        print("RES ERROR", flush=True)
    finally:
        fmesh.close_mesh(mesh)


if __name__ == "__main__":
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import exit_on_fail

    exit_on_fail(main)
