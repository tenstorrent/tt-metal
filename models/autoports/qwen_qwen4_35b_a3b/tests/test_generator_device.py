# SPDX-License-Identifier: Apache-2.0
"""Device checks of the generator's own state plumbing (tt/generator.py), no model weights:

  1. GDN state slot rows -> vLLM block region (aliased in a QSA kv tensor) -> another slot: bitwise round trip, for
     every GDN layer; timing per user per event (all 30 GDN layers).
  2. slot_remap (cycle through the null block region): rows permuted exactly; QSA tails permuted.
  3. zero_blocks: the kv / kc regions of the listed blocks read zero, neighbours untouched.
  4. decode rows -> output buffer copy (the async output ring).

Run: SNAPSHOT=1 tools/devjob.sh gen_dev 900 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_device
"""

import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import QSA_LAYERS, DeviceState
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import PageCopier, Qwen4Generator, qsa_norm_weights
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as GR
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import default_dir

B, NVB = 8, 24


def main():
    mesh = open_mesh()
    fails = []
    try:
        st = DeviceState(
            mesh, B=B, max_ctx=4096, num_blocks=GC.DEV_PER_VB * NVB, qsa_weights=qsa_norm_weights(default_dir("v1"))
        )
        g = Qwen4Generator.__new__(Qwen4Generator)
        g.mesh, g.B, g.state = mesh, B, st
        g.copier = PageCopier(mesh)
        g.timing = dict(state_copy_s=0.0, remaps=0)
        g.book = GC.SamplingBook(32)
        g.pos, g.fresh, g.ple, g.idle_at = [-1] * 32, {}, None, {}
        gl = [L for L in range(40) if L not in QSA_LAYERS]
        # GDN layer L -> QSA layer by group position (3 groups of 10 GDN layers over 10 attention slots)
        g.gdn_qsa = {L: QSA_LAYERS[i % 10] for i, L in enumerate(gl)}
        nd = st.ndev
        torch.manual_seed(0)
        ref = {}
        for L in gl:
            conv = torch.randn(nd, B, GR.CONV_CH, 3)
            S = torch.randn(nd, B, GR.NV, 128, 128)
            st._write_gdn(L, conv, S)
            ref[L] = [st.read_gdn(L, c) for c in range(nd)]
        ttnn.synchronize_device(mesh)

        # ---- 1. slot 2 -> blocks 5 / 6 / 7 (one per group: a group's layers sit on distinct kv tensors, as vLLM's
        # tensor_idx sharing gives them) -> slot 6 (all 30 layers); timing
        groups = [(gl[10 * k : 10 * k + 10], 5 + k) for k in range(3)]
        for _ in range(2):  # first pass compiles the copy program
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for lay, blk in groups:
                g._gdn_xfer(lay, 2, blk, to_block=True)
            ttnn.synchronize_device(mesh)
            t1 = time.perf_counter()
            for lay, blk in groups:
                g._gdn_xfer(lay, 6, blk, to_block=False)
            ttnn.synchronize_device(mesh)
            t2 = time.perf_counter()
        print(f"[gen_dev] GDN state of one user, 30 layers (3 groups): slot->block {1e6 * (t1 - t0):.0f} us, "
              f"block->slot {1e6 * (t2 - t1):.0f} us")  # fmt: skip
        for L in gl:
            for c in range(nd):
                conv, S = st.read_gdn(L, c)
                if not (torch.equal(conv[6], ref[L][c][0][2]) and torch.equal(S[6], ref[L][c][1][2])):
                    fails.append(f"round trip layer {L} chip {c}: conv max err "
                                 f"{(conv[6] - ref[L][c][0][2]).abs().max():.3g}, S max err "
                                 f"{(S[6] - ref[L][c][1][2]).abs().max():.3g}")  # fmt: skip
                    if L == gl[0] and c == 0:
                        kvr = ttnn.to_torch(ttnn.get_device_tensors(st.qsa[g.gdn_qsa[L]]["kv"])[0])
                        reg = (
                            kvr.reshape(-1, 2048)[5 * 256 : 6 * 256].contiguous().view(torch.int32).view(torch.float32)
                        )
                        sv = reg.reshape(256, 1024)[:128].reshape(-1)
                        print("[gen_dev] diag: region S head", sv[:6].tolist(), "ref", ref[L][c][1][2].reshape(-1)[:6].tolist(),
                              "slot6", S[6].reshape(-1)[:6].tolist())  # fmt: skip
                if not (torch.equal(conv[1], ref[L][c][0][1]) and torch.equal(S[7], ref[L][c][1][7])):
                    fails.append(f"neighbour slot changed layer {L} chip {c}")
                ref[L][c][0][6], ref[L][c][1][6] = conv[6].clone(), S[6].clone()
        print(f"[gen_dev] 1. block round trip: {'PASS' if not fails else fails[:4]}")

        # ---- 2. remap
        remap = [3, 0, 1, 2, 4, 7, 6, 5]
        tails0 = {L: [t.reshape(32, -1).clone() for t in st.read_qsa(L, "tail")] for L in QSA_LAYERS}
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        g._remap(remap)
        ttnn.synchronize_device(mesh)
        print(f"[gen_dev] remap {remap}: {1e3 * (time.perf_counter() - t0):.1f} ms (incl. tails / rows host RMW)")
        nf = len(fails)
        for L in gl[:6] + gl[-3:]:
            for c in range(nd):
                conv, S = st.read_gdn(L, c)
                for i, j in enumerate(remap):
                    if not (torch.equal(conv[i], ref[L][c][0][j]) and torch.equal(S[i], ref[L][c][1][j])):
                        fails.append(f"remap layer {L} chip {c} slot {i}")
        for L in QSA_LAYERS[:2]:
            t1 = [t.reshape(32, -1) for t in st.read_qsa(L, "tail")]
            if not torch.equal(t1[0][:B], tails0[L][0][torch.tensor(remap)]):
                fails.append(f"tail remap layer {L}")
        print(f"[gen_dev] 2. remap: {'PASS' if len(fails) == nf else fails[nf:nf + 4]}")

        # ---- 3. zero_blocks
        nf = len(fails)
        L = QSA_LAYERS[0]
        kv = st.qsa[L]["kv"]
        h = ttnn.from_torch(torch.ones(nd * GC.DEV_PER_VB * NVB * 32, 2048), dtype=ttnn.bfloat16,
                            layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, kv)
        g.zero_src = ttnn.from_torch(torch.zeros(1, 1, 32, 1024), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                     device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        g.ple_store = {}
        g.zero_blocks([4, 9])
        k = ttnn.to_torch(ttnn.get_device_tensors(kv)[1]).float().reshape(NVB, 256, 2048)
        if not (k[4].abs().sum() == 0 and k[9].abs().sum() == 0 and (k[5] == 1).all() and (k[3] == 1).all()):
            fails.append("zero_blocks kv")
        kc = ttnn.to_torch(ttnn.get_device_tensors(st.qsa[L]["kc"])[0]).float().reshape(NVB, 256, 128)
        if not (kc[4].abs().sum() == 0 and kc[9].abs().sum() == 0):
            fails.append("zero_blocks kc")
        print(f"[gen_dev] 3. zero_blocks: {'PASS' if len(fails) == nf else fails[nf:]}")

        # ---- 4. output ring copy
        nf = len(fails)
        rows = torch.randint(0, 1 << 30, (32, 16), dtype=torch.int64)
        st.decode.set(rows)
        ob = ttnn.from_torch(torch.zeros(32, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                             device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        tb = g.copier.table("out", torch.tensor([[r, 0, r, 0] for r in range(32)]))
        g.copier.copy(st.decode.t, ob, tb, 64, 64, 64)
        got = ttnn.to_torch(ttnn.get_device_tensors(ob)[3]).to(torch.int64) & 0xFFFFFFFF
        if not torch.equal(got, rows):
            fails.append("output ring copy")
        print(f"[gen_dev] 4. output copy: {'PASS' if len(fails) == nf else fails[nf:]}")
    finally:
        close_mesh(mesh)
    print("[gen_dev] ALL PASS" if not fails else f"[gen_dev] FAIL {len(fails)}: {fails[:8]}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
