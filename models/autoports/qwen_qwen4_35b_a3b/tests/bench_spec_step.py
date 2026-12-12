# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Step time of every captured decode stack, plain buckets and speculative chain stacks (QWEN4_SPEC_K > 0).

One request is prefilled (--prompt-len real ids) and every row of the stack under test points at its pages, with
positions around the prompt end (the state the rows write is garbage: timing only). Per stack:
  - pipelined: --reps replays submitted back to back, one sync -> device time per step
  - latency: replay + blocking read of the decode rows, one at a time -> what a synchronous verify step waits for
Run: QWEN4_SPEC_K=2 devjob.sh bench 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.bench_spec_step --seq a.json
"""

import argparse
import json
import time

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import Alloc, Req, prefill, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--nvb", type=int, default=None, help="default: enough blocks for the longest length")
    ap.add_argument("--lens", type=int, nargs="+", default=None,
                    help="context lengths, prefilled incrementally into one request (default: --prompt-len); ids are "
                         "repeated past the sequence's end (timing only)")  # fmt: skip
    ap.add_argument("--distinct", action="store_true",
                    help="every row its own real token and position (plain: P + i), so the MoE union is a verify's; "
                         "default: every row the same token")  # fmt: skip
    a = ap.parse_args()
    lens = sorted(a.lens or [a.prompt_len])
    Lmax = lens[-1]
    raw = [int(x) for x in json.load(open(a.seq))["ids"]]
    ids = (raw * (-(-(Lmax + 64) // len(raw))))[: Lmax + 64]
    nvb = a.nvb or -(-(Lmax + 128) // GC.VB) + 8  # + the 3 state blocks of the first chunk
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        gen = Qwen4Generator(mesh, max_batch_size=8, max_seq_len=max(8192, nvb * GC.VB))
        gen.allocate(specs(nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        r = Req(ids, Alloc(nvb), 8, max_blocks=max(64, nvb))
        res = {}
        done = 0
        for P in lens:
            cuts = list(range(done, P, GC.VB)) + [P]
            t0 = time.time()
            for s0, e in zip(cuts[:-1], cuts[1:]):
                # timing only: after the first chunk the request keeps its 3 state blocks (a new window per chunk would
                # take 3 blocks per 1K chunk: 384 at 128K, more than the pool)
                prefill(gen, 8, r, 0, s0, e, final=e == P, new_win=s0 == 0)
            done = P
            print(f"[bench] context {P}: prefilled in {time.time() - t0:.0f} s", flush=True)
            bench_at(a, gen, r, ids, P, mesh, res)
        print("[bench] RESULT " + json.dumps(res), flush=True)
    finally:
        close_mesh(mesh)


def bench_at(a, gen, r, ids, P, mesh, res):
    if True:
        st = gen.state
        sp = gen.spec
        stacks = [("plain", bk, gen.stacks[bk]) for bk in gen.buckets]
        if sp is not None:
            stacks += [("chain", U, sp.stacks[U]) for U in sp.users]
        for kind, key, ds in stacks:
            if kind == "plain":  # the plain stacks first (no chain stack resident yet)
                gen._swap_resident(key)
            else:
                sp._resident(ds)
            B = ds.B
            tok, pos, ctx = [0] * 32, [-1] * 32, [(GC.EOS_CTX, GC.EOS_CTX)] * 32
            for i in range(B):
                tok[i], pos[i], ctx[i] = ids[P - 1], P + (i % 3 if kind == "chain" else 0), (ids[P - 3], ids[P - 2])
                if a.distinct:
                    q = P + (i % 3 if kind == "chain" else i)
                    tok[i], pos[i], ctx[i] = ids[q], q, (ids[q - 2], ids[q - 1])
            if kind == "chain":
                sp.sel_host.zero_()
                for i in range(B):
                    u, c = divmod(i, sp.CH)
                    sp.sel_host[0, i] = u | ((u if c == 0 else gen.B + u * sp.K + c - 1) << 16)
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(sp.sel_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), sp.sel_t)  # fmt: skip
            gen._set_bt_rows({i: r.pt[0] for i in range(B)})
            rows = HS.DecodeState.rows(tok, [q & 0xFFFFFFFF for q in pos], ctx, [0] * 32, [0.0] * 32, [1] * 32,
                                       [1.0] * 32)  # fmt: skip
            lat = []
            for k in range(8):
                st.decode.set(rows)
                ds.set_input(tok[:B], gen.embed)
                t0 = time.time()
                ds.replay(blocking=False)
                st.decode.get(0)
                lat.append(time.time() - t0)
            st.decode.set(rows)
            ttnn.synchronize_device(mesh)
            t0 = time.time()
            for k in range(a.reps):
                ds.replay(blocking=False)
            ttnn.synchronize_device(mesh)
            pipe = (time.time() - t0) / a.reps
            lat = sorted(lat[2:])
            need = sum(-(-(pos[i] // 4) // 32) for i in range(B))  # QSA tile rows (over the stack's cap: NaN rows)
            cap = sp.tr_cap.get(key) if kind == "chain" and sp is not None else None
            res[f"L{P}_{kind}_B{B}"] = dict(pipelined_ms=round(pipe * 1e3, 2), latency_ms=round(lat[len(lat) // 2] * 1e3, 2),
                                            qsa_tile_rows=need, cap=cap)  # fmt: skip
            print(f"[bench] L={P} {kind} B={B}: pipelined {pipe * 1e3:.2f} ms/step, replay + row read "
                  f"{lat[len(lat) // 2] * 1e3:.2f} ms", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
