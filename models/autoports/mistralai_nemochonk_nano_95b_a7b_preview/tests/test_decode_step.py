"""Whole-model fused decode step (tt/decode.py DecodeStep) vs the prefill path, and its speed.

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_decode_step [B] [steps]
- Row 0 holds a real prompt prefilled to n tokens; rows 1..B-1 hold other prompts (B > 1) or are inactive (-1).
- Check: decode logits of row 0 at position n vs a 1-token prefill at n in a spare slot (KL, top-1), then K greedy
  steps: decode tokens vs the prefill path's greedy tokens (agreement), with the decode-produced text printed.
- Speed: trace of DecodeStep (+ position advance), replay N times: ms/step; DRAM free after build.
NEMO_CTX=<tokens> pads row 0's prompt with filler text to that context first (speed at a context).
"""
import os
import sys
import time

import torch

import ttnn

from ..tt import ckpt
from ..tt.common import close_mesh, dram_free_bytes, heartbeat, open_mesh
from ..tt.model import NemoChonk

PROMPTS = [
    "The water cycle describes how water evaporates from oceans and lakes, condenses into clouds, and",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Paris is the capital of France. Berlin is the capital of",
    "List three prime numbers greater than ten:",
]


def tok():
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    return MistralTokenizer.from_file(os.path.join(ckpt.CKPT, "tekken.json")).instruct_tokenizer.tokenizer


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    ctx = int(os.environ.get("NEMO_CTX", "0"))
    from ..tt.decode import DecodeStep

    t = tok()
    mesh = open_mesh()
    try:
        with heartbeat("weights"):
            m = NemoChonk(mesh, max_slots=B + 1)  # slot B = spare slot for the prefill-path reference
        bs = 128
        per = (max(ctx, 512) + K + 2 * bs) // bs
        nb = per * (B + 1)
        caches = m.allocate_caches(num_kv_blocks=nb, block_size=bs)
        W = per
        tables = [torch.arange(r * per, (r + 1) * per, dtype=torch.int32) for r in range(B + 1)]
        seqs = []
        for r in range(B):
            ids = t.encode(PROMPTS[r % len(PROMPTS)], bos=True, eos=False)
            if r == 0 and ctx > len(ids):
                filler = t.encode(" The quick brown fox jumps over the lazy dog." * (ctx // 8), bos=False, eos=False)
                ids = [ids[0]] + filler[: ctx - len(ids)] + ids[1:]
            seqs.append(list(ids))
        # prefill every row (8192-token chunks) and take its first greedy token
        firsts = []
        for r in range(B):
            ids = torch.tensor(seqs[r])
            for s in range(0, len(ids), 8192):
                e = min(len(ids), s + 8192)
                h = m.prefill_row(ids[:e], s, r, tables[r], want_hidden=e == len(ids))
            firsts.append(int(m.logits_host(h).argmax()))
            seqs[r].append(firsts[-1])
        n0 = len(seqs[0]) - 1
        # persistent decode inputs
        rep = ttnn.ReplicateTensorToMesh(mesh)
        tokv = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
        posv = torch.full((B,), -1, dtype=torch.int32)
        for r in range(B):
            tokv[0, 0, 0, r] = seqs[r][-1]
            posv[r] = len(seqs[r]) - 1
        pt = torch.stack(tables[:B])
        dev = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep)
        tok_d, pos_d, pt_d = dev(tokv, ttnn.uint32), dev(posv, ttnn.int32), dev(pt, ttnn.int32)
        logits = ttnn.empty((1, 1, 32, ckpt.VOCAB // m.mesh.get_num_devices()), dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        with heartbeat("decode build"):
            step = DecodeStep(mesh, m, caches, B, page_table_width=W)
            step(tok_d, pos_d, pt_d, logits)  # builds + runs step 1 (row r at position len-1)
            ttnn.synchronize_device(mesh)
        if step.record_routes:  # NEMO_ROUTES_DUMP=path.npy: [MoE layers, B, 10] expert ids of step 1 (roofline --routes)
            import numpy as np

            path = os.environ["NEMO_ROUTES_DUMP"]
            np.save(path, step.routes[0])
            r = step.routes[0]
            uni = [len(set(r[i].ravel().tolist())) for i in range(r.shape[0])]
            print(f"RES routes {r.shape} -> {path}; union per MoE layer mean {sum(uni) / len(uni):.1f} "
                  f"(min {min(uni)}, max {max(uni)})", flush=True)
            step.record_routes = False  # no host reads inside the trace capture below
        print(f"DRAM free/chip after decode build {dram_free_bytes(mesh) / 2**30:.2f} GiB", flush=True)
        full = lambda: torch.cat([ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(logits)], -1)[0, 0]
        lg_dec = full()[0]
        # reference: 1-token prefill of row 0's last token in the spare slot (restore the prefix first by prefill)
        ids0 = torch.tensor(seqs[0])
        spare = B
        for s in range(0, n0, 8192):
            e = min(n0, s + 8192)
            m.prefill_row(ids0[:e], s, spare, tables[B], want_hidden=False)
        lg_ref = m.logits_host(m.prefill_row(ids0, n0, spare, tables[B]))
        p, q = torch.log_softmax(lg_ref.float(), -1), torch.log_softmax(lg_dec.float(), -1)
        kl = float((p.exp() * (p - q)).sum())
        print(f"RES step1 row0 pos {n0}: top1 dec {int(lg_dec.argmax())} ref {int(lg_ref.argmax())} KL {kl:.3g}",
              flush=True)
        # greedy continuation by decode (host argmax over the device logits, fed back) vs prefill path
        dec_toks, ref_toks = [int(lg_dec.argmax())], [int(lg_ref.argmax())]
        refseq = seqs[0] + [ref_toks[0]]
        for k in range(K - 1):
            row = full()
            for r in range(B):
                tokv[0, 0, 0, r] = int(row[r].argmax())
            posv = torch.where(posv >= 0, posv + 1, posv)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(tokv, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                            mesh_mapper=rep), tok_d)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(posv, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                            mesh_mapper=rep), pos_d)
            step(tok_d, pos_d, pt_d, logits)
            dec_toks.append(int(full()[0].argmax()))
            lr = m.logits_host(m.prefill_row(torch.tensor(refseq), len(refseq) - 1, spare, tables[B]))
            ref_toks.append(int(lr.argmax()))
            refseq.append(ref_toks[-1])
        agree = sum(a == b for a, b in zip(dec_toks, ref_toks))
        print(f"RES greedy agreement {agree}/{K}; decode text {t.decode(dec_toks)!r}; prefill-path text "
              f"{t.decode(ref_toks)!r}", flush=True)
        # speed: trace the step with on-device position advance (plus_one compiled before the capture, then the
        # positions restored: a program first seen during capture fails "not yet in program cache")
        ttnn.plus_one(pos_d, skip_negative_entries=True)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(posv, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                        mesh_mapper=rep), pos_d)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        step(tok_d, pos_d, pt_d, logits)
        ttnn.plus_one(pos_d, skip_negative_entries=True)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        N = int(os.environ.get("NEMO_REPS", "50"))
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t0 = time.time()
        for _ in range(N):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ms = (time.time() - t0) / N * 1000
        print(f"RES decode step B={B} ctx~{n0}: {ms:.3f} ms/step ({1000 / ms:.1f} tok/s/user)", flush=True)
        ttnn.release_trace(mesh, tid)
        if step.step_trace is not None:  # per-program timeline of the last replay (NEMO_STEP_TRACE=1)
            tl = step.timeline()
            kinds = {}
            for i, (name, a0, a1) in enumerate(tl):
                if a0 is None:
                    print(f"RES tl {i} {name} (no marks)", flush=True)
                    continue
                nxt = tl[i + 1][1] if i + 1 < len(tl) else None
                span = a1 - a0
                share = (nxt - a0) if (nxt is not None and a0 is not None) else span
                print(f"RES tl {i} {name} start {a0:.1f} span {span:.1f} until next {share:.1f} us", flush=True)
                kinds.setdefault(name.split(".")[0], []).append(share)
            for k, v in kinds.items():
                print(f"RES kind {k}: n={len(v)} total {sum(v) / 1000:.3f} ms mean {sum(v) / len(v):.1f} us",
                      flush=True)
            last = max((r[2] for r in tl if r[2] is not None), default=0.0)
            print(f"RES timeline last mark {last:.1f} us (from the first sublayer's first mark)", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
