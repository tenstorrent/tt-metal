"""Whole-model fused decode step (tt/decode.py DecodeStep) vs the prefill path, and its speed.

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_decode_step [B] [steps]
- Row 0 holds a real prompt prefilled to n tokens; rows 1..B-1 hold other prompts (B > 1) or are inactive (-1).
- Check: decode logits of row 0 at position n vs a 1-token prefill at n in a spare slot (KL, top-1), then K greedy
  steps: decode tokens vs the prefill path's greedy tokens (agreement), with the decode-produced text printed.
- All rows (NEMO_ACC_ROWS=1, default): every row's decode logits at every step vs a prefill-path reference of
  the same prefix (the decode-chosen tokens, teacher-forced) in a reference slot of its own: KL(ref || dec) and
  top-1 agreement per row and step, mean / max over rows and steps. Each row has its own prompt (different lengths).
- Inactive rows (NEMO_INACTIVE=1, default): a step with every row at -1 (the generator's warm-up), a step with the
  odd rows at -1 (B > 1), then every row active again, each active row vs its reference (RES inactive PASS/FAIL).
- Speed: trace of DecodeStep (+ position advance), replay N times: ms/step; DRAM free after build.
NEMO_NPROMPTS=n: rows cycle the first n prompts (default all 16; before 39eaaa1 rows cycled 4, so B=16 rows had 4
distinct MoE route sets). NEMO_CTX=<tokens> pads row 0's prompt with filler text to that context first (speed at a context).
NEMO_ROW_CTX=lo:hi pads rows 1..B-1 to lengths spread evenly over [lo, hi] (each row's filler is another prompt's text
repeated, so rows differ), e.g. 2800:7000 for mixed lengths past the 2048-key indexer select.
"""
import hashlib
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
    "In 1969, the Apollo 11 mission landed the first humans on the Moon. Neil Armstrong and Buzz Aldrin spent about "
    "two and a half hours outside the lunar module, collecting samples and setting up experiments, while Michael "
    "Collins remained in orbit aboard the command module. The crew returned safely to Earth on July 24, and the",
    "Translate to French: 'The weather is beautiful today, so we are going to the park.'\nFrench:",
    "SELECT name, COUNT(*) AS orders FROM customers JOIN orders ON customers.id = orders.customer_id GROUP BY",
    "Q: A train travels 120 km in 1.5 hours. What is its average speed in km/h?\nA: Let's think step by step.",
    "Photosynthesis",
    "Once upon a time, in a small village at the edge of a vast forest, there lived an old clockmaker who had never "
    "left the valley. Every morning he opened his shop at dawn, wound each of the hundred clocks on the walls, and "
    "listened for the one that was out of step. One winter morning, a stranger arrived carrying a broken watch "
    "that no one had been able to repair. The clockmaker turned it over in his hands and noticed",
    "import numpy as np\n\ndef softmax(x):\n",
    "The three branches of the United States government are",
    "Water boils at 100 degrees Celsius at sea level. At higher altitudes, the boiling point",
    "Here is a haiku about autumn leaves:\n",
    "The mitochondria is often called the powerhouse of the cell because it produces most of the cell's supply of "
    "adenosine triphosphate, which is used as a source of chemical energy. In addition to supplying energy, "
    "mitochondria are involved in other tasks, such as signaling, cellular differentiation, and cell death, as "
    "well as maintaining control of the cell cycle and cell growth. Mitochondrial biogenesis is in turn",
    "1, 1, 2, 3, 5, 8, 13,",
]


def tok():
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    return MistralTokenizer.from_file(os.path.join(ckpt.CKPT, "tekken.json")).instruct_tokenizer.tokenizer


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    ctx = int(os.environ.get("NEMO_CTX", "0"))
    rc = os.environ.get("NEMO_ROW_CTX", "")
    row_ctx = [0] * B
    if rc and B > 1:
        lo, hi = (int(v) for v in rc.split(":"))
        row_ctx = [0] + [lo + (hi - lo) * (r - 1) // max(1, B - 2) for r in range(1, B)]
    from ..tt.decode import DecodeStep

    t = tok()
    mesh = open_mesh()
    try:
        with heartbeat("weights"):
            acc_rows = os.environ.get("NEMO_ACC_ROWS", "1") == "1"
            nslots = B + 1 + (B if acc_rows else 0)  # slot B: row 0's greedy reference; B+1+r: row r's reference
            m = NemoChonk(mesh, max_slots=nslots)
        bs = 128
        per = (max(ctx, 512, *row_ctx) + K + 2 * bs) // bs
        nb = per * nslots
        caches = m.allocate_caches(num_kv_blocks=nb, block_size=bs)
        W = per
        tables = [torch.arange(r * per, (r + 1) * per, dtype=torch.int32) for r in range(nslots)]
        seqs = []
        npr = int(os.environ.get("NEMO_NPROMPTS", str(len(PROMPTS))))  # distinct prompts (rows cycle them)
        for r in range(B):
            ids = t.encode(PROMPTS[r % npr], bos=True, eos=False)
            if r == 0 and ctx > len(ids):
                filler = t.encode(" The quick brown fox jumps over the lazy dog." * (ctx // 8), bos=False, eos=False)
                ids = [ids[0]] + filler[: ctx - len(ids)] + ids[1:]
            elif r > 0 and row_ctx[r] > len(ids):
                txt = " " + PROMPTS[(r + 3) % len(PROMPTS)]
                filler = t.encode(txt * (row_ctx[r] // max(1, len(t.encode(txt, bos=False, eos=False))) + 2),
                                  bos=False, eos=False)
                ids = [ids[0]] + filler[: row_ctx[r] - len(ids)] + ids[1:]
            seqs.append(list(ids))
        if any(row_ctx):
            print(f"RES row lengths {[len(sq) for sq in seqs]}", flush=True)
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
        lg_all = full()
        lg_dec = lg_all[0]
        # NEMO_LOGITS_HASH=1: sha256 over every step's decode logits (all rows, fp32 bytes) of the greedy run below,
        # to compare two builds for bit-identical logits (RES logits sha)
        lhash = hashlib.sha256() if os.environ.get("NEMO_LOGITS_HASH", "0") == "1" else None
        if lhash is not None:
            lhash.update(lg_all.contiguous().numpy().tobytes())
        acc = []  # (step, row, KL, top1 equal)
        accseq = [list(sq) for sq in seqs]

        def acc_record(k, rows, active=None, out=None):
            """Every (active) row's decode logits at step k vs its prefill-path reference on the same prefix; then
            append the row's decode token (fed at the next step)."""
            out = acc if out is None else out
            for r in range(B):
                if active is not None and not active[r]:
                    continue
                slot = B + 1 + r
                lr = m.logits_host(m.prefill_row(torch.tensor(accseq[r]), len(accseq[r]) - 1, slot, tables[slot]))
                pr, qr = torch.log_softmax(lr.float(), -1), torch.log_softmax(rows[r].float(), -1)
                out.append((k, r, float((pr.exp() * (pr - qr)).sum()), int(lr.argmax()) == int(rows[r].argmax())))
                accseq[r].append(int(rows[r].argmax()))

        if acc_rows:  # reference prefixes (positions [0, len - 1)) of every row
            for r in range(B):
                slot, ids = B + 1 + r, torch.tensor(seqs[r])
                for s in range(0, len(ids) - 1, 8192):
                    m.prefill_row(ids[:min(len(ids) - 1, s + 8192)], s, slot, tables[slot], want_hidden=False)
            acc_record(1, lg_all)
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
        rows_now = lg_all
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
            rows_now = full()
            if lhash is not None:
                lhash.update(rows_now.contiguous().numpy().tobytes())
            dec_toks.append(int(rows_now[0].argmax()))
            if acc_rows:
                acc_record(k + 2, rows_now)
            lr = m.logits_host(m.prefill_row(torch.tensor(refseq), len(refseq) - 1, spare, tables[B]))
            ref_toks.append(int(lr.argmax()))
            refseq.append(ref_toks[-1])
        agree = sum(a == b for a, b in zip(dec_toks, ref_toks))
        if lhash is not None:
            print(f"RES logits sha {lhash.hexdigest()[:16]} ({K} steps x {B} rows)", flush=True)
        print(f"RES greedy agreement {agree}/{K}; decode text {t.decode(dec_toks)!r}; prefill-path text "
              f"{t.decode(ref_toks)!r}", flush=True)
        if acc:
            kls = [a[2] for a in acc]
            worst = max(acc, key=lambda a: a[2])
            lens = [len(sq) - 1 for sq in seqs]
            print(f"RES acc rows B={B} steps {K} (prompt lengths {min(lens)}..{max(lens)}): KL mean {sum(kls) / len(kls):.3g} "
                  f"max {worst[2]:.3g} (row {worst[1]} step {worst[0]}); top1 {sum(a[3] for a in acc)}/{len(acc)}",
                  flush=True)
            for r in range(B):
                kr = [a[2] for a in acc if a[1] == r]
                tr = sum(a[3] for a in acc if a[1] == r)
                print(f"RES acc row {r} len {lens[r]}: KL mean {sum(kr) / len(kr):.3g} max {max(kr):.3g} top1 {tr}/{len(kr)}",
                      flush=True)
        if os.environ.get("NEMO_INACTIVE", "1") == "1":
            # inactive rows (the served states: generator warm-up with every row at -1, partial batches): one step with
            # every row inactive, one with the odd rows inactive (even rows checked), then every row active again,
            # checked against its reference: the inactive steps must not touch a paused row's state or caches
            def run(pos_in):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(tokv, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                                mesh_mapper=rep), tok_d)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(pos_in, dtype=ttnn.int32,
                                                                layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), pos_d)
                step(tok_d, pos_d, pt_d, logits)
                ttnn.synchronize_device(mesh)
                return full()

            for r in range(B):
                tokv[0, 0, 0, r] = int(rows_now[r].argmax())
            nxt = posv + 1  # every row's pending position (its token in tokv)
            t0 = time.time()
            run(torch.full((B,), -1, dtype=torch.int32))
            print(f"RES inactive all {B} rows: step done ({time.time() - t0:.1f} s)", flush=True)
            acc_in = []
            act = [r % 2 == 0 for r in range(B)] if B > 1 else None
            if act is not None:
                t0 = time.time()
                rows_h = run(torch.tensor([int(nxt[r]) if act[r] else -1 for r in range(B)], dtype=torch.int32))
                print(f"RES inactive half (odd rows -1): step done ({time.time() - t0:.1f} s)", flush=True)
                if acc_rows:
                    acc_record(K + 1, rows_h, active=act, out=acc_in)
                for r in range(B):
                    if act[r]:
                        tokv[0, 0, 0, r] = int(rows_h[r].argmax())
                        nxt[r] += 1
            rows_r = run(nxt.clone())
            print("RES inactive resume (all rows active): step done", flush=True)
            if acc_rows:
                acc_record(K + 2, rows_r, out=acc_in)
            posv = nxt.clone()  # positions of the last step (the speed trace below reruns them)
            if acc_in:
                kls = [a[2] for a in acc_in]
                worst = max(acc_in, key=lambda a: a[2])
                ok = all(k == k for k in kls) and worst[2] < 0.05
                print(f"RES inactive acc: half step rows {sum(1 for a in acc_in if a[0] == K + 1)}, resume rows "
                      f"{sum(1 for a in acc_in if a[0] == K + 2)}: KL mean {sum(kls) / len(kls):.3g} max {worst[2]:.3g} "
                      f"(row {worst[1]} step {worst[0]}); top1 {sum(a[3] for a in acc_in)}/{len(acc_in)}", flush=True)
                print(f"RES inactive {'PASS' if ok else 'FAIL'} (KL max < 0.05)", flush=True)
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
    from ..tt.fused.tests.test_streamer import exit_on_fail

    exit_on_fail(main)  # a RES ... FAIL line (inactive rows) fails the job
