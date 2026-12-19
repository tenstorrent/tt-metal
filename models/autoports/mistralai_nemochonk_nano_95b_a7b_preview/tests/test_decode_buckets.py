"""Decode buckets in one generator (NEMOCHONK_DECODE_BUCKETS, tt/generator.py): bucket switching equals staying in
the largest bucket, and each bucket's step time.

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_decode_buckets [steps per phase]
NEMOCHONK_DECODE_BUCKETS=1,16 (the test sets it if unset). 16 rows, each its own prompt; row 0 padded to NEMO_CTX
tokens (default 32768); NEMO_MAX_SEQ=<tokens> builds at that max context. Schedule: phase a only row 0 active (bucket 1), phase b every row (bucket 16), phase c only
row 0 again (bucket 1; rows 1..15 paused at their positions).
- Run A: the schedule with the generator's own bucket choice; the fed tokens are A's greedy tokens.
- Run B: everything re-prefilled, the same schedule and tokens, but every step forced into the largest bucket.
- Check: per active row and step KL(B || A) and top-1 agreement; PASS if KL mean < 5e-3 and max < 0.05.
- Speed: each bucket's model trace replayed (row 0 alone for bucket 1, all rows for 16): ms/step.
"""
import os
import sys
import time

import torch

os.environ.setdefault("NEMOCHONK_DECODE_BUCKETS", "1,16")

import ttnn  # noqa: E402

from ..tt import ckpt  # noqa: E402
from ..tt.common import close_mesh, dram_free_bytes, heartbeat, open_mesh  # noqa: E402
from ..tt.generator import NemoGenerator  # noqa: E402
from .test_decode_step import PROMPTS, tok  # noqa: E402


def main():
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    B = 16
    ctx = int(os.environ.get("NEMO_CTX", "32768"))
    bs = 128
    t = tok()
    seqs = []
    for r in range(B):
        ids = t.encode(PROMPTS[r % len(PROMPTS)], bos=True, eos=False)
        if r == 0 and ctx > len(ids):
            filler = t.encode(" The quick brown fox jumps over the lazy dog." * (ctx // 8), bos=False, eos=False)
            ids = [ids[0]] + filler[: ctx - len(ids)] + ids[1:]
        seqs.append(list(ids))
    steps = 3 * K + 2
    per = [(len(s) + steps + 2 * bs) // bs for s in seqs]
    max_seq = (max(per) + 1) * bs
    # NEMO_MAX_SEQ: build at the server's max context (MAX_MODEL_LEN; programs and page tables sized by it)
    max_seq = max(max_seq, -(-int(os.environ.get("NEMO_MAX_SEQ", "0")) // bs) * bs)
    mesh = open_mesh()
    ok = False
    try:
        with heartbeat("generator"):
            g = NemoGenerator(mesh, max_batch=B, max_seq_len=max_seq)
            print(f"RES buckets {g.buckets}", flush=True)
            assert g.buckets[0] < B, "set NEMOCHONK_DECODE_BUCKETS with a bucket below 16"
            base = [sum(per[:r]) for r in range(B)]
            g.allocate_caches(sum(per) + 1)
            g.prepare_traces()
        print(f"RES DRAM free/chip after build of {len(g.steps)} buckets {dram_free_bytes(mesh) / 2**30:.2f} GiB",
              flush=True)
        for b, st in g.steps.items():
            print(f"RES bucket {b}: decode MQA {st.mqa_choice}", flush=True)
        table = torch.zeros(B, g.W, dtype=torch.int32)
        for r in range(B):
            table[r, : per[r]] = torch.arange(base[r], base[r] + per[r], dtype=torch.int32)

        def prefill_all():
            firsts = []
            for r in range(B):
                ids = torch.tensor(seqs[r])
                for s in range(0, len(ids), 8192):
                    e = min(len(ids), s + 8192)
                    h = g.model.prefill_row(ids[:e], s, r, table[r], want_hidden=e == len(ids))
                firsts.append(int(g.model.logits_host(h).argmax()))
            g._eager_since_capture = True  # eager prefill after the capture: the traces are re-checked (as g.prefill)
            return firsts

        small = g.buckets[0]
        sched = [("a", small)] * K + [("b", B)] * K + [("c", small)] * K

        def run(feed=None, force=None):
            """feed: tokens per step [step][row] (None: own greedy); force: bucket for every step. Returns
            (logits per step {row: [V]}, fed tokens per step, buckets used)."""
            firsts = prefill_all()
            ttnn.synchronize_device(mesh)
            cur = list(firsts)  # each row's next input token
            nxt = [len(s) for s in seqs]  # each row's next position
            outs, fed, used = [], [], []
            for k, (ph, _) in enumerate(sched):
                act = [r == 0 or ph == "b" for r in range(B)]
                toks = feed[k] if feed is not None else list(cur)
                pos = torch.tensor([nxt[r] if act[r] else -1 for r in range(B)], dtype=torch.int32)
                g.refresh_inputs(torch.tensor(toks, dtype=torch.int32), pos, table)
                if force is not None:
                    g.bucket = force
                used.append(g.bucket)
                g.forward_decode()
                rows = g.read_logits_rows(range(B))
                outs.append({r: rows[r].float() for r in range(B) if act[r]})
                fed.append(list(toks))
                for r in range(B):
                    if act[r]:
                        cur[r] = int(rows[r].argmax())
                        nxt[r] += 1
            return outs, fed, used

        ta = time.time()
        outs_a, fed, used_a = run()
        print(f"RES run A buckets {used_a} ({time.time() - ta:.0f} s)", flush=True)
        outs_b, _, used_b = run(feed=fed, force=B)
        print(f"RES run B buckets {used_b}", flush=True)
        acc = []
        for k in range(len(sched)):
            for r, la in outs_a[k].items():
                lb = outs_b[k][r]
                pb, pa = torch.log_softmax(lb, -1), torch.log_softmax(la, -1)
                acc.append((k, r, float((pb.exp() * (pb - pa)).sum()), int(la.argmax()) == int(lb.argmax())))
        for ph in "abc":
            ks = [k for k, (p_, _) in enumerate(sched) if p_ == ph]
            sel = [a for a in acc if a[0] in ks]
            kl = [a[2] for a in sel]
            print(f"RES phase {ph} (bucket {sched[ks[0]][1]} vs {B}): rows x steps {len(sel)} KL mean "
                  f"{sum(kl) / len(kl):.3g} max {max(kl):.3g}; top1 {sum(a[3] for a in sel)}/{len(sel)}", flush=True)
        r0a = [int(outs_a[k][0].argmax()) for k in range(len(sched))]
        r0b = [int(outs_b[k][0].argmax()) for k in range(len(sched))]
        print(f"RES row 0 greedy: switching {t.decode(r0a)!r} vs bucket {B} {t.decode(r0b)!r}", flush=True)
        kls = [a[2] for a in acc]
        worst = max(acc, key=lambda a: a[2])
        ok = sum(kls) / len(kls) < 5e-3 and worst[2] < 0.05
        print(f"RES switching vs largest bucket: KL mean {sum(kls) / len(kls):.3g} max {worst[2]:.3g} (step {worst[0]} "
              f"row {worst[1]}); top1 {sum(a[3] for a in acc)}/{len(acc)} -> {'PASS' if ok else 'FAIL'}", flush=True)
        # speed per bucket: the bucket's trace replayed with its rows active (positions advance on device)
        N = int(os.environ.get("NEMO_REPS", "50"))
        nxt = [len(s) + steps for s in seqs]
        for b in g.buckets:
            pos = torch.tensor([nxt[r] if r < b else -1 for r in range(B)], dtype=torch.int32)
            g.refresh_inputs(torch.tensor(fed[-1], dtype=torch.int32), pos, table)
            assert g.bucket == b, (g.bucket, b)
            g.forward_decode()
            ttnn.synchronize_device(mesh)
            t0 = time.time()
            for _ in range(N):
                g.forward_decode()
            ttnn.synchronize_device(mesh)
            ms = (time.time() - t0) / N * 1000
            print(f"RES decode step bucket {b} ({min(b, B)} active rows, row 0 at ~{len(seqs[0])}): {ms:.3f} ms/step",
                  flush=True)
        print("RES stats", {k: v for k, v in g.stats.items() if k.startswith(("decode", "trace"))}, flush=True)
    finally:
        close_mesh(mesh)
    return ok


if __name__ == "__main__":
    from ..tt.fused.tests.test_streamer import exit_on_fail

    exit_on_fail(main)
