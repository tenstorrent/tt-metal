# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill in the last 1,792 tokens of a full context: a chunk of 2048 would pass the end of the tables, so 512 and 128 are taken there.

  python -u tests/test_p_end.py [look]   (tools/djob.sh)     look: only small prefills, and the position that differs most in each

7424 tokens of own_swe32k are read into slot 0. Slot 1's page table repeats their 29 blocks 141 times and ends with 7 blocks of its own, so that the text goes on in
order from position 1,046,784. (The repeated groups have equal keys, and rotary positions of their first place: what the text says is not judged, only that both ways
agree, also in which of the equal groups they take.) Reference: the last 1,791 tokens forced through decode. Then n of them by prefill, those before and behind forced:
logits of the last tokens, which the assistant wrote, within 0.05 nats of the reference (tests/test_p_prompt.py's limit), every run twice with the same bits.
The chunks are counted: sizes 128 and 512, one that ends exactly at the end, and tokens that decode has to take because no chunk fits; a count of 0 fails."""
import collections, os, sys, time
import numpy as np

FULL, BASE, SPAN, LAST = 1 << 20, 7424, 1792, 60
LOOK = ((0, 100), (0, 64), (0, 128), (256, 100), (512, 100), (0, 356))  # look: the last positions stay the same, the bits before them change
CASES = ((0, 100), (0, 1300), (0, 1732), (256, 1476))  # forced, then by prefill: a 128; 512s; 512s, a 128 in the last block and decode; a 512 that ends at the end


def main(look=False):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.ref import metrics
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID

    os.environ.update(HY41_SPEC="0", HY41_SIXTEEN="0", HY41_POOL_TOKENS=str(1 << 16))
    os.environ.setdefault("HY41_BAIL", "300000000")
    g, start, bad, seen = Golden("own_swe32k"), FULL - SPAN, [], dict.fromkeys(("128", "512", "ends at the end", "by decode"), 0)
    ids = np.r_[[PAD_ID, PAD_ID], np.asarray(g.tokens[: BASE + SPAN + 1])].astype(np.int32)  # ids[i + 2]: token i of the text
    assert metrics.target_mask(g.model_mask, np.arange(len(g.tokens)))[BASE + SPAN - 1 - LAST : BASE + SPAN - 1].all()
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        b = DeviceBackend(m, SNAP, None, DeviceBackend.plan(None, 4, FULL, 16))
        b.allocate(b.plan_.pool_tokens // b.plan_.kv_block)
        b.warmup(False), b.warmup(True)
        t0, u, nb = time.time(), b.u, BASE // 256
        base, own = np.arange(1, 1 + nb), np.arange(1 + nb, 1 + nb + SPAN // 256)
        table = np.r_[np.resize(base, 4096 - len(own)), own]
        assert len(table) == 4096 and table[4095 - len(own)] == base[-1], "the text has to go on in order"
        b.write_pages(0, 0, np.r_[base, 0]), b.write_pages(1, 0, table)
        for at in range(0, BASE, 2048):
            e = min(BASE, at + 2048)
            b.prefill(0, ids[at : e + 2], at, e, "none", None)
        b.snapshot_save(0, BASE, 0)

        def run(a, n):
            """tokens a .. a + n - 1 behind `start` by prefill, the others forced -> logits of the last positions, chunks"""
            b.snapshot_load(0, 1, start)
            ops, out = [], []
            for i in range(SPAN - 1):
                if a <= i < a + n:
                    if i == a:
                        b.last_ops = collections.deque()  # the backend's own keeps 48
                        b.prefill(1, ids[BASE + a : BASE + a + n + 2], start + a, start + a + n, "none", None)
                        ops = list(b.last_ops)
                    continue
                u.force(ids[BASE + i : BASE + i + 3], start + i, 1, GREEDY)
                u.step()
                if i >= SPAN - 1 - LAST:
                    out.append(u.d.read_logits())
                elif i % 64 == 0:
                    ttnn.synchronize_device(m)
            return np.stack(out), ops

        ref, _ = run(0, 0)
        print(f"RES forced to position {FULL - 2}, {time.time() - t0:.0f} s; finite {bool(np.isfinite(ref).all())}", flush=True)
        for a, n in LOOK if look else CASES:
            (x, ops), (y, _) = run(a, n), run(a, n)
            chunks = [(at, k, next(T for T in b.pre.sizes if k <= T)) for what, _, at, k in ops if what == "chunk"]
            for at, _, T in chunks:
                seen[str(T)] = seen.get(str(T), 0) + 1
                seen["ends at the end"] += at + T == FULL
                bad.extend([f"{a}, {n}: a chunk past the end"] if at + T > FULL else [])
            late = sum(what == "prompt token" for what, *_ in ops)
            seen["by decode"] += late
            k, top1 = metrics.compare(ref[-len(x) :], x)
            ok = np.isfinite(x).all() and np.array_equal(x, y) and k.mean() <= 0.05
            bad.extend([] if ok else [f"{n} tokens behind {a}"])
            if look:
                where, lp = {int(p): i for i, p in enumerate(g.logit_positions())}, lambda v: np.asarray(v, np.float64) - np.logaddexp.reduce(np.asarray(v, np.float64))
                for i in np.argsort(-k)[:3]:
                    p = BASE + SPAN - 1 - len(k) + int(i)  # its place in the text
                    rows = dict(forced=lp(ref[-len(x) :][i]), prefilled=lp(x[i]), **({"fp32 at its first place": lp(g.logits()[where[p]])} if p in where else {}))
                    tops = {name: [(int(t), round(float(np.exp(v[t])), 3)) for t in np.argsort(-v)[:3]] for name, v in rows.items()}
                    print(f"RES look {n} tokens behind {a}: position {p} of the text, KL {k[i]:.4f}; next token {ids[p + 3]}; first three: {tops}", flush=True)
            print(f"RES {'ok   ' if ok else 'WRONG'} {n} tokens from {start + a}: chunks (start, tokens, size) {chunks}, {late} by decode; against forced: KL mean {k.mean():.4f}, max {k.max():.4f}, same top token "
                  f"{np.mean(top1):.3f}, n {len(k)}; repeat {'equal' if np.array_equal(x, y) else 'DIFFERENT'} [{time.time() - t0:.0f} s]", flush=True)
        bad += [] if look else [f"never taken: {k}" for k, v in seen.items() if not v]
        bad += ["stuck"] if u.d.stuck_report() else []
        b.close()
    print("RES", "FAIL" if bad else "PASS", bad, "counts:", seen, flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(sys.argv[1:] == ["look"])
