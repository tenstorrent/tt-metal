# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Is a slot of tests/test_soak.py that gives few different tokens a loop of the text or a broken state? The soak's 16 prompts, read as the soak reads them, 256 tokens behind each: by the one-user
program and by the 16-user program, greedy and at T = 1 with a seed per slot. Counts different tokens per slot; the one-user program's logits have to be finite in every step.

  python tests/test_loop.py [seed of the soak] [slot]     (tools/djob.sh)  tokens of all, logits of that slot to <work>/long/loop
  python tests/test_loop.py score                         no boards: the slot's two replies through the fp32 reference (greedy: KL at most 0.020 and top-1 at least 95 %, else FAIL)"""
import json, os, sys, time
import numpy as np

OUT, STEPS, FEW = "/home/ttuser/bringup-hy41-opus56/work/long/loop", 256, 20


def boards(seed, look):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tests.test_soak import CALL, LENGTHS, MOST, prompt_ids
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, DecodeStep, Reload, Sampling

    os.environ.setdefault("HY41_PREFILL", "128,512,2048")
    rng, ids, bad, res = np.random.default_rng(seed), prompt_ids(), 0, {}
    os.makedirs(OUT, exist_ok=True)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 20, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        pages, page = np.random.default_rng(7).permutation(np.arange(1, plan.pool_tokens // plan.kv_block)), 0
        hist, edge = {}, {}
        for s, n in enumerate(LENGTHS):
            k = -(-(n + MOST + 2) // 256)
            b.write_pages(s, 0, pages[page : page + k].astype(np.int64)), b.write_pages(s, k, np.zeros(1, np.int64))
            page += k
            hist[s] = [PAD_ID, PAD_ID] + ids[2500 * s : 2500 * s + n]
            edge[s] = max(0, (n - 1) // 256 * 256 - 256 * int(rng.integers(0, 9)))
            for at in range(0, edge[s], CALL):
                to = min(at + CALL, edge[s])
                b.prefill(s, np.asarray(hist[s][at : to + 2]), at, to, "none", None)
            b.snapshot_save(s, edge[s], s)
        for name, how in (("greedy", [GREEDY] * 16), ("T1", [Sampling(1.0, 1000 + s) for s in range(16)])):
            first, one, fin = [], [], []

            def again():
                out = []
                for s, n in enumerate(LENGTHS):
                    b.snapshot_load(s, s, edge[s])
                    out.append(b.prefill(s, np.asarray(hist[s][edge[s] :]), edge[s], n, "token", how[s]))
                return out

            first = again()
            for s, n in enumerate(LENGTHS):
                b.u.force(hist[s][-2:] + [first[s]], n, s, how[s])
                toks, x, ok = [], [], 0
                for _ in range(STEPS):
                    feed = b.u.step()
                    ttnn.synchronize_device(m)
                    y = b.u.d.read_logits()
                    ok += bool(np.isfinite(y).all())
                    toks.append(b.u.token(feed))
                    if s == look:
                        x.append(y.copy())
                one.append(toks), fin.append(ok)
                if s == look:
                    np.save(f"{OUT}/logits_{name}.npy", np.stack(x))
            assert again() == first, "the prompts' ends read again give other first tokens"
            step = Reload(np.arange(16, dtype=np.int32), np.array(LENGTHS, np.int32), np.array([hist[s][-2:] + [first[s]] for s in range(16)], np.int32), how)
            many = []
            for i in range(STEPS):
                many.append(b.read_end(b.read_begin(b.decode(DecodeStep(16, "token", None if i else step)))[0]).copy())
            ttnn.synchronize_device(m)
            ok16 = bool(np.isfinite(b.sixteen.read_logits()).all())
            one, many = np.array(one), np.stack(many, 1)
            bad += fin != [STEPS] * 16 or not ok16
            print(f"RES {name}: one-user logits finite in all {STEPS} steps in {sum(f == STEPS for f in fin)} of 16 slots, 16 users' in the last step {ok16}", flush=True)
            for what, t in (("one user", one), ("16 users", many)):
                n = [len(set(r.tolist())) for r in t]
                print(f"RES {name}, {what}: different tokens in {STEPS}, by slot: {n}; below {FEW}: {[s for s in range(16) if n[s] < FEW]}", flush=True)
            print(f"RES {name}: first step at which the two programs differ, by slot ({STEPS}: never): {[int((a != c).argmax()) if (a != c).any() else STEPS for a, c in zip(one, many)]}", flush=True)
            res |= {f"one_{name}": one, f"sixteen_{name}": many, f"first_{name}": np.array(first)}
        np.savez(f"{OUT}/tokens.npz", **res)
        json.dump(dict(slot=look, prompt=[int(t) for t in hist[look][2:]]), open(f"{OUT}/meta.json", "w"))
        bad += bool(b.u.d.stuck_report()) if b.arena.now == "one" else 0
        b.close()
    print("RES", "FAIL" if bad else "PASS", "(finite logits, repeated first tokens; the counts above are not judged here)", flush=True)
    sys.exit(bool(bad))


def score():
    import torch
    from models.autoports.tencent_hy4_1_flash.ref import hy_ref
    from models.autoports.tencent_hy4_1_flash.ref.on_state import kl_top

    torch.set_num_threads(6)
    meta, t, t0 = json.load(open(f"{OUT}/meta.json")), np.load(f"{OUT}/tokens.npz"), time.time()
    s, prompt, names = meta["slot"], meta["prompt"], ("greedy", "T1")
    # step i reads the token before its own: positions n .. n + 255 hold the first token and 255 of the steps'
    replies = {v: [int(t[f"first_{v}"][s]), *t[f"one_{v}"][s].tolist()] for v in names}
    ref = hy_ref.HyRef()
    seqs = [hy_ref.Seq(np.array(prompt + replies[v][:-1])) for v in names]
    fins, bad = ref.run(seqs), 0
    for v, h in zip(names, fins):
        n = len(prompt)
        full, x = ref.logits(h[n - 1 :]).detach().numpy(), np.load(f"{OUT}/logits_{v}.npy")
        k, top = kl_top(full[1:], x)
        own = (full.argmax(-1) == np.array(replies[v])).mean()
        good = k.mean() <= 0.020 and top.mean() >= 0.95
        bad += v == "greedy" and not good
        print(f"RES {v}, slot {s}: {len(set(replies[v][1:]))} different tokens in {len(x)}; fp32 || boards KL {k.mean():.5f}, 95 % of the steps below {np.quantile(k, 0.95):.4f}, top-1 {100 * top.mean():.2f} %; "
              f"tokens given out that are fp32's own first choice behind the same text: {100 * own:.1f} %{'' if v != 'greedy' else ' ok' if good else ' WRONG'}", flush=True)
    np.savez(f"{OUT}/fp32.npz", **{v: np.array(replies[v]) for v in names})
    print("RES", "FAIL" if bad else "PASS", f"{time.time() - t0:.0f} s", flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    score() if sys.argv[1:] == ["score"] else boards(int(sys.argv[1]) if len(sys.argv) > 1 else 7, int(sys.argv[2]) if len(sys.argv) > 2 else 2)
