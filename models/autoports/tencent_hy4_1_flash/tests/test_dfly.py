"""The drafter on the devices (tt/spec, second program) against its reference (ref/dfly.py).

  python tests/test_dfly.py run [text] [ram]      writes <work>/spec/dfly_<text>.npz: at every anchor the token, the drafts and the logits of the four rows
  python tests/test_dfly.py speed [text] [ram]    below and past 2048: ms of a round and of its pass, drafts at 0.9 against the noise computed on the host, streams of 400 tokens
                                                  with 2, 3 and 4 drafts, greedy and at 0.9 with four seeds: the same tokens as by single rows, tokens a round, tokens/s
  python tests/test_dfly.py check [text]          host only: the same anchors through ref/dfly.py, fp32 and with bfp8 weights, from the target's state in <work>/spec/own

The target's state is the devices' own in the first and that of the host's model with the devices' weight formats in the second (ref/spec_own.py state), so the
logits are not those of the same input: the distance is judged against that between the bfp8 and the fp32 drafter. Tokens are the best ones, without noise."""
import os
import sys
import time

import numpy as np

W = "/home/ttuser/bringup-hy41-opus56/work/spec"
SPANS = ((96, 24), (600, 24), (2200, 24))  # first anchor, how many; every 5th position: all places in a group of 4 are met


def anchors():
    return [a + 5 * i for a, n in SPANS for i in range(n)]


def dump(base):
    """after a wait of the host has given up (nothing is reset yet): L1 words, call stacks, the words again, beside the job's log"""
    import subprocess

    to, here = f"{W}/../logs/dfly_{time.strftime('%m%d_%H%M%S', time.gmtime())}.triage", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env, words = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, ["timeout", "60", sys.executable, f"{here}/tools/l1dump.py", str(base)]
    with open(to, "w") as f:
        for c, d in ((words + [to + ".1.npz"], None), (["timeout", "150", sys.executable, "tools/triage/triage.py"], os.environ["TT_METAL_HOME"]), (words + [to + ".2.npz"], None)):
            print("RES   dump rc", subprocess.run(c, cwd=d, stdout=f, stderr=subprocess.STDOUT, env=env).returncode, to, flush=True)


def run(text, a, what=None):
    os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")  # a program that hangs: an exception in the host, then dump()
    import ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
    from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
    from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
    from models.autoports.tencent_hy4_1_flash.tt.spec.program import Verify
    from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

    ck, tok = Checkpoint(), np.r_[120002, 120002, np.asarray(Golden(text).tokens)].astype(int)
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        t0 = time.time()
        tab = E.Tables() if "ram" in a else E.Tables(ram=False, populate=False, keep_warm=0)
        one = OneUser(m, Weights(m, ck), tab, range(42), slots=4, bail=300_000_000, pool_blocks=13, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        v = Verify(one, bail=300_000_000, drafter=True)
        one.d.write_table(0, 0, 1 + np.arange(12))
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
        base = v.d.l1.buffer_address()
        try:
            (what or rounds)(ttnn, m, one, v, tok, text)
        except Exception as e:
            print("RES WRONG", repr(e)[:300], flush=True)
            dump(base)
            raise
        v.close()
        one.close()


def rounds(ttnn, m, one, v, tok, text):
    from models.autoports.tencent_hy4_1_flash.tt.spec.program import M as SM

    at, out = 0, []

    def to(end):
        nonlocal at
        while at < end:
            n = min(8, end - at)
            v.block(tok[at : at + n + 2], at, 0)
            v.step()
            at += n
            if v.trace is None:
                ttnn.synchronize_device(m)
                print("RES first pass done", flush=True)
                v.capture()

    def gave_up(what):
        k = v.d.stuck(v.d.read())
        for x in k[:16]:
            print("RES   gave up", x)
        print(f"RES {what}: {'WRONG, waits gave up' if k else 'no wait gave up'}", flush=True)
        return bool(k)

    for i, p in enumerate(anchors()):
        n = 1 + i % 4  # rows of the pass before; their tokens are the text's
        to(p - n)
        if i == 0:
            ttnn.synchronize_device(m)
            print(f"RES {at} positions passed", flush=True)
        v.block(tok[at : at + n + 2], at, 0, drafts=4)
        v.step()
        at += n
        ttnn.synchronize_device(m)
        mine = v.read_logits()[:n].argmax(1)
        v.draft()
        ttnn.synchronize_device(m)
        if i < 2 and gave_up(f"drafter, call {i}"):
            break
        h = v.header()
        acc = next((k for k in range(n - 1) if mine[k] != tok[at - n + k + 3]), n - 1)
        pos = h[SM.H_POS : SM.H_POS + 5].astype(np.int32)
        good = h[SM.H_ACC] == acc and pos[0] == at - n + acc + 1 and h[SM.H_TOKEN] == mine[acc]
        out.append((int(pos[0]), int(h[SM.H_TOKEN]), h[SM.H_TOKEN + 1 : SM.H_TOKEN + 5].copy(), v.read_logits()[:4].copy()))
        if not good or i < 3:
            print(f"RES anchor {p}, {n} rows: accepted row {h[SM.H_ACC]} (host {acc}), rows at {pos}, tokens {h[SM.H_TOKEN : SM.H_TOKEN + 5]}: {'ok' if good else 'WRONG'}", flush=True)
    np.savez(f"{W}/dfly_{text}.npz", p=[o[0] for o in out], anchor=[o[1] for o in out], drafts=np.stack([o[2] for o in out]), logits=np.stack([o[3] for o in out]))
    gave_up("end")
    times(ttnn, m, v, tok, at)
    gave_up("rounds")
    streams(ttnn, m, v, tok, at)
    gave_up("loop")


def times(ttnn, m, v, tok, at):
    """ms of a round (pass and drafter in one trace, as served) and of its pass alone, going on by themselves"""
    from models.autoports.tencent_hy4_1_flash.tt.spec.program import M as SM

    ttnn.synchronize_device(m)
    # a round as served is one trace; the pass alone: the same number of rows, each going on by its own token, no drafter
    v.block(tok[at : at + 3], at, 0, drafts=4)
    v.round()
    ttnn.synchronize_device(m)
    if not getattr(v, "captured", False):
        v.capture_round()
        v.captured = True
    for again in range(2):  # the second time the host's engram pages are in memory in any case
        for k in (4, 3, 2, 1):
            ms = []
            for what in ("round", "pass"):
                v.block(tok[at : at + 3] if what == "round" else tok[at : at + k + 3], at, 0, drafts=k if what == "round" else 0)
                for _ in range(2):
                    v.round() if what == "round" else v.step()
                ttnn.synchronize_device(m)
                t0 = time.perf_counter()
                for _ in range(40):
                    v.round() if what == "round" else v.step()
                ttnn.synchronize_device(m)
                ms.append((time.perf_counter() - t0) / 40 * 1e3)
                if what == "round":
                    h = v.header()
            print(f"RES {k} drafts, {k + 1} rows, from {at}, time {again + 1}: round {ms[0]:.3f} ms, pass alone {ms[1]:.3f} ms, now at position {h[SM.H_POS]}", flush=True)


def streams(ttnn, m, v, tok, at, n=160, seeds=(1234567,), ks=(4, 2)):
    """texts by single rows, and the same through tt/spec/loop.py"""
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import Sampling
    from models.autoports.tencent_hy4_1_flash.tt.spec.loop import Stream

    for sampling in (Sampling(0.0, 0), *(Sampling(0.9, x) for x in seeds)):
        last = [int(x) for x in tok[at : at + 3]]
        v.block(last, at, 0, sampling)
        want = [v.tokens(v.step())[0] for _ in range(n)]
        for k in ks:
            s, got = Stream(v, 4, 14, drafts=k), []
            s.pages(0, 0, 1 + np.arange(12))
            s.start(last, at, 0, sampling)
            q = s.step()
            for i in range(n):  # the next step is submitted before the token is read, as by the plugin
                if i == 16:
                    t0 = time.perf_counter()
                q, now = s.step(), q
                got.append(s.token(now))
            ms = (time.perf_counter() - t0) / (n - 16) * 1e3
            s.stop()
            ttnn.synchronize_device(m)
            same = next((i for i in range(n) if got[i] != want[i]), n)
            s.stop()
            print(f"RES from {at}, {sampling.temperature} seed {sampling.seed}, {k} drafts: {'ok' if same == n else f'WRONG from token {same}'}: {n} tokens as by single rows; {s.counts()['spec_tokens_read'] / s.counts()['spec_rounds_read']:.2f} tokens a round, {1e3 / ms:.0f} tokens/s", flush=True)


def speed(ttnn, m, one, v, tok, text):
    from models.autoports.tencent_hy4_1_flash.tests.test_dec import gumbel
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import Sampling
    from models.autoports.tencent_hy4_1_flash.tt.decode.sampling import seeds
    from models.autoports.tencent_hy4_1_flash.tt.spec.program import M as SM

    at = 0
    for start in (700, 2300):
        while at < start:
            n = min(8, start - at)
            v.block(tok[at : at + n + 2], at, 0)
            v.step()
            at += n
            if v.trace is None:
                ttnn.synchronize_device(m)
                v.capture()
        same, changed = np.zeros(4, int), np.zeros(4, int)
        for i in range(16):  # positions start .. start + 63, written again behind this
            p, seed = start + 4 * i, 77_000_001 + i
            v.block(tok[p : p + 6], p, 0, Sampling(0.9, seed), drafts=4)
            v.step()
            v.draft()
            ttnn.synchronize_device(m)
            h, lg = v.header(), v.read_logits()[:4].astype(np.float64)
            for k in range(4):
                best = int((lg[k] / 0.9 + gumbel(lg.shape[1], *seeds(seed, int(h[SM.H_POS + k]) + 1))).argmax())
                same[k] += best == h[SM.H_TOKEN + 1 + k]
                changed[k] += best != lg[k].argmax()
        print(f"RES from {start}, 0.9: drafts equal to the host's choice with the target's noise at their position: {same.tolist()} of 16 {'ok' if (same == 16).all() else 'WRONG'}; the noise changed {changed.tolist()}", flush=True)
        times(ttnn, m, v, tok, start)
        streams(ttnn, m, v, tok, start, 400, (1234567, 7, 88_888, 31_415_926), (4, 3, 2))
        k = v.d.stuck(v.d.read())
        print(f"RES from {start}: {f'WRONG, waits gave up {k[:8]}' if k else 'no wait gave up'}", flush=True)


def check(text, file):
    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../ref")
    import hy_ref
    import metrics
    import quant_sim
    from dfly import DFly, Hist
    from goldens import Golden

    torch.set_num_threads(6)
    torch.set_grad_enabled(False)
    z, s = np.load(f"{W}/dfly_{file}.npz"), torch.load(f"{W}/own/{text}.pt", weights_only=False)
    ck = hy_ref.Checkpoint()
    ref = type("R", (), dict(c=hy_ref.load_cfg(), ck=ck))()
    p, hist = torch.from_numpy(z["p"]).long(), Hist(s["lat"], s["krot"], s["hidden"], s["sel"])
    toks = torch.from_numpy(np.asarray(Golden(text).tokens)).long().clone()
    toks[p] = torch.from_numpy(z["anchor"]).long()
    ds = torch.from_numpy(z["drafts"].astype(np.int64))

    def ref_logits(d):
        """the rows' logits, given the devices' drafts before them"""
        lg = []
        h = d.hidden(hist, toks, p)
        d.chain(h, toks, p, pick=lambda x, q: (lg.append(x.numpy()), x.argmax(-1))[1], forced=torch.cat((ds, ds[:, :3]), 1))
        return np.stack(lg[:4], 1)

    d = DFly(ref)
    fp32 = ref_logits(d)
    d.p = {k: quant_sim.bfp(x, 7) if x.ndim == 2 and min(x.shape) >= 32 and x.shape[0] % 16 == 0 else x for k, x in d.p.items()}  # as ref/spec_own.py
    d.head = quant_sim.bfp(d.head, 7)
    b8 = ref_logits(d)
    dev = z["logits"]
    bad = False
    for name, sel in (("below 2048", p.numpy() < 2048), ("past 2048", p.numpy() >= 2048), ("prompt, 96-211", p.numpy() < 212), ("the model's own text, 600-715", (p.numpy() >= 600) & (p.numpy() < 2048))):
        for i in range(4):
            if not sel.any():
                continue
            f = lambda x, y: metrics.compare(y[sel, i], x[sel, i])
            (k1, t1), (k2, t2) = f(dev, fp32), f(b8, fp32)
            own = (dev[sel, i].argmax(-1) == z["drafts"][sel, i]).all()
            good = own and np.mean(k1) < 0.02 + 2 * np.mean(k2)
            bad |= not good
            print(f"RES {name}, draft {i + 1}, {sel.sum()} anchors: devices to fp32 KL {np.mean(k1):.4f} max {np.max(k1):.4f} top-1 {100 * np.mean(t1):.0f} %; host with bfp8 {np.mean(k2):.4f} max {np.max(k2):.4f} top-1 {100 * np.mean(t2):.0f} %; draft = best logit {bool(own)}: {'ok' if good else 'WRONG'}")
    sys.exit(int(bad))


if __name__ == "__main__":
    text = next((x for x in sys.argv[2:] if x != "ram" and "=" not in x), "own_chem")
    check(text, next((x[5:] for x in sys.argv if x.startswith("file=")), text)) if sys.argv[1] == "check" else run(text, sys.argv[2:], speed if sys.argv[1] == "speed" else None)
