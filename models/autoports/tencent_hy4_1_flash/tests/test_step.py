"""The step interface of the decode program, without the layers in between: embedding -> (engram layer 1) -> LM head, chained
through the device's own token loop, against the same computed on the host.

  python tests/test_step.py [eng]      eng: with the host's engram loop (tables from the page cache)"""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_dec import gumbel, hc_ref
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.decode import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.backend_api import Sampling
from models.autoports.tencent_hy4_1_flash.tt.decode.sampling import seeds
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights


class StepOnly(OneUser):
    """an item list without attention; without tables also without the host's loop"""

    def __init__(self, m, weights, tables, items):
        self.items = items
        real, D.half_layers = D.half_layers, lambda *a, **k: items
        try:
            super().__init__(m, weights, tables, [0], bail=60_000_000)
        finally:
            D.half_layers = real


def engram_add(ck, l, s, v, w={}):
    p = f"model.layers.{l}.engram_layer."
    if not w:
        w.update({n: ck.raw(p + n).float().numpy() for n in ["value_proj.weight", "value_proj.bias", "unified_pre_gamma"] + [f"{a}.{i}{b}" for i in range(4) for a, b in
                  (("key_projs", ".weight"), ("key_projs", ".bias"), ("norm_key", ".weight"), ("norm_query", ".weight"), ("unified_per_hc_scales", ""))]})  # fmt: skip
    rms = lambda x: x / np.sqrt((x**2).mean() + 1.1920929e-7)
    y = w["unified_pre_gamma"] * rms(w["value_proj.weight"] @ v + w["value_proj.bias"])
    out = []
    for i in range(4):
        g = (rms(w[f"key_projs.{i}.weight"] @ v + w[f"key_projs.{i}.bias"]) * w[f"norm_key.{i}.weight"] * rms(s[i]) * w[f"norm_query.{i}.weight"]).sum() / np.sqrt(3072)
        g = 1 / (1 + np.exp(-np.sign(g) * np.sqrt(max(abs(g), 1e-6))))
        out.append(s[i] + (g + w[f"unified_per_hc_scales.{i}"]) * y)
    return np.stack(out)


def main(eng):  # reads of the L1 buffer are 0.5 GB: few of them
    ck, ok = Checkpoint(), True
    emb, lm = ck.raw("model.embed_tokens.weight"), ck.raw("lm_head.weight").float().numpy()
    items = [(D.START, 1 if eng else 0)] + ([(D.ENG, 1)] if eng else []) + [(D.HEAD, 42)]
    STEPS, prompt, pos0, T, seed = 24, [791, 6864, 315], 131070, 0.9, 0x123456789ABCDEF0
    with mesh("FABRIC_1D_RING", trace=60_000_000) as m:
        if eng:
            t0 = time.time()
            tab = E.Tables(ram=False, populate=False, keep_warm=0)
            print(f"RES engram tables in {time.time() - t0:.1f} s")
        else:
            tab = None
        u = StepOnly(m, Weights(m, ck), tab, items)
        d = u.d
        print("RES loaded")
        u.force(prompt, pos0, sampling=Sampling(T, seed))
        u.step()  # compiles
        print("RES submitted")
        bad = d.stuck_report()
        print("RES first step done", flush=True)
        for i in range(1, STEPS):  # two untraced steps, the trace, then growing runs: a stuck step is reported, not repeated
            if i == 3:
                u.capture()
                print("RES traced", flush=True)
            u.step()
            if not bad and i in (1, 2, 3, 6, STEPS - 1):
                bad = d.stuck_report()
                if bad:
                    r, mem = d.r, d.read()[0]
                    w = lambda c, off, n: mem[d.ix[c], off // 4 :][:n].tolist()
                    print(f"RES stuck in step {i + 1}: header {w(r.root, M.HDR, 10)}, token {w(r.root, M.TOK, 1)}, line {[hex(v) for v in w(r.root, M.LINE, 2)]}, feed flags root {w(r.root, M.EVR, 2)} W {w(r.W[0], M.EVR + 28672, 2)}, items {w(r.root, M.STATE, 8)}")
                    if u.loop:
                        print("RES host loop: served", u.loop.served, "failed", u.loop.failed)
                    u.close()
                    sys.exit(1)
        steps = d.last(M.HIST, 1024)[1 : STEPS + 1].tolist()
        lg = d.read_logits()
        hdr = d.last(M.HDR, 16 + 256)
        n = 200
        t0 = time.perf_counter()
        for i in range(n):
            u.step()
        ttnn.synchronize_device(m)
        print(f"RES traced loop: {(time.perf_counter() - t0) / n * 1e6:.1f} us per step")
        mem, r, n_it = d.read(), d.r, len(items)
        it = int(mem[0, d.ix[r.root], (M.STATE + 28) // 4]) - 1  # the last item, the head of the last step
        S = lambda cs, who, i, k: mem[0, [d.ix[c] for c in cs], (M.STAMPS + who * 256 + (i % 4) * 64) // 4 + k].astype(np.int64)
        z = S([r.root], 0, it - n_it, 0)[0]  # the token of the step before
        us = lambda v: np.round((np.asarray(v) - z) / 1350, 1).tolist()
        print("RES us after the last token was known: head's input at W", us(S(r.W, 2, it, 0).min()), "| head's products done, first and last core", us([S(r.W, 2, it, 1).min(), S(r.W, 2, it, 1).max()]), "| next token", us(S([r.root], 0, it, 0)[0]))
        print("RES   lanes closing", us(S(r.lanes, 0, it - n_it, 9)), "closed", us(S(r.lanes, 0, it - n_it, 10)), "| next step: root starts", us(S([r.root], 0, it - n_it + 1, 8)), "lanes open", us(S(r.lanes, 0, it - n_it + 1, 8)), "embedding out", us(S([r.root], 0, it - n_it + 1, 9)), "root: sums here, summed, scalars, sent", [us(S([r.root], 0, it - n_it + 1, k)[0]) for k in (3, 4, 5, 6, 7)])
        bad |= d.stuck_report()
        if eng:
            got = [u.token(u.feed - i) for i in range(8)]
            want = d.last(M.HIST, 1024)
            same = got == [int(want[(u.feed - 1 - i) & 1023]) for i in range(8)]
            print("RES tokens published to the host equal the device's:", same)
            ok &= same
        u.close()
    # the same on the host, from the device's tokens
    hc = D.Hc(ck)
    hist, agree = list(prompt), []
    for i, t in enumerate(steps):
        s = np.repeat(emb[hist[-1]].float().numpy()[None], 4, 0)
        if eng:
            v = (tab.tiles(np.array(hist[-3:]), 1)[0, 0].reshape(-1).astype(np.uint32) << 16).view(np.float32)
            s = engram_add(ck, 1, s, v)
        _, x = hc_ref(s, hc.start(1 if eng else 0, True))
        z = lm @ x.astype(np.float32)
        q = z / T + gumbel(len(z), *seeds(seed, pos0 + i + 1))
        o = np.argsort(-q)[:3]
        agree.append((t == o[0], float(q[o[0]] - q[o[1]]), t in o))
        hist.append(t)
    err = np.linalg.norm(lg - z) / np.linalg.norm(z)
    print(f"RES last logits rel err {err:.1e}; tokens equal to the host's: {sum(a[0] for a in agree)} of {STEPS}; the others' margins {[round(a[1], 3) for a in agree if not a[0]]}")
    ok &= err < 2e-2 and all(a[0] or (a[1] < 0.1 and a[2]) for a in agree) and not bad
    pos = pos0 + STEPS - 1
    rope = hdr[16:].view(np.float32).reshape(4, 64)
    want = np.stack([f(pos * th ** (-np.arange(0, 64, 2) / 64)).repeat(2) for th in (1e4, 1e7) for f in (np.cos, np.sin)])
    print(f"RES position {hdr[M.H_POS]} (want {pos}), rotary values max error {abs(rope - want).max():.1e}")
    ok &= int(hdr[M.H_POS]) == pos and abs(rope - want).max() < 2e-6
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)


if __name__ == "__main__":
    main("eng" in sys.argv[1:])
