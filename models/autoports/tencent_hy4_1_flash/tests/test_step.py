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
from models.autoports.tencent_hy4_1_flash.tt.decode.sampling import seeds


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


def main(eng):
    ck, ok = Checkpoint(), True
    emb, lm = ck.raw("model.embed_tokens.weight"), ck.raw("lm_head.weight").float().numpy()
    items = [(D.START, 1 if eng else 0)] + ([(D.ENG, 1)] if eng else []) + [(D.HEAD, 42)]
    STEPS, prompt, pos0, T, seed = 24, [791, 6864, 315], 131070, 0.9, 0x123456789ABCDEF0
    with mesh("FABRIC_1D_RING", trace=60_000_000) as m:
        d = D.Decode(m, ck, items, bail=60_000_000)
        d.upload()
        loop = None
        if eng:
            from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E

            t0 = time.time()
            tab = E.Tables(ram=False, populate=False, keep_warm=0)
            a, b = (m.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in ((0, 0), (10, 9)))
            loop = E.TokenLoop(tab, list(m.get_device_ids()), [(a.x, a.y, b.x, b.y, d.l1.buffer_address() + M.EVR + i * M.EVS) for i in range(4)], max_bucket=16)
            d.host_page = loop.host_addr(0)
            print(f"RES engram tables and loop in {time.time() - t0:.1f} s")
            loop.reload(1, [prompt], [1])
        d.reload(prompt[-1], pos0, 1, temperature=T, seed=seed)
        d.run()  # compiles; also the first step
        print("RES compiled and run")
        steps = [d.last(M.TOK)]
        d.stuck_report()
        tr = ttnn.begin_trace_capture(m, cq_id=0)
        d.run()
        ttnn.end_trace_capture(m, tr, cq_id=0)
        for i in range(1, STEPS):  # one by one, so that the tokens can be read without the loop
            ttnn.execute_trace(m, tr, cq_id=0, blocking=True)
            steps.append(d.last(M.TOK))
        lg = d.read_logits()
        hdr = d.last(M.HDR, 16 + 256)
        t0 = time.perf_counter()
        n = 200
        for i in range(n):
            ttnn.execute_trace(m, tr, cq_id=0, blocking=False)
        ttnn.synchronize_device(m)
        print(f"RES traced loop: {(time.perf_counter() - t0) / n * 1e6:.1f} us per step")
        bad = d.stuck_report()
        if loop:
            seen = [int(loop.tokens(2 + i)[0]) for i in range(max(0, STEPS - 8), STEPS)]
            print("RES tokens published to the host equal the device's:", seen == [s for s in steps[max(0, STEPS - 8) :]])
            ok &= seen == steps[max(0, STEPS - 8) :]
            loop.close()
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
