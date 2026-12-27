# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A text that is read again: do the logits depend on how the prompt is cut into chunks?

  python -u tests/test_p_twice.py boards out name:text:base:first:last[:written] ..   (tools/djob.sh)
  python -u tests/test_p_twice.py layers text base[,base,..] out    (tools/djob.sh)
  python tests/test_p_twice.py compare out [fp32.npy first]         (host)

text: a golden's name, repeated as often as needed; or a file of tokens (.npy), taken as it is. last = +n: the file is a prompt, first its
last token, and n tokens of our own greedy answer, read in chunks of 2048, follow. written: all scored tokens are the model's own; then the bar
holds, set before the first run: between any two ways KL mean at most 0.005. Each case goes to out/name.
Tokens 0 .. base - 1 are read in chunks of 2048, the same for all ways. Then the logits of every
position first .. last (behind that token), the last step always by decode, with what lies between base and the position read
  2048    in one chunk of the 2048 program (every fourth position)
  512     in chunks of 512 tokens
  256     in chunks of 256 tokens (the 512 program, half full)
  128     of every 256 tokens 128 in a chunk of 128, the others by decode (a chunk starts on a 256 edge), as the server does it
  forced  by decode, token by token
Before every chunk the rings are loaded from the snapshot behind its start. out/<way>.npy: fp32 [positions, vocabulary]; NaN: not read.
layers: 512 tokens at each base in one chunk and as 256 + 256, the 512 program one step after the other: how far the residual streams of the
second 256 tokens are apart behind every half layer, and how many of the chosen groups differ in every sparse layer. A base inside the
first copy of the text is the control. out/<base>_groups.npz: the chosen groups of both.
compare: KL and first choice per position, every way against forced and against fp32, and -log p of the text's own next token."""
import json, os, sys, time
import numpy as np

WAYS = ("2048", "512", "256", "128", "forced")


def logp(x):
    x = np.asarray(x, np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def tiled(text, n):
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden

    if text.endswith(".npy"):
        t = np.load(text).astype(np.int32)
        return np.r_[t, np.zeros(max(0, n - len(t)), np.int32)][:n], len(t)
    t = np.asarray(Golden(text).tokens)
    return np.tile(t, -(-n // len(t)))[:n].astype(np.int32), len(t)


def compare(out, fp32=None, at=None):
    c = json.load(open(f"{out}/case.json"))
    first, last = c["first"], c["last"]
    ids, length = tiled(c["text"], last + 2)
    pos, nxt = np.arange(first, last + 1), ids[first + 1 : last + 2]
    lp = {w: logp(np.load(f"{out}/{w}.npy")) for w in WAYS}
    if fp32:
        x = np.load(fp32, mmap_mode="r")
        lp["fp32"] = logp(np.asarray(x[first - int(at) : last + 1 - int(at)]))
        assert lp["fp32"].shape == lp["forced"].shape
    print(f"RES {c['text']} ({length} tokens) read again, positions {first} to {last}, place {first % length} to {last % length} of copy {first // length + 1}")
    for w, x in lp.items():
        ok = np.isfinite(x[:, 0])
        nll = -x[np.arange(len(x)), nxt][ok]
        print(f"RES {w:6s} -log p of the text's own next token: mean {nll.mean():.4f}, median {np.median(nll):.4f}, over 1 nat at {spans(pos[ok][nll > 1])}")
    for ref in ("forced", "fp32"):
        for w, x in lp.items():
            if ref not in lp or w == ref:
                continue
            ok = np.isfinite(x[:, 0])
            p, q = lp[ref][ok], x[ok]
            k = (np.exp(p) * (p - q)).sum(-1)
            top = p.argmax(-1) == q.argmax(-1)
            print(f"RES {w:6s} from {ref}: KL mean {k.mean():.4f}, median {np.median(k):.4f}, max {k.max():.3f} at {pos[ok][k.argmax()]}; first choice the same {top.mean():.4f}; over 0.1 at {spans(pos[ok][k > 0.1])}")
    names, worst = [w for w in WAYS if w in lp], 0.0
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ok = np.isfinite(lp[a][:, 0]) & np.isfinite(lp[b][:, 0])
            p, q = lp[a][ok], lp[b][ok]
            k = (np.exp(p) * (p - q)).sum(-1)
            worst = max(worst, k.mean())
            print(f"RES pair {a:6s} {b:6s}: KL mean {k.mean():.5f}, median {np.median(k):.5f}, 90 % {np.quantile(k, 0.9):.4f}, max {k.max():.3f}; first choice the same {(p.argmax(-1) == q.argmax(-1)).mean():.4f}, n {len(k)}")
    h = -(np.exp(lp["forced"]) * lp["forced"]).sum(-1)
    print(f"RES entropy of forced: mean {h.mean():.3f}, median {np.median(h):.3f}")
    if c.get("written"):
        print(f"RES BAR {'met' if worst <= 0.005 else 'MISSED'}: written tokens, largest mean KL between two ways {worst:.5f}, at most 0.005")
    ref = "fp32" if "fp32" in lp else "forced"
    k = {w: (np.exp(lp[ref]) * (lp[ref] - x)).sum(-1) for w, x in lp.items() if w != ref}
    for a in range(0, len(pos), 16):
        print(f"RES positions {pos[a]} to {pos[min(a + 15, len(pos) - 1)]}: mean KL from {ref}: " + ", ".join(f"{w} {np.nanmean(v[a : a + 16]):.3f}" for w, v in k.items()))
    return worst <= 0.005 or not c.get("written")


def spans(p):
    if not len(p):
        return "none"
    cut = np.flatnonzero(np.diff(p) > 1)
    s = [f"{a}-{b}" if a != b else str(a) for a, b in zip(np.r_[p[0], p[cut + 1]], np.r_[p[cut], p[-1]])]
    return f"{len(p)} positions: " + " ".join(s[:24]) + (" .." if len(s) > 24 else "")


def one_case(m, p, u, arena, snaps, name, text, base, first, last, written, out, t0):
    """-> did a repeat give the same bits"""
    import ttnn

    os.makedirs(out, exist_ok=True)
    more = int(last[1:]) if last[0] == "+" else 0
    last = first + more if more else int(last)
    ids = np.r_[[120002, 120002], tiled(text, last + 2)[0]].astype(np.int32)  # ids[p + 2]: token p
    count = {}

    def chunk(at, n, T):
        arena.now = None
        p._load()
        sizes, p.sizes = p.sizes, (T,)
        p.chunk(0, ids[at : at + n + 2], at, n)
        p.sizes = sizes
        ttnn.synchronize_device(m)
        count[T] = count.get(T, 0) + 1

    def step(q, read=True):
        """token q by decode -> the logits behind it"""
        u.force(ids[q : q + 3], q)
        u.step()
        return u.d.read_logits().copy().reshape(-1) if read else None

    for at in range(0, base, 2048):
        chunk(at, 2048, 2048)
    snaps.save(0, 0)
    ttnn.synchronize_device(m)
    if more:  # our own greedy answer behind the prompt
        chunk(base, first - base, 2048)
        for q in range(first, last + 1):
            ids[q + 3 : q + 4] = int(step(q).argmax())
        np.save(f"{out}/tokens.npy", ids[2:])
        text = f"{out}/tokens.npy"
    print(f"RES {name}: loaded and {base} tokens read, {time.time() - t0:.0f} s", flush=True)

    def walk(way):
        x = None

        def keep(q, v):
            nonlocal x
            if x is None:
                x = np.full((last - first + 1, len(v)), np.nan, np.float32)
            x[q - first] = v

        snaps.load(0, 0)
        if way == "forced":
            for q in range(base, last + 1):
                v = step(q, q >= first)
                if q >= first:
                    keep(q, v)
                elif q % 64 == 63:
                    ttnn.synchronize_device(m)
            return x
        T = {"2048": 2048, "512": 512, "256": 512, "128": 128}[way]
        span, by_chunk = {"2048": (2048, 2048), "512": (512, 512), "256": (256, 256), "128": (256, 128)}[way]
        for s in range(base, last, span):
            snaps.save(0, 1)
            for q in range(max(first, s + 1), min(last, s + by_chunk) + 1, 4 if way == "2048" else 1):
                snaps.load(1, 0)
                chunk(s, q - s, T)
                keep(q, step(q))
            if s + by_chunk > last:
                break
            snaps.load(1, 0)
            chunk(s, by_chunk, T)
            for q in range(s + by_chunk, min(s + span, last + 1)):
                v = step(q, q >= first)
                if q % 64 == 63:
                    ttnn.synchronize_device(m)
                if q >= first and q > s + by_chunk:
                    keep(q, v)
            if s + span <= last and by_chunk < span and s + span >= first:  # the edge itself: read, then the next block starts from before that step
                snaps.save(0, 1)
                keep(s + span, step(s + span))
                snaps.load(1, 0)
        return x

    for way in WAYS:
        x = walk(way)
        np.save(f"{out}/{way}.npy", x)
        print(f"RES {way}: {int(np.isfinite(x[:, 0]).sum())} of {len(x)} positions, {time.time() - t0:.0f} s; chunks so far {count}", flush=True)
    # the same again gives the same bits
    x = np.load(f"{out}/512.npy")
    snaps.load(0, 0)
    s = base + (last - 1 - base) // 512 * 512
    for at in range(base, s, 512):
        chunk(at, 512, 512)
    chunk(s, last - s, 512)
    same = np.array_equal(step(last), x[-1])
    print("RES", "PASS" if same else "FAIL", "the last position of 512 read again:", "equal" if same else "DIFFERENT")
    json.dump(dict(text=text, base=base, first=first, last=last, written=bool(written)), open(f"{out}/case.json", "w"))
    return same


def boards(root, cases):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tests.test_p_ab import SIZE, SIZES
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
    from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
    from models.autoports.tencent_hy4_1_flash.tt.decode.snapshots import Snapshots
    from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
    from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
    from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

    ck, tab, t0, bad, top = Checkpoint(), E.Tables(), time.time(), [], 0
    for name, text, base, first, last, _ in cases:
        end = first + int(last[1:]) if last[0] == "+" else int(last)
        assert base % 2048 == 0 and base >= 1024 and base < first and end - base <= 2048
        top = max(top, end)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=max(256, top // 256 + 18), arena=arena)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks - 1)[: u.d.table.shape[1]])
        u.force([120002] * 3, 0)
        u.step()
        ttnn.synchronize_device(m)
        p, snaps = Prefill(m, ck, W, tab, u.d, arena, SIZES), Snapshots(u.d, 2)
        u.capture()
        arena.now = None
        p.capture()
        for name, text, base, first, last, written in cases:
            same = one_case(m, p, u, arena, snaps, name, text, base, first, last, written, f"{root}/{name}", t0)
            bad += [] if same else [name + ": a repeat differs"]
        u.close()
    for name, *_ in cases:
        print("RES ==", name)
        bad += [] if compare(f"{root}/{name}") else [name + ": over the bar"]
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


def layers(text, bases, out):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tests.test_p_ab import SIZE
    from models.autoports.tencent_hy4_1_flash.tests.test_p_chain import residual
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
    from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
    from models.autoports.tencent_hy4_1_flash.tt.decode.snapshots import Snapshots
    from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
    from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
    from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

    os.makedirs(out, exist_ok=True)
    ck, tab, t0, n = Checkpoint(), E.Tables(), time.time(), max(bases) + 512
    ids = np.r_[[120002, 120002], tiled(text, n)[0]].astype(np.int32)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=max(256, n // 256 + 18), arena=arena)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks - 1)[: u.d.table.shape[1]])
        u.force([120002] * 3, 0)
        u.step()
        ttnn.synchronize_device(m)
        p, snaps = Prefill(m, ck, W, tab, u.d, arena, (512, 2048)), Snapshots(u.d, 1)
        u.capture()
        arena.now = None
        p.capture()
        c, parts = p.chains[512], ttnn.get_device_tensors
        raw = lambda t: np.stack([ttnn.to_torch(x).numpy().view(np.uint32) for x in parts(t)])

        def chunk(at, k, each=None):
            arena.now = None
            if each is None:
                p._load()
                p.chunk(0, ids[at : at + k + 2], at, k)
            else:
                c.inputs(ids[at : at + k + 2], at, at + k, 0, tab)
                p._load()
                c.run(each)
            ttnn.synchronize_device(m)

        def seen(at, k):
            """-> residual streams [k tokens, 4, 3072] at every boundary, chosen groups by layer: [k][..]"""
            res, sel = [], {}

            def each(l, name):
                if name in ("edge", "boundary"):
                    x = raw(arena.l1).reshape(4, 110, -1).view(np.uint8)
                    res.append((f"{len(res)}: layer {l} {name}", residual(x, c.start.f, 16)[:k].copy()))
                if name == "choice":
                    z = raw(c.att["dsa"].t["sel"]).reshape(4, 512, -1)
                    sel[l] = [set(int(g) * 4 + h for h in range(4) for g in np.ascontiguousarray(z[h, q, 1:]).view(np.uint16)[: int(z[h, q, 0])]) for q in range(k)]

            chunk(at, k, each)
            return res, sel

        at = 0
        for base in sorted(bases):
            while at < base:
                k = min(2048, base - at)
                chunk(at, k)
                at += k
            snaps.save(0, 0)
            one, one_sel = seen(base, 512)
            snaps.load(0, 0)
            a, a_sel = seen(base, 256)
            b, b_sel = seen(base + 256, 256)
            print(f"RES base {base}, {time.time() - t0:.0f} s; first 256 tokens of both: residuals equal bit for bit at {sum(np.array_equal(x[1][:256], y[1]) for x, y in zip(one, a))} of {len(one)} places, groups at {sum(one_sel[l][:256] == a_sel[l] for l in a_sel)} of {len(a_sel)} layers", flush=True)
            assert len(one) == len(b) and [x[0] for x in one] == [x[0] for x in b]
            for (name, x), (_, y) in zip(one, b):
                x = x[256:].astype(np.float64)
                e = np.sqrt(((x - y) ** 2).sum((1, 2)) / (x**2).sum((1, 2)))
                print(f"RES base {base} place {name}: apart per token: first {e[0]:.1e}, median {np.median(e):.1e}, 90 % {np.quantile(e, 0.9):.1e}, max {e.max():.1e} at {base + 256 + int(e.argmax())}, last {e[-1]:.1e}", flush=True)
            for l in one_sel:
                d = np.array([len(x ^ y) // 2 for x, y in zip(one_sel[l][256:], b_sel[l])])
                size = np.array([len(x) for x in one_sel[l][256:]])
                print(f"RES base {base} layer {l} groups: of {size.min()} to {size.max()} chosen differ: median {np.median(d):.0f}, mean {d.mean():.1f}, max {d.max()} at {base + 256 + int(d.argmax())}; tokens with none {np.mean(d == 0):.3f}", flush=True)
            pack = lambda s: {str(l): np.array([sorted(v) + [-1] * (511 - len(v)) for v in rows], np.int32) for l, rows in s.items()}
            np.savez(f"{out}/{base}_groups.npz", **{"one_" + k: v[256:] for k, v in pack(one_sel).items()}, **{"two_" + k: v for k, v in pack(b_sel).items()})
            snaps.load(0, 0)
        u.close()
    print("RES PASS (reports only)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "layers":
        layers(a[1], [int(b) for b in a[2].split(",")], a[3])
        sys.exit()
    if a[0] == "boards":
        c = [(v + [""])[:6] for v in (x.split(":") for x in a[2:])]
        boards(a[1], [(n, t, int(b), int(f), l, w) for n, t, b, f, l, w in c])
    compare(*a[1:])
