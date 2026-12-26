"""Prefill, layer boundary: output parts of four chips, residual and post weights from the goldens -> new residual and next input,
against fp32.   python -m ...tests.test_p_boundary layer [tokens ...]      (tools/djob.sh)"""
import sys
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_mm import tiles, untile
from models.autoports.tencent_hy4_1_flash.tt.decode.program import Hc, bf16
from models.autoports.tencent_hy4_1_flash.tt.prefill import shuffle as S
from models.autoports.tencent_hy4_1_flash.tt.prefill.constants import boundary_constants, planes


def fp32(o, s, post, c):
    """the same in numpy: output o [T, 3072], streams [T, 4, 3072] -> streams, input, post weights"""
    out, fn, base, scale, n2 = c
    s = s + post[..., None] * (o * out / np.sqrt((o**2).mean(-1, keepdims=True) + 1e-5))[:, None]
    m = np.einsum("tih,kih->tk", s, fn.reshape(8, 4, 3072), optimize=True) / np.sqrt((s**2).mean((1, 2))[:, None] + 1e-5)
    w = 1 / (1 + np.exp(-(m * np.repeat(scale, 4) + base))) * np.repeat([1, 2], 4) + 1e-6
    x = np.einsum("ti,tih->th", w[:, :4], s)
    return s, x * n2 / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-5), w[:, 4:]


def main(l, Ts):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.prefill.device import Stage, boundary_map, boundary_program, dram

    g, ck, bad = Golden("mixed4k"), Checkpoint(), []
    c = Hc(ck).after(l, True)
    pages = boundary_constants(*c)
    rel = lambda a, r: np.linalg.norm((a - r).reshape(len(a), -1), axis=-1) / np.linalg.norm(r.reshape(len(r), -1), axis=-1)
    with mesh() as m:
        consts = dram(m, np.repeat(pages[None], 4, 0), 16384)
        for T in Ts:
            R, (gr, n) = T // 32, S.groups(T // 32)
            s, o, post = g.resid_in(l)[:T].numpy(), g.stage(l, "o_proj")[:T].float().numpy(), g.stage(l, "attn_hc_post_w")[:T].float().numpy()
            want = fp32(o, s, post, c)
            print(f"RES T {T}: this math in fp32 against the golden input {rel(want[1], g.stage(l, 'ffn_in')[:T].float().numpy()).max():.1e}")
            CTL, RES = 0x1000, 0x2000
            defs, size = boundary_map(R, RES, RES + 4 * n * 4096)
            mem = np.zeros((4, 110, size // 4), np.uint32)
            rng = np.random.default_rng(0)
            parts = rng.standard_normal((4, T, 3072)).astype(np.float32) * np.abs(o).mean() / 2
            parts[3] = o - parts[:3].sum(0)
            pt = np.stack([bf16(tiles(p)) for p in parts])
            st4 = [tiles(s[:, i]) for i in range(4)]
            Q = R // 4
            for q in range(4):
                for lr, cores in enumerate(gr):
                    r = q * Q + lr
                    for j, core in enumerate(cores):
                        put = lambda off, a: mem[q, core].view(np.uint8).__setitem__(slice(off, off + a.nbytes), np.ascontiguousarray(a).reshape(-1).view(np.uint8))
                        k = slice(j * n, j * n + n)
                        put(RES, np.stack([st4[i][r, k] for i in range(4)]))
                        put(defs["B_PART"], pt[:, r, k])
                        put(defs["B_PP"] + 4096, planes(post[r * 32 : r * 32 + 32].T))
            st = Stage(m, size)
            st.write(mem)
            ttnn.generic_op([consts, st.l1], boundary_program(st, R, defs, CTL, consts, 0))
            ttnn.synchronize_device(m)
            got = st.read()
            st.free()
            S1, H, P1 = np.zeros((4, R, 96, 1024), np.float32), np.zeros((R, 96, 1024), np.float32), np.zeros((R, 4, 32), np.float32)
            for q in range(4):
                for lr, cores in enumerate(gr):
                    r = q * Q + lr
                    for j, core in enumerate(cores):
                        k, b = slice(j * n, j * n + n), got[q, core]
                        S1[:, r, k] = b[RES // 4 :][: 4 * n * 1024].view(np.float32).reshape(4, n, 1024)
                        H[r, k] = (b[defs["B_OUT"] // 4 :][: n * 512].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n, 1024)
                    w = b[(defs["B_PP"] + 4096) // 4 :][:1024].view(np.float32).reshape(4, 16, 16)
                    for t in range(32):
                        P1[r, :, t] = w[:, t // 8 * 4 + t % 4, t // 4 % 2]
            e = rel(np.stack([untile(x) for x in S1], 1), want[0]), rel(untile(H), want[1]), rel(P1.transpose(0, 2, 1).reshape(T, 4), want[2])
            if len(gr[0]) == 24 and max(x.max() for x in e) > 1e-2:  # members 12.. of the mix reduction are still in the root's slots
                sl = got[0, gr[0][0], (defs["B_S"] + 5 * 4096) // 4 :][: 24 * 512].view(np.float32).reshape(24, 2, 16, 16)
                fn = c[1].reshape(8, 4, 3072)
                for j in (12, 13, 23):
                    v = want[0][:32, :, j * n * 32 : (j + 1) * n * 32]
                    mix = np.einsum("tih,kih->tk", v, fn[:, :, j * n * 32 : (j + 1) * n * 32])
                    mine = np.concatenate([sl[j, 0], sl[j, 1]])
                    print("RES member", j, "token 0 products", np.round(mine[0, :8], 3), "want", np.round(mix[0], 3), "squares", mine[0, 8:10], (v[0] ** 2).sum())
                    a, b = mine[:, :8], mix
                    print("RES   ratio", np.round((a * b).sum(0) / (b * b).sum(0), 3), "error", np.round(np.linalg.norm(a - b) / np.linalg.norm(b), 4), "squares error", np.abs(mine[:, 8] / (v**2).sum((1, 2)) - 1).max())
                j, b = 1, got[0, gr[0][1]]
                k, f32 = slice(j * n * 32, (j + 1) * n * 32), lambda o, m: b[o // 4 :][: m * 1024].view(np.float32).reshape(m, 1024)
                b16 = lambda o, m: (b[o // 4 :][: m * 512].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(m, 1024)
                d = lambda a, r: float(np.linalg.norm(a - r) / np.linalg.norm(r))
                V, F = b16(defs["B_V"], 4 * n), b16(defs["B_F"], 4 * n)
                sv = np.stack([tiles(want[0][:32, i, k])[0] for i in range(4)], 1).reshape(-1, 1024)
                print("RES V per tile", np.round([d(V[t], sv[t]) for t in range(4 * n)], 4))
                cand = np.concatenate([sv, np.zeros((1, 1024))])
                for t in (0, 1, 2):
                    ds = [np.linalg.norm(V[t] - q) / np.linalg.norm(sv[t]) for q in cand]
                    print("RES V tile", t, "is closest to", int(np.argmin(ds)), "distance", round(min(ds), 4), "by face", [int(np.argmin([np.linalg.norm(V[t, 256 * f : 256 * f + 256] - q[256 * f2 : 256 * f2 + 256]) for q in cand for f2 in range(4)])) for f in range(4)],
                          "first values", V[t, :4], "want", sv[t, :4], "bits", hex(int(b[defs["B_V"] // 4 + t * 512])), "ratio", np.round(V[t, :4] / sv[t, :4], 3))
                page = pages[j * n : (j + 1) * n]
                print("RES F equal", (b[defs["B_F"] // 4 :][: 4 * n * 512] == page[:, 8192:].copy().view(np.uint32).reshape(-1)).all(), "norms equal", (b[defs["B_WN"] // 4 :][: 2 * n * 1024] == page[:, :8192].copy().view(np.uint32).reshape(-1)).all())
                m = np.einsum("tih,kih->tk", want[0], fn, optimize=True) / np.sqrt((want[0] ** 2).mean((1, 2))[:, None] + 1e-5)
                w = 1 / (1 + np.exp(-(m * np.repeat(c[3], 4) + c[2]))) * np.repeat([1, 2], 4) + 1e-6
                x = np.einsum("ti,tih->th", w[:, :4], want[0])
                pr = f32(defs["B_PP"], 1).reshape(4, 16, 16)
                P0 = np.stack([pr[:, t // 8 * 4 + t % 4, t // 4 % 2] for t in range(32)])
                print("RES pre", P0[0], w[0, :4], "error", d(P0, w[:32, :4]), "post", d(f32(defs["B_PP"] + 4096, 1).reshape(4, 16, 16)[:, 0, 0], w[0, 4:]))
                xw = np.einsum("ti,tih->th", P0, want[0][:32]) * c[4]
                print("RES x with these weights, per tile", np.round([d(f32(defs["B_X"], n)[t], tiles(xw[:, k])[0, t]) for t in range(n)], 4))
                sc = f32(defs["B_S"] + 2 * 4096, 1).reshape(4, 16, 16)[0, :, :2]
                print("RES scale of tokens 0-3, 4-7, 8-11", sc[0:4, 0], sc[0:4, 1], sc[4:8, 0], "want", 1 / np.sqrt((x[:12] ** 2).mean(-1) + 1e-5))
                pre = got[0, gr[0][1], defs["B_PP"] // 4 :][:1024].view(np.float32).reshape(4, 16, 16)
                print("RES pre of token 0", pre[:, 0, 0], "constants", got[0, gr[0][0], defs["B_K"] // 4 :][:1024].view(np.float32).reshape(4, 16, 16)[0, [0, 4], :9], c[3], c[2])
            used = [i for q in gr for i in q]
            w = got[:, used, (CTL + 0x140) // 4 :][:, :, :4].astype(np.int64)
            t0 = w[:, :, 0].min(1)[:, None]
            f = lambda i: f"{((w[:, :, i] - t0) / 1350).max():.1f}"
            print(f"RES T {T}: {len(used)} cores; relative error per token, mean / max: residual {e[0].mean():.1e} / {e[0].max():.1e}, next input {e[1].mean():.1e} / {e[1].max():.1e}, post weights {e[2].mean():.1e} / {e[2].max():.1e};"
                  f" us: output norm {f(1)}, weights {f(2)}, end {f(3)}; L1 {size // 1024} KB", flush=True)  # fmt: skip
            if not (np.isfinite(e[1]).all() and max(x.max() for x in e) < 1e-2):
                bad.append(T)
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(int(sys.argv[1]), [int(a) for a in sys.argv[2:]] or [128, 512, 2048])
