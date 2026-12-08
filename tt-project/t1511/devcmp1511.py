# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1511: the device replay of a dumped Flash dense call (test_replay_flash1511.py: lazy off and on) read on CPU.
Part 1, whole sequence, no emulation: lazy minus exact per ring device and Q chunk, and how that difference changes
from one latent frame to the next (same picture position, 1008 tokens on). Part 2, one device and a few Q chunks:
device exact and device lazy beside the emulation's exact and lazy and float64.
  devcmp1511.py <dump folder> --replay <out dir> [--device 3] [--chunk0 8] [--nchunks 8] --out <prefix>"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emul1511 as E  # noqa: E402
import temporal1511 as T  # noqa: E402

FRAME = T.TOKENS_PER_FRAME
VIDEO_START = {77690: 5114, 113366: 5510}


def rms(x):
    return float(x.double().pow(2).mean().sqrt())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--device", type=int, default=3)
    ap.add_argument("--chunk0", type=int, default=8)
    ap.add_argument("--nchunks", type=int, default=8)
    ap.add_argument("--no-emul", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    m = E.read_meta(a.folder)
    ring, rows, ln, scale, Rq = m["ring"], m["rows"], m["logical_n"], m["scale"], m["q_chunk"]
    tag = "-".join(a.folder.rstrip("/").split("/")[-2:])
    dev = {n: torch.load(os.path.join(a.replay, f"{tag}-{n}.pt"), weights_only=True).float() for n in ("exact", "lazy")}
    model = torch.cat([E.load(a.folder, f) for f in m["files"]["out"]], dim=1)
    H = model.shape[0]
    res = {"folder": tag, "logical_n": ln}
    L = []

    # part 1: the whole sequence
    ex, lz, mo = dev["exact"][:, :ln], dev["lazy"][:, :ln], model[:, :ln]
    res["replay exact against model call"] = {
        "differ": float((ex != mo).double().mean()),
        "rel": rms(ex - mo) / rms(mo),
    }
    d = (lz - ex).double()
    res["lazy minus exact, rel rms"] = rms(d) / rms(ex)
    per = []
    for j in range(ring):
        for c in range(rows // Rq):
            lo, hi = j * rows + c * Rq, min(j * rows + (c + 1) * Rq, ln)
            if hi > lo:
                per.append((rms(d[:, lo:hi]) / max(rms(ex[:, lo:hi]), 1e-12), j, c))
    vals = torch.tensor([p[0] for p in per])
    res["per Q chunk rel rms of lazy minus exact"] = {
        "median": float(vals.median()),
        "p90": float(vals.quantile(0.9)),
        "max": float(vals.max()),
        "top": [(round(v, 5), j, c) for v, j, c in sorted(per, reverse=True)[:8]],
        "per device median": [float(torch.tensor([p[0] for p in per if p[1] == j]).median()) for j in range(ring)],
    }
    vs = VIDEO_START.get(ln)
    if vs is not None:
        dv = d[:, vs:ln]
        dd = dv[:, FRAME:] - dv[:, :-FRAME]
        xv = ex[:, vs:ln].double()
        dx = xv[:, FRAME:] - xv[:, :-FRAME]
        move = dx.pow(2).mean(-1).sqrt() / xv[:, :-FRAME].pow(2).mean(-1).sqrt().clamp(min=1e-12)
        still = move <= move.flatten().quantile(0.25)
        res["video rows, lazy minus exact"] = {
            "rel rms": rms(dv) / rms(xv),
            "frame-to-frame change over uncorrelated": rms(dd) / (2**0.5 * rms(dv)),
            "frame-to-frame change rel": rms(dd) / rms(xv),
            "still quarter, change rel": rms(dd[still]) / rms(xv),
            "exact's own frame-to-frame move rel (median)": float(move.median()),
            "gain of lazy on exact": float((lz[:, vs:ln].double() * xv).sum() / xv.pow(2).sum()),
        }
        # the gain per latent frame: a pulse shows as a gain that moves from frame to frame
        nf = (ln - vs) // FRAME
        g = [
            float((lz[:, vs + f * FRAME : vs + (f + 1) * FRAME].double() * xv[:, f * FRAME : (f + 1) * FRAME]).sum())
            / float(xv[:, f * FRAME : (f + 1) * FRAME].pow(2).sum())
            for f in range(nf)
        ]
        gt = torch.tensor(g)
        res["gain of lazy on exact per latent frame"] = {
            "min": float(gt.min()),
            "max": float(gt.max()),
            "std": float(gt.std()),
            "values": [round(x, 5) for x in g],
        }
    for k, v in res.items():
        L.append(f"- {k}: {json.dumps(v)}")
    print("\n".join(L), flush=True)

    # part 2: one device, a few Q chunks, beside the emulation and float64
    if not a.no_emul:
        cfg = {
            "scale": scale,
            "scale_alpha": E.f32_upper16(scale),
            "fast_a_scaled": E.f32(E.f32(E.FAST_A) * scale),
            "thr": E.f32_upper16(E.f32(E.f32(16.0 * E.LN2) / scale)),
            "thr28": 28.0 * E.LN2 / scale,
            "exp": "fast",
            "round": "nearest",
            "mm_acc": "tile",
            "oct": scale / E.LN2,
        }
        k_all = torch.stack([E.load(a.folder, f) for f in m["files"]["k"]], dim=1)
        v_all = torch.stack([E.load(a.folder, f) for f in m["files"]["v"]], dim=1)
        k_valid = k_all.reshape(H, ring * rows, -1)[:, :ln]
        v_valid = v_all.reshape(H, ring * rows, -1)[:, :ln]
        j = a.device
        r0, n = a.chunk0 * Rq, a.nchunks * Rq
        g0 = j * rows + r0
        q_dev = E.load(a.folder, m["files"]["q"][j])[:, r0 : r0 + n]
        steps = E.k_steps(E.ring_order(j, ring, m["topology"]), rows, m["k_chunk"], ln)
        outs, info = T.run_grid(q_dev, k_all, v_all, steps, cfg, ["exact", "lazy as built"], Rq, f"dev {j}")
        ref = E.reference_f64(q_dev.reshape(H, -1, Rq, q_dev.shape[-1]), k_valid, v_valid, scale).reshape(H, n, -1)
        arms = {
            "emulated exact": outs["exact"],
            "emulated lazy": outs["lazy as built"],
            "device exact": dev["exact"][:, g0 : g0 + n],
            "device lazy": dev["lazy"][:, g0 : g0 + n],
        }
        ref_rms = rms(ref)
        npair = n - FRAME
        part2 = {"device": j, "rows": [r0, r0 + n], "lazy_info": info, "arms": {}, "cross": {}}
        for name, o in arms.items():
            err = o.double() - ref
            r = {"gain": float((o.double() * ref).sum() / ref.pow(2).sum()), "err_rel": rms(err) / ref_rms}
            if npair > 0:
                de = err[:, FRAME:] - err[:, :npair]
                r["derr_rel"] = rms(de) / ref_rms
                r["derr_over_uncorrelated"] = rms(de) / (2**0.5 * rms(err))
            r["err_rel per Q chunk"] = [
                round(rms(err[:, c * Rq : (c + 1) * Rq]) / rms(ref[:, c * Rq : (c + 1) * Rq]), 5)
                for c in range(a.nchunks)
            ]
            r["gain per Q chunk"] = [
                round(
                    float(
                        (o[:, c * Rq : (c + 1) * Rq].double() * ref[:, c * Rq : (c + 1) * Rq]).sum()
                        / ref[:, c * Rq : (c + 1) * Rq].pow(2).sum()
                    ),
                    5,
                )
                for c in range(a.nchunks)
            ]
            part2["arms"][name] = r
        for x, y in (
            ("device exact", "emulated exact"),
            ("device lazy", "emulated lazy"),
            ("device lazy", "device exact"),
            ("emulated lazy", "emulated exact"),
        ):
            part2["cross"][f"{x} minus {y}, rel rms"] = rms(arms[x] - arms[y]) / ref_rms
        res["part2"] = part2
        for name, r in part2["arms"].items():
            L.append(f"- {name}: {json.dumps(r)}")
        for k, v in part2["cross"].items():
            L.append(f"- {k}: {v:.5f}")
        L.append(f"- lazy_info: {json.dumps(info)[:600]}")
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=1)
    with open(a.out + ".md", "w") as f:
        f.write(f"# t1511 device replay read on CPU: {tag}\n\n" + "\n".join(L) + "\n")
    print("\n".join(L[-8:]), flush=True)


if __name__ == "__main__":
    main()
