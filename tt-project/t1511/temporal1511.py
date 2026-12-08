#!/usr/bin/env python3
"""Task 1511, continue step 1: how the output error of the dense streaming softmax changes from one latent
frame to the next, exact rescale against the lazy rescale and its candidate fixes. CPU only, on the dumped
Flash Q/K/V (emul1511.py reads them and holds the bf16 emulation this file builds on).

Two measures, both against the float64 softmax:
  A. frame pairs: the token at the same picture position in the next latent frame is `tokens_per_frame` rows
     later in the sequence (video part: frame-major, row-major inside a frame). E = out - float64;
     dE = E(next frame) - E(this frame). A kernel whose error is a steady function of the token's own data
     has a small dE where the picture stands still; one whose error depends on something else does not.
  B. chunk grid: the same Q rows run twice, the second time with the Q chunk grid moved by
     (-tokens_per_frame) mod q_chunk rows, which is where the grid falls on the next frame's tokens. Any
     kernel that treats each row by itself returns the same bits; the Q-chunk-wide accept of the lazy path
     does not. This is the part of dE a perfectly still picture would keep.

Variants: exact; lazy as built (bf16 accumulators, Q-chunk-wide accept); lazy with Float32 accumulators;
lazy with a per-row accept; lazy with the reference max rounded up to a whole octave of the fast exp;
and, as a diagnostic, exact and lazy with the exact exp (math) instead of the fast exp.
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emul1511 as E  # noqa: E402

TOKENS_PER_FRAME = 1008  # 768x1344: 48x84 latent, patches of 2x2 -> 24 x 42 rows a latent frame

# name: (lazy, accumulators, octave-rounded max, accept, exp override)
VARIANTS = {
    "exact": (False, "bf16", False, "chunk", None),
    "lazy as built": (True, "bf16", False, "chunk", None),
    "lazy f32 acc": (True, "f32", False, "chunk", None),
    "lazy f32 slots, bf16 reads": (True, "f32r", False, "chunk", None),
    "lazy, in-place add truncates": (True, "trunc", False, "chunk", None),
    "lazy row accept": (True, "bf16", False, "row", None),
    "lazy octave max": (True, "bf16", True, "chunk", None),
    "lazy octave + f32": (True, "f32", True, "chunk", None),
    "exact octave max": (False, "bf16", True, "chunk", None),
    "exact, math exp": (False, "bf16", False, "chunk", "math"),
    "lazy, math exp": (True, "bf16", False, "chunk", "math"),
}
GRID_DEPENDENT = [
    "lazy as built",
    "lazy f32 acc",
    "lazy f32 slots, bf16 reads",
    "lazy, in-place add truncates",
    "lazy octave max",
    "lazy octave + f32",
    "lazy, math exp",
]


class EmuV(E.Emu):
    """emul1511.Emu with the candidate fixes of the lazy path as options."""

    def __init__(self, cfg, lazy, acc="bf16", octave=False, accept="chunk", exp=None):
        cfg = dict(cfg, exp=exp) if exp else cfg
        super().__init__(cfg, lazy)
        self.acc, self.octave, self.accept = acc, octave, accept
        self.n_steps = 0
        self.n_redo = 0
        self.rows_stale = 0.0

    def step(self, s, rowmax, vc, step_idx, ring_iter):
        R, c = self.R, self.cfg
        A = (lambda x: x) if self.acc == "f32" else R  # Float32 slots keep the sum, bf16 slots round it
        if self.octave:
            rowmax = R(torch.ceil(rowmax * c["oct"]) / c["oct"])
        first = self.m is None
        if first:
            m_use = rowmax
        else:
            m_new = torch.maximum(self.m, rowmax)
            if self.lazy:
                over = R(m_new - self.m) > c["thr"]  # [H, nq, R, 1]
                redo = over.amax(dim=(-2, -1))  # [H, nq]
                self.n_steps += redo.numel()
                self.n_redo += int(redo.sum())
                m_use = torch.where(over if self.accept == "row" else redo[..., None, None], m_new, self.m)
            else:
                m_use = m_new
        p = R(self.exp_p(R(s - m_use)))
        sum_cur = self.sum_tile(p)
        out_cur = self.matmul(p, vc)
        if first:
            self.out, self.sum = out_cur, sum_cur
        else:
            alpha = R(torch.exp(R(self.m - m_use) * c["scale_alpha"]))
            if self.acc == "f32r":
                # what Float32 slots give with a 16-bit DEST: an accepted step adds the new block onto the slot
                # in the packer; a redone step reads the slot through the unpacker and writes a bf16 value back
                kept = ~redo[..., None, None]
                self.out = torch.where(kept, self.out + out_cur, R(out_cur + R(alpha * R(self.out))))
                self.sum = torch.where(kept, self.sum + sum_cur, R(sum_cur + R(alpha * R(self.sum))))
            elif self.acc == "trunc":
                # as built, if the packer's add onto the bf16 slot cut the low bits instead of rounding them
                kept = ~redo[..., None, None]
                self.out = torch.where(kept, E.bf16_trunc(self.out + out_cur), R(out_cur + R(alpha * self.out)))
                self.sum = R(sum_cur + R(alpha * self.sum))
            else:
                self.out = A(out_cur + A(alpha * self.out))
                self.sum = A(sum_cur + A(alpha * self.sum))
        self.m = m_use
        self.true_max = rowmax if first else torch.maximum(self.true_max, rowmax)

    def result(self):
        R = self.R
        if self.acc == "f32r":
            total = R(R(self.sum).sum(-1, keepdim=True))
            return R(R(self.out) * R(1.0 / total))
        A = (lambda x: x) if self.acc == "f32" else R
        total = A(self.sum.sum(-1, keepdim=True))
        return R(self.out * A(1.0 / total))


def run_grid(q_rows, k_all, v_all, steps, cfg, names, Rq, tag):
    """q_rows [H, n * Rq, D] -> {variant: out [H, n * Rq, D]}, and what each lazy variant redid."""
    H, n, D = q_rows.shape
    q = q_rows.reshape(H, n // Rq, Rq, D).contiguous()
    emus = {name: EmuV(cfg, *VARIANTS[name][:4], exp=VARIANTS[name][4]) for name in names}
    t0 = time.time()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    R = E.bf16_nearest if cfg["round"] == "nearest" else E.bf16_trunc
    for i, (it, dev, a, nk) in enumerate(steps):
        kt = k_all[:, dev, a : a + nk].unsqueeze(1).transpose(-1, -2)
        vc = v_all[:, dev, a : a + nk].unsqueeze(1)
        s = None
        for t in range(0, D, E.TILE):
            part = q[..., t : t + E.TILE] @ kt[..., t : t + E.TILE, :]
            s = R(part) if s is None else R(s + part)
        rowmax = s.amax(-1, keepdim=True)
        for e in emus.values():
            e.step(s, rowmax, vc, i, it)
        if (i + 1) % 40 == 0:
            print(f"    {tag}: K step {i + 1}/{len(steps)}, {time.time() - t0:.0f} s", flush=True)
    torch.set_num_threads(threads)
    outs = {name: e.result().reshape(H, n, -1) for name, e in emus.items()}
    info = {}
    for name, e in emus.items():
        if e.lazy:
            # how far below the row's true max the reference in use ended, in octaves of the exp
            stale = (e.true_max - e.m).clamp(min=0) * cfg["oct"]
            info[name] = {
                "redo": e.n_redo,
                "steps": e.n_steps,
                "stale_octaves_mean": float(stale.mean()),
                "stale_octaves_max": float(stale.max()),
            }
    return outs, info


def rms(x):
    return float(x.double().pow(2).mean().sqrt())


def measure(folder, args):
    meta = E.read_meta(folder)
    ring, rows, ln, scale = meta["ring"], meta["rows"], meta["logical_n"], meta["scale"]
    Rq = meta["q_chunk"]
    thr_raw = E.f32(E.f32(args.thr_octaves * E.LN2) / scale)
    cfg = {
        "scale": scale,
        "scale_alpha": E.f32_upper16(scale),
        "fast_a_scaled": E.f32(E.f32(E.FAST_A) * scale),
        "thr": E.f32_upper16(thr_raw),
        "thr28": 28.0 * E.LN2 / scale,
        "exp": args.exp,
        "round": "nearest",
        "mm_acc": "tile",
        "oct": scale / E.LN2,  # octaves of the exp per unit of the raw score
    }
    video_start = ln - ((ln - args.front) // TOKENS_PER_FRAME) * TOKENS_PER_FRAME if args.front else None
    k_all = torch.stack([E.load(folder, f) for f in meta["files"]["k"]], dim=1)
    v_all = torch.stack([E.load(folder, f) for f in meta["files"]["v"]], dim=1)
    H = k_all.shape[0]
    k_valid = k_all.reshape(H, ring * rows, -1)[:, :ln]
    v_valid = v_all.reshape(H, ring * rows, -1)[:, :ln]
    shift = (-TOKENS_PER_FRAME) % Rq
    res = {"folder": os.path.basename(folder), "devices": {}}
    for dev in args.devices:
        n_q_chunks = rows // Rq
        c0 = min(args.chunk0, n_q_chunks - args.nchunks - 1)
        r0, n = c0 * Rq, args.nchunks * Rq
        q_dev = E.load(folder, meta["files"]["q"][dev])
        steps = E.k_steps(E.ring_order(dev, ring, meta["topology"]), rows, meta["k_chunk"], ln)
        g0 = dev * rows + r0
        assert g0 + n + Rq <= ln, "the Q range must hold no pad row"
        t0 = time.time()
        outs, info = run_grid(q_dev[:, r0 : r0 + n], k_all, v_all, steps, cfg, list(VARIANTS), Rq, f"dev {dev} grid A")
        outs_b, _ = run_grid(
            q_dev[:, r0 + shift : r0 + shift + n], k_all, v_all, steps, cfg, GRID_DEPENDENT, Rq, f"dev {dev} grid B"
        )
        t1 = time.time()
        ref = E.reference_f64(q_dev[:, r0 : r0 + n + Rq].reshape(H, -1, Rq, q_dev.shape[-1]), k_valid, v_valid, scale)
        ref = ref.reshape(H, n + Rq, -1)
        ref_a = ref[:, :n]
        print(
            f"  device {dev}: rows {r0}..{r0 + n}, emulation {t1 - t0:.0f} s, float64 {time.time() - t1:.0f} s",
            flush=True,
        )

        # A: frame pairs inside grid A
        npair = n - TOKENS_PER_FRAME
        d_ref = ref_a[:, TOKENS_PER_FRAME:] - ref_a[:, :npair]  # [H, npair, D]
        ref_rms = rms(ref_a)
        # still pairs: the quarter whose float64 output moves least from this frame to the next
        move = d_ref.pow(2).mean(-1).sqrt() / ref_a[:, :npair].pow(2).mean(-1).sqrt().clamp(min=1e-12)
        still = move <= move.flatten().quantile(0.25)
        rows_out = {}
        for name, o in outs.items():
            err = o.double() - ref_a
            d_err = err[:, TOKENS_PER_FRAME:] - err[:, :npair]
            e_rms = rms(err)
            gain = float((o.double() * ref_a).sum() / ref_a.pow(2).sum())  # least-squares gain of out on float64
            r = {
                "gain": gain,
                "err_rel": e_rms / ref_rms,
                "derr_rel": rms(d_err) / ref_rms,
                "derr_over_uncorrelated": rms(d_err) / (2**0.5 * e_rms),
                "derr_still_rel": rms(d_err[still]) / ref_rms,
                "err_still_rel": rms(err[:, :npair][still]) / ref_rms,
            }
            if name in outs_b:
                # B: the same rows under the moved grid; grid B row i is grid A row i + shift
                a_common = o[:, shift:]
                b_common = outs_b[name][:, : n - shift]
                r["grid_rel"] = rms(a_common.double() - b_common.double()) / ref_rms
            rows_out[name] = r
        res["devices"][str(dev)] = {
            "rows": [r0, r0 + n],
            "global_rows": [g0, g0 + n],
            "pairs": int(npair) * H,
            "still_pairs": int(still.sum()),
            "ref_move_rel_median": float(move.median()),
            "ref_move_rel_still_max": float(move.flatten().quantile(0.25)),
            "variants": rows_out,
            "lazy_info": info,
        }
    return res


def table(results):
    lines = []
    for res in results:
        for dev, d in res["devices"].items():
            lines.append(
                f"\n### {res['folder']}, device {dev}, global rows {d['global_rows'][0]}..{d['global_rows'][1]} "
                f"({d['pairs']} frame pairs x dims, {d['still_pairs']} still; float64 output moves "
                f"{100 * d['ref_move_rel_median']:.1f} % between frames at the median, "
                f"under {100 * d['ref_move_rel_still_max']:.1f} % for the still quarter)\n"
            )
            lines.append(
                "| variant | gain | error | frame-to-frame change of the error | same, still quarter | "
                "change / uncorrelated | moved chunk grid | x exact (all) | x exact (still) |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|")
            ex = d["variants"]["exact"]
            for name, r in d["variants"].items():
                grid = f"{100 * r['grid_rel']:.3f} %" if "grid_rel" in r else "0 (row by row)"
                lines.append(
                    f"| {name} | {r['gain']:.4f} | {100 * r['err_rel']:.2f} % | {100 * r['derr_rel']:.2f} % | "
                    f"{100 * r['derr_still_rel']:.2f} % | {r['derr_over_uncorrelated']:.2f} | {grid} | "
                    f"{r['derr_rel'] / ex['derr_rel']:.2f} | {r['derr_still_rel'] / ex['derr_still_rel']:.2f} |"
                )
            for name, i in d["lazy_info"].items():
                lines.append(
                    f"- {name}: redo {i['redo']}/{i['steps']} steps; reference max below the row's true max at the "
                    f"end: mean {i['stale_octaves_mean']:.2f}, max {i['stale_octaves_max']:.1f} octaves"
                )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump_dir")
    ap.add_argument("--folders", type=lambda s: s.split(","), default=None)
    ap.add_argument("--devices", type=lambda s: [int(x) for x in s.split(",")], default=[3])
    ap.add_argument("--chunk0", type=int, default=8, help="first Q chunk of the contiguous range")
    ap.add_argument("--nchunks", type=int, default=16, help="Q chunks in the range (16 = 4 latent frames)")
    ap.add_argument("--exp", choices=["math", "fast"], default="fast")
    ap.add_argument("--thr-octaves", dest="thr_octaves", type=float, default=16.0)
    ap.add_argument("--front", type=int, default=0, help="unused: the video part is taken from the device choice")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    folders = args.folders or sorted(
        f for f in os.listdir(args.dump_dir) if os.path.isdir(os.path.join(args.dump_dir, f))
    )
    results = []
    for f in folders:
        print(f"{f}:", flush=True)
        results.append(measure(os.path.join(args.dump_dir, f), args))
        with open(args.out + ".json", "w") as fh:
            json.dump({"args": vars(args), "results": results}, fh, indent=1)
        with open(args.out + ".md", "w") as fh:
            fh.write(
                "# t1511: frame-to-frame change of the dense SDPA output error (CPU emulation, bf16, fast exp)\n\n"
                f"dump: {args.dump_dir}; devices {args.devices}, Q chunks {args.chunk0}..{args.chunk0 + args.nchunks}; "
                f"all values relative to the rms of the float64 output.\n" + table(results) + "\n"
            )
    print(table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
