#!/usr/bin/env python3
"""t773 CPU analysis of the Sol block masks dumped by test_t773_drive.py (no device).

  overlap.py mass <dump dir> [--rm-k]     attention mass per (Q block, K block) from the Q/K dumps -> mass_s*_l*.npy
  overlap.py table <dump dir>...          the overlap table over runs of one length (every run is the fresh one in turn)
  overlap.py same <dump dir> <dump dir>   two runs of one prompt and seed: where their masks first differ

A reused mask R against the fresh mask F of the same call, over the Q blocks that are not dense prefix rows:
  blocks  = |F and R| / |F|                          share of the fresh mask's kept blocks R also keeps
  mass    = sum(M * (F and R)) / sum(M * F)          share of the fresh mask's kept attention mass R keeps
  M[q block, k block] = attention probability of the sampled Q tokens of the block (2 per block) on the K block,
  from softmax(scale * q.k) over all valid tokens (the op's own logits). Mass exists only where Q/K were dumped.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t773run")


def geometry(meta):
    from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sp

    geo = sp.SolGeometry(shards=meta["shards"], rows=meta["rows"], logical_n=meta["logical_n"])
    c = sp.build_constants(geo, band=1, sink_tokens=meta["sink_tokens"], force_first_block=True, scale=meta["scale"])
    S, nb, nbp = geo.shards, geo.nb, geo.nb_pad
    cols = torch.cat([torch.arange(s * nbp, s * nbp + nb) for s in range(S)])
    const = ((c["band"] + c["sink_row"] + c["force_row"]) > 0)[:, 0, :nb][..., cols]  # [S, nb, nb*S] always kept
    valid = c["valid_row"].view(-1)[cols] > 0  # [nb*S]
    prefix_q = (const | ~valid).all(-1)  # [S, nb] dense prefix query rows
    return geo, const.numpy(), valid.numpy(), prefix_q.numpy()


def calls(d: Path, kind: str):
    out = {}
    for f in d.glob(f"{kind}_s*_l*.npy"):
        m = re.fullmatch(rf"{kind}_s(\d+)_l(\d+)\.npy", f.name)
        out[int(m.group(1)), int(m.group(2))] = f
    return out


def load_mask(f: Path, n: int) -> np.ndarray:
    return np.unpackbits(np.load(f), axis=-1, count=n).astype(bool)  # [S, H, nb, nb*S]


def mass(d: Path, rm_k: bool):
    meta = json.loads((d / "meta.json").read_text())
    S, rows, nb, n, scale, block = (meta[k] for k in ("shards", "rows", "nb", "logical_n", "scale", "block"))
    q_rows = torch.from_numpy(np.load(d / "q_rows.npy")).long()
    q_blk = q_rows // block
    tok = torch.arange(n)
    k_blk = (tok // rows) * nb + (tok % rows) // block  # block of each valid token
    cnt = torch.zeros(nb).index_add_(0, q_blk, torch.ones(len(q_rows)))
    for (step, layer), fq in sorted(calls(d, "q").items()):
        fk, fm = d / f"k_s{step}_l{layer}.npy", d / f"mass_s{step}_l{layer}.npy"
        if fm.exists() or not fk.exists():
            continue
        q = torch.from_numpy(np.load(fq)).float()  # [S, H, nq, D]
        k = torch.from_numpy(np.load(fk)).float()  # [S, H, rows, D]
        H = q.shape[1]
        k_all = k.permute(1, 0, 2, 3).reshape(H, S * rows, -1)[:, :n]  # [H, n, D]
        M = torch.zeros(S, H, nb, S * nb)
        for s in range(S):
            p = torch.softmax(scale * torch.einsum("hqd,hnd->hqn", q[s], k_all), dim=-1)  # [H, nq, n]
            pb = torch.zeros(H, len(q_rows), S * nb).index_add_(2, k_blk, p)
            M[s] = torch.zeros(H, nb, S * nb).index_add_(1, q_blk, pb) / cnt[None, :, None]
        tmp = d / f".mass_s{step}_l{layer}.tmp.npy"
        np.save(tmp, M.numpy())
        tmp.rename(fm)
        if rm_k:
            fk.unlink()
        print(f"mass step {step} layer {layer}: row sums {float(M.sum(-1).min()):.4f}..{float(M.sum(-1).max()):.4f}", flush=True)


class Run:
    def __init__(self, d: Path):
        self.d, self.meta = d, json.loads((d / "meta.json").read_text())
        self.masks, self.mass = calls(d, "mask"), calls(d, "mass")
        self.n = self.meta["nb"] * self.meta["shards"]
        self.key = (self.meta["prompt"], self.meta["seed"])
        self._cache = {}

    def mask(self, key):
        if key not in self._cache:
            self._cache[key] = load_mask(self.masks[key], self.n)
        return self._cache[key]

    def forget(self, below_layer):
        for key in [k for k in self._cache if k[1] < below_layer]:
            del self._cache[key]


def same(da, db):
    """Two runs of the same prompt and seed: where do their masks first differ?"""
    a, b = Run(Path(da)), Run(Path(db))
    first = None
    for step in sorted({s for s, _ in a.masks}):
        eq = {}
        for layer in sorted(l for s, l in a.masks if s == step and (s, l) in b.masks):
            eq[layer] = float((a.mask((step, layer)) == b.mask((step, layer))).mean())
            if first is None and eq[layer] < 1.0:
                first = (step, layer)
            a.forget(layer + 1), b.forget(layer + 1)
        if eq:
            ident = [l for l, v in eq.items() if v == 1.0]
            print(f"forward {step + 1}: {len(ident)}/{len(eq)} layers bit-identical; equal bits min {min(eq.values()):.4f} "
                  f"mean {np.mean(list(eq.values())):.4f}; " + " ".join(f"L{l}={v:.4f}" for l, v in sorted(eq.items())[:8]))
    print(f"first differing call (forward, layer), 1-based forward: {None if first is None else (first[0] + 1, first[1])}")


def table(dirs):
    runs = [Run(Path(d)) for d in dirs]
    a = runs[0]
    geo, const, valid, prefix_q = geometry(a.meta)
    qsel = ~prefix_q  # [S, nb]
    steps = sorted({s for r in runs for s, _ in r.masks})
    layers = sorted({l for r in runs for _, l in r.masks})
    acc = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))  # [candidate][layer] -> blocks num/den, mass num/den
    dens = defaultdict(lambda: defaultdict(list))  # [candidate][layer] -> density of R over density of F
    sel = None

    def add(cand, layer, F, R, M):
        Fq, Rq = F[sel], R[sel]
        both = Fq & Rq
        v = acc[cand][layer]
        v[0] += both.sum()
        v[1] += Fq.sum()
        if M is not None:
            Mq = M[sel]
            v[2] += (Mq * both).sum()
            v[3] += (Mq * Fq).sum()
        dens[cand][layer].append(Rq.mean() / Fq.mean())

    info = defaultdict(lambda: defaultdict(list))
    for layer in layers:
        for r in runs:
            r.forget(layer - 1)
        union = {}  # run -> its masks of this layer over forwards 2.., or-ed
        for r in runs:
            ms = [r.mask((st, layer)) for st in steps[1:] if (st, layer) in r.masks]
            if ms:
                union[id(r)] = np.logical_or.reduce(ms)
        for run in runs:
            for step in steps[1:]:
                if (step, layer) not in run.masks:
                    continue
                F = run.mask((step, layer))
                if sel is None:
                    sel = np.broadcast_to(qsel[:, None, :], F.shape[:3]).copy()
                M = np.load(run.mass[step, layer]) if (step, layer) in run.mass else None
                info["density"][layer].append(F[:, :, :, valid].mean())
                if M is not None:
                    info["fresh mask's share of all mass"][layer].append((M[sel] * F[sel]).sum() / M[sel].sum())
                    info["always-kept part's share of all mass"][layer].append(
                        (M * const[:, None])[sel].sum() / M[sel].sum()
                    )
                if (step - 1, layer) in run.masks and step >= 2:
                    add("a: previous step", layer, F, run.mask((step - 1, layer)), M)
                for first in (1, 2):  # mask of forward `first` + 1 kept for every later forward
                    if step > first and (first, layer) in run.masks:
                        add(f"a: frozen from forward {first + 1}", layer, F, run.mask((first, layer)), M)
                for nl, name in ((layer - 1, "c: layer below"), (layer + 1, "c: layer above")):
                    if (step, nl) in run.masks:
                        add(name, layer, F, run.mask((step, nl)), M)
                others = [o for o in runs if o is not run and (step, layer) in o.masks]
                diff = [o for o in others if o.key != run.key]
                for o in others:
                    name = "b: one other prompt or seed" if o.key != run.key else "b0: same prompt and seed, another run"
                    add(name, layer, F, o.mask((step, layer)), M)
                for nfix in range(2, len(diff) + 1):
                    R = np.logical_or.reduce([o.mask((step, layer)) for o in diff[:nfix]])
                    add(f"fixed: union of {nfix} other prompts or seeds, per step", layer, F, R, M)
                if len(diff) >= 2:
                    R = np.logical_or.reduce([union[id(o)] for o in diff])
                    add(f"fixed: union of {len(diff)} other prompts or seeds over all steps", layer, F, R, M)

    out = {"dirs": [str(r.d) for r in runs], "meta": a.meta, "steps": steps, "layers": layers, "rows": {}, "info": {}}
    print(f"runs: {[r.d.name for r in runs]}  frames {a.meta['frames']}  steps (forwards 2..) {steps[1:]}  layers {len(layers)}")
    for name, per in info.items():
        vals = {l: float(np.mean(v)) for l, v in per.items()}
        out["info"][name] = vals
        print(f"{name}: min {min(vals.values()):.3f} mean {np.mean(list(vals.values())):.3f} max {max(vals.values()):.3f}  "
              + " ".join(f"L{l}={v:.3f}" for l, v in sorted(vals.items()) if l in (0, 12, 24, 36, 48)))
    print(f"{'candidate':48s} {'blocks: min/mean over layers':30s} {'mass: min/mean over layers':28s} density x")
    for cand in sorted(acc):
        per = acc[cand]
        blocks = {l: v[0] / v[1] for l, v in per.items()}
        massv = {l: v[2] / v[3] for l, v in per.items() if v[3] > 0}
        dx = {l: float(np.mean(v)) for l, v in dens[cand].items()}
        out["rows"][cand] = {"blocks": blocks, "mass": massv, "density_x": dx}
        ms = f"{min(massv.values()):.3f} / {np.mean(list(massv.values())):.3f} ({len(massv)} layers)" if massv else "-"
        print(f"{cand:48s} {min(blocks.values()):.3f} / {np.mean(list(blocks.values())):.3f} ({len(blocks):2d} layers)"
              f"       {ms:28s} {np.mean(list(dx.values())):.2f}")
        if massv:
            print("    mass per layer: " + " ".join(f"L{l}={v:.3f}" for l, v in sorted(massv.items())))
    return out


if __name__ == "__main__":
    cmd, args = sys.argv[1], [x for x in sys.argv[2:] if not x.startswith("--")]
    if cmd == "mass":
        torch.set_num_threads(16)
        mass(Path(args[0]), "--rm-k" in sys.argv)
    elif cmd == "same":
        same(*args[:2])
    elif cmd == "table":
        res = table(args)
        name = "overlap_" + "_".join(Path(d).name for d in args) + ".json"
        (Path(args[0]).parent / name).write_text(json.dumps(res, indent=1, default=float))
