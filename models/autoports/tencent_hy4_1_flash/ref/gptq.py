# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Error-compensated bfp4 rounding (GPTQ) of the routed experts. Same format, same size, no cost at run time.

  python calib_texts.py                 calibration text
  python gptq.py calib [--threads 6]    fp32 reference over it; keeps each layer's expert inputs, routing and weights
  python gptq.py gate 2 5 11            relative error of moe_sum on the golden stages, plain bfp4 against GPTQ
  python gptq.py table                  the image's decoding table against gptq.cpp, on random codes
  python gptq.py tune 5 20 35 --step 32  options (HY_OPT='{"n0": 500}' for `run`), judged on calibration sequences left out of the fit
  python gptq.py run [layers]           writes <work>/gptq/<recipe>/layer_LL.codes (about 2 GB each)

Per expert e, with the tokens t routed to it and their routing weights w_t (tokens outside the assistant's turns count `other`):
  gate_up_proj  H = (1 - m) H_layer + m H_e, second moment of the latent input (H_layer: all tokens, H_e: w_t x_t)
  down_proj     H = s H_e + (1 - s) diag(H_e), second moment of w_t * (gated hidden values)
The inputs are swept by descending diagonal; every block of 16 outputs takes the largest exponent or one less, whichever
rounds it better, and its error is pushed to the inputs that follow through the inverse Hessian (gptq.cpp).
Codes: [512, inputs, outputs / 16, 9] uint8 for gate_up, then for down: exponent byte, then 16 nibbles (sign, magnitude).
"""
import argparse
import ctypes
import sys
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

import hy_ref

WORK = "/home/ttuser/bringup-hy41-opus56/work"
CALIB, OUT = os.environ.get("HY_CALIB", f"{WORK}/calib"), f"{WORK}/gptq"
RECIPE = os.environ.get("HY_RECIPE", "gptq1")  # the codes' directory under <work>/gptq; HY_CALIB says what they were fitted on
NE, INT = 512, 1536
GU, DN = (NE, INT, 2 * INT // 16, 9), (NE, INT, INT // 16, 9)
OPT = dict(mix=0.5, gu_damp=0.03, own=0.7, dn_damp=0.03, other=0.3, n0=0, cap=0, cap_from=0) | json.loads(os.environ.get("HY_OPT", "{}"))
THREADS = 6
_lib = None


def lib():
    global _lib
    if _lib is None:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gptq.cpp")
        so = f"{WORK}/build/gptq_{hashlib.sha256(open(src, 'rb').read()).hexdigest()[:12]}.so"
        if not os.path.exists(so):
            os.makedirs(os.path.dirname(so), exist_ok=True)
            tmp = f"{so}.{os.getpid()}"
            subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", src, "-o", tmp], check=True)
            os.replace(tmp, so)
        _lib = ctypes.CDLL(so)
        P, I = ctypes.c_void_p, ctypes.c_int64
        _lib.gptq_sweep.argtypes = [P, I, I, P, P, ctypes.c_int, P, ctypes.c_int]
        _lib.gptq_decode.argtypes = [P, I, I, P, ctypes.c_int]
    return _lib


def ptr(t):
    return t.numpy().ctypes.data


def factor(H, damp):
    """Sweep order and the matrix nt of gptq_sweep. H = T T' with T upper triangular (Cholesky from the far end), then
    H^-1 = U' U with U = T^-1, and an error at input b changes input a > b by U[b, a] / U[b, b]."""
    n = len(H)
    order = H.diagonal().argsort(descending=True)
    h = H[order][:, order].clone()
    h.diagonal().add_(damp * h.diagonal().mean())
    T = torch.linalg.cholesky(h.flip(0, 1)).flip(0, 1)
    U = torch.linalg.solve_triangular(T, torch.eye(n), upper=True)
    return order.int(), (U / U.diagonal()[:, None]).T.contiguous()


def sweep(w, H=None, damp=0.03, modes=2):
    """w bf16 [out, in] -> codes [in, out / 16, 9]. H None: plain rounding."""
    rows, n = w.shape
    assert w.dtype == torch.bfloat16 and w.is_contiguous() and rows % 128 == 0
    order, nt = (torch.arange(n, dtype=torch.int32), None) if H is None else factor(H, damp)
    c = torch.empty(n, rows // 16, 9, dtype=torch.uint8)
    lib().gptq_sweep(ptr(w.view(torch.int16)), rows, n, ptr(order), None if nt is None else ptr(nt), modes, ptr(c), THREADS)
    return c


def decode(c):
    """codes [in, out / 16, 9] -> bf16 [out, in]"""
    n, b, _ = c.shape
    q = torch.empty(b * 16, n, dtype=torch.int16)
    lib().gptq_decode(ptr(c), b * 16, n, ptr(q), THREADS)
    return q.view(torch.bfloat16)


def hidden(gu, x, clamp=10.0):
    g, u = F.linear(x, gu.float()).chunk(2, -1)
    return F.silu(g.clamp(max=clamp)) * u.clamp(-clamp, clamp)


def by_expert(ids):
    flat, order = ids.flatten().sort(stable=True)
    return order.split(torch.bincount(flat, minlength=NE).tolist())


class Layer:
    """Weights and calibration of one layer; codes(e) -> the two code arrays of an expert."""

    def __init__(self, ck, l, x, ids, w, model, opt=OPT):
        p = f"model.layers.{l}.mlp.experts."
        self.gu, self.dn = ck.raw(p + "gate_up_proj"), ck.raw(p + "down_proj")
        self.x, self.o = x, opt
        v = torch.where(model, 1.0, opt["other"])[:, None]
        self.w = (w * v.sqrt()).flatten()
        self.at = by_expert(ids)
        if opt["cap"] and l >= opt["cap_from"]:  # of an expert's tokens only those with the largest routing weights: they carry most of its error energy
            self.at = [s if len(s) <= opt["cap"] else s[self.w[s].topk(opt["cap"])[1]] for s in self.at]
        self.H = (x * v).T @ x / v.sum()

    def codes(self, e):
        o, slot = self.o, self.at[e]
        if len(slot) == 0:  # never routed to in the calibration: the layer's input statistics, plain down
            return sweep(self.gu[e], self.H, o["gu_damp"]), sweep(self.dn[e])
        w = self.w[slot][:, None]
        trust = len(slot) / (len(slot) + o["n0"])  # an expert with few tokens leans on what all experts share
        x = self.x[slot // 16]
        xw = x * w
        He = xw.T @ xw
        He *= self.H.diagonal().mean() / He.diagonal().mean()
        cg = sweep(self.gu[e], (1 - o["mix"] * trust) * self.H + o["mix"] * trust * He, o["gu_damp"])
        a = hidden(self.gu[e], x) * w
        Ha = a.T @ a / len(a)
        d = Ha.diagonal().clone()
        Ha *= o["own"] * trust
        Ha.diagonal().copy_(d)
        return cg, sweep(self.dn[e], Ha, o["dn_damp"])


def sequences(d=None, l=0):
    """The set's sequences; one with a `last_layer` is not carried beyond that layer (`calib` drops it, so later layers have fewer tokens)."""
    return [s for s in json.load(open(f"{d or CALIB}/sources.json"))["sequences"] if s.get("last_layer", 99) >= l]


def calib_all(l, d=None):
    """moe_in, top_ids, top_w, roles of a layer, and the sequence number of each token"""
    d, src = d or CALIB, sequences(d, l)
    with safe_open(f"{d}/layer_{l:02d}.safetensors", "pt") as f:
        x = [f.get_tensor(n) for n in ("moe_in", "top_ids", "top_w")]
    roles = torch.cat([torch.from_numpy(np.load(f"{d}/{s['seq']:02d}/roles.npy")) for s in src])
    return *x, roles, torch.cat([torch.full((s["T"],), s["seq"]) for s in src])


def calib_data(l, dirs=None):
    """The calibration's tokens (never a held-out sequence) of one or more sets: moe_in, top_ids, top_w, roles"""
    out = []
    for d in dirs or [CALIB]:
        *x, seq = calib_all(l, d)
        keep = ~torch.isin(seq, torch.tensor([s["seq"] for s in sequences(d) if s.get("held_out")], dtype=torch.long))
        out.append([v[keep] for v in x])
    return [torch.cat(v) for v in zip(*out)]


def calib(layers=None, every=2):
    """Resumes from <calib>/state.safetensors."""
    t0 = time.time()
    state, start = f"{CALIB}/state.safetensors", 0
    if os.path.exists(state):
        with safe_open(state, "pt") as f:
            start = int(f.get_tensor("next"))
    src = sequences(l=start)
    seqs = [hy_ref.Seq(np.load(f"{CALIB}/{s['seq']:02d}/tokens.npy")) for s in src]
    for q, s in zip(seqs, src):
        q.no, q.last = s["seq"], s.get("last_layer", 99)
    ref = hy_ref.HyRef(log=lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
    inner = ref.moe

    def moe(l, h, cap):
        got = {}
        out = inner(l, h, lambda n, t: got.__setitem__(n, t) if n in ("moe_in", "top_ids", "top_w") else None)
        f = f"{CALIB}/layer_{l:02d}.safetensors"
        save_file({"moe_in": got["moe_in"], "top_ids": got["top_ids"].short(), "top_w": got["top_w"]}, f + ".tmp")
        os.replace(f + ".tmp", f)
        return out

    ref.moe = moe
    if start:
        with safe_open(state, "pt") as f:
            for s in seqs:
                s.x = f.get_tensor(f"x{s.no}")
                assert s.x.shape[0] == s.T, "the state belongs to another set"
        print("resume at layer", start, "with", len(seqs), "sequences,", sum(s.T for s in seqs), "tokens", flush=True)

    def done(l, ss):
        ss[:] = [s for s in ss if s.last > l]
        if (l + 1) % every == 0:
            save_file({f"x{s.no}": s.x for s in ss} | {"next": torch.tensor(l + 1)}, state + ".tmp")
            os.replace(state + ".tmp", state)

    fin = ref.run(seqs, layers, on_layer_done=done, start=start)
    if layers:
        return
    nll = []
    for s, h in zip(seqs, fin):
        nll.append(float(-ref.logits(h[:-1]).log_softmax(-1).gather(1, s.ids[1:, None]).mean()))
    print("tokens", sum(s.T for s in seqs), round(time.time() - t0), "s; nll per sequence", [round(x, 2) for x in nll], flush=True)


def apply(gu, dn, x, ids, w):
    """The routed sum with weights gu(e), dn(e)."""
    acc = torch.zeros_like(x)
    for e, slot in enumerate(by_expert(ids)):
        if len(slot):
            t = slot // 16
            acc.index_add_(0, t, F.linear(hidden(gu(e), x[t]), dn(e).float()) * w.flatten()[slot][:, None])
    return acc


def gate(layers):
    """moe_sum on golden stages (text the calibration has not seen), inputs and routing from the goldens."""
    from goldens import TEXTS, Golden

    ck = hy_ref.Checkpoint()
    for l in layers:
        g = [Golden(t) for t in TEXTS]
        x, ids, w, ref = (torch.cat([y.stage(l, n) for y in g]) for n in ("moe_in", "top_ids", "top_w", "moe_sum"))
        lens = [len(y.tokens) for y in g]
        model = torch.cat([torch.from_numpy(y.model_mask) for y in g])

        def show(tag, out):
            e = [((a - b).norm() / b.norm()).item() for a, b in zip(out.split(lens), ref.split(lens))]
            m = ((out - ref)[model].norm() / ref[model].norm()).item()
            print(f"layer {l} {tag:60s} " + " ".join(f"{t} {v:.4f}" for t, v in zip(TEXTS, e)) + f" | assistant tokens {m:.4f}", flush=True)

        cx, ci, cw, cr = calib_data(l)
        L = Layer(ck, l, cx, ci.long(), cw, cr == 2)
        show("plain", apply(lambda e: decode(sweep(L.gu[e], modes=1)), lambda e: decode(sweep(L.dn[e], modes=1)), x, ids, w))
        t0, q = time.time(), {}

        def both(e, i):
            if i == 0:
                q[e] = L.codes(e)
            return decode(q.pop(e)[1] if i else q[e][0])

        show(json.dumps(OPT).replace('"', ""), apply(lambda e: both(e, 0), lambda e: both(e, 1), x, ids, w))
        print(f"   {time.time() - t0:.0f} s", flush=True)
        ck.unmap()


def bound(layers, sets, step):
    """Error energy of every step-th expert's output on the held-out sequences of the first set, the model's own tokens, over that of plain
    bfp4: about the factor on the experts' part of the KL. One line per choice of calibration sets."""
    ck = hy_ref.Checkpoint()
    for l in layers:
        x, ids, w, roles, seq = calib_all(l, sets[0])
        held = [s for s in sequences(sets[0]) if s.get("held_out")]
        test = torch.isin(seq, torch.tensor([s["seq"] for s in held])) & (roles == 2)
        x, ids, w, seq = x[test], ids[test].long(), w[test], seq[test]
        at, t0 = by_expert(ids), time.time()
        choices = {"+".join(os.path.basename(d) for d in c): c for c in [[d] for d in sets] + ([sets] if len(sets) > 1 else [])}
        L = {}
        for k, c in choices.items():
            cx, ci, cw, cr = calib_data(l, c)
            L[k] = Layer(ck, l, cx, ci.long(), cw, cr == 2)
        err = {k: torch.zeros(len(held)) for k in ["plain", *L]}
        for e in range(3, NE, step):
            if len(at[e]) == 0:
                continue
            t, ww = at[e] // 16, w.flatten()[at[e]][:, None]
            one = next(iter(L.values()))
            out = lambda gu, dn: F.linear(hidden(gu, x[t]), dn.float()) * ww
            ref = out(one.gu[e], one.dn[e])
            for k in err:
                q = [sweep(one.gu[e], modes=1), sweep(one.dn[e], modes=1)] if k == "plain" else L[k].codes(e)
                d = (out(decode(q[0]), decode(q[1])) - ref).pow(2).sum(1)
                err[k] += torch.stack([d[seq[t] == s["seq"]].sum() for s in held])
        for k in L:
            v = err[k] / err["plain"]
            print(f"layer {l:2d} calibrated on {k:20s} tokens {len(L[k].x):6d}: energy ratio {float(err[k].sum() / err['plain'].sum()):.3f} | "
                  + " ".join(f"{s['source']} {float(a):.3f}" for s, a in zip(held, v)) + f"  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
        ck.unmap()


def table(n=4096):
    """tt/weights/image.py decodes the codes with a table instead of gptq.cpp; the two must agree bit for bit."""
    from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

    rng = np.random.default_rng(0)
    c = rng.integers(0, 256, (n, 8, 9), dtype=np.uint8)
    c[..., 0] = rng.integers(3, 255, (n, 8))  # the exponent bytes quant() can write, besides 0
    c[rng.random((n, 8)) < 0.05, 0] = 0  # blocks of zeros
    mine = decode(torch.from_numpy(c)).view(torch.int16).numpy().astype(np.uint16)  # [out, in]
    t, theirs = I.code_table(), np.empty((8 * 16, n), np.uint16)
    for k in range(16):
        theirs[k::16] = t[(c[..., 0].astype(np.int32) << 4) | (c[..., 1 + k // 2] >> 4 * (k & 1) & 15)].T
    bad = int((mine != theirs).sum())
    print(f"{'PASS' if not bad else 'FAIL'}: {mine.size} values of {n} inputs decoded, {bad} differ")
    return 1 if bad else 0


def tune(layers, step, every=5):
    """Options judged on calibration text alone: fitted without every `every`-th sequence, error energy over plain bfp4 on those, for the
    model's tokens, all others, by how many tokens an expert had in the fit, and the share of (token, expert) pairs that get worse than 4x."""
    grid = [{}, dict(n0=500), dict(n0=1500), dict(own=0.5), dict(own=0.5, n0=500), dict(dn_damp=0.1), dict(gu_damp=0.1), dict(mix=0.3), dict(mix=0.7), dict(other=1.0), dict(n0=500, other=1.0), dict(n0=1500, other=1.0), dict(n0=1500, other=1.0, cap=4000), dict(n0=1500, other=1.0, cap=2000)]  # fmt: skip
    grid = json.loads(os.environ.get("HY_GRID", "null")) or grid
    ck, names, edges = hy_ref.Checkpoint(), ["plain", *map(json.dumps, grid)], [0, 100, 400, 1600, 1 << 40]
    for l in layers:
        x, ids, w, roles, seq = calib_all(l)
        ids, use = ids.long(), [s["seq"] for s in sequences() if not s.get("held_out")]
        test = torch.isin(seq, torch.tensor(use[every // 2 :: every]))
        fit = torch.isin(seq, torch.tensor(use)) & ~test
        data = x[fit], ids[fit], w[fit], roles[fit] == 2  # one copy for all
        Ls = [Layer(ck, l, *data, OPT | o) for o in grid]
        x, ids, w, mine = x[test], ids[test], w[test], roles[test] == 2
        at, one, n = by_expert(ids), Ls[0], 0
        e2, worse = torch.zeros(len(names), 2, 4), torch.zeros(len(names))
        for e in range(3, NE, step):
            if len(at[e]) == 0:
                continue
            t, ww = at[e] // 16, w.flatten()[at[e]][:, None]
            out = lambda gu, dn: F.linear(hidden(gu, x[t]), dn.float()) * ww
            ref, n = out(one.gu[e], one.dn[e]), n + len(t)
            g = next(i for i in range(4) if len(one.at[e]) < edges[i + 1])
            for i in range(len(names)):
                q = Ls[i - 1].codes(e) if i else [sweep(one.gu[e], modes=1), sweep(one.dn[e], modes=1)]
                d = (out(decode(q[0]), decode(q[1])) - ref).pow(2).sum(1)
                base = d if i == 0 else base
                e2[i, 0, g] += d[mine[t]].sum()
                e2[i, 1, g] += d[~mine[t]].sum()
                worse[i] += (d > 4 * base).sum()
        for i in range(1, len(names)):
            by_role, by_n = e2[i].sum(1) / e2[0].sum(1), e2[i].sum(0) / e2[0].sum(0)
            print(f"layer {l:2d} {names[i]:26s} model {by_role[0]:.3f} other {by_role[1]:.3f} | tokens in the fit <100 {by_n[0]:.2f} <400 {by_n[1]:.2f} "
                  f"<1600 {by_n[2]:.2f} more {by_n[3]:.2f} | worse than 4x {float(worse[i]) / n:.2%} of {n}", flush=True)  # fmt: skip
        ck.unmap()


def codes_path(l, recipe=RECIPE):
    return f"{OUT}/{recipe}/layer_{l:02d}.codes"


def run(layers):
    ck = hy_ref.Checkpoint()
    os.makedirs(f"{OUT}/{RECIPE}", exist_ok=True)
    json.dump(dict(OPT, recipe=RECIPE, calibration=CALIB), open(f"{OUT}/{RECIPE}/recipe.json", "w"))
    for l in layers:
        p, t0 = codes_path(l), time.time()
        if os.path.exists(p):
            continue
        while not os.path.exists(f"{CALIB}/layer_{l:02d}.safetensors"):  # `calib` may still be on its way
            time.sleep(10)
        t0 = time.time()
        x, ids, w, roles = calib_data(l)
        L = Layer(ck, l, x, ids.long(), w, roles == 2)
        n = int(np.prod(GU))
        out = np.memmap(p + ".tmp", np.uint8, "w+", shape=(n + int(np.prod(DN)),))
        a, b = out[:n].reshape(GU), out[n:].reshape(DN)
        for e in range(NE):
            cg, cd = L.codes(e)
            a[e], b[e] = cg.numpy(), cd.numpy()
        out.flush()
        os.replace(p + ".tmp", p)
        ck.unmap()
        counts = [len(s) for s in L.at]
        print(time.strftime("%H:%M:%S"), f"layer {l} {time.time() - t0:.0f} s; tokens per expert min {min(counts)} median {int(np.median(counts))}", flush=True)


class Codes:
    """Decoded weights of a recipe by checkpoint name and expert (bf16 [out, in])."""

    def __init__(self, recipe=RECIPE):
        self.recipe, self.m = recipe, {}

    def _map(self, l):
        if l not in self.m:
            while not os.path.exists(codes_path(l, self.recipe)):  # `run` may still be on its way
                time.sleep(10)
            m = np.memmap(codes_path(l, self.recipe), np.uint8, "r")
            n = int(np.prod(GU))
            self.m = {l: (m[:n].reshape(GU), m[n:].reshape(DN))}
        return self.m[l]

    def expert(self, l, which, e):
        return decode(torch.from_numpy(np.array(self._map(l)[("gate_up_proj", "down_proj").index(which)][e])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["calib", "gate", "bound", "tune", "run", "table"])
    ap.add_argument("layers", type=int, nargs="*")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sets", default=CALIB, help="bound: calibration folders, comma separated; the first has the held-out sequences")
    ap.add_argument("--step", type=int, default=8, help="bound: every n-th expert")
    a = ap.parse_args()
    THREADS = a.threads
    torch.set_num_threads(a.threads)
    with torch.no_grad():
        if a.what == "table":
            sys.exit(table())
        if a.what == "calib":
            calib(a.layers[0] if a.layers else None)
        elif a.what == "gate":
            gate(a.layers or [2, 5, 11])
        elif a.what == "bound":
            bound(a.layers or [2, 5, 11], a.sets.split(","), a.step)
        elif a.what == "tune":
            tune(a.layers or [5, 20, 35], a.step)
        else:
            run(a.layers or range(1, 42))
