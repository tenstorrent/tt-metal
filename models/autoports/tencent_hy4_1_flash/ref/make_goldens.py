# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Runs hy_ref over the fixed texts and writes the goldens (layout: README.md).

  python make_goldens.py short  [--texts reason,code,agentic,mixed4k] [--threads 10]
  python make_goldens.py long   [--text long32k] [--threads 8]          # resumes from its last saved layer
"""
import argparse
import json
import os
import resource
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import hy_ref
from goldens import ROOT, STAGE_LAYERS, TEXTS


def log(*a):
    rss = int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e9
    print(time.strftime("%H:%M:%S"), *a, f"rss {rss:.1f} GB", flush=True)


def tokens(t):
    return np.load(f"{ROOT}/{t}/tokens.npy")


def save(path, tensors):
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, path + ".tmp")
    os.replace(path + ".tmp", path)


def report(ref, t0, texts):
    log("total", round(time.time() - t0, 1), "s", json.dumps({k: round(v, 1) for k, v in ref.times.items()}))
    log("peak rss GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "tokens", texts)


def short(texts):
    t0 = time.time()
    ref = hy_ref.HyRef(log=log)
    seqs = []
    for t in texts:
        buf = {}
        s = hy_ref.Seq(tokens(t), cap=lambda l, n, x, b=buf: b.__setitem__(n, x.clone()), stages=STAGE_LAYERS)
        s.buf, s.dir = buf, f"{ROOT}/{t}"
        seqs.append(s)

    def layer_in(l, s):
        save(f"{s.dir}/resid_{l:02d}.safetensors", {"resid": s.x})

    def layer_done(l, ss):
        for s in ss:
            if s.buf:
                save(f"{s.dir}/stage_{l:02d}.safetensors", s.buf)
                s.buf.clear()

    fin = ref.run(seqs, on_layer_in=layer_in, on_layer_done=layer_done)
    for s, h in zip(seqs, fin):
        layer_in(ref.c.L, s)
        save(f"{s.dir}/final.safetensors", {"hidden": h})
        np.save(f"{s.dir}/logits.npy", ref.logits(h).numpy())
    report(ref, t0, {t: s.T for t, s in zip(texts, seqs)})


def long_positions(text, T, last=640, spread=512, bucket=4096):
    """The last positions plus the same number in every earlier bucket, scored targets first, fixed seed."""
    score = np.append(np.load(f"{ROOT}/{text}/score_mask.npy")[1:], False)  # over logits rows
    edges = list(range(0, T - last, bucket))
    per = -(-spread // len(edges))
    rng = np.random.default_rng(0)
    out = []
    for a in edges:
        p = np.arange(a, min(a + bucket, T - last))
        good, rest = p[score[p]], p[~score[p]]
        take = list(rng.permutation(good)[:per])
        out += take + list(rng.permutation(rest)[: per - len(take)])
    out = sorted(out)
    out = sorted(np.random.default_rng(1).permutation(out)[:spread])
    return np.array(out + list(range(T - last, T)))


def long(text, every=3):
    t0 = time.time()
    d = f"{ROOT}/{text}"
    ref = hy_ref.HyRef(log=log)
    s = hy_ref.Seq(tokens(text))
    s.sel_last = 16
    pos = long_positions(text, s.T)
    np.save(f"{d}/logit_positions.npy", pos)
    state, start = f"{d}/state.safetensors", 0
    if os.path.exists(state):
        st = load_file(state)
        s.x, start = st.pop("x"), int(st.pop("next"))
        s.selected = {int(k): [v] for k, v in st.items()}
        log("resume at layer", start)

    def layer_in(l, q):
        save(f"{d}/resid_last640_{l:02d}.safetensors", {"resid": q.x[-640:]})

    def layer_done(l, ss):
        if (l + 1) % every == 0:
            sel = {str(k): torch.cat(v) for k, v in s.selected.items()}
            save(state, {"x": s.x, "next": torch.tensor(l + 1), **sel})
        log("times", json.dumps({k: round(v, 1) for k, v in ref.times.items()}))

    h = ref.run([s], on_layer_in=layer_in, on_layer_done=layer_done, start=start)[0]
    layer_in(ref.c.L, s)
    save(f"{d}/selected.safetensors", {f"layer_{k:02d}": torch.cat(v) for k, v in s.selected.items()})
    save(f"{d}/final.safetensors", {"hidden": h})  # all positions: any other logits row is one matmul away
    np.save(f"{d}/logits.npy", ref.logits(h[pos]).numpy())
    if os.path.exists(state):
        os.remove(state)
    report(ref, t0, {text: s.T})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["short", "long"])
    ap.add_argument("--texts", default=",".join(TEXTS))
    ap.add_argument("--text", default="long32k")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    short(a.texts.split(",")) if a.what == "short" else long(a.text)
