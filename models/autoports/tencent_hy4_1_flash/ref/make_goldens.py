# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Runs hy_ref over the fixed texts and writes the goldens (layout: README.md).

  python make_goldens.py short  [--texts reason,code,agentic,mixed4k] [--threads 10]
  python make_goldens.py long   [--text long32k] [--threads 8]          # resumes from its last saved layer
  python make_goldens.py ids gpqa1=a.json swe1=b.npz [--threads 8]      # token files, several at once; resumes too

A token file (.json object or .npz) holds `ids` [T] and `mask` [T], true where the model under test wrote the token; a json
`source` string is kept. Logits: the rows that predict a masked token, and the last row.
"""
import argparse
import hashlib
import json
import os
import resource
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import hy_ref
from goldens import ROOT, STAGE_LAYERS, TEXTS
from metrics import VOCAB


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


def import_ids(name, path):
    """Token file -> <ROOT>/<name>/{tokens,roles,model_mask,score_mask,logit_positions}.npy, source.json."""
    if path.endswith(".npz"):
        with np.load(path) as z:
            ids, mask, source = z["ids"], z["mask"], ""
    else:
        z = json.load(open(path))
        ids, mask, source = np.array(z["ids"]), np.array(z["mask"]), z.get("source", "")
    assert ids.ndim == 1 and ids.dtype.kind in "iu" and ids.shape == mask.shape, (path, ids.dtype, ids.shape, mask.shape)
    assert ids.min() >= 0 and ids.max() < VOCAB, f"{path}: token ids outside 0..{VOCAB - 1}"
    assert np.isin(mask, (0, 1)).all() and mask[1:].any(), f"{path}: mask must be 0/1 with a token to predict"
    ids, mask, d = ids.astype(np.int64), mask.astype(bool), f"{ROOT}/{name}"
    if os.path.exists(f"{d}/tokens.npy"):
        same = np.array_equal(np.load(f"{d}/tokens.npy"), ids) and np.array_equal(np.load(f"{d}/model_mask.npy"), mask)
        assert same and os.path.exists(f"{d}/source.json"), f"{d} holds another text: choose another name"
    os.makedirs(d, exist_ok=True)
    np.save(f"{d}/tokens.npy", ids)
    np.save(f"{d}/roles.npy", np.where(mask, 2, 1).astype(np.int8))  # 1 = anything the model did not write
    np.save(f"{d}/model_mask.npy", mask)
    np.save(f"{d}/score_mask.npy", mask)
    rows = np.append(mask[1:], True)
    np.save(f"{d}/logit_positions.npy", np.flatnonzero(rows))
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    json.dump({"file": os.path.abspath(path), "sha256": sha, "source": source}, open(f"{d}/source.json", "w"))


def write_logits(ref, h, pos, path, step=1024):
    out = np.lib.format.open_memmap(path + ".tmp", "w+", np.float32, (len(pos), VOCAB))
    for i in range(0, len(pos), step):
        out[i : i + step] = ref.logits(h[pos[i : i + step]]).numpy()
    out.flush()
    os.replace(path + ".tmp", path)


def long(texts, every=3):
    """Logits at each text's logit_positions.npy, resid of the last 640 positions. One state file per set of texts."""
    t0 = time.time()
    ref = hy_ref.HyRef(log=log)
    seqs = [hy_ref.Seq(tokens(t)) for t in texts]
    for t, s in zip(texts, seqs):
        s.sel_last, s.dir = 16, f"{ROOT}/{t}"
    state, start = f"{ROOT}/state_{'+'.join(texts)}.safetensors", 0
    if os.path.exists(state):
        st = load_file(state)
        start = int(st.pop("next"))
        for i, s in enumerate(seqs):
            s.x = st.pop(f"{i}.x")
            assert torch.equal(st.pop(f"{i}.ids"), s.ids), f"{state} is of other tokens"
            s.selected = {int(k.split(".")[1]): [v] for k, v in st.items() if k.startswith(f"{i}.")}
        log("resume at layer", start)

    def layer_in(l, q):
        save(f"{q.dir}/resid_last640_{l:02d}.safetensors", {"resid": q.x[-640:]})

    def layer_done(l, ss):
        if (l + 1) % every == 0:
            st = {"next": torch.tensor(l + 1)}
            for i, s in enumerate(ss):
                st |= {f"{i}.x": s.x, f"{i}.ids": s.ids, **{f"{i}.{k}": torch.cat(v) for k, v in s.selected.items()}}
            save(state, st)
        log("times", json.dumps({k: round(v, 1) for k, v in ref.times.items()}))

    fin = ref.run(seqs, on_layer_in=layer_in, on_layer_done=layer_done, start=start)
    for s, h in zip(seqs, fin):
        layer_in(ref.c.L, s)
        save(f"{s.dir}/selected.safetensors", {f"layer_{k:02d}": torch.cat(v) for k, v in s.selected.items()})
        save(f"{s.dir}/final.safetensors", {"hidden": h})  # all positions: any other logits row is one matmul away
        write_logits(ref, h, np.load(f"{s.dir}/logit_positions.npy"), f"{s.dir}/logits.npy")
    if os.path.exists(state):
        os.remove(state)
    report(ref, t0, {t: s.T for t, s in zip(texts, seqs)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["short", "long", "ids"])
    ap.add_argument("files", nargs="*", help="ids: name=token_file")
    ap.add_argument("--texts", default=",".join(TEXTS))
    ap.add_argument("--text", default="long32k")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.what == "short":
        short(a.texts.split(","))
    elif a.what == "long":
        np.save(f"{ROOT}/{a.text}/logit_positions.npy", long_positions(a.text, len(tokens(a.text))))
        long([a.text])
    else:
        named = [f.split("=", 1) for f in a.files]
        assert named and all(len(n) == 2 for n in named), "ids needs name=token_file"
        assert len({n for n, _ in named}) == len(named), "names must differ"
        for n, f in named:
            import_ids(n, f)
        long([n for n, _ in named])
