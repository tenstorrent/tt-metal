# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Runs hy_ref over the fixed texts and writes the goldens (layout: README.md).

  python make_goldens.py short  [--texts reason,code,agentic,mixed4k] [--threads 10]
  python make_goldens.py long   [--text long32k] [--threads 8]          # resumes from its last saved layer
  python make_goldens.py ids gpqa1=a.json swe1=b.npz [--threads 8]      # token files, several at once; resumes too
  python make_goldens.py ids long=a.json --rows 128000                  # also keeps every layer's K/V rows before that position
  python make_goldens.py behind --text long --rows 128000 [r2=b.json]   # other replies behind the same tokens, in minutes (no file: a proof)

A token file (.json object or .npz) holds `ids` [T] and `mask` [T], true where the model under test wrote the token; a json
`source` string is kept. Logits: the rows that predict a masked token, and the last row.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import hy_ref
from goldens import ROOT, STAGE_LAYERS, TEXTS
from metrics import VOCAB

sys.path.append(os.path.abspath(f"{os.path.dirname(os.path.abspath(__file__))}/../../../.."))  # ref/on_state.py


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


class KeepRows(hy_ref.HyRef):
    """Also writes what attention holds of the rows before P (`sq.rows`), per layer to <golden>/rows_<P>/layer_LL.safetensors: latents and rotated keys
    (sparse layers all rows, the others the last window) and the sparse layers' pooled group keys, fp32, HF's angles. Computed beside the pass."""

    def index_groups(self, l, sq, *a):
        out = super().index_groups(l, sq, *a)
        self.group_keys = out[1]
        return out

    def attention(self, l, sq, h, cap):
        out = super().attention(l, sq, h, cap)
        P = getattr(sq, "rows", None)
        if P:
            c, p, dsa = self.c, f"model.layers.{l}.self_attn.", self.c.dsa[l]
            a = 0 if dsa else P - c.window
            kva = torch.nn.functional.linear(h[a : P], self.w(p + "kv_a_proj_with_mqa.weight"))
            cos, sin = hy_ref.rope_tables(sq.pos[a : P], c.rope, c.theta_dsa if dsa else c.theta_swa)
            z = {"latent": hy_ref.rms(kva[:, : c.kv_rank], self.w(p + "kv_a_layernorm.weight"), c.eps), "k_rot": hy_ref.apply_rope(kva[:, c.kv_rank :], cos, sin)}
            os.makedirs(f"{sq.dir}/rows_{P}", exist_ok=True)
            save(f"{sq.dir}/rows_{P}/layer_{l:02d}.safetensors", z | ({"group_keys": self.group_keys[: P // c.kpool]} if dsa else {}))
        return out


def long(texts, every=3, rows=None, share=False):
    """Logits at each text's logit_positions.npy, resid of the last 640 positions. One state file per set of texts."""
    t0 = time.time()
    ref = KeepRows(log=log)
    seqs = [hy_ref.Seq(tokens(t)) for t in texts]
    for t, s, P in zip(texts, seqs, rows or [None] * len(texts)):
        s.sel_last, s.dir, s.rows = 16, f"{ROOT}/{t}", P
    if share:
        ref.shared = hy_ref.share(seqs)
        log("rows", sum(s.T for s in seqs), "computed", len(ref.shared[0]))
    name = "+".join(texts)
    name = name if len(name) < 200 else hashlib.sha256(name.encode()).hexdigest()[:16]
    state, start = f"{ROOT}/state_{name}.safetensors", 0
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


class Rows:
    """Rows written by KeepRows as ref/on_state.py's Cont reads them (turned back to exact angles; Cont turns them to HF's again)."""

    def __init__(self, d, P, cfg):
        self.d, self.P, self.c = d, P, cfg

    def _get(self, l, *names):
        with safe_open(f"{self.d}/layer_{l:02d}.safetensors", "pt") as f:
            return torch.cat([f.get_tensor(n) for n in names], -1)

    def _back(self, x, pos, l):
        from models.autoports.tencent_hy4_1_flash.ref import on_state as o

        return o.turn(x, pos, self.c.theta_dsa if self.c.dsa[l] else self.c.theta_swa, o.between, True)

    def lat(self, l, groups):
        x = self._get(l, "latent", "k_rot").view(self.P // 4, 4, -1)[groups]
        return self._back(x, torch.as_tensor(groups)[:, None] * 4 + torch.arange(4), l)

    def keys(self, l):
        return self._back(self._get(l, "group_keys"), torch.arange(self.P // 4) * 4, l)

    def ring(self, l):
        return self._back(self._get(l, "latent", "k_rot"), torch.arange(self.P - self.c.window, self.P), l)


def behind(text, P, files, layers=None):
    """fp32 of other replies behind the same first P tokens, from the rows kept there, without the long pass: goldens under the files' names
    (whole texts: the first P tokens must be the same). Without files: the golden's own tokens from P on, compared with its logits."""
    from models.autoports.tencent_hy4_1_flash.ref import on_state as o

    ref, head = o.OnState(log=log), tokens(text)[:P]
    names = [n for n, _ in files]
    for n, f in files:
        import_ids(n, f)
    seqs = []
    for t in names or [text]:
        ids = tokens(t)
        assert np.array_equal(ids[:P], head) and len(ids) > P, f"{t} does not begin with the first {P} tokens of {text}"
        seqs.append(o.Cont(np.append(ids[P - 2 :], [0] * (-(len(ids) - P) % 4)), P, Rows(f"{ROOT}/{text}/rows_{P}", P, ref.c)))
    for t, h in zip(names or [text], ref.run(seqs, layers)):
        pos = np.load(f"{ROOT}/{t}/logit_positions.npy")
        at = np.flatnonzero(pos >= P)
        if names:
            assert len(at) == len(pos) or (pos[: len(pos) - len(at)] == P - 1).all(), "scored tokens before P"
            np.save(f"{ROOT}/{t}/logit_positions.npy", pos[at])
            write_logits(ref, h, pos[at] - P, f"{ROOT}/{t}/logits.npy")
        else:
            kl, top = o.kl_top(np.load(f"{ROOT}/{t}/logits.npy", mmap_mode="r")[at], ref.logits(h[pos[at] - P]).numpy())
            log(f"{t}: the long pass || continued from its rows: KL mean {kl.mean():.2e} max {kl.max():.2e}, top-1 {100 * top.mean():.2f}, {len(kl)} positions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["short", "long", "ids", "behind"])
    ap.add_argument("files", nargs="*", help="ids: name=token_file")
    ap.add_argument("--texts", default=",".join(TEXTS))
    ap.add_argument("--text", default="long32k")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rows", help="ids: also keep every layer's K/V rows before this position (one a text, comma separated); behind: that position")
    ap.add_argument("--share", action="store_true", help="ids: compute the rows of common beginnings once (many replies of one conversation)")
    a = ap.parse_args()
    assert not (a.share and a.rows), "--rows needs a text of its own"
    if a.what == "behind":  # --text NAME --rows P [name=token_file ...]
        torch.set_num_threads(a.threads)
        behind(a.text, int(a.rows), [f.split("=", 1) for f in a.files])
        raise SystemExit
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
        rows = [int(p) for p in a.rows.split(",")] if a.rows else None
        assert rows is None or len(rows) == len(named), "--rows needs a position for every text"
        long([n for n, _ in named], rows=rows, share=a.share)
