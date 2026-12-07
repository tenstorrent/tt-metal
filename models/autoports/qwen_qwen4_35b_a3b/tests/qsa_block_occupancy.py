"""QSA selection block occupancy on a real long text (fp32 CPU reference, no ttnn): bounds for block-sparse SDPA
and gather-based sparse attention in prefill.

  QWEN4_REF_THREADS=6 /home/ubuntu/bringup/ref_env/bin/python -m \
      models.autoports.qwen_qwen4_35b_a3b.tests.qsa_block_occupancy [--n 32768] [--layers 39] [--chunk 8192]

Runs the reference layers 0 .. --layers over texts.long_chat(n) (the accuracy `long` prompt), and at every QSA
layer records, per query block of bq rows and key block of bk tokens (bq, bk in BLOCKS), whether any query of the
block selected any key of the block (selection = the reference's own top-512 groups + the open group). Prints and
saves (OUT json) per layer: the non-empty fraction of the causal blocks, over all rows and over the last 8K rows,
and the union of selected tokens per query block (what a per-block gather must read).
"""

import argparse
import json
import time

from ..reference.common import assert_no_ttnn, setup_torch

torch = setup_torch()

from ..reference import model as M  # noqa: E402
from ..reference import texts  # noqa: E402
from ..reference.weights import Checkpoint  # noqa: E402

BLOCKS = [(32, 32), (64, 64), (128, 128), (32, 128), (128, 32)]
OUT = "/home/ubuntu/bringup/ref/qsa_block_occupancy_{n}.json"


class Acc:
    """Per QSA layer: per query block (one list per (bq, bk)) the non-empty and causal key block counts, and the
    union of selected tokens per query block for bq in (32, 128)."""

    def __init__(self):
        self.ne = {b: [] for b in BLOCKS}
        self.ca = {b: [] for b in BLOCKS}
        self.un = {32: [], 128: []}

    def add(self, sel, pos0):
        S = sel.shape[0]
        T = pos0 + S
        m = torch.zeros(S, T + 1, dtype=torch.bool)
        m.scatter_(1, torch.where(sel < 0, T, sel).long(), True)
        m = m[:, :T]
        for bq, bk in BLOCKS:
            assert S % bq == 0 and pos0 % bq == 0
            Tk = -(-T // bk) * bk
            mk = torch.nn.functional.pad(m, (0, Tk - T))
            blk = mk.view(S // bq, bq, Tk // bk, bk).any(3).any(1)  # [S/bq, Tk/bk]
            last = torch.arange(pos0 + bq - 1, pos0 + S, bq)  # last row of each query block
            self.ne[(bq, bk)] += blk.sum(1).tolist()
            self.ca[(bq, bk)] += (last // bk + 1).tolist()
        for bq in self.un:
            self.un[bq] += m.view(S // bq, bq, T).any(1).sum(1).tolist()

    def summary(self, n):
        out = {}
        for b in BLOCKS:
            ne, ca = torch.tensor(self.ne[b], dtype=torch.float64), torch.tensor(self.ca[b], dtype=torch.float64)
            k = len(ne) - (8192 // b[0])  # query blocks of the last 8K rows
            out[f"{b[0]}x{b[1]}"] = dict(
                frac_all=float(ne.sum() / ca.sum()),
                frac_last8k=float(ne[k:].sum() / ca[k:].sum()),
                nonempty_blocks=float(ne.sum()),
                causal_blocks=float(ca.sum()),
            )
        for bq in self.un:
            u = torch.tensor(self.un[bq], dtype=torch.float64)
            out[f"union_tokens_bq{bq}"] = dict(mean=float(u.mean()), mean_last8k=float(u[-(8192 // bq) :].mean()),
                                               total=float(u.sum()))  # fmt: skip
        return out


def main():
    assert_no_ttnn()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=39)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--save-caches", default="", help="also save every QSA layer's fp32 reference caches here: "
                    "{L: {k, v: [2, n, 256] bf16 (post norm + RoPE), ckeys: [n / 4, 128] fp32}}")  # fmt: skip
    a = ap.parse_args()
    ids, _ = texts.long_chat(a.n, 1)
    ids = torch.tensor(ids[: a.n])
    N = len(ids)
    ckpt = Checkpoint()
    cfg = M.Cfg()
    table = ckpt.ngram_table()
    stream = M.Head(cfg, ckpt).embed_stream(ids)
    res = {"n": N, "chunk": a.chunk, "layers": {}}
    orig_qsa = M.qsa
    cur = {}

    def qsa_rec(cfg_, x, W, st, pos0, rec=None, **kw):
        r = {}
        y = orig_qsa(cfg_, x, W, st, pos0, r, **kw)
        cur["acc"].add(r["selected"], pos0)
        return y

    M.qsa = qsa_rec
    caches = {}
    t0 = time.time()
    for L in range(a.layers + 1):
        tl = time.time()
        W = ckpt.layer(L)
        st, outs = {}, []
        qsa_layer = cfg.layer_types[L] != "linear_attention"
        cur["acc"] = Acc()
        for s in range(0, N, a.chunk):
            e = min(N, s + a.chunk)
            outs.append(M.run_layer(cfg, L, W, stream[s:e], ids[s:e], s, st, table))
        stream = torch.cat(outs)
        if qsa_layer and a.save_caches:
            q_ = st["qsa"]
            caches[L] = dict(k=q_["k"].bfloat16(), v=q_["v"].bfloat16(), ckeys=q_["ckeys"].float().clone())
            torch.save(caches, a.save_caches)
        del outs, W, st
        msg = f"layer {L} {cfg.layer_types[L]} {time.time() - tl:.0f}s (total {time.time() - t0:.0f}s)"
        if qsa_layer:
            res["layers"][L] = cur["acc"].summary(N)
            json.dump(res, open(OUT.format(n=N), "w"), indent=1)
            s_ = res["layers"][L]
            msg += "  " + "  ".join(f"{k} {v['frac_all']:.3f}/{v['frac_last8k']:.3f}" for k, v in s_.items()
                                    if "x" in k)  # fmt: skip
            msg += f"  union bq32 {s_['union_tokens_bq32']['mean_last8k']:.0f} bq128 {s_['union_tokens_bq128']['mean_last8k']:.0f}"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
