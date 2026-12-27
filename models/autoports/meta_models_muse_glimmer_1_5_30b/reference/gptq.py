# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Error-feedback rounding (GPTQ) for bfp8 / bfp4 weights in the ttnn block orientation.

W [out, in] (HF). Input features are quantized one after the other; the rounding error of feature j is moved to the
not yet quantized features with the calibration inputs' second moment H = X^T X. Each step rounds W[:, j] with ordinary
bfp blocks of 16 along out, so the result is a plain bfp tensor: packing it again changes nothing, and the device
runs it at the same speed.

The weights are rounded in the form the device stores (model.fold_gains, lm_head * final norm gain): the files hold folded
weights, HF orientation [out, in]. Use them without the gains, and pack them as they are.
"""

import argparse
import ctypes
import json
import time
from pathlib import Path

import model as ref
import torch
from scipy.linalg import lapack
from bfp import bfp
from safetensors.torch import save_file
from transformers import AutoTokenizer

WORK = Path("/home/ttuser/bringup-muse-opus56/work/ref")


def inv_chol(H, damp=0.1):
    """Upper triangular U with U^T U = H^-1, damping relative to the mean diagonal. LAPACK of scipy's OpenBLAS."""
    H = H.clone()
    d = H.diagonal()
    d += damp * d.mean()
    P, info = lapack.spotrf(H.flip(0, 1).numpy().T, lower=1, overwrite_a=1)  # H = R R^T, R upper = flipped P
    assert info == 0, info
    P, info = lapack.strtri(P, lower=1, overwrite_c=1)
    assert info == 0, info
    return torch.from_numpy(P).flip(0, 1).triu().contiguous()


def gptq(w, U, bits=3, mse=False):
    """w: [out, in]; U: inv_chol(H). Returns the quantized weight."""
    if mse:
        return gptq_torch(w, U, bits, mse=True)
    W = w.T.contiguous().float()
    n, m = W.shape
    assert m % 16 == 0
    Rt = (U / U.diagonal()[:, None]).T.contiguous()
    Q = torch.empty_like(W)
    ptr = [ctypes.c_void_p(t.data_ptr()) for t in (W, Rt, Q)]
    ref.native("gptq").gptq(
        *ptr, ctypes.c_long(n), ctypes.c_long(m), ctypes.c_int(bits), ctypes.c_int(torch.get_num_threads())
    )
    return Q.T.contiguous()


def gptq_torch(w, U, bits=3, blk=256, sub=16, mse=False):
    """w: [out, in]; U: inv_chol(H). Returns the quantized weight."""
    W = w.T.contiguous().float()  # [in, out]: one row per input feature, the block runs along the row
    n = W.shape[0]
    R = U / U.diagonal()[:, None]  # row j: how the error of feature j spreads over features > j
    for a in range(0, n, blk):
        b = min(a + blk, n)
        X = W[a:b].clone()
        E = torch.empty_like(X)
        r = R[a:b, a:b]
        for c in range(0, b - a, sub):
            e = min(c + sub, b - a)
            for j in range(c, e):
                q = bfp(X[j], bits, mse=mse)
                E[j] = X[j] - q
                X[j] = q
                if j + 1 < e:
                    X[j + 1 : e].addr_(r[j, j + 1 : e], E[j], alpha=-1)
            if e < b - a:
                X[e:] -= ref.matmul_t(r[c:e, e:].T, E[c:e].T)
        W[a:b] = X
        if b < n:
            W[b:] -= ref.matmul_t(R[a:b, b:].T, E.T)
    return W.T.contiguous()


INPUT_OF = {
    "q": "attn_norm",
    "k": "attn_norm",
    "v": "attn_norm",
    "attn_gate": "attn_norm",
    "o": "attn_gated",
    "gate": "ffn_norm",
    "up": "ffn_norm",
    "down": "ffn_gated",
}


def calib_texts(tok):
    """~15K tokens, none of them from the scored texts: the calib split of gen_texts.py, source code, documentation."""
    texts = [t["ids"] for t in json.loads((WORK / "texts_short.json").read_text()) if t["split"] == "calib"]
    site = Path(torch.__file__).parent.parent
    repo = Path(__file__).resolve().parents[4]
    for f in (
        site / "networkx/algorithms/dag.py",
        site / "starlette/routing.py",
        repo / "tech_reports/LLMs/llms.md",
        repo / "METALIUM_GUIDE.md",
        site / "sympy/core/power.py",
    ):
        ids = tok(f.read_text(), add_special_tokens=False).input_ids
        texts.append([200000] + ids[1500:3500])
    return texts


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(
        description="Write GPTQ-rounded weights for every layer and lm_head (bf16 files, exact in bfp)"
    )
    p.add_argument("--bits", type=int, default=7, help="7: bfp8, 3: bfp4")
    p.add_argument("--damp", type=float, default=0.1)
    p.add_argument("--tensors", default=",".join(INPUT_OF) + ",lm_head")
    p.add_argument("--texts", help="calibration texts: json list of token id lists, instead of calib_texts()")
    p.add_argument("--out", help="folder to write to, instead of work/ref/gptq_bf8 or gptq_bf4")
    a = p.parse_args()
    want = a.tensors.split(",")
    torch.set_num_threads(ref.THREADS)
    out = Path(a.out) if a.out else WORK / {7: "gptq_bf8", 3: "gptq_bf4"}[a.bits]
    out.mkdir(parents=True, exist_ok=True)
    W = ref.Weights()
    texts = json.loads(Path(a.texts).read_text()) if a.texts else calib_texts(AutoTokenizer.from_pretrained(W.path))
    print(len(texts), "texts,", sum(map(len, texts)), "tokens", flush=True)
    xs = [W.embed(torch.tensor(t)) for t in texts]
    for i in range(ref.CFG.n_layers + 1):
        t0 = time.time()
        if i == ref.CFG.n_layers:
            if "lm_head" not in want:
                break
            nw = W.final_norm()
            X = torch.cat([ref.rms(x, ref.CFG.eps) for x in xs])
            q = gptq(W.lm_head() * nw[None], inv_chol(ref.matmul_t(X.T, X.T), a.damp), a.bits, mse=a.bits == 3)
            save_file({"lm_head": q.bfloat16()}, str(out / "lm_head.part"))
            (out / "lm_head.part").rename(out / "lm_head.safetensors")
            break
        w = W.layer(i)
        H, f = {}, out / f"layer_{i:02d}.safetensors"
        if f.exists():  # resumed
            xs = [ref.decoder_layer(x, w, i)[0] for x in xs]
            continue
        for j, x in enumerate(xs):
            tap = {}
            xs[j], _ = ref.decoder_layer(x, w, i, tap=tap)
            tap["attn_norm"] = ref.rms(tap["input"], ref.CFG.eps)  # inputs of the folded weights: before the gain
            tap["ffn_norm"] = ref.rms(tap["resid_mid"], ref.CFG.eps)
            for key in {INPUT_OF[s] for s in want if s in INPUT_OF}:
                h = ref.matmul_t(tap[key].T, tap[key].T)
                H[key] = H[key].add_(h) if key in H else h
        ref.fold_gains(w)
        t1, U, res = time.time(), {}, {}
        for s, key in INPUT_OF.items():
            if s not in want:
                continue
            if key not in U:
                U = {key: inv_chol(H.pop(key), a.damp)}
            res[s] = gptq(w[s], U[key], a.bits, mse=a.bits == 3).bfloat16()
        save_file(res, str(f) + ".part")
        Path(str(f) + ".part").rename(f)
        print(f"layer {i}: forward {t1 - t0:.0f} s, gptq {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
