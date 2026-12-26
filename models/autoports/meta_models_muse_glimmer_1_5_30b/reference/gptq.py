# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Error-feedback rounding (GPTQ) for bfp4 weights in the ttnn block orientation.

W [out, in] (HF). Input features are quantized one after the other; the rounding error of feature j is moved to the
not yet quantized features with the calibration inputs' second moment H = X^T X. Each step rounds W[:, j] with ordinary
bfp blocks of 16 along out, so the result is a plain bfp4 tensor: packing it again changes nothing, and the device
runs it at the same speed.
"""

import argparse
import json
import time
from pathlib import Path

import model as ref
import torch
from bfp import bfp
from safetensors.torch import save_file
from transformers import AutoTokenizer

WORK = Path("/home/ttuser/bringup-muse-opus56/work/ref")


def inv_chol(H, damp=0.01):
    """Upper Cholesky factor of H^-1, with damping relative to the mean diagonal."""
    H = H.clone()
    d = H.diagonal()
    d += damp * d.mean()
    L = torch.linalg.cholesky(H)
    Hi = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hi, upper=True)


def gptq(w, U, bits=3, blk=128, mse=False):
    """w: [out, in]; U: inv_chol(H). Returns the quantized weight."""
    W = w.T.contiguous().float()  # [in, out]: one row per input feature, the block runs along the row
    Q = torch.empty_like(W)
    n = W.shape[0]
    R = U / U.diagonal()[:, None]  # row j: how the error of feature j spreads over features > j
    for a in range(0, n, blk):
        b = min(a + blk, n)
        X = W[a:b].clone()
        E = torch.empty_like(X)
        for j in range(b - a):
            q = bfp(X[j], bits, mse=mse)
            Q[a + j] = q
            E[j] = X[j] - q
            if j + 1 < b - a:
                X[j + 1 :].sub_(torch.outer(R[a + j, a + j + 1 : b], E[j]))
        if b < n:
            W[b:] -= ref.matmul_t(R[a:b, b:].T, E.T)
    return Q.T.contiguous()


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
    p = argparse.ArgumentParser(description="Write bfp4 GPTQ weights for every layer and lm_head (bf16 files)")
    p.add_argument("--out", default=str(WORK / "gptq_bf4"))
    p.add_argument("--damp", type=float, default=0.1)
    p.add_argument("--tensors", default=",".join(INPUT_OF) + ",lm_head")
    a = p.parse_args()
    want = a.tensors.split(",")
    torch.set_num_threads(8)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W = ref.Weights()
    texts = calib_texts(AutoTokenizer.from_pretrained(W.path))
    print(len(texts), "texts,", sum(map(len, texts)), "tokens", flush=True)
    xs = [W.embed(torch.tensor(t)) for t in texts]
    for i in range(ref.CFG.n_layers + 1):
        t0 = time.time()
        if i == ref.CFG.n_layers:
            if "lm_head" not in want:
                break
            nw = W.final_norm()
            X = torch.cat([ref.rms(x, ref.CFG.eps) * nw for x in xs])
            q = gptq(W.lm_head(), inv_chol(X.T @ X, a.damp), mse=True)
            save_file({"lm_head": q.bfloat16()}, str(out / "lm_head.safetensors"))
            break
        w = W.layer(i)
        H = {}
        for j, x in enumerate(xs):
            tap = {}
            xs[j], _ = ref.decoder_layer(x, w, i, tap=tap)
            for key in {INPUT_OF[s] for s in want if s in INPUT_OF}:
                h = ref.matmul_t(tap[key].T, tap[key].T)
                H[key] = H[key].add_(h) if key in H else h
        t1, U, res = time.time(), {}, {}
        for s, key in INPUT_OF.items():
            if s not in want:
                continue
            if key not in U:
                U = {key: inv_chol(H.pop(key), a.damp)}
            res[s] = gptq(w[s], U[key], mse=True).bfloat16()
        save_file(res, str(out / f"layer_{i:02d}.safetensors"))
        print(f"layer {i}: forward {t1 - t0:.0f} s, gptq {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
