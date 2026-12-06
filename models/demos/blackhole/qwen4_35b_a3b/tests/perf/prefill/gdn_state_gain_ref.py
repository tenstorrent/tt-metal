# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU ONLY (no device): the fp64 GDN state of one layer for the real-text prompt of the SP4 integration runs, at several prompt lengths.

layer input = embedding rows repeated on the 4 HC streams -> HC read (fp64, original checkpoint weights) -> per TP4 shard on the weights AS THE
DEVICE HOLDS THEM (dequantized converter files): in-proj -> causal conv (taps) + silu -> gates -> serial gated delta rule, all fp64.  Two variants:
``exact`` (fp64 end to end) and ``bf16in`` (the conv output and beta rounded to bf16 as the decode path does, the rest fp64).
Writes ``--out`` (torch file): {variant: {n: [4 shards] of [8, 128, 128] fp64}}.

  env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd>/blackhole_P150.yaml python gdn_state_gain_ref.py --layer 0 --ns 1024,2048,4096,8192
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import EMBEDDING_NAME, LM, Qwen4Checkpoint  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidualWeights  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--ns", default="1024,2048,4096,8192")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--store", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
ap.add_argument("--out", default=None)
args = ap.parse_args()
NS = sorted(int(x) for x in args.ns.split(","))
NMAX = NS[-1]
SHARDS, HV, HK, DK, DV = 4, D.HEADS, D.QK_HEADS, D.HEAD_DIM, D.HEAD_DIM  # per shard: 8 value heads, 4 qk heads


def prompt_tokens(n, seed):
    """the sp4_run.py --text prompt: the committed doc paragraphs rotated by seed, the first n tokens."""
    from tokenizers import Tokenizer

    paras = json.loads(
        (REPO / "models/demos/blackhole/qwen4_35b_a3b/tests/perf/accuracy/prompts_docs.json").read_text()
    )
    paras = paras[seed % len(paras) :] + paras[: seed % len(paras)]
    ids = Tokenizer.from_file(str(next(Path(SNAPSHOT).rglob("tokenizer.json")))).encode(" ".join(paras)).ids
    assert len(ids) >= n, (len(ids), n)
    return np.asarray(ids[:n], dtype=np.int64)


t0 = time.time()
ck = Qwen4Checkpoint(SNAPSHOT)
cfg = ck.config
ids = torch.from_numpy(prompt_tokens(NMAX, args.seed)).reshape(1, -1)
emb = ck.tensor_rows(EMBEDDING_NAME, ids)[0].double()  # [n, 2048] (bf16 stored)
print("embeddings", tuple(emb.shape), round(time.time() - t0, 1), flush=True)

# ---- HC read, fp64, original checkpoint weights (reference.gated_residual_read in fp64)
w = GatedResidualWeights.load(ck, cfg, f"{LM}.layers.{args.layer}.attn_hyper_connection")
norm_w, down, up = (t.double() for t in (w.norm, w.down, w.up))
hc, hid = cfg.residual_branches, cfg.hidden_size
res = emb.repeat(1, hc)  # [n, 4 * 2048]
grouped = res.unflatten(-1, (hc, hid))
normalized = (grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)).flatten(-2) * (
    1.0 + norm_w
)
low = F.silu(normalized @ down.T / hc)
gate = torch.sigmoid(low @ up.T).unflatten(-1, (hc, hid))
x = (gate * normalized.unflatten(-1, (hc, hid))).mean(-2)  # [n, 2048] block input
print("hc read", tuple(x.shape), round(time.time() - t0, 1), flush=True)

# ---- the shards' device-view weights
unit = L.Unit(args.layer, Path(args.store))
g_in = [unit.torch("gdn_in", c).double().reshape(hid, -1) for c in range(SHARDS)]  # [2048, 3136]
taps = [unit.torch("gdn_conv_taps", c).double().reshape(4, -1) for c in range(SHARDS)]
dt_bias = [unit.torch("gdn_dt_bias", c).double().reshape(-1) for c in range(SHARDS)]
neg_exp_a = [unit.torch("gdn_neg_exp_A", c).double().reshape(-1) for c in range(SHARDS)]
A_COL, B_COL = D.QKV_WIDTH + D.VALUE_WIDTH, D.QKV_WIDTH + D.VALUE_WIDTH + 32
print("weights", round(time.time() - t0, 1), flush=True)


def front(c, bf16in):
    """k [n, HV, DK] (l2-normalised, repeated to the value heads), v [n, HV, DV], beta [n, HV], log_decay [n, HV] of shard c, fp64."""
    proj = x @ g_in[c]
    qkv = proj[:, : D.QKV_WIDTH]
    pad = torch.cat([torch.zeros(3, D.QKV_WIDTH, dtype=torch.float64), qkv])
    conv = sum(pad[j : j + NMAX] * taps[c][j] for j in range(4))
    conv = F.silu(conv)
    beta = torch.sigmoid(proj[:, B_COL : B_COL + HV])
    if bf16in:
        conv, beta = conv.bfloat16().double(), beta.bfloat16().double()
    k = conv[:, D.QK_WIDTH : 2 * D.QK_WIDTH].reshape(NMAX, HK, DK)
    k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(HV // HK, dim=1)
    v = conv[:, 2 * D.QK_WIDTH :].reshape(NMAX, HV, DV)
    log_decay = neg_exp_a[c] * F.softplus(proj[:, A_COL : A_COL + HV] + dt_bias[c])
    return k, v, beta, log_decay


out = {}
for variant, bf16in in (("exact", False), ("bf16in", True)):
    parts = [front(c, bf16in) for c in range(SHARDS)]
    k, v, beta, ld = (
        torch.cat([p[i] for p in parts], dim=1) for i in range(4)
    )  # heads of the 4 shards side by side: [n, 32, ...]
    state = torch.zeros(SHARDS * HV, DK, DV, dtype=torch.float64)
    decay = ld.exp()
    snaps = {}
    for t in range(NMAX):
        state *= decay[t][:, None, None]
        remembered = torch.einsum("hkd,hk->hd", state, k[t])
        state += k[t][:, :, None] * ((v[t] - remembered) * beta[t][:, None])[:, None, :]
        if t + 1 in NS:
            snaps[t + 1] = [state[c * HV : (c + 1) * HV].clone() for c in range(SHARDS)]
            print(variant, "n =", t + 1, round(time.time() - t0, 1), flush=True)
    out[variant] = snaps
out["meta"] = dict(
    layer=args.layer, ns=NS, seed=args.seed, decay_mean=float(decay.mean()), decay_min=float(decay.min())
)
dest = args.out or f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/gdn_state_ref_L{args.layer}.pt"
torch.save(out, dest)
print("saved", dest, round(time.time() - t0, 1))
