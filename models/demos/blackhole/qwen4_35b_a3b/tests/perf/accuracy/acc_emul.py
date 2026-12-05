# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host emulation of the two precision levers that need a KERNEL change (so the device cannot run them), CPU only:

  L3 GDN recurrent state stored in bf16 instead of fp32: the serial scan of the oracle with the state rounded to bf16 after every step
     (``rne`` = round to nearest even, ``trunc`` = the low 16 bits dropped) against the same scan with the fp32 state;
  L2 QSA KV cache stored in 8 bits: the K and V used by the attention rounded to ``fp8`` (e4m3, clamped to +-448, the raw format
     ``sparse_sdpa`` accepts) or ``bfp8`` (shared exponent per 16 elements along the head dim, the tile format) against bf16.

``long``: same-input mixer error per position of layers 0-3 on the 2560-step device taps (``run_acc_device.py --lean``): error of each lever
  against the baseline oracle and against the DEVICE sum (the lever adds to the 0.7 % GDN / 1.5 % QSA error the device already has).
``chain``: free-running device-weight oracle chains of all 40 layers on the real-text device inputs, one chain per lever, final hidden through the
  final mixer + bfp8 LM head, compared with the baseline chain with the same paired statistics as the device levers (``acc_levers_text.py``).

    nice -n 19 env -u TT_VISIBLE_DEVICES python acc_emul.py long --dev acc/dev_long_0_4.pt --out acc/emul_long.json
    nice -n 19 env -u TT_VISIBLE_DEVICES python acc_emul.py chain --dev acc/dev_0_17.pt ... --out acc/emul_chain.json --dump d.pt
    python acc_emul.py pool --dev d0.pt d1.pt ... --out pooled.json     (paired statistics over the clusters of several batches)
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import (  # noqa: E402
    FINAL_MIXER_PREFIX,
    LM_HEAD_NAME,
    Qwen4Checkpoint,
)
from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.reference import _l2_norm  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_levers_text import compare, summarize  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_oracle import (  # noqa: E402
    layer_forward,
    load_taps,
    pos_rel,
    stats,
    to_hidden,
)
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import (  # noqa: E402
    DEVICE_DTYPES,
    QuantSource,
)
from models.demos.blackhole.qwen4_35b_a3b.tt import gdn as gdn_mod  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt import qsa as qsa_mod  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual, GatedResidualWeights  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.layer import DecoderLayer  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.model import text_rope  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import causal_mask  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402


# ------------------------------------------------------------------------------------------------ L3: GDN state dtype
def round_state(state: torch.Tensor, mode: str | None) -> torch.Tensor:
    if mode is None:
        return state
    if mode == "rne":
        return state.bfloat16().float()
    if mode == "trunc":  # drop the low 16 mantissa bits (round toward zero)
        return (state.contiguous().view(torch.int32) & -65536).view(torch.float32)
    raise ValueError(mode)


def serial_scan(mode):
    """``tt/gdn.py`` scan replacement: the serial FP32 gated delta rule of ``reference.gated_delta_recurrent`` with the carried state rounded
    to ``mode`` after every step (the output of a step still sees the fp32 state it was computed with)."""

    def scan(query, key, value, log_decay, beta, initial_state=None, **_):
        input_dtype = query.dtype
        query, key = _l2_norm(query.float()), _l2_norm(key.float())
        query, key, value, beta, log_decay = [
            t.transpose(1, 2).contiguous().float() for t in (query, key, value, beta, log_decay)
        ]
        batch, heads, sequence, key_dim = key.shape
        query = query * (1.0 / math.sqrt(key_dim))
        state = torch.zeros(batch, heads, key_dim, value.shape[-1]) if initial_state is None else initial_state.float()
        output = torch.empty(batch, heads, sequence, value.shape[-1])
        for t in range(sequence):
            state = state * log_decay[:, :, t].exp()[..., None, None]
            remembered = (state * key[:, :, t].unsqueeze(-1)).sum(dim=-2)
            delta = (value[:, :, t] - remembered) * beta[:, :, t].unsqueeze(-1)
            state = state + key[:, :, t].unsqueeze(-1) * delta.unsqueeze(-2)
            output[:, :, t] = (state * query[:, :, t].unsqueeze(-1)).sum(dim=-2)
            state = round_state(state, mode)
        return output.transpose(1, 2).contiguous().to(input_dtype), state

    return scan


# ------------------------------------------------------------------------------------------------ L2: KV cache dtype
def q_fp8(x: torch.Tensor) -> torch.Tensor:
    return x.float().clamp(-448, 448).to(torch.float8_e4m3fn).float().to(x.dtype)


def q_bfp8(x: torch.Tensor) -> torch.Tensor:
    """Block float, 16 elements along the last dim share the exponent of their max, |q| <= 127 at step 2^(e-6) (matches the host packer)."""
    g = x.float().reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    e = torch.floor(torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(1e-30)))
    step = torch.exp2(e - 6)
    return ((g / step).round().clamp(-127, 127) * step).reshape(x.shape).to(x.dtype)


class _TorchProxy:
    """Stands in for ``torch`` inside ``tt/qsa.py``: the two attention matmuls get their second operand (K^T, then V: the cache) quantized."""

    mode = None
    calls = 0

    def __getattr__(self, name):
        return getattr(torch, name)

    def matmul(self, a, b):
        self.calls += 1
        if self.mode is not None:
            if self.mode == "fp8":
                b = q_fp8(b)
            elif self.calls % 2 == 1:  # scores = q @ key^T: the groups run along the head dim = dim -2 of key^T
                b = q_bfp8(b.transpose(-1, -2)).transpose(-1, -2)
            else:  # probabilities @ value: head dim last
                b = q_bfp8(b)
        return torch.matmul(a, b)


PROXY = _TorchProxy()
qsa_mod.torch = PROXY


def set_levers(gdn_state=None, kv=None):
    gdn_mod.gated_delta_chunked = serial_scan(gdn_state)
    PROXY.mode, PROXY.calls = kv, 0


def mixer(layer, blk, chunk):
    S = blk.shape[1]
    outs = []
    for lo in range(0, blk.shape[0], chunk):
        x = blk[lo : lo + chunk]
        PROXY.calls = 0
        if layer.kind == LINEAR:
            outs.append(layer.attention.forward(x, None)[0].float())
        else:
            rope = text_rope(CFG, batch=x.shape[0], length=S, dtype=torch.bfloat16)
            outs.append(layer.attention.forward(x, rope, causal_mask(x.shape[0], S, 0), state=None)[0].float())
    return torch.cat(outs)


def run_long(a):
    d = torch.load(a.dev)
    base = Qwen4Checkpoint(SNAPSHOT)
    out = dict(steps=d["steps"], users=a.users, layers={})
    for i in map(int, a.layers.split(",")):
        blk = d["blk_attn"][i].permute(1, 0, 2).contiguous()[: a.users]
        dev = d["attn_sum"][i].permute(1, 0, 2)[: a.users]
        layer = DecoderLayer.load(QuantSource(base, DEVICE_DTYPES), CFG, layer=i)
        kinds = (
            {"gdn_rne": (("rne", None)), "gdn_trunc": (("trunc", None))}
            if layer.kind == LINEAR
            else {"kv_fp8": (None, "fp8"), "kv_bfp8": (None, "bfp8")}
        )
        set_levers()
        t0 = time.time()
        ref = mixer(layer, blk, a.chunk)
        res = {"baseline_vs_device": pos_rel(dev, ref)}
        for name, (g, kv) in kinds.items():
            set_levers(g, kv)
            o = mixer(layer, blk, a.chunk)
            res[f"{name}_vs_baseline"] = pos_rel(ref, o)
            res[f"{name}_vs_device"] = pos_rel(dev, o)
            print(
                json.dumps(
                    dict(
                        layer=i,
                        lever=name,
                        secs=round(time.time() - t0, 1),
                        vs_baseline=sum(res[f"{name}_vs_baseline"]) / d["steps"],
                        vs_device=sum(res[f"{name}_vs_device"]) / d["steps"],
                        baseline_vs_device=sum(res["baseline_vs_device"]) / d["steps"],
                    )
                ),
                flush=True,
            )
        set_levers()
        out["layers"][i] = dict(kind=layer.kind, rel=res)
        Path(a.out).write_text(json.dumps(out))
        del layer


CHAINS = {  # name -> (gdn state rounding, kv format)
    "baseline": (None, None),
    "gdn_rne": ("rne", None),
    "gdn_trunc": ("trunc", None),
    "kv_fp8": (None, "fp8"),
    "kv_bfp8": (None, "bfp8"),
}


def run_chain(a):
    taps, tokens = load_taps(a.dev)
    hidden_dev = taps["hidden"]  # device final hidden of the baseline (kept for the record only)
    S = tokens.shape[1]
    base = Qwen4Checkpoint(SNAPSHOT)
    src = QuantSource(base, DEVICE_DTYPES)
    rope = text_rope(CFG, batch=32, length=S, dtype=torch.bfloat16)
    mask = causal_mask(32, S, 0)
    names = a.chains.split(",")
    h = {c: to_hidden(taps["R_in"][0]) for c in names}
    growth = []
    for i in range(CFG.num_hidden_layers):
        t0 = time.time()
        layer = DecoderLayer.load(src, CFG, layer=i)
        for c in names:
            set_levers(*CHAINS[c])
            h[c] = layer_forward(layer, h[c], tokens, rope, mask)
        row = dict(layer=i, kind=layer.kind, secs=round(time.time() - t0, 1))
        for c in names:
            if c != "baseline":
                row[f"rel_{c}"] = round(stats(h[c].float(), h["baseline"].float())[1], 5)
        growth.append(row)
        print(json.dumps(row), flush=True)
        del layer
    mixer_gr = GatedResidual(GatedResidualWeights.load(src, CFG, FINAL_MIXER_PREFIX, inject=False), CFG)
    head = QuantSource(base, {"lm_head": "bfp8"}).tensor(LM_HEAD_NAME).float()
    hb = mixer_gr.mix(h["baseline"])
    res = dict(
        layers=growth,
        S=S,
        device_hidden_vs_baseline_chain_rel=stats(hidden_dev.permute(1, 0, 2).float(), hb.float())[1],
    )
    raw = {}
    for c in names:
        if c != "baseline":
            raw[c] = compare(hb, mixer_gr.mix(h[c]), head, tokens)
            res[c] = summarize([raw[c]], first=8)
            print(c, json.dumps(res[c]), flush=True)
    if a.dump:  # per-position tensors, to pool several batches with ``pool``
        torch.save(raw, a.dump)
    Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["long", "chain", "pool"])
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0,1,2,3")
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--chains", default=",".join(CHAINS))
    ap.add_argument(
        "--dump", default=None, help="chain: torch file for the per-position comparison tensors of every lever"
    )
    a = ap.parse_args()
    torch.set_num_threads(6)
    if a.mode == "pool":  # --dev = dump files of several batches
        dumps = [torch.load(p) for p in a.dev]
        res = {c: summarize([d[c] for d in dumps], first=8) for c in dumps[0]}
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    elif a.mode == "long":
        a.dev = a.dev[0]
        run_long(a)
    else:
        run_chain(a)


if __name__ == "__main__":
    main()
