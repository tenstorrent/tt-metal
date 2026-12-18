#!/usr/bin/env python3
"""Host-only: the fp32 reference with every weight the device stores as bfp8 rounded to bfp8 (round-to-nearest,
16-element groups along N of W^T), on the short golden prompt -> KL / top-1 vs the fp32 golden. The accuracy floor
that bfp8 weight storage alone sets. No device."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, HERE)
from host_quant_probe import bfp8  # noqa: E402
from qwen4_ref import Qwen4Ref  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/short.pt"
BF16_KEEP = ("gate.weight", "shared_expert_gate.weight")  # router: bf16 on device (exact)
QUANT = (
    "input_mix_weight_down",
    "input_mix_weight_up",
    "block_inject_weight",
    "in_proj_",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "index_qk_proj",
    "o_proj",
    "shared_expert.",
    "key_proj",
    "value_proj",
    "lm_head",
)


HC = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")


def bf16(t):
    return t.bfloat16().float()


def quant(name, t):
    """bf16all: every stored weight rounded to bf16; hcbf16: bfp8 except the HC weights in bf16."""
    if MODE == "bf16all" or (MODE == "hcbf16" and any(h in name for h in HC)):
        return bf16(t)
    return bfp8(t)


class LazyQ:
    def __init__(self, t):
        self.t = t
        self.shape = t.shape

    def __getitem__(self, e):
        return bf16(self.t[e]) if MODE == "bf16all" else bfp8(self.t[e])


MODE = sys.argv[1] if len(sys.argv) > 1 else "all"  # all | experts | dense | <comma list of name fragments>


def want_dense(name):
    if MODE == "experts":
        return False
    if MODE in ("all", "dense", "bf16all", "hcbf16"):
        return True
    return any(f in name for f in MODE.split(","))


class Q(Qwen4Ref):
    def W(self, name):
        full = self.p + name if not name.startswith("lm_head") else name
        if full in self._cache:
            return self._cache[full]
        t = self.w.get(full).float()
        if any(q in name for q in QUANT) and not name.endswith(BF16_KEEP) and t.dim() == 2 and want_dense(name):
            t = quant(name, t)
        self._cache[full] = t
        return t

    def raw(self, name):
        t = super().raw(name)
        if (name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj")) and MODE in (
            "all",
            "experts",
            "bf16all",
            "hcbf16",
        ):
            return LazyQ(t)
        return t


def main():
    gold = torch.load(GOLD)
    m = Q(threads=12)
    st = m.new_state()
    lg = m.forward(gold["tokens"], st, logits_positions="all")
    ref = gold["logits"]
    lp, lq = torch.log_softmax(ref.double(), -1), torch.log_softmax(lg.double(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top1 = (ref.argmax(-1) == lg.argmax(-1)).float().mean()
    print(
        f"[{MODE}] bfp8-weights host model vs fp32: KL mean {kl.mean():.5f} p95 {kl.quantile(0.95):.5f} max {kl.max():.4f} "
        f"top1 {top1:.4f} (n={kl.numel()})"
    )
    torch.save(lg, f"/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/short_bfp8host_{MODE}_logits.pt")


if __name__ == "__main__":
    main()
