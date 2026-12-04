# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Cross-check tt/mk/gdn_ref.py (the per-chip GDN decode oracle) against the official HF qwen4_moe GatedDeltaNet
module, run in the reference env (no ttnn):

  /home/ubuntu/bringup/ref_env/bin/python models/autoports/qwen_qwen4_35b_a3b/tests/gdn_hf_crosscheck.py

Builds Qwen4MoeTextGatedDeltaNet with layer 0's real weights (in_proj replaced by identity-like probing: we feed the
module's internals directly), runs the HF decode path (causal_conv1d_update, torch_recurrent_gated_delta_rule with
use_qk_l2norm_in_kernel, RMSNormGated) for 4 steps on all 32 heads, and compares each chip's shard with gdn_ref.
"""

import importlib.util
import json
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gdn_ref", os.path.join(HERE, "..", "tt", "mk", "gdn_ref.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

CK = "/home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"


def load_layer(idx):
    wm = json.load(open(f"{CK}/model.safetensors.index.json"))["weight_map"]
    pre = f"model.language_model.layers.{idx}.linear_attn."
    out = {}
    for k, f in wm.items():
        if k.startswith(pre) and "in_proj" not in k and "out_proj" not in k:
            with safe_open(f"{CK}/{f}", framework="pt") as h:
                out[k[len(pre) :]] = h.get_tensor(k).float()
    return out


def main():
    torch.manual_seed(0)
    cfg = json.load(open(f"{CK}/config.json"))
    tc = Qwen4MoeTextConfig(**cfg["text_config"])
    mod = M.Qwen4MoeTextGatedDeltaNet(tc, layer_idx=0).float()
    lw = load_layer(0)
    mod.conv1d.weight.data.copy_(lw["conv1d.weight"])
    mod.A_log.data.copy_(lw["A_log"])
    mod.dt_bias.data.copy_(lw["dt_bias"])
    mod.norm.weight.data.copy_(lw["norm.weight"])
    print("norm activation:", mod.norm.activation)
    B, steps = 3, 4
    conv = torch.randn(B, 8192, 3)
    S = torch.randn(B, 32, 128, 128) * 0.05
    convs = [conv.clone()]
    chip_state = [(conv.clone(), S.clone())]
    worst = 0.0
    hf_conv = torch.cat([torch.zeros(B, 8192, 1), conv], -1)  # HF conv_state may hold K=4 columns; oldest unused
    for t in range(steps):
        qkv = torch.randn(B, 8192) * 2
        z = torch.randn(B, 4096)
        a = torch.randn(B, 32) * 2
        b = torch.randn(B, 32) * 2
        # ---- HF path (Qwen4MoeTextGatedDeltaNet.forward body, seq_len = 1, with a cache) ----
        w = mod.conv1d.weight.squeeze(1)
        mixed = M.causal_conv1d_update(qkv[:, :, None], hf_conv, w, mod.conv1d.bias, activation=mod.activation)
        mixed = mixed.transpose(1, 2)
        q, k, v = torch.split(mixed, [2048, 2048, 4096], dim=-1)
        q = q.reshape(B, 1, 16, 128)
        k = k.reshape(B, 1, 16, 128)
        v = v.reshape(B, 1, 32, 128)
        beta = b[:, None].sigmoid()
        g = -mod.A_log.float().exp() * F.softplus(a[:, None].float() + mod.dt_bias)
        o, S = M.torch_recurrent_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=S, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        on = mod.norm(o.reshape(-1, 128), z.reshape(-1, 128)).reshape(B, 4096)
        # ---- oracle per chip ----
        new_states = []
        for c in range(4):
            cs = R.chip_slice(lw, c)
            x = torch.cat([qkv[:, 512 * c : 512 * c + 512], qkv[:, 2048 + 512 * c : 2048 + 512 * c + 512],
                           qkv[:, 4096 + 1024 * c : 4096 + 1024 * c + 1024], z[:, 1024 * c : 1024 * c + 1024],
                           a[:, 8 * c : 8 * c + 8], b[:, 8 * c : 8 * c + 8]], dim=1)  # fmt: skip
            cv, Sc = chip_state[-1][0], chip_state[-1][1]
            ch = torch.cat([cv[:, 512 * c : 512 * c + 512], cv[:, 2048 + 512 * c : 2048 + 512 * c + 512],
                            cv[:, 4096 + 1024 * c : 4096 + 1024 * c + 1024]], dim=1)  # fmt: skip
            out, nc, nS, _ = R.gdn_decode_ref(x, ch, Sc[:, 8 * c : 8 * c + 8], **cs)
            ref = on[:, 1024 * c : 1024 * c + 1024]
            e1 = (out - ref).abs().max().item()
            e2 = (nS - S[:, 8 * c : 8 * c + 8]).abs().max().item()
            hc = hf_conv[:, :, 1:]
            e3 = (nc - torch.cat([hc[:, 512 * c : 512 * c + 512], hc[:, 2048 + 512 * c : 2048 + 512 * c + 512],
                                  hc[:, 4096 + 1024 * c : 4096 + 1024 * c + 1024]], 1)).abs().max().item()  # fmt: skip
            print(f"step {t} chip {c}: out {e1:.3g} (|ref| max {ref.abs().max():.3g})  state {e2:.3g}  conv {e3:.3g}")
            worst = max(worst, e1, e2, e3)
        chip_state.append((hf_conv[:, :, 1:].clone(), S.clone()))
    print("WORST", worst)
    sys.exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    main()
