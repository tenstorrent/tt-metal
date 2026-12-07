# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (no ttnn): layer-0 GDN inputs of the 32K long prompt for chip 0 (key heads 0-3, value heads 0-7) and fp32
reference states, for tests/test_gdn_long.py (the prefill GDN op over long prompts).
  PYTHONPATH=<tt-metal> /home/ubuntu/bringup/ref_env/bin/python models/autoports/qwen_qwen4_35b_a3b/tests/gdn_long_ref.py OUT.pt
OUT: q, k [N, 512], v [N, 1024] (conv + silu, fp32, before the L2 norm), g, beta [N, 8]; S_ref {n: [8, 128, 128]}
(fp32 inputs) and S_ref16 {n: ...} (q / k / v rounded to bf16, what the op is fed) at n in CKPT."""
import sys

import torch

from models.autoports.qwen_qwen4_35b_a3b.reference import model as M
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint

torch.set_num_threads(12)
SRC = "/home/ubuntu/bringup/ref/accuracy_tt/p16_decbuild/long_B1.pt"
N, CH = 32768, 2048
CKPT = (1024, 2048, 4096, 8192, 16384, 32768)
out = sys.argv[1]
ids = torch.tensor(torch.load(SRC, weights_only=False)["token_ids"][:N])
ck, cfg = Checkpoint(), M.Cfg()
head, W = M.Head(cfg, ck), ck.layer(0)
x, _ = M.gated_residual(cfg, head.embed_stream(ids), W, "attn_hyper_connection.", None)
st, qkv, g, beta = {}, [], [], []
for s0 in range(0, N, CH):
    rec = {}
    M.gdn(cfg, x[s0 : s0 + CH], W, st, rec=rec)
    qkv.append(rec["qkv_conv"])
    g.append(rec["g"])
    beta.append(rec["beta"])
qkv, g, beta = torch.cat(qkv), torch.cat(g), torch.cat(beta)
kd = cfg.lk_heads * cfg.lk_dim
q, k, v = qkv[:, :512], qkv[:, kd : kd + 512], qkv[:, 2 * kd : 2 * kd + 1024]
g, beta = g[:, :8].float(), beta[:, :8].float()
full_S = st["rec"][:8].clone()


def run(q, k, v):
    res, S0 = {}, None
    qh, kh = q.reshape(1, N, 4, 128).repeat_interleave(2, 2), k.reshape(1, N, 4, 128).repeat_interleave(2, 2)
    vh = v.reshape(1, N, 8, 128)
    p = 0
    for n in CKPT:
        _, S0 = M.torch_chunk_gated_delta_rule(
            qh[:, p:n],
            kh[:, p:n],
            vh[:, p:n],
            g=g[None, p:n],
            beta=beta[None, p:n],
            initial_state=S0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        res[n] = S0[0].clone()
        p = n
    return res


S_ref = run(q, k, v)
r = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
print("own fp32 run vs the layer's state (GQA mapping check):", r(S_ref[N], full_S))
S_ref16 = run(q.bfloat16().float(), k.bfloat16().float(), v.bfloat16().float())
for n in CKPT:
    print(f"n {n}: bf16 qkv vs fp32 S rel {r(S_ref16[n], S_ref[n]):.5f}")
torch.save(dict(q=q, k=k, v=v, g=g, beta=beta, S_ref=S_ref, S_ref16=S_ref16), out)
