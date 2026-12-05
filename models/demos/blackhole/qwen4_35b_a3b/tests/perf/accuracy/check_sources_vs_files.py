# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Bit comparison of ``QuantSource`` (host packer round trip of the checkpoint) with the converter FILES (dequantized), CPU only.

    env -u TT_VISIBLE_DEVICES python check_sources_vs_files.py <root> <layer> [<layer> ...]

Dense: gdn_in z / gdn_out (GDN layer) or qsa_out (QSA layer) / shared_down; routed experts: the first 8 experts of chip 0 through ``unpack_experts``.
Prints per tensor: max |difference| (0 = identical) and the dtype of the checkpoint tensor.
"""

import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.convert import store  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.convert.check import unpack_experts  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import device_source  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402


def main():
    root, layers = Path(sys.argv[1]), [int(x) for x in sys.argv[2:]]
    base = Qwen4Checkpoint(SNAPSHOT)
    dev = device_source(base)
    for L in layers:
        unit = root / f"layer{L:02d}"
        p = f"model.language_model.layers.{L}"
        gdn = CFG.layer_types[L] == "linear_attention"
        rows = []
        if gdn:
            s = CFG.gdn_value_width // 4
            qk = CFG.gdn_qk_width // 4
            gin = store.load_torch(unit, "gdn_in")
            z_file = torch.cat([gin[c][:, 2 * qk + s : 2 * qk + 2 * s] for c in range(4)], 1)  # [in, z]
            rows.append(
                (
                    "gdn z",
                    z_file,
                    dev.tensor(f"{p}.linear_attn.in_proj_z.weight").t().float(),
                    base.tensor(f"{p}.linear_attn.in_proj_z.weight").dtype,
                )
            )
            out_file = torch.cat([v for _, v in sorted(store.load_torch(unit, "gdn_out").items())], 0)
            rows.append(
                (
                    "gdn out_proj",
                    out_file,
                    dev.tensor(f"{p}.linear_attn.out_proj.weight").t().float(),
                    base.tensor(f"{p}.linear_attn.out_proj.weight").dtype,
                )
            )
        else:
            qo = store.load_torch(unit, "qsa_out")
            out_file = torch.cat([qo[h] for h in range(CFG.qsa_geometry(4).kv_tp)], 0)
            rows.append(
                (
                    "qsa o_proj",
                    out_file,
                    dev.tensor(f"{p}.self_attn.o_proj.weight").t().float(),
                    base.tensor(f"{p}.self_attn.o_proj.weight").dtype,
                )
            )
        sd = torch.cat([v for _, v in sorted(store.load_torch(unit, "shared_down").items())], 0)
        rows.append(
            (
                "shared down",
                sd,
                dev.tensor(f"{p}.mlp.shared_expert.down_proj.weight").t().float(),
                base.tensor(f"{p}.mlp.shared_expert.down_proj.weight").dtype,
            )
        )
        t0 = time.time()
        p01, p2 = store.load_torch(unit, "experts_w0_w1")[0], store.load_torch(unit, "experts_w2")[0]
        lay = CFG.moe_layout(4, 4)
        (e0, e1), (a, b) = lay.chip_slice(0)
        w0, w1, w2 = unpack_experts(p01, p2, CFG.hidden_size, b - a, 8)
        n = 8
        gu = dev.tensor_slice(f"{p}.mlp.experts.gate_up_proj", (slice(e0, e0 + n), slice(None), slice(None))).float()
        dn = dev.tensor_slice(f"{p}.mlp.experts.down_proj", (slice(e0, e0 + n), slice(None), slice(None))).float()
        big_i = CFG.expert_intermediate_size
        rows.append(
            (
                "experts gate",
                w0[:n],
                gu[:, :big_i].transpose(1, 2),
                base.tensor_slice(f"{p}.mlp.experts.gate_up_proj", (slice(0, 1), slice(None), slice(None))).dtype,
            )
        )
        rows.append(("experts up", w1[:n], gu[:, big_i:].transpose(1, 2), None))
        rows.append(("experts down", w2[:n], dn.transpose(1, 2), None))
        for name, f, q, dt in rows:
            print(
                f"layer {L:2d} {name:13s} max|file - quantsource| = {float((f.float() - q).abs().max()):.3g}  (max|w| {float(q.abs().max()):.3g}; ckpt dtype {dt})",
                flush=True,
            )
        print(f"layer {L} expert unpack+quant {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
