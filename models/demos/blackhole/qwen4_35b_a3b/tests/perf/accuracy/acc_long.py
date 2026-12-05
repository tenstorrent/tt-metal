# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Position-dependent suspects on a LONG real-text run (``run_acc_device.py --seg 0:4 --lean --tokens tokens_long.pt``), CPU only.

Same-input mixer unit per layer (oracle GDN / QSA mixer of the DEVICE block input vs the device all-reduce sum), relative error per position:
  * GDN layers: conv ring phase (position mod 4), fp32 state drift (error vs position up to the run length);
  * QSA layer: short context (all visible tokens are selected while the cache holds <= budget + ratio - 1 tokens), and the region beyond the
    indexer budget where the top-k selection starts to prune (``dense`` variant = selection switched off: shows the test is sensitive).

    nice -n 19 env -u TT_VISIBLE_DEVICES python acc_long.py --dev acc/dev_long_0_4.pt --out acc/long.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_oracle import pos_rel, variant_dtypes  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import QuantSource  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt import qsa as qsa_mod  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.layer import DecoderLayer  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.model import text_rope  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import causal_mask  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402


def mixer(layer, blk, chunk):
    """Oracle mixer of ``blk [32,S,H]`` (users in chunks: the QSA score matrix is S x S per head)."""
    S = blk.shape[1]
    outs = []
    for lo in range(0, 32, chunk):
        x = blk[lo : lo + chunk]
        if layer.kind == LINEAR:
            outs.append(layer.attention.forward(x, None)[0].float())
        else:
            rope = text_rope(CFG, batch=x.shape[0], length=S, dtype=torch.bfloat16)
            outs.append(layer.attention.forward(x, rope, causal_mask(x.shape[0], S, 0), state=None)[0].float())
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--variants", default="dev,orig")
    ap.add_argument("--only", type=int, default=None, help="a single layer")
    a = ap.parse_args()
    torch.set_num_threads(6)
    d = torch.load(a.dev)
    A, B = d["seg"]
    base = Qwen4Checkpoint(SNAPSHOT)
    budget = CFG.index_budget + CFG.index_compress_ratio - 1
    out = dict(steps=d["steps"], budget_tokens=budget, layers={})
    real_sel = qsa_mod.qsa_selected_token_mask
    for i in range(A, B) if a.only is None else [a.only]:
        blk = d["blk_attn"][i].permute(1, 0, 2).contiguous()  # [32,S,H] bf16
        dev = d["attn_sum"][i].permute(1, 0, 2)
        res, refs = {}, {}
        for v in a.variants.split(","):
            for dense in (False, True) if CFG.layer_types[i] != "linear_attention" and v == "dev" else (False,):
                t0 = time.time()
                qsa_mod.qsa_selected_token_mask = (
                    (lambda *x, **k: x[4]) if dense else real_sel
                )  # all visible tokens selected
                layer = DecoderLayer.load(QuantSource(base, variant_dtypes(v)), CFG, layer=i)
                ref = mixer(layer, blk, a.chunk)
                name = v + ("_dense" if dense else "")
                res[name] = pos_rel(dev, ref)
                refs[name] = ref
                print(
                    json.dumps(
                        dict(
                            layer=i,
                            kind=CFG.layer_types[i],
                            variant=name,
                            secs=round(time.time() - t0, 1),
                            rel_mean=sum(res[name]) / len(res[name]),
                        )
                    ),
                    flush=True,
                )
                del layer, ref
        if (
            "dev_dense" in refs
        ):  # how much the indexer selection changes the oracle mixer itself (sensitivity of this test)
            res["oracle_selection_vs_dense"] = pos_rel(refs["dev_dense"], refs["dev"])
        qsa_mod.qsa_selected_token_mask = real_sel
        out["layers"][i] = dict(kind=CFG.layer_types[i], rel=res)
        Path(a.out).write_text(json.dumps(out))
        del refs


if __name__ == "__main__":
    main()
