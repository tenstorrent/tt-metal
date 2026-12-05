# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Final integration validation, text level (teacher forced, CPU only): the DEVICE final hidden of the all-defaults model vs
  base    the earlier device baseline run on the same tokens (the cumulative gate: dNLL CI upper <= +0.01, KL <= 0.03),
  dev     the free-running oracle with the device-format weights (device vs oracle = assembly),
  orig    the free-running oracle with the original bf16 weights and the checkpoint LM head.

``chains``: the two oracle chains of one batch from the embedding residual in the segment taps, final mixed hidden stored in a file.
``compare``: paired statistics (``acc_levers_text.summarize``: cluster bootstrap over (batch, user)) of every pair over the listed batches.

    nice -n 19 env -u TT_VISIBLE_DEVICES python acc_final.py chains --dev acc/sw_base_main_0_17.pt ... --out acc/final_chain_main.pt
    python acc_final.py compare --batches '[{"defaults": [files], "base": [files], "chains": "acc/final_chain_main.pt"}]' --out acc/final.json
"""

import argparse
import json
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
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_levers_text import (  # noqa: E402
    compare,
    load,
    summarize,
)
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_oracle import (  # noqa: E402
    layer_forward,
    load_taps,
    to_hidden,
)
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import (  # noqa: E402
    DEVICE_DTYPES,
    QuantSource,
)
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual, GatedResidualWeights  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.layer import DecoderLayer  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.model import text_rope  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import causal_mask  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402


def run_chains(a):
    taps, tokens = load_taps(a.dev)
    S = tokens.shape[1]
    base = Qwen4Checkpoint(SNAPSHOT)
    srcs = {"orig": base, "dev": QuantSource(base, DEVICE_DTYPES)}
    rope = text_rope(CFG, batch=32, length=S, dtype=torch.bfloat16)
    mask = causal_mask(32, S, 0)
    h = {c: to_hidden(taps["R_in"][0]) for c in srcs}
    for i in range(CFG.num_hidden_layers):
        t0 = time.time()
        for c, src in srcs.items():
            layer = DecoderLayer.load(src, CFG, layer=i)
            h[c] = layer_forward(layer, h[c], tokens, rope, mask)
            del layer
        print(f"layer {i} {time.time() - t0:.1f}s", flush=True)
    out = {"tokens": tokens}
    for c, src in srcs.items():
        mixer = GatedResidual(GatedResidualWeights.load(src, CFG, FINAL_MIXER_PREFIX, inject=False), CFG)
        out[c] = mixer.mix(h[c])
    torch.save(out, a.out)


def run_compare(a):
    torch.set_num_threads(6)
    base = Qwen4Checkpoint(SNAPSHOT)
    head_dev = QuantSource(base, {"lm_head": "bfp8"}).tensor(LM_HEAD_NAME).float()
    head_orig = base.tensor(LM_HEAD_NAME).float()
    parts = {}
    for b in json.loads(a.batches):
        pairs = {}
        hd = hb = None
        if b.get("defaults"):
            tk, hd = load(b["defaults"])
        if b.get("base"):
            tb, hb = load(b["base"])
            if hd is not None:
                assert torch.equal(tk, tb), "defaults and baseline runs used different tokens"
                pairs["defaults_vs_base"] = (hb, head_dev, hd)
            tk = tb
        if b.get("chains"):
            ch = torch.load(b["chains"])
            assert torch.equal(tk, ch["tokens"])
            if hd is not None:
                pairs["defaults_vs_dev_oracle"] = (ch["dev"], head_dev, hd)
                pairs["defaults_vs_orig_oracle"] = (ch["orig"], head_orig, hd)
            if hb is not None:
                pairs["base_vs_dev_oracle"] = (ch["dev"], head_dev, hb)
                pairs["base_vs_orig_oracle"] = (ch["orig"], head_orig, hb)
        for name, (hbase, hbase_head, hlever) in pairs.items():
            parts.setdefault(name, []).append(compare(hbase, hlever, head_dev, tk, head_b=hbase_head))
    res = {name: summarize(p, a.first, a.boot) for name, p in parts.items()}
    res["batches"] = {name: len(p) for name, p in parts.items()}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["chains", "compare"])
    ap.add_argument("--dev", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches")
    ap.add_argument("--first", type=int, default=8)
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    if a.mode == "chains":
        torch.set_num_threads(6)
        run_chains(a)
    else:
        run_compare(a)


if __name__ == "__main__":
    main()
