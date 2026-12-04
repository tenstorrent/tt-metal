# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Native bf16 run: the unmodified HF Qwen4MoeForCausalLM (all 40 layers) with bf16 weights AND bf16 activations on CPU
(as HF/vLLM run it on GPU, eager attention/experts), teacher-forced, vs the fp32 reference logits saved by
precision_study --save-ref. The checkpoint is bf16, so the weights are the checkpoint's own values. The 160M-row n-gram
table is a sparse mmap bf16 file with only the rows the test texts need filled (as validate_hf does for fp32).
  python -m models.autoports.qwen_qwen4_35b_a3b.tools.hf_bf16 --texts golden:REF.pt,reasoning:REF2.pt --n 512
"""
import argparse
import json
import os
import time

from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT, OUT, assert_no_ttnn, setup_torch

torch = setup_torch()
import torch.nn as nn  # noqa: E402

from models.autoports.qwen_qwen4_35b_a3b.reference import model as M  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.reference.validate_hf import ref_rows  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import PREFIX, Checkpoint  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tools.precision_study import kl_stats  # noqa: E402


def build(ckpt, table, rows_needed, sparse_path, dtype):
    from transformers import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextRotaryEmbedding

    cd = json.load(open(f"{CKPT}/config.json"))["text_config"]
    cd.pop("model_type", None)
    config = Qwen4MoeTextConfig(**cd)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    config.dtype = dtype
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(config)
    emb = model.model.layers[1].ple.ple_embedding.ngram_embedding
    nrows, dim = emb.weight.shape
    emb._parameters["weight"] = None
    model.to_empty(device="cpu")
    sd = {}
    for k in ckpt.weight_map:
        if k.startswith("mtp.") or k.startswith("model.visual") or "ngram_embedding.shard_" in k:
            continue
        name = "model." + k[len(PREFIX) :] if k.startswith(PREFIX) else k
        sd[name] = ckpt.get(k, dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if "ngram_embedding" not in m]
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config)
    assert not unexpected, unexpected
    assert set(missing) <= {"model.rotary_emb.inv_freq", "model.rotary_emb.original_inv_freq"}, missing
    del sd
    with open(sparse_path, "wb") as f:
        f.truncate(nrows * dim * 2)
    big = torch.from_file(sparse_path, shared=True, size=nrows * dim, dtype=dtype).view(nrows, dim)
    rows = torch.unique(rows_needed)
    big[rows] = table.lookup(rows).to(dtype)
    emb.weight = nn.Parameter(big, requires_grad=False)
    return model.eval(), config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True, help="name:ref_logits.pt,... (ids are stored in the ref file)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="/home/ubuntu/bringup/ref/hf_bf16.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    items = [t.split(":") for t in a.texts.split(",")]
    refs = {n: torch.load(p) for n, p in items}
    cfg = M.Cfg()
    ckpt = Checkpoint()
    table = ckpt.ngram_table()
    rows = torch.cat([ref_rows(cfg, ckpt, r["ids"]).flatten() for r in refs.values()])
    sparse = f"{OUT}/tmp/ngram_sparse_bf16_{os.getpid()}.bin"
    os.makedirs(f"{OUT}/tmp", exist_ok=True)
    t0 = time.time()
    model, _ = build(ckpt, table, rows, sparse, torch.bfloat16)
    print(f"built bf16 HF model in {time.time()-t0:.0f}s", flush=True)
    assert_no_ttnn()
    res = {}
    for n, r in refs.items():
        t0 = time.time()
        out = model(input_ids=r["ids"][None], use_cache=False).logits[0]
        dt = time.time() - t0
        res[n] = dict(kl_stats(r["logits"][16:], out.float()[16:]), time_s=dt)
        print(n, out.dtype, res[n], flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    os.remove(sparse)


if __name__ == "__main__":
    main()
