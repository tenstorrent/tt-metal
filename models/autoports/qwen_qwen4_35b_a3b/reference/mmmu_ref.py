# SPDX-License-Identifier: Apache-2.0
"""fp32 CPU reference for the MMMU subset served by tools/mmmu_eval.py (workstream V): per question the first answer
token's distribution (thinking off, the same prompt as the served request). Lets a served MMMU run be judged per
question (served answer letter == fp32 reference letter, where the reference is confident) instead of by score only.

  python -m models.autoports.qwen_qwen4_35b_a3b.reference.mmmu_ref --n 45 --out ~/qwen4_work/vision/ref/mmmu45_ref.json

Output JSON per question id: n_tokens, grids, top-10 (token, logprob) at the last prompt position, the logprob of
each option letter, ref letter (argmax over the option letters) and margin (nat, letter 1 vs letter 2).
Needs transformers >= 5.26 (qwen4 processor; ~/qwen4_work/vision/pylib) and the checkpoint.
"""

import argparse
import io
import json
import os
import time

from .common import CKPT, setup_torch

torch = setup_torch()
import torch.nn.functional as F  # noqa: E402

from . import model as M  # noqa: E402
from . import vision_ref as V  # noqa: E402
from .weights import Checkpoint  # noqa: E402


def build_msgs(r):
    """the served request's message (tools/mmmu_eval.build), with PIL images in place of data URLs"""
    from PIL import Image

    from models.autoports.qwen_qwen4_35b_a3b.tools import mmmu_eval as E

    content, opts = E.build(r)
    images, parts = [], []
    for p in content:
        if p["type"] == "image_url":
            import base64

            b = base64.b64decode(p["image_url"]["url"].split(",", 1)[1])
            images.append(Image.open(io.BytesIO(b)).convert("RGB"))
            parts.append({"type": "image"})
        else:
            parts.append(p)
    return [{"role": "user", "content": parts}], images, opts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/data/MMMU")
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--max-tokens", type=int, default=6000, help="skip questions longer than this (CPU memory)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoProcessor

    from models.autoports.qwen_qwen4_35b_a3b.tools import mmmu_eval as E

    t0 = time.time()
    rows = E.load(a.data)
    rows = rows[:: max(1, len(rows) // a.n)][: a.n] if a.n else rows
    processor = AutoProcessor.from_pretrained(CKPT, trust_remote_code=True)
    tok = processor.tokenizer
    ckpt = Checkpoint()
    cfg = M.Cfg()
    table = ckpt.ngram_table()
    head = M.Head(cfg, ckpt)
    vis = V.load_visual(ckpt)
    items = {}
    for r in rows:
        msgs, images, opts = build_msgs(r)
        text = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        inp = processor(text=[text], images=images or None, return_tensors="pt")
        ids = inp["input_ids"][0]
        if ids.numel() > a.max_tokens:
            print(f"{r['id']}: {ids.numel()} tokens > {a.max_tokens}, skipped", flush=True)
            continue
        x = head.embed[ids].clone()
        if images:
            P3, delta = V.rope_index(ids, inp["mm_token_type_ids"][0], inp["image_grid_thw"])
            emb = V.image_embeds(vis, inp["pixel_values"], inp["image_grid_thw"]).float()
            x[ids == V.IMAGE_TOKEN] = emb
            grids = inp["image_grid_thw"].tolist()
        else:
            n = ids.numel()
            P3, delta, grids = torch.arange(n).view(1, -1).expand(3, n).clone(), 0, []
        items[r["id"]] = dict(ids=ids, P3=P3, delta=delta, grids=grids, opts=opts, answer=r["answer"],
                              qtype=r["question_type"], stream=x.repeat(1, cfg.hc), tail=text[-80:])  # fmt: skip
        print(f"{r['id']}: {ids.numel()} tokens, grids {grids}", flush=True)
    del vis
    print(f"prompts ready: {len(items)} ({sum(int(v['ids'].numel()) for v in items.values())} tokens) "
          f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip
    for L in range(cfg.num_layers):
        tl = time.time()
        W = ckpt.layer(L)
        for it in items.values():
            with V.Rope3D(it["P3"]):
                it["stream"] = M.run_layer(cfg, L, W, it["stream"], it["ids"], 0, {}, table)
        del W
        print(f"layer {L} {time.time() - tl:.1f}s (total {time.time() - t0:.0f}s)", flush=True)
    out = {}
    for qid, it in items.items():
        lg = head.logits(it["stream"][-1:]).float()[0]
        lp = F.log_softmax(lg, -1)
        top = torch.topk(lp, 10)
        rec = dict(n_tokens=int(it["ids"].numel()), grids=it["grids"], delta=int(it["delta"]), answer=it["answer"],
                   qtype=it["qtype"], top10=[(tok.decode([int(i)]), float(v)) for v, i in zip(top.values, top.indices)],
                   prompt_tail=it["tail"])  # fmt: skip
        if it["qtype"] == "multiple-choice" and it["opts"]:
            letters = [chr(65 + i) for i in range(len(it["opts"]))]
            ll = {c: float(lp[tok.encode(c, add_special_tokens=False)[0]]) for c in letters}
            srt = sorted(ll.items(), key=lambda kv: -kv[1])
            rec.update(letter_lp=ll, ref_letter=srt[0][0], margin=srt[0][1] - (srt[1][1] if len(srt) > 1 else -1e9))
        out[qid] = rec
        print(qid, rec.get("ref_letter"), it["answer"], rec["top10"][:3], flush=True)
    os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.expanduser(a.out), "w"), indent=1)
    mc = [v for v in out.values() if "ref_letter" in v]
    acc = sum(v["ref_letter"] == v["answer"] for v in mc) / max(len(mc), 1)
    print(f"done {time.time() - t0:.0f}s; fp32 first-token letter accuracy on {len(mc)} MC questions: {acc:.3f}")


if __name__ == "__main__":
    main()
