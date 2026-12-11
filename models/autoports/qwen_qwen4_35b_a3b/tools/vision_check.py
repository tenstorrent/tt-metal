"""F1 / F2 (workstream V, CPU only): the served host vision path vs the HF oracle.

F1 encoder: tt/vision_host.Qwen4VisionHost (self-contained torch) vs HF Qwen4MoeVisionModel fp32 eager
    (reference/vision_ref.load_visual) on the test images: fp32 eager (must be ~exact), fp32 sdpa, bf16 sdpa
    (serving candidates: error + time per image).
F2 positions: tt/vision_host.rope_index vs HF get_rope_index (single image, two images, image first / last, text only,
    odd grids); mrope_cos_sin32 vs the oracle's interleaved M-RoPE (first 32 of 64 columns) and, for text-only
    positions, bitwise vs qsa_ref.rope_cos_sin (the device's table).

Run with the oracle env (transformers 5.26): scripts/env.sh;  python -m models.autoports.qwen_qwen4_35b_a3b.tools.vision_check
"""

import argparse
import json
import os
import time

import torch

from models.autoports.qwen_qwen4_35b_a3b.reference import model as M
from models.autoports.qwen_qwen4_35b_a3b.reference import vision_ref as V
from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT, setup_torch
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tt import vision_host as VH
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R

IMG_DIR = os.environ.get("QWEN4_VIS_IMAGES", os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/ref/images")
IMAGES = ["img0_chart", "img1_text", "img2_shapes", "img3_table", "img4_tall"]


def f2(processor, out):
    from PIL import Image

    ims = {n: Image.open(f"{IMG_DIR}/{n}.png").convert("RGB") for n in IMAGES}
    cases = {
        "one": ["T", "img0_chart", "T"],
        "two": ["T", "img3_table", "T", "img2_shapes", "T"],
        "first": ["img4_tall", "T"],
        "tall_wide": ["img4_tall", "img1_text", "T"],
        "text": ["T"],
    }
    res = {}
    for name, parts in cases.items():
        content, imgs = [], []
        for p in parts:
            if p == "T":
                content.append({"type": "text", "text": "Look at this and answer briefly."})
            else:
                content.append({"type": "image"})
                imgs.append(ims[p])
        text = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                             tokenize=False)  # fmt: skip
        inp = processor(text=[text], images=imgs or None, return_tensors="pt")
        ids = inp["input_ids"][0]
        grids = inp["image_grid_thw"].tolist() if imgs else []
        P3, d = VH.rope_index(ids, grids)
        if imgs:
            P3h, dh = V.rope_index(ids, inp["mm_token_type_ids"][0], inp["image_grid_thw"])
        else:
            P3h, dh = torch.arange(ids.numel()).view(1, -1).expand(3, -1), 0
        c32, s32 = VH.mrope_cos_sin32(P3)
        cfg = M.Cfg()
        ch, sh = V.mrope_cos_sin(cfg, P3h)
        r = dict(L=int(ids.numel()), grids=grids, pos_equal=bool(torch.equal(P3, P3h)), delta=d, hf_delta=dh,
                 cos_equal=bool(torch.equal(c32, ch[:, :32]) and torch.equal(s32, sh[:, :32])),
                 cos_dup=bool(torch.equal(ch[:, :32], ch[:, 32:])))  # fmt: skip
        if not imgs:
            ct, st = R.rope_cos_sin(torch.arange(ids.numel()))
            r["text_bitwise_device_table"] = bool(torch.equal(ct, c32) and torch.equal(st, s32))
        res[name] = r
        print("F2", name, r, flush=True)
    out["F2"] = res


def f1(processor, out, dtypes):
    from PIL import Image

    ckpt = Checkpoint()
    hf = V.load_visual(ckpt)
    res = {}
    hosts = {}
    for tag in dtypes:
        dt, attn = {"fp32_eager": (torch.float32, "eager"), "fp32_sdpa": (torch.float32, "sdpa"),
                    "bf16_sdpa": (torch.bfloat16, "sdpa")}[tag]  # fmt: skip
        hosts[tag] = VH.Qwen4VisionHost.from_checkpoint(CKPT, dtype=dt, attn=attn)
    for n in IMAGES:
        im = Image.open(f"{IMG_DIR}/{n}.png").convert("RGB")
        o = processor.image_processor(images=[im], return_tensors="pt")
        pv, g = o["pixel_values"], o["image_grid_thw"]
        t0 = time.time()
        ref = V.image_embeds(hf, pv, g).float()
        r = dict(grid=g.tolist()[0], tokens=int(ref.shape[0]), hf_s=time.time() - t0)
        for tag, h in hosts.items():
            t0 = time.time()
            y = h(pv, g).float()
            dt = time.time() - t0
            err = (y - ref).abs()
            r[tag] = dict(s=dt, maxabs=float(err.max()), rel=float(err.norm() / ref.norm()),
                          cos_min=float(torch.nn.functional.cosine_similarity(y, ref, dim=-1).min()))  # fmt: skip
        res[n] = r
        print("F1", n, r, flush=True)
    out["F1"] = res


def main():
    setup_torch()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/results/f1f2_vision_check.json")
    ap.add_argument("--skip-f1", action="store_true")
    ap.add_argument("--dtypes", default="fp32_eager,fp32_sdpa,bf16_sdpa")
    a = ap.parse_args()
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(CKPT, trust_remote_code=True)
    out = {}
    f2(processor, out)
    if not a.skip_f1:
        f1(processor, out, a.dtypes.split(","))
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
