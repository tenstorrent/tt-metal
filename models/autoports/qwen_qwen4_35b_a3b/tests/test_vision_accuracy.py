# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Image input on the generator path vs the fp32 oracle (workstream V, F3 / F4). Needs QWEN4_VISION=1 for image rows.

Oracle: reference/vision_oracle.py -> <ref>/<case>.pt (input_ids with expanded <|image_pad|>, P3, delta, n_prompt,
img_emb (HF tower fp32), positions = n_prompt-1 .. L-2, logits fp16, target_ids).
Per row: the prompt (0 .. n_prompt-1) is prefilled as served (1024-token chunks resuming from the GDN state block the
previous chunk wrote; chunk cuts fall inside the image runs), with the image rows from --enc host (tt/vision_host fp32,
the served path) or oracle (the oracle's own rows); then every answer token is fed by a traced decode step (host
logits), so decode runs with the slot's RoPE offset (= delta). Scored: KL(oracle || device) and top-1 agreement at every
oracle position.

--B 1: cases one after another in slot 0. --B N (N > 1): every case in its own slot plus --text-rows text-only rows
(the same token streams with the image runs removed), all decoded together: rows with different offsets (and 0) in one
batch, and image rows next to text rows.
--dump-text PATH: save the text rows' logits (F4: run once with QWEN4_VISION=0 and once with =1, then compare with
--compare A B: bitwise equal = the text path is unchanged by the flag).

Run: QWEN4_VISION=1 tools/devjob.sh vis_acc 3600 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_vision_accuracy \
       --B 1 --cases chart,text,shapes,table,tall
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

REF = os.environ.get("QWEN4_VIS_ORACLE", os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/ref/oracle")
IMAGE_TOKEN = 248056


def strip_images(ids):
    return [t for t in ids if t != IMAGE_TOKEN]


def compare(a, b):
    A, B = torch.load(a), torch.load(b)
    res = {}
    for k in A:
        same = k in B and A[k]["positions"] == B[k]["positions"] and torch.equal(A[k]["logits"], B[k]["logits"])
        res[k] = bool(same)
    print(json.dumps(res))
    return all(res.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--cases", default="chart,text,shapes,table,tall")
    ap.add_argument("--enc", default="host", choices=["host", "oracle", "device"])
    ap.add_argument("--text-rows", type=int, default=1, help="--B > 1: text-only rows added to the batch")
    ap.add_argument("--chunk", type=int, default=1024, help="prefill chunk (served: 1024-token blocks)")
    ap.add_argument("--out", default=os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/results/f3")
    ap.add_argument("--dump-text", default=None)
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--text-only", action="store_true", help="only the text rows (F4 / flag-off vs RC1), any flag")
    a = ap.parse_args()
    if a.compare:
        raise SystemExit(0 if compare(*a.compare) else 1)

    import ttnn
    from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_accuracy import MAXB, Row
    from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import Alloc, mstate, specs
    from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
    from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    vision = os.environ.get("QWEN4_VISION", "0") == "1"
    os.makedirs(a.out, exist_ok=True)
    cases = a.cases.split(",")
    refs = {c: torch.load(f"{REF}/{c}.pt") for c in cases}
    enc = None
    if vision and a.enc in ("host", "device") and not a.text_only:
        from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT
        from models.autoports.qwen_qwen4_35b_a3b.tt import vision_host as VH

        enc = VH.Qwen4VisionHost.from_checkpoint(os.environ.get("QWEN4_CKPT", CKPT))
    # rows: (name, ids, n_prompt, mm-or-None)
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    dev_rows = {}
    if enc is not None and a.enc == "device":  # E3: the device tower encodes every image before the LLM loads
        from models.autoports.qwen_qwen4_35b_a3b.tt import vision_tt as VT

        t0 = time.time()
        venc = VT.Qwen4VisionTT(mesh, enc)
        for c in cases:
            dev_rows[c] = enc_rows(venc, c, refs[c])
        venc.close()
        print(f"[vis_acc] device encoder: {len(cases)} images in {time.time() - t0:.0f} s", flush=True)
    specs_rows = []
    for c in cases:
        r = refs[c]
        ids = r["input_ids"].tolist()
        if vision and not a.text_only:
            emb = r["img_emb"]
            if enc is not None:
                emb_h = dev_rows[c] if c in dev_rows else enc_rows(enc, c, r)
                d_ = emb_h - emb
                print(f"[vis_acc] {c}: {a.enc} encoder vs oracle rows max|d| {float(d_.abs().max()):.2e} "
                      f"rel {float(d_.norm() / emb.norm()):.2e}")  # fmt: skip
                emb = emb_h
            img_pos = torch.nonzero(r["input_ids"] == IMAGE_TOKEN).reshape(-1)
            specs_rows.append((c, ids, int(r["n_prompt"]), dict(P3=r["P3"], img_pos=img_pos, img_emb=emb,
                                                                delta=int(r["delta"]))))  # fmt: skip
    text_rows = []
    for k in range(a.text_rows if (a.B > 1 or not vision) else 0):
        c = cases[k % len(cases)]
        ids = strip_images(refs[c]["input_ids"].tolist())
        text_rows.append((f"text_{c}", ids, int(refs[c]["n_prompt"]) - int((refs[c]["input_ids"] == IMAGE_TOKEN).sum()), None))
    if not vision or a.text_only:  # F4 / no-regression runs: only text rows
        specs_rows = []
        text_rows = [(f"text_{c}", strip_images(refs[c]["input_ids"].tolist()),
                      int(refs[c]["n_prompt"]) - int((refs[c]["input_ids"] == IMAGE_TOKEN).sum()), None) for c in cases]  # fmt: skip
    allrows = specs_rows + text_rows
    B = a.B
    batches = [[r] for r in allrows] if B == 1 else [allrows[i : i + B] for i in range(0, len(allrows), B)]
    maxlen = max(max(len(r[1]) for r in allrows), max(GC.PREFILL_BUCKETS))
    need = sum(-(-(len(r[1]) + 64) // GC.VB) + 6 for r in allrows) + 8
    results, text_dump = {}, {}
    try:
        t0 = time.time()
        gen = Qwen4Generator(mesh, max_batch_size=B, max_seq_len=-(-(maxlen + 64) // GC.VB) * GC.VB)
        gen.allocate(specs(need), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        print(f"[vis_acc] generator B={B} ready in {time.time() - t0:.0f} s (vision={vision})", flush=True)
        for batch in batches:
            alloc = Alloc(need)
            rows = {}
            for s, (name, ids, n_prompt, mm) in enumerate(batch):
                r = Row(name, ids, list(range(n_prompt - 1, len(ids) - 1)), n_prompt, alloc)
                r.mm = mm
                rows[s] = r
            # prefill each row (chunks of a.chunk tokens, state block hand-off as served)
            for s, r in rows.items():
                cuts = list(range(0, r.p0, a.chunk)) + [r.p0]
                for k, (s0, e) in enumerate(zip(cuts[:-1], cuts[1:])):
                    final = e == r.p0
                    win = r.wins[k % 2]
                    ms = mstate(B, {0: (r.state if s0 > 0 else [0, 0, 0], win, None)})  # row index 0 (one row per prefill call), not the slot
                    ms.intermediate_prefill_mask = torch.tensor([not final])
                    toks = torch.tensor(r.ids[:e]).reshape(1, -1)
                    mm = None
                    if r.mm is not None:
                        mm = [dict(P3=r.mm["P3"][:, :e], img_pos=r.mm["img_pos"], img_emb=r.mm["img_emb"],
                                   embed=gen.embed, delta=r.mm["delta"])]  # fmt: skip
                    out = gen.prefill(toks, [s0], [e], r.pt, [s], ms, None, [not final], **({"mm": mm} if mm is not None else {}))
                    r.state = win
                r.record(r.p0 - 1, out[0].float().reshape(-1))
            pt = torch.zeros(B, MAXB, dtype=torch.int32)
            for s, r in rows.items():
                pt[s] = r.pt[0]
            cur = {s: r.p0 for s, r in rows.items()}
            steps = 0
            while True:
                live = {s: p for s, p in cur.items() if p < len(rows[s].ids) - 1}
                if not live:
                    break
                tok = torch.zeros(B, 1, dtype=torch.int64)
                pos = torch.full((B,), -1, dtype=torch.int64)
                for s, p in live.items():
                    tok[s, 0], pos[s] = rows[s].ids[p], p
                h = gen.decode(tok, pos, pt, None, reload_inputs=True, reload_page_table=steps == 0,
                               reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
                for s, p in live.items():
                    rows[s].record(p, h["logits"][s].float())
                    cur[s] = p + 1
                steps += 1
            for s, r in rows.items():
                lg = torch.stack(r.logits).float()
                if r.mm is not None:
                    ref = refs[r.case]
                    rl = ref["logits"].float()
                    assert r.pos == ref["positions"].tolist(), (r.pos[:3], ref["positions"][:3])
                    lp, lq = F.log_softmax(rl, -1), F.log_softmax(lg, -1)
                    kl = (lp.exp() * (lp - lq)).sum(-1)
                    t1 = (rl.argmax(-1) == lg.argmax(-1)).float()
                    res = dict(B=B, slot=s, n=len(r.pos), kl_mean=float(kl.mean()), kl_max=float(kl.max()),
                               kl_first=float(kl[0]), top1=float(t1.mean()), top1_first=bool(t1[0]),
                               delta=r.mm["delta"], enc=a.enc)  # fmt: skip
                    results[f"{r.case}_B{B}_s{s}"] = res
                    print(f"[vis_acc] {r.case} B={B} slot {s}: {json.dumps(res)}", flush=True)
                else:
                    text_dump[r.case] = dict(positions=r.pos, logits=torch.stack(r.logits))
    finally:
        close_mesh(mesh)
    tag = f"B{B}_{a.enc}_vis{int(vision)}"
    json.dump(results, open(f"{a.out}/vis_acc_{tag}.json", "w"), indent=1)
    if a.dump_text:
        torch.save(text_dump, a.dump_text)
        print(f"[vis_acc] text rows' logits -> {a.dump_text}")


IMAGES = {"chart": "img0_chart", "text": "img1_text", "shapes": "img2_shapes", "table": "img3_table", "tall": "img4_tall"}
IMG_DIR = os.environ.get("QWEN4_VIS_IMAGES", os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/ref/images")


def enc_rows(enc, case, ref):
    """the served host encoder on the case's image (pixels from the checkpoint's processor, as vLLM's processor
    produces them); the grid must equal the oracle's"""
    pxf = os.path.join(os.path.dirname(IMG_DIR), "pixels", f"{case}.pt")  # the processor's output, saved by the kit
    if os.path.exists(pxf):  # (the device python env cannot load the checkpoint's processor: it needs xgrammar)
        o = torch.load(pxf)
        assert o["image_grid_thw"].tolist()[0] == list(ref["grid"]), (o["image_grid_thw"], ref["grid"])
        return enc(o["pixel_values"].to(torch.bfloat16), o["image_grid_thw"]).float()
    from PIL import Image
    from transformers import AutoProcessor

    from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT

    global _PROC
    if "_PROC" not in globals():
        _PROC = AutoProcessor.from_pretrained(os.environ.get("QWEN4_CKPT", CKPT), trust_remote_code=True)
    o = _PROC.image_processor(images=[Image.open(f"{IMG_DIR}/{IMAGES[case]}.png").convert("RGB")], return_tensors="pt")
    assert o["image_grid_thw"].tolist()[0] == list(ref["grid"]), (o["image_grid_thw"], ref["grid"])
    return enc(o["pixel_values"].to(torch.bfloat16), o["image_grid_thw"]).float()  # vLLM hands bf16 pixels to the model


if __name__ == "__main__":
    main()
