"""Phase-1 oracle (workstream V): fp32 CPU reference logits for image prompts, full 40-layer model.

Cases (deterministic synthetic images, ref/images, made by scripts/make_images.py): one image + a question + a
hand-written thinking/answer continuation (teacher-forced). Saved per case to <out>/<case>.pt:
  input_ids [L], P3 [3, L], delta, n_prompt, grid, img_emb [n_img, 2048] fp32 (HF tower fp32),
  scored positions = n_prompt-1 .. L-2 (the last prompt token predicts the first answer token, ...),
  logits fp16 [n_scored, V] at those positions, target_ids, ref_nll per scored position.
Layer-major over all cases (each layer loaded once).

  python -m models.autoports.qwen_qwen4_35b_a3b.reference.vision_oracle [--cases a,b] [--out DIR]
"""

import argparse
import json
import os
import time

from .common import CKPT, setup_torch

torch = setup_torch()
import torch.nn.functional as F  # noqa: E402

from . import model as M  # noqa: E402
from . import vision_ref as V  # noqa: E402
from .weights import Checkpoint  # noqa: E402

IMG_DIR = os.environ.get("QWEN4_VIS_IMAGES", os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/ref/images")

CASES = {
    "chart": ("img0_chart", "Which day had the most orders, and how many?",
              "\nThe bar chart titled \"Orders per day\" shows Mon 12, Tue 30, Wed 22, Thu 41 and Fri 17. The tallest "
              "bar is Thursday.\n</think>\n\nThursday had the most orders: 41.<|im_end|>"),
    "text": ("img1_text", "What does the code print, and which port does the server listen on?",
             "\nThe function returns the n-th Fibonacci number, so fib(10) is 55. The note says the server listens on "
             "port 8431 and retries 3 times.\n</think>\n\nIt prints 55, and the server listens on port 8431.<|im_end|>"),
    "shapes": ("img2_shapes", "How many red circles, green squares and blue triangles are there?",
               "\nThere is a row of three red circles at the top, two green squares in the middle and one blue "
               "triangle at the bottom.\n</think>\n\n3 red circles, 2 green squares and 1 blue triangle.<|im_end|>"),
    "table": ("img3_table", "Which region had the highest Q4 value, and what was it?",
              "\nThe Q4 column reads North 160, South 130, East 230, West 98. The largest is East.\n</think>\n\nEast, "
              "with 230.<|im_end|>"),
    "tall": ("img4_tall", "List the colors of the stripes from top to bottom.",
             "\nThe stripes from top to bottom are red, orange, yellow, green, blue and purple.\n</think>\n\nRed, "
             "orange, yellow, green, blue, purple.<|im_end|>"),
}  # fmt: skip


def build_case(processor, name):
    from PIL import Image

    img, q, ans = CASES[name]
    im = Image.open(f"{IMG_DIR}/{img}.png").convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    text = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    full = processor(text=[text + ans], images=[im], return_tensors="pt")
    n_prompt = processor(text=[text], images=[im], return_tensors="pt")["input_ids"].shape[1]
    return text, full, n_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--out", default=os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/ref/oracle")
    ap.add_argument("--layers", type=int, default=None)
    a = ap.parse_args()
    from transformers import AutoProcessor

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(CKPT, trust_remote_code=True)
    ckpt = Checkpoint()
    cfg = M.Cfg(num_layers=a.layers)
    table = ckpt.ngram_table()
    head = M.Head(cfg, ckpt)
    vis = V.load_visual(ckpt)
    cases = {}
    for name in a.cases.split(","):
        text, inp, n_prompt = build_case(processor, name)
        ids = inp["input_ids"][0]
        P3, delta = V.rope_index(ids, inp["mm_token_type_ids"][0], inp["image_grid_thw"])
        t1 = time.time()
        emb = V.image_embeds(vis, inp["pixel_values"], inp["image_grid_thw"]).float()
        x = head.embed[ids].clone()
        x[ids == V.IMAGE_TOKEN] = emb
        cases[name] = dict(ids=ids, P3=P3, delta=delta, n_prompt=n_prompt, grid=inp["image_grid_thw"].tolist()[0],
                           img_emb=emb, prompt_text=text, stream=x.repeat(1, cfg.hc), st={})  # fmt: skip
        print(f"{name}: L {ids.numel()} prompt {n_prompt} grid {cases[name]['grid']} delta {delta} "
              f"(vision {time.time() - t1:.1f}s)", flush=True)  # fmt: skip
    del vis
    for L in range(cfg.num_layers):
        tl = time.time()
        W = ckpt.layer(L)
        for name, c in cases.items():
            with V.Rope3D(c["P3"]):
                c["stream"] = M.run_layer(cfg, L, W, c["stream"], c["ids"], 0, c["st"], table)
            c["st"] = {}  # one prefill per case: the next layer starts from an empty state
        del W
        print(f"layer {L} {time.time() - tl:.1f}s (total {time.time() - t0:.0f}s)", flush=True)
    summary = {}
    for name, c in cases.items():
        ids, n_prompt = c["ids"], c["n_prompt"]
        pos = torch.arange(n_prompt - 1, ids.numel() - 1)
        lg = head.logits(c["stream"][pos])
        tgt = ids[pos + 1]
        nll = -F.log_softmax(lg.float(), -1).gather(1, tgt[:, None])[:, 0]
        top1 = lg.argmax(-1)
        torch.save(dict(input_ids=ids, P3=c["P3"], delta=c["delta"], n_prompt=n_prompt, grid=c["grid"],
                        img_emb=c["img_emb"], positions=pos, logits=lg.half(), target_ids=tgt, ref_nll=nll,
                        prompt_text=c["prompt_text"]), f"{a.out}/{name}.pt")  # fmt: skip
        summary[name] = dict(L=int(ids.numel()), n_prompt=int(n_prompt), grid=c["grid"], delta=c["delta"],
                             mean_nll=float(nll.mean()), top1_eq_target=float((top1 == tgt).float().mean()),
                             first_token=processor.tokenizer.decode([int(top1[0])]),
                             greedy_on_answer=processor.tokenizer.decode(top1.tolist()))  # fmt: skip
        print(name, json.dumps(summary[name]), flush=True)
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
