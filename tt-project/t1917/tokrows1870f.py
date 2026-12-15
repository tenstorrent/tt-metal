"""task 1917 (update 7578.7 item 2): which token is row 63 of the Flash voice job's prompt rows (task 1870's dump, read only).
Text side of a voice arm (task 1870, gen1870.py:295): "<Audio 1>: ", then per picture "<Picture i>: ", <|vision_start|>,
N x <|image_pad|>, <|vision_end|>, then the prompt; no chat template, no special tokens.
tokrows1870f.py <tokenizer dir> <prompt file> <text-state.pt> <rows a,b,c> [<pads per picture> <grid columns>]"""
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
prompt = Path(sys.argv[2]).read_text().strip()
st = torch.load(sys.argv[3], map_location="cpu", weights_only=False)
st = st.get("values", st)
tt = [int(v) for v in st["text_token_tags"].flatten().tolist()]
want = [int(v) for v in sys.argv[4].split(",")]
npad = int(sys.argv[5]) if len(sys.argv) > 5 else 1008
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 42
ids, tags, where = [], [], []
lab = tok("<Audio 1>: ", add_special_tokens=False)["input_ids"]
ids += lab
tags += [1] * len(lab)
where += ["label of audio 1"] * len(lab)
for p in (1, 2):
    lab = tok(f"<Picture {p}>: ", add_special_tokens=False)["input_ids"]
    ids += lab
    tags += [1] * len(lab)
    where += [f"label of picture {p}"] * len(lab)
    ids += [tok.convert_tokens_to_ids("<|vision_start|>")] + [tok.convert_tokens_to_ids("<|image_pad|>")] * npad + [tok.convert_tokens_to_ids("<|vision_end|>")]
    tags += [0] * (npad + 2)
    where += [f"picture {p} start"] + [f"picture {p} patch {i} (grid row {i // cols}, column {i % cols} of {npad // cols} x {cols})" for i in range(npad)] + [f"picture {p} end"]
pt = tok(prompt, add_special_tokens=False)["input_ids"]
ids += pt
tags += [1] * len(pt)
where += [f"prompt token {i} of {len(pt)}" for i in range(len(pt))]
print(f"rows built {len(ids)}; rows in the text state {len(tt)}; tags equal: {tags == tt}; prompt tokens {len(pt)}")
e = st["prompt_embeds"].float().reshape(-1, st["prompt_embeds"].shape[-1]).double()
n = e.norm(dim=1)
big = torch.nonzero(n > 5 * n.median()).flatten().tolist()
print(f"CPU text state: row norm median {float(n.median()):.1f}; rows over 5 times the median: {big}; norms {[round(float(n[i])) for i in big]}")
for r in want + [b for b in big if b not in want]:
    if r < len(ids):
        print(f"row {r}: id {ids[r]} piece {tok.convert_ids_to_tokens(ids[r])!r}; tag {tt[r] if r < len(tt) else '-'}; CPU norm {float(n[r]):.0f}; {where[r]}")
