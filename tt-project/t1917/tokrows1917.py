"""task 1917: which token sits at a row of the ref2va prompt embeddings (update 7575.8). Tokenizer only, no model.
The sequence is built as the authors' _build_presentation does (minimax_h3/encoders.py): per reference picture the label
"<Picture i>: ", <|vision_start|>, N x <|image_pad|>, <|vision_end|>; then the prompt verbatim, no special tokens.
tokrows1917.py <tokenizer dir> <prompt file> <pictures> <pads per picture> <grid columns> <rows file or a,b,c> [<text-state.pt>]"""
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
prompt = Path(sys.argv[2]).read_text()
npic, npad, cols = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
src = sys.argv[6]
if Path(src).exists():
    want = []
    for m in re.finditer(r"^row (\d+):", Path(src).read_text(), re.M):
        if int(m.group(1)) not in want:
            want.append(int(m.group(1)))
else:
    want = [int(v) for v in src.split(",")]
ids, tags, where = [], [], []
for p in range(1, npic + 1):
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
special = set(tok.all_special_ids) | set(getattr(tok, "added_tokens_decoder", {}).keys())
print(f"rows {len(ids)}: text {sum(tags)}, picture {len(tags) - sum(tags)}; prompt tokens {len(pt)}; label of picture 1 = {[tok.convert_ids_to_tokens(i) for i in tok('<Picture 1>: ', add_special_tokens=False)['input_ids']]}")
if len(sys.argv) > 7:
    import torch

    st = torch.load(sys.argv[7], map_location="cpu", weights_only=False)["values"]
    tt = [int(v) for v in st["text_token_tags"].flatten().tolist()]
    print(f"text_token_tags of the fp32 run: {len(tt)} rows, text {sum(tt)}; equal to the tags built here: {tt == tags}")
for r in want:
    if r >= len(ids):
        print(f"row {r}: beyond the {len(ids)} rows")
        continue
    piece = tok.convert_ids_to_tokens(ids[r])
    print(f"row {r}: id {ids[r]} piece {piece!r} text {tok.decode([ids[r]])!r}; {'special or placeholder token' if ids[r] in special else 'ordinary token'}; {where[r]}")
