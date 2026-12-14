"""tt-project/t1901/box/stage1901b.py <job folder> <plan file>: CPU-only staging on the box for job a2 of task 1901.

1. Five more changed picture copies, so every first + last clip of plan a2 has pictures the process has not seen:
   H (in-A, 3% cropped and scaled back), I (in-B, cropped), J (the voice pair, cropped, with its prompt under a new
   opening), K (in-A mirrored, brighter), M (in-B mirrored, cropped).
2. The token count of each prompt of the plan and the rung it packs to (first + last: 77434 + tokens; text: 73386 +).
Opens no device.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

K = Path(sys.argv[1])
PLAN = json.loads((K / sys.argv[2]).read_text())
T = Path("/mnt/raid/smarton/fasth3-d30u08")
V = Path("/mnt/raid/smarton/fasth3-t1793/in/voice")
A, B = T / "t1857/in-A", T / "t1857/in-B"


def crop(img, frac):
    w, h = img.size
    dx, dy = int(w * frac), int(h * frac)
    return img.crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.LANCZOS)


MAKE = {
    "H": (A, lambda i: crop(i, 0.03)),
    "I": (B, lambda i: crop(i, 0.03)),
    "J": (V, lambda i: crop(i, 0.04)),
    "K": (A, lambda i: ImageEnhance.Brightness(ImageOps.mirror(i)).enhance(1.08)),
    "M": (B, lambda i: crop(ImageOps.mirror(i), 0.05)),
}
for name, (src, change) in MAKE.items():
    out = K / "in" / name
    out.mkdir(parents=True, exist_ok=True)
    for pic in ("first.png", "last.png"):
        img = change(Image.open(src / pic).convert("RGB"))
        img.save(out / pic)
        print("picture", out / pic, img.size)
(K / "in/J/prompt.txt").write_text("A closer view of the room, a moment later. " + (V / "prompt.txt").read_text().strip() + "\n")

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(str(T / "models/minimax-h3"), subfolder="tokenizer")
RUNGS = (71168, 71680, 73728, 75776, 76800, 77824, 79872, 81920, 82688, 83968)
for clip in PLAN["clips"]:
    ins = PLAN["sets"][clip["set"]]
    prompt = ins["prompt"]
    if prompt.startswith("@"):
        prompt = Path(prompt[1:]).read_text().strip()
    n = len(tok(prompt)["input_ids"])
    seq = (77434 if clip["kind"] == "fl" else 73386) + n
    print("prompt", clip["tag"], clip["set"], len(prompt), "chars", n, "tokens", "seq about", seq, "rung", min(r for r in RUNGS if r >= seq))
    for key in ("first", "last"):
        if key in ins and not Path(ins[key]).exists():
            print("MISSING", ins[key])
