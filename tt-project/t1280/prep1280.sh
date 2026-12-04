#!/bin/bash
# prep1280.sh: the inputs of task #1280's second scene (CPU only, safe to rerun). A copy of task 1236's
# prep1236f.sh recipe: chat-int's ex2 first.jpg and last.jpg through serving's cover_crop to 1344x768, and
# cases1280.json = ex4 as in task 1236's casesf.json plus ex2 = the video half of chat-int's ex2 prompt.
# Everything is written under /home/smarton/fasth3/data/t1280; the inputs are read only.
set -eo pipefail
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, math, os
from PIL import Image
R = "/home/smarton/fasth3/data/t1280"
S = "/home/smarton/fasth3/data/t1236"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"

def cover_crop(img, width, height):  # sulphur ltx_server/h3.py cover_crop, copied
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))

for which in ("first", "last"):
    img = Image.open(f"{M}/ex2/{which}.jpg").convert("RGB"); img.load()
    out = cover_crop(img, 1344, 768)
    assert out.size == (1344, 768)
    out.save(f"{R}/frames/ex2-{which}.tmp.png"); os.replace(f"{R}/frames/ex2-{which}.tmp.png", f"{R}/frames/ex2-{which}.png")
    print("PREP1280 frame ex2", which, img.size, hashlib.sha256(out.tobytes()).hexdigest()[:16])
cases = json.load(open(f"{S}/casesf.json"))
cases = {"ex4": cases["ex4"]}
text = open(f"{M}/ex2/prompt.txt").read()
video = text[text.index("Generated video:") + len("Generated video:"):].strip()
assert 400 < len(video) < 3000 and "Generated video:" not in video, len(video)
cases["ex2"] = {"video_prompt": video, "chars": len(video), "sha256": hashlib.sha256(video.encode()).hexdigest()}
json.dump(cases, open(f"{R}/cases1280.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases1280.json.tmp", f"{R}/cases1280.json")
print("PREP1280 cases", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PY
echo "PREP1280 ok"
