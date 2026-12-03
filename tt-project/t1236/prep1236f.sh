#!/bin/bash
# prep1236f.sh: the inputs of task #1236's follow-up cells (coordinator update 07:28 PST 12-03; CPU only, safe to
# rerun). It leaves prep1236.sh's files as they are (blx04 jobs 444 and 445 read them) and adds
#   frames/ex1-first.png  chat-int's ex1 first.jpg through serving's cover_crop to 1344x768 (the second still-text scene)
#   casesf.json           ex4 as in cases.json, plus ex1 = the video half of chat-int's ex1 prompt
set -eo pipefail
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, math, os
from PIL import Image
R = "/home/smarton/fasth3/data/t1236"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"

def cover_crop(img, width, height):  # sulphur ltx_server/h3.py cover_crop, copied
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))

img = Image.open(f"{M}/ex1/first.jpg").convert("RGB"); img.load()
out = cover_crop(img, 1344, 768)
assert out.size == (1344, 768)
out.save(f"{R}/frames/ex1-first.tmp.png"); os.replace(f"{R}/frames/ex1-first.tmp.png", f"{R}/frames/ex1-first.png")
print("PREP1236F frame ex1 first", img.size, hashlib.sha256(out.tobytes()).hexdigest()[:16])
cases = json.load(open(f"{R}/cases.json"))
assert list(cases) == ["ex4"], list(cases)
text = open(f"{M}/ex1/prompt.txt").read()
video = text[text.index("Generated video:") + len("Generated video:"):].strip()
assert 400 < len(video) < 3000 and "Generated video:" not in video, len(video)
cases["ex1"] = {"video_prompt": video, "chars": len(video), "sha256": hashlib.sha256(video.encode()).hexdigest()}
json.dump(cases, open(f"{R}/casesf.json.tmp", "w"), indent=1)
os.replace(f"{R}/casesf.json.tmp", f"{R}/casesf.json")
print("PREP1236F cases", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PY
echo "PREP1236F ok"
