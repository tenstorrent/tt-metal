#!/usr/bin/env python3
"""prep1895.py OUT SCENE=SRCDIR [SCENE=SRCDIR ...] [--same SCENE=PNGDIR]: task 1895's fixtures, CPU only.

Per scene: SRCDIR/first.jpg and last.jpg (serving's mode matrix, 1920x1088) through serving's cover_crop to
1344x768 RGB PNGs OUT/frames/<scene>-first.png and -last.png, and the video prompt = the text of SRCDIR/prompt.txt
after 'Generated video:' (as tt-project/t1205/prep1205.sh made ex4 for tasks 1205..1882). Writes OUT/cases1895.json
(the driver's cases file) and OUT/FIXTURES.json (every hash). `--same SCENE=PNGDIR`: the pictures of SCENE must be
pixel-identical to PNGDIR/<scene>-first.png and -last.png (ex4: the files tasks 1444..1882 used); those files are
then copied byte for byte, so their sha256 stays the one on record.
"""
import hashlib
import json
import math
import os
import shutil
import sys

from PIL import Image

W, H = 1344, 768


def cover_crop(img, width, height):  # sulphur ltx_server/h3.py cover_crop, copied (as tt-project/t1205/prep1205.sh)
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fsha(p):
    return sha(open(p, "rb").read())


out, args = sys.argv[1], sys.argv[2:]
same = {}
while "--same" in args:
    i = args.index("--same")
    k, v = args[i + 1].split("=", 1)
    same[k] = v
    del args[i : i + 2]
os.makedirs(f"{out}/frames", exist_ok=True)
cases, fix = {}, {}
for a in args:
    scene, src = a.split("=", 1)
    assert scene[0] not in "whl", f"{scene}: a scene name must not start with w, h or l (the job script strips them)"
    rec = {"source_dir": src, "pictures": {}}
    for name in ("first", "last"):
        jpg, png = f"{src}/{name}.jpg", f"{out}/frames/{scene}-{name}.png"
        im = Image.open(jpg)
        size = im.size
        px = cover_crop(im.convert("RGB"), W, H)
        assert px.size == (W, H) and px.mode == "RGB"
        if scene in same:
            ref = f"{same[scene]}/{scene}-{name}.png"
            assert Image.open(ref).convert("RGB").tobytes() == px.tobytes(), f"{scene} {name}: pixels differ from {ref}"
            shutil.copyfile(ref, png)
        else:
            px.save(png)
        back = Image.open(png)
        assert back.mode == "RGB" and back.size == (W, H) and back.tobytes() == px.tobytes()
        rec["pictures"][name] = {
            "source": f"{name}.jpg", "source_size": list(size), "source_sha256": fsha(jpg),
            "png": f"frames/{scene}-{name}.png", "png_sha256": fsha(png), "pixels_sha256": sha(px.tobytes()),
            "same_bytes_as": f"{same[scene]}/{scene}-{name}.png" if scene in same else None,
        }
    raw = open(f"{src}/prompt.txt", "rb").read()
    text = raw.decode()
    assert text.count("Generated video:") == 1, f"{scene}: prompt.txt has no single 'Generated video:' half"
    vp = text.split("Generated video:", 1)[1].strip()
    cases[scene] = {"video_prompt": vp, "chars": len(vp), "sha256": sha(vp.encode()), "from": f"{src}/prompt.txt after 'Generated video:'"}
    rec["prompt"] = {"source": "prompt.txt", "source_sha256": sha(raw), "video_prompt_chars": len(vp), "video_prompt_sha256": sha(vp.encode())}
    # serving's matrix keeps one MANIFEST.sha256 beside the scene folders: every source file must match its line
    man = os.path.join(os.path.dirname(os.path.abspath(src)), "MANIFEST.sha256")
    lines = dict(reversed(l.split()) for l in open(man)) if os.path.exists(man) else {}
    base = os.path.basename(os.path.abspath(src))
    for f in ("first.jpg", "last.jpg", "prompt.txt"):
        assert lines.get(f"{base}/{f}") == fsha(f"{src}/{f}"), f"{base}/{f}: not the sha256 of {man}"
    rec["source_manifest"] = man
    rec["source_manifest_sha256"] = fsha(man)
    rec["asset_id"] = base
    fix[scene] = rec
json.dump(cases, open(f"{out}/cases1895.json", "w"), indent=1, ensure_ascii=False)
open(f"{out}/cases1895.json", "a").write("\n")
doc = {"made_by": "tt-project/t1895/prep1895.py", "prep_sha256": fsha(sys.argv[0]), "size": [W, H],
       "cover_crop": "sulphur ltx_server/h3.py cover_crop (LANCZOS resize to cover, centre crop)",
       "cases_file": "cases1895.json", "cases_sha256": fsha(f"{out}/cases1895.json"), "scenes": fix}
json.dump(doc, open(f"{out}/FIXTURES.json", "w"), indent=1)
open(f"{out}/FIXTURES.json", "a").write("\n")
for s, r in fix.items():
    print(s, r["pictures"]["first"]["png_sha256"][:12], r["pictures"]["last"]["png_sha256"][:12], cases[s]["chars"], cases[s]["sha256"][:12])
print("cases1895.json", doc["cases_sha256"])
