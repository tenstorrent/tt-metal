"""Writes drive_flash1584.py from task 1526's driver: each replacement must match exactly once."""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
R = [
    (
        "# READY1205\n",
        "# READY1205\n"
        "# t1584: the copy of tt-project/t1526/drive_flash1526.py with three changes. A plan token may name a size\n"
        "# (mos-z768x1344-n362-f6-t-s44; none = 1344x768, text clips only) and 345 frames (14 s); the size is part of\n"
        "# a clip's kind (its own warm-up, time key and noise file). The start picture is opened only when a clip has\n"
        "# one. T1584_CONVERT=1 lets a missing converted leaf be made and written (exabox: no Flash leaf there yet).\n",
    ),
    (
        'TOKEN = re.compile(r"(w)?(h|l)?(ex4|mo|sc1)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45)")',
        'TOKEN = re.compile(r"(w)?(h|l)?(ex4|mo|sc1)s-(?:z(1344x768|768x1344|1536x672)-)?n(107|124|243|345|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45)")\n'
        'SIZE0 = "1344x768"\n'
        'CONVERT = os.environ.get("T1584_CONVERT") == "1"',
    ),
    ("COLD_S = {107: 60.0, 124: 70.0, 243: 110.0, 362: 170.0}", "COLD_S = {107: 60.0, 124: 70.0, 243: 110.0, 345: 165.0, 362: 170.0}"),
    ("WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 362: 50.0}", "WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 345: 48.0, 362: 50.0}"),
    (
        'scene=m.group(3), frames=int(m.group(4)), forwards=int(m.group(5)), mode=m.group(6), seed=int(m.group(7)), name=f"{MODEL}-{tok}")\n',
        'scene=m.group(3), size=m.group(4) or SIZE0, frames=int(m.group(5)), forwards=int(m.group(6)), mode=m.group(7), seed=int(m.group(8)), name=f"{MODEL}-{tok}")\n'
        '        assert c["size"] == SIZE0 or c["mode"] == "t", f"{tok}: the pictures are {SIZE0}"\n',
    ),
    (
        '    if sub.startswith(("transformer", "text_encoder")) and kw.get("get_torch_state_dict") is not None and not tt_model.is_loaded():\n',
        '    if not CONVERT and sub.startswith(("transformer", "text_encoder")) and kw.get("get_torch_state_dict") is not None and not tt_model.is_loaded():\n',
    ),
    ('    req["kind"] = f"{scene}{mode}"\n', '    req["kind"] = f"{scene}{mode}" + ("" if c["size"] == SIZE0 else f"-z{c[\'size\']}")\n'),
    ('FRAME = os.environ["T1205_FRAME"]\n', 'FRAME = os.environ.get("T1205_FRAME", "")\n'),
    (
        '    image = Image.open(FRAME).convert("RGB")\n    assert image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"\n',
        '    image = None\n'
        '    if any(c.get("mode") in ("a", "e") for c in todo):\n'
        '        image = Image.open(FRAME).convert("RGB")\n'
        '        assert image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"\n',
    ),
    (
        '            frames, kind = c["frames"], (c["model"], c["scene"], c["mode"], c["frames"], c["forwards"])\n',
        '            frames, kind = c["frames"], (c["model"], c["scene"], c["mode"], c["frames"], c["forwards"], c["size"])\n',
    ),
    (
        '(x["model"], x["scene"], x["mode"], x["frames"], x["forwards"]) == kind:',
        '(x["model"], x["scene"], x["mode"], x["frames"], x["forwards"], x["size"]) == kind:',
    ),
    (
        '            REQUEST["num_frames"] = frames\n            key = f"clip_s_{SHORT[c[\'model\']]}n{frames}_f{c[\'forwards\']}_{c[\'mode\']}"\n',
        '            REQUEST["num_frames"] = frames\n'
        '            REQUEST["width"], REQUEST["height"] = (int(v) for v in c["size"].split("x"))\n'
        '            key = f"clip_s_{SHORT[c[\'model\']]}n{frames}_f{c[\'forwards\']}_{c[\'mode\']}" + ("" if c["size"] == SIZE0 else f"_z{c[\'size\']}")\n',
    ),
    (
        "    seen, grids = set(), set()\n",
        "    seen, grids, late_s = set(), set(), {}  # late_s: seconds of a new kind's first clip later in this process, by frames\n",
    ),
    (
        "            need = 40.0 if rendered == 0 else COLD_S[frames] if kind not in seen else _times().get(key, WARM_S[frames]) + 15\n",
        "            # t1584: once a later new kind of this length was measured in this process, the next one needs that + 25 s\n"
        "            cold = late_s[frames] + 25 if frames in late_s else COLD_S[frames]\n"
        "            need = 40.0 if rendered == 0 else cold if kind not in seen else _times().get(key, WARM_S[frames]) + 15\n",
    ),
    (
        "            clip_s = _render(pipeline, c, req, image, rendered == 0, last)\n            rendered += 1\n",
        "            clip_s = _render(pipeline, c, req, image, rendered == 0, last)\n"
        "            if rendered > 0 and c[\"first_of_kind\"]:\n"
        "                late_s[frames] = max(late_s.get(frames, 0.0), clip_s)\n"
        "            rendered += 1\n",
    ),
]
for old, new in R:
    assert src.count(old) == 1, f"{src.count(old)} matches: {old[:70]!r}"
    src = src.replace(old, new)
Path(sys.argv[2]).write_text(src)
print("ok", len(R), "changes")
