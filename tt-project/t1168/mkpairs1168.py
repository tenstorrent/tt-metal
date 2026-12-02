#!/usr/bin/env python3
"""Task #1168: writes pairs1168.json, the list of clips and pairs post1168.py works from: all of task #1150's
(../t1150/pairs1150.json, unchanged, so its table rows and page blocks stay) plus this task's clips, pairs and looks,
and the text sections of sections1168.json when it exists (mkreads1168.py writes it).
A pair of this task carries "task": 1168 and says in its title which arm is A and which is B. A look names the four
on and the four off of one model and seed as its ends and the arms between them: post1168.py prints each arm's share
of the four-off change from it. A pair's "also" names a second pair of the same new clip whose numbers go into the
same chat text."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = "/home/smarton/fasth3/private/four-defaults"
R68 = "/home/smarton/fasth3/data/t1168/out"
cfg = json.loads((HERE.parent / "t1150" / "pairs1150.json").read_text())
clips, pairs = cfg["clips"], cfg["pairs"]
EM, MY = "ErosMax low-step file (v1t)", "ErosMax + Mystic 0.25 (v1tm025)"
HEDGE = "hedgehog start frame"
OWN = "both clips ours, blx04 through the broker; served tree 9cf21b09f31b, full attention, no low-res stage, the same start noise"
INFO = "information, " + OWN


def clip(key, label, token, text, model, four, chain, **more):
    assert key not in clips, key
    clips[key] = {"path": f"{OUT}/clips/{label}-{token}.mp4", "label": f"blx04 (task 1168, served tree): {text}", "scene": "ex4", "model": model, "forwards": 8,
                  "four": four, "source": f"task 1168, chain {chain}", "record": f"{R68}/{label}/{label.split('.')[0]}-{token}.json", **more}


def pair(name, a, b, title, counts, **more):
    assert all(p["name"] != name for p in pairs) and a in clips and b in clips, name
    pairs.append({"name": name, "a": a, "b": b, "scene": "ex4", "title": title, "counts": counts, "task": 1168, **more})


S44, S42 = "ex4s-10-f8-a-s44", "ex4s-10-f8-a-s42"
clip("mq44", "v1tm025.oq", S44, "ErosMax + Mystic 8 forwards, seed 44, only to_qkv off", MY, "to_qkv off only", "a")
clip("mon42", "v1tm025", S42, "ErosMax + Mystic 8 forwards, seed 42, the four on", MY, "on", "b")
clip("moff42", "v1tm025.b", S42, "ErosMax + Mystic 8 forwards, seed 42, the four off", MY, "off", "c")
clip("oqx", "v1t.oqx", S44, "ErosMax 8 forwards, seed 44, only to_qkv and ring attention (SDPA) off", EM, "to_qkv and SDPA off only", "d", off_only=["SDPA", "to_qkv"])
clip("mq42", "v1tm025.oq", S42, "ErosMax + Mystic 8 forwards, seed 42, only to_qkv off", MY, "to_qkv off only", "e (the optional fifth job)")

M8 = f"ErosMax + Mystic, 8 forwards, {HEDGE}"
V8 = f"ErosMax low-step file, 8 forwards, {HEDGE}"
pair("m8-qkv-s44", "m8a-ex4", "mq44", f"{M8}, seed 44: A the four on (task 1150's job 223), B only to_qkv off (cell mystic8-qkv-s44)", OWN, also=["m8-qkv-off-s44"])
pair("m8-qkv-off-s44", "mq44", "m8b-ex4", f"{M8}, seed 44: A only to_qkv off, B the four off (task 1150's job 224): what the other three add", INFO)
pair("m8-s42", "mon42", "moff42", f"{M8}, seed 42: A the four on, B the four off (cells mystic8-on-s42, mystic8-off-s42)", OWN)
pair("v1t-qx-on", "e0", "oqx", f"{V8}, seed 44: A the four on (task 1150's job 227), B to_qkv and ring attention (SDPA) off together (cell v1t8-qkv-sdpa-s44)", OWN,
     also=["v1t-qx-off"])
pair("v1t-qx-off", "oqx", "e1", f"{V8}, seed 44: A to_qkv and ring attention (SDPA) off together, B the four off (task 1150's job 232): what FF-up and the matmul mode add", INFO)
pair("m8-qkv-s42", "mon42", "mq42", f"{M8}, seed 42: A the four on, B only to_qkv off (the optional fifth job)", OWN, also=["m8-qkv-off-s42"])
pair("m8-qkv-off-s42", "mq42", "moff42", f"{M8}, seed 42: A only to_qkv off, B the four off: what the other three add", INFO)

cfg["looks"] = [
    {"title": f"{M8}, seed 44: to_qkv alone between the ends (the ends are task 1150's jobs 223 and 224)", "on": "m8a-ex4", "off": "m8b-ex4", "arms": ["mq44"]},
    {"title": f"{M8}, seed 42: the ends, and to_qkv alone when the optional fifth job ran", "on": "mon42", "off": "moff42", "arms": ["mq42"]},
    {"title": f"{V8}, seed 44: to_qkv and ring attention off together between the ends, beside task 1150's arms with one of the two off", "on": "e0", "off": "e1",
     "arms": ["oq", "ox", "oqx"]},
]
extra = json.loads((HERE / "sections1168.json").read_text()) if (HERE / "sections1168.json").exists() else {}
cfg["page_notes"] = [*cfg.get("page_notes", []), "Task 1168's pairs (the second look, the last blocks before the number tables) are not all 'on against off': each says in its "
                     "title which arm is A (left) and which is B (right).", *extra.get("page_notes", [])]
cfg["sections"] = {**cfg.get("sections", {}), **extra.get("sections", {})}
(HERE / "pairs1168.json.tmp").write_text(json.dumps(cfg, indent=1) + "\n")
(HERE / "pairs1168.json.tmp").replace(HERE / "pairs1168.json")
print(f"wrote pairs1168.json: {len(clips)} clips, {len(pairs)} pairs, {len(cfg['looks'])} looks; longest label {max(len(v['label']) for v in clips.values())}")
