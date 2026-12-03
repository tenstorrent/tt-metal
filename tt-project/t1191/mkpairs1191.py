#!/usr/bin/env python3
"""Task #1191: writes pairs1191.json, the list of clips and pairs post1191.py works from: all of task #1168's
(../t1168/pairs1168.json, unchanged, so the table rows and page blocks of tasks #1150 and #1168 stay) plus this task's
three clips (ErosMax 8 forwards, hedgehog start frame, seed 42: the four on, to_qkv at hifi2 alone, the four off), their
three pairs, the "seeds" block that sets seed 44 beside seed 42, and the text sections of sections1191.json when it
exists (mkreads1191.py writes it). A pair of this task carries "task": 1191 and says in its title which arm is A and
which is B."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = "/home/smarton/fasth3/private/four-defaults"
R91 = "/home/smarton/fasth3/data/t1191/out"
cfg = json.loads((HERE.parent / "t1168" / "pairs1168.json").read_text())
clips, pairs = cfg["clips"], cfg["pairs"]
EM = "ErosMax low-step file (v1t)"
OWN = "both clips ours, blx04 through the broker; served tree 9cf21b09f31b, full attention, no low-res stage, the same start noise"
INFO = "information, " + OWN
S42 = "ex4s-10-f8-a-s42"
V8 = "ErosMax low-step file, 8 forwards, hedgehog start frame"


def clip(key, label, text, four, chain):
    assert key not in clips, key
    clips[key] = {"path": f"{OUT}/clips/{label}-{S42}.mp4", "label": f"blx04 (task 1191, served tree): {text}", "scene": "ex4", "model": EM, "forwards": 8,
                  "four": four, "source": f"task 1191, chain {chain}", "record": f"{R91}/{label}/{label.split('.')[0]}-{S42}.json"}


def pair(name, a, b, title, counts):
    assert all(p["name"] != name for p in pairs) and a in clips and b in clips, name
    pairs.append({"name": name, "a": a, "b": b, "scene": "ex4", "title": title, "counts": counts, "task": 1191})


clip("on42", "v1t", "ErosMax 8 forwards, seed 42, the four on", "on", "a")
clip("oq42", "v1t.oq", "ErosMax 8 forwards, seed 42, only to_qkv off (hifi2), the other three on", "to_qkv off only", "b")
clip("off42", "v1t.b", "ErosMax 8 forwards, seed 42, the four off", "off", "c")
pair("v1t-qkv-s42", "on42", "oq42", f"{V8}, seed 42: A the four on, B only to_qkv off (cells v1t8-on-s42, v1t8-qkv-s42; the pair RULE-SEED42.txt decides)", OWN)
pair("v1t-s42", "on42", "off42", f"{V8}, seed 42: A the four on, B the four off (cell v1t8-off-s42)", OWN)
pair("v1t-qkv-off-s42", "oq42", "off42", f"{V8}, seed 42: A only to_qkv off, B the four off: what the other three add", INFO)

cfg["seeds"] = {
    "title": f"{V8}: seed 44 (task 1150's jobs) beside seed 42 (task 1191's): to_qkv at hifi2 alone between the four on and the four off",
    "rows": [{"seed": 44, "on": "e0", "qkv": "oq", "off": "e1", "pair": "split-oq"},
             {"seed": 42, "on": "on42", "qkv": "oq42", "off": "off42", "pair": "v1t-qkv-s42"}],
}
extra = json.loads((HERE / "sections1191.json").read_text()) if (HERE / "sections1191.json").exists() else {}
cfg["page_notes"] = [*cfg.get("page_notes", []), "Task 1191's pairs (the second seed of ErosMax 8, names v1t-*-s42) say in their titles which arm is A (left) and "
                     "which is B (right); the block 'Second seed (task 1191)' sets seed 44's numbers beside seed 42's.", *extra.get("page_notes", [])]
cfg["sections"] = {**cfg.get("sections", {}), **extra.get("sections", {})}
(HERE / "pairs1191.json.tmp").write_text(json.dumps(cfg, indent=1) + "\n")
(HERE / "pairs1191.json.tmp").replace(HERE / "pairs1191.json")
print(f"wrote pairs1191.json: {len(clips)} clips, {len(pairs)} pairs, {len(cfg['looks'])} looks; longest label {max(len(v['label']) for v in clips.values())}")
