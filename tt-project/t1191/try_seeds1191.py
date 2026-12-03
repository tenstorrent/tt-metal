"""Task #1191: a dry check of post1191.py's seeds block and short chat text before any seed-42 clip exists: task #1168's
ErosMax + Mystic seed-42 clips stand in for ours. Writes nothing into the shared folder (POST1191_DRY must be set)."""
import importlib.util
import json
import os
import sys
from pathlib import Path

assert os.environ.get("POST1191_DRY"), "set POST1191_DRY"
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("post1191", HERE / "post1191.py")
m = importlib.util.module_from_spec(spec)
sys.argv = ["post1191.py", "none"]
src = (HERE / "post1191.py").read_text().rsplit("\nif __name__", 1)[0]
exec(compile(src, "post1191.py", "exec"), m.__dict__)
c = m.cfg()
c["seeds"]["rows"][1] = {"seed": 42, "on": "mon42", "qkv": "mq42", "off": "moff42", "pair": "m8-qkv-s42"}
rows = {r["key"]: r for r in m.index()}
meth = m.method_rows()
got = json.loads((m.OUT / "pairs" / "pairs.json").read_text())
lines = m.seeds_lines(c, rows, meth, got)
print("\n".join(lines))
full = (m.OUT / "pairs" / "tell-m8-qkv-s42.full.txt")
t = full.read_text().splitlines() if full.exists() else (m.OUT / "pairs" / "tell-m8-qkv-s42.txt").read_text().splitlines()
t = [x for x in t if not x.startswith(("Measure ", "The ends", "Cost of")) and " against the four on: " not in x]
t[-2:-2] = [x for x in lines[1:] if " | " not in x]
short = m.short_tell(t, "v1t-qkv-s42", "/home/smarton/fasth3/private/four-defaults/pairs/tell-v1t-qkv-s42.full.txt")
print("---- short text:", len("\n".join(short)), "characters; whole", len("\n".join(t)))
print("\n".join(short))
# the pass line on made-up rows: each word once
base = {"static_text": 0.5, "static_leaves": 0.4, "sharp": {"24": 0.8, "120": 0.9}, "luma": {f: {"mean": -6.0, "dark40": 0.0, "bright200": -1.0} for f in ("24", "120")}}
def alt(st, sl, d=1.0, lum=0.0):
    return {"static_text": 0.5 * st, "static_leaves": 0.4 * sl, "sharp": {"24": 0.8 * d, "120": 0.9 * d},
            "luma": {f: {"mean": -6.0 - lum, "dark40": 0.0, "bright200": -1.0 - lum} for f in ("24", "120")}}
for want, b, p8 in (("HOLDS", alt(0.75, 0.78), 30), ("SMALLER", alt(0.85, 0.95), 30), ("NO GAIN", alt(0.95, 1.05), 30), ("NO GAIN", alt(1.15, 1.05), 30),
                    ("HARM", alt(1.25, 0.9), 30), ("HARM", alt(0.7, 0.7, d=0.85), 30), ("NOT DECIDED", alt(0.7, 0.7), 15), ("HOLDS NOT MET", alt(0.7, 0.7, lum=3.0), 30),
                    ("NO GAIN", alt(0.95, 0.85 + 0.2), 30), ("SMALLER", alt(0.79, 0.81), 30)):
    word, text = m.seed42_rule(base, b, p8)
    print(("ok  " if word == want else "BAD ") + f"{want}: {word}: {text[:150]}")
    assert word == want
