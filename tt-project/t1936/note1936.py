# Task 1936: the text of a ROWS note for arms of a lane folder or parts view, from its table.txt (table1936.py) and
# seconds.txt (parts1936.py). Prints one note per line group that stays under 900 characters (notes are separated by
# a line holding only "----"); figures only, no verdict words.
#   note1936.py <folder> <head text> [--tail <text>] <arm> [...]
import json, os, sys

d, head = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
tail = ""
if rest and rest[0] == "--tail":
    tail, rest = rest[1], rest[2:]
SEEDS = ("42", "43", "44")
t = None
for l in open(os.path.join(d, "table.txt")):
    if l.startswith("T1936 TABLE "):
        t = json.loads(l[12:])
if t is None:
    sys.exit("no T1936 TABLE line in " + d)
steady, delta = {}, {}
sp = os.path.join(d, "seconds.txt")
for l in open(sp) if os.path.exists(sp) else []:
    if l.startswith("STEADY "):
        _, name, j = l.split(" ", 2)
        steady[name] = json.loads(j)
    elif l.startswith("DELTA "):
        name, j = l.split(") ", 1)[1].split(" ", 1)
        delta[name] = json.loads(j)


def f3(x):
    return "-" if x is None else f"{x:.3f}".replace("0.", ".", 1) if x < 1 else f"{x:.3f}"


def tri(a, key, who):
    return "/".join(f3(((a["seeds"].get(s) or {}).get("shim_k25_end", {}).get(who) or {}).get(key)) for s in SEEDS)


STAGES = (("small_s", "small forwards"), ("upscale_s", "upscale"), ("full_s", "full pass"), ("decode_dev_s", "decode on device"))
parts = []
for arm in rest:
    a = t["arms"].get(arm)
    if not a:
        parts.append(f"{arm}: no row in the table yet.")
        continue
    n = sum(1 for s in SEEDS if a["seeds"].get(s))
    s = (f"{arm} ({n} of 3 seeds): sweater {tri(a, 'sweater', 'arm')} (base {tri(a, 'sweater', 'base')}), "
         f"mouth {tri(a, 'mouth', 'arm')} (base {tri(a, 'mouth', 'base')}), wall {tri(a, 'wall', 'arm')} (base {tri(a, 'wall', 'base')}); "
         f"rule item 1 on {a['items'].get('1')}, item 3 on {a['items'].get('3')}, item 4 on {a['items'].get('4')} of 3")
    if arm in steady and "base" in steady:
        st, sb, dl = steady[arm], steady["base"], delta.get(arm, {})
        mv = [f"{lab} {dl[k]:+.2f} s" for k, lab in STAGES if abs(dl.get(k) or 0) >= 0.08]
        lo = st.get("load1") or []
        s += (f"; device seconds a clip {st['wall_s']:.2f} against base {sb['wall_s']:.2f} ({dl.get('wall_s', 0):+.2f}; steady clips {st['n']}"
              + (f", load1 {min(lo):.0f}-{max(lo):.0f}" if lo else "") + "; " + ("moves: " + ", ".join(mv) if mv else "no stage moves by 0.08 s") + ")")
    else:
        s += "; no steady seconds row"
    parts.append(s + ".")
notes, cur = [], head
for p in parts:
    if len(cur) + 1 + len(p) + len(tail) + 1 >= 890 and cur != head:
        notes.append(cur + (" " + tail if tail else ""))
        cur = head
    cur += " " + p
notes.append(cur + (" " + tail if tail else ""))
print("\n----\n".join(notes))
