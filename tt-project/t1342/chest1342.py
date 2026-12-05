"""Task 1342: the chest-fur rows (the coordinator's addition of 12:15 PST 12-05), printed from files other steps wrote.

  chest1342.py table ROWS-CHEST.jsonl ROWS-HEAD.jsonl   the 22-frame clips: head window and chest fur, frames 8 16 21
  chest1342.py note ROWS-CHEST.jsonl                    one line: the chest rows at 8 / 16 / 21
  chest1342.py console CONSOLE-3SEEDS.txt               TT Console's 10 s clips: both windows per seed and mean, 8 24 120

ROWS-*.jsonl come from measure1342.py rows (BOX in the environment; its "fur" key is whatever window BOX names).
CONSOLE-3SEEDS.txt holds the chat's perframe.py output, one block a window, each headed by a `BOX=x,y,w,h MARGIN=m` line.
"""
import json
import sys

NAMES = {"100,330,320,240": "head window", "270,520,120,90": "chest fur"}
FR = ("0", "1", "2", "4", "8", "12", "16", "21")


def load(path):
    recs = {}
    for line in open(path):
        r = json.loads(line)
        recs[r["label"]] = r
    return recs


def table(chest_path, head_path):
    chest, head = load(chest_path), load(head_path)
    box = ",".join(str(v) for v in next(iter(chest.values()))["box"])
    print(f"detail against the start picture's same window, MARGIN=16, seed 44, frames {' '.join(FR)}")
    print(f"head window BOX=100,330,320,240 (the first-written window); chest fur BOX={box}")
    for label, r in chest.items():
        if label in head:
            print(f"{label:34s} head window " + " ".join(f"{head[label]['fur']['detail'][i]:5.2f}" for i in FR))
        luma = r["fur"]["luma"]
        tail = f" | still {r['fur']['still_pct']:.0f}%" + (f", luma 8/21 {luma['8']:+.1f}/{luma['21']:+.1f}" if luma else "")
        print(f"{label:34s} chest fur   " + " ".join(f"{r['fur']['detail'][i]:5.2f}" for i in FR) + tail)


def console(path):
    box, clip, frames, out = None, None, None, {}
    for line in open(path):
        t = line.split()
        if line.startswith("BOX="):
            box = t[0][4:]
        elif len(t) > 2 and t[1] == "frames":
            clip = t[0]
        elif t[:2] == ["frame", ":"]:
            frames = t[2:]
        elif t[:1] == ["detail:"]:
            out.setdefault(box, {})[clip] = dict(zip(frames, (float(v) for v in t[1:])))
    for box, clips in out.items():
        print(f"TT Console LightX2V, 10 s clips, {NAMES.get(box, 'window')} BOX={box} MARGIN=16, raw, frames 8 / 24 / 120")
        for clip, d in clips.items():
            print(f"  {clip:14s} " + " / ".join(f"{d[f]:.2f}" for f in ("8", "24", "120")))
        print(f"  {'mean':14s} " + " / ".join(f"{sum(d[f] for d in clips.values()) / len(clips):.2f}" for f in ("8", "24", "120")))


def note(chest_path):
    """One line for a note: the chest-fur rows of the clips a reader asks for first, frames 8 / 16 / 21."""
    chest = load(chest_path)
    parts = []
    for label in ("cpu-card", "dev-card-alloff", "dev-card-served", "dev-stream4", "console-lightx2v"):
        if label in chest:
            d = chest[label]["fur"]["detail"]
            parts.append(f"{label} {d['8']:.2f} / {d['16']:.2f} / {d['21']:.2f}")
    print("; ".join(parts))


if __name__ == "__main__":
    if sys.argv[1] == "note":
        note(sys.argv[2])
    elif sys.argv[1] == "table":
        table(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "console":
        console(sys.argv[2])
    else:
        sys.exit(__doc__)
