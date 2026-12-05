"""Task 1317, for information only (not in RULE-DIP.txt): the head shift of earlier one-pass clips at 1344x768 from the
same start noise (task 1191's 8 Euler forwards, exports under private/four-defaults/clips), measured as measure1317
measures an export. Run: python -I onepass1317.py"""
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure1317 as mm  # noqa: E402

CLIPS = Path("/home/smarton/fasth3/private/four-defaults/clips")
RECS = Path("/home/smarton/fasth3/data/t1191/out")
NAMES = [("v1t", 42), ("v1t.b", 42), ("v1t.oq", 42), ("v1t", 44), ("v1t.b", 44), ("v1t.oq", 44)]


def main():
    out = {}
    for label, seed in NAMES:
        mp4 = CLIPS / f"{label}-ex4s-10-f8-a-s{seed}.mp4"
        rec = RECS / label / f"v1t-ex4s-10-f8-a-s{seed}.json"
        if not mp4.exists():
            print(f"{label} s{seed}: no export", flush=True)
            continue
        v = types.SimpleNamespace(mp4=mp4, w=mm.W, h=mm.H, kind="main", key=f"{label}-s{seed}")
        r = mm.shifts(mm.exported(v))
        d = json.loads(rec.read_text()) if rec.exists() else {}
        r.update(clip=str(mp4), job=d.get("job"), noise=(d.get("noise_sha256") or [{}])[0].get("video"), size=d.get("size"),
                 forwards=d.get("forwards"), load_env=d.get("load_env"), sampler=d.get("sampler", "no key (the tree had the Euler step only)"))  # fmt: skip
        out[v.key] = r
        print(f"{v.key}: D {r['D']} sink {r['sink']} pulse {r['pulse']:.1f} dy f1-8,12,24 "
              f"{[r['shift'][str(t)][1] for t in (1, 2, 3, 4, 5, 6, 7, 8, 12, 24)]} job {r['job']} noise {r['noise']}", flush=True)
    (mm.X / "rows").mkdir(parents=True, exist_ok=True)
    (mm.X / "rows" / "onepass-1191.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
