# Task 1942 sound rows: voice (v1 one pass, vs split 3+2) beside the plain twins (p83, p32), seeds 42-44.
#   rows1942.py prep <out dir> <rows dir>   raw tracks -> rows/snd/<tag>.npy (16 kHz mono), rows/pair-*.json, stats.json
#   (then: rows1886.py ecapa <rows dir> <ecapa model dir>)   rows1942.py table <rows dir>
# The measure is task 1905's (rows1886 functions, unchanged); the reference is rows/snd/ref-male3 (default; voice B: see below).npy.
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "rows1886", Path("/home/smarton/fasth3/tt-metal/tt-project/t1886/rows1886.py")
)
r86 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r86)

SEEDS = (42, 43, 44)
# arm: (dir, twin arm)
# Voice B job: VOICE_NAME=voiceB VOICE_DIR=voiceB/voice VOICE_WAV=<wav>; the twins stay the plain clips of the plain job.
VOICE = os.environ.get("VOICE_NAME", "male3")
VDIR = os.environ.get("VOICE_DIR", "voice/voice")
ARMS = {"v1": (VDIR, "p83"), "vs": (VDIR, "p32"), "p83": ("plain/plain", None), "p32": ("plain/plain", None)}


def prep(out, rows):
    out, rows = Path(out), Path(rows)
    (rows / "snd").mkdir(parents=True, exist_ok=True)
    stats = {}
    if os.environ.get("VOICE_WAV"):
        x, rate = r86.load_sound(os.environ["VOICE_WAV"], 32000)
        np.save(rows / "snd" / f"ref-{VOICE}.npy", r86.to16k(x, rate))
    for arm, (d, twin) in ARMS.items():
        for s in SEEDS:
            tag = f"{arm}-s{s}"
            raw = out / d / f"audio-{tag}.npy"
            x, rate = r86.load_sound(raw, 32000)
            st = r86.sound_stats(x, rate)
            np.save(rows / "snd" / f"{tag}.npy", r86.to16k(x, rate))
            stats[tag] = st
            print(
                "sound", tag, {k: st.get(k) for k in ("dur_s", "rate", "channels", "rms_db", "peak", "clipped_samples")}
            )
    for tag, st in stats.items():
        arm, s = tag.split("-s")
        twin = ARMS[arm][1]
        refs = [(VOICE, f"snd/ref-{VOICE}.npy")]
        if twin:
            refs.append((f"{twin}-s{s}", f"snd/{twin}-s{s}.npy"))
        for name, path in refs:
            key = f"{tag}~{name}"
            doc = {"key": key, "after": {"snd16k": f"snd/{tag}.npy", "ref16k": path, "sound": st, "voice_ref": name}}
            (rows / f"pair-{key}.json").write_text(json.dumps(doc))
    (rows / "stats.json").write_text(json.dumps(stats, indent=1))
    print("prep: %d clips, %d pairs" % (len(stats), len(list(rows.glob("pair-*.json")))))


def table(rows):
    rows = Path(rows)
    cos = json.loads((rows / "ecapa.json").read_text())["cos"]
    stats = json.loads((rows / "stats.json").read_text())

    def c(tag, ref):
        d = cos.get(f"after/{tag}~{ref}")
        return (None, None) if not d else (d["span"], d["whole"])

    out = [
        "| clip | seed | voice sent | voice span / whole | twin span / whole | span minus twin | verdict | level dB | peak | clipped | noise floor dB | speech share |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    verdicts = {}
    for arm, (d, twin) in ARMS.items():
        for s in SEEDS:
            tag = f"{arm}-s{s}"
            st = stats[tag]
            sp, wh = c(tag, VOICE)
            tsp, twh = c(tag, f"{twin}-s{s}") if twin else (None, None)
            f = lambda v: "-" if v is None else "%.2f" % v  # noqa: E731
            diff = None if sp is None or tsp is None else sp - tsp
            if twin:
                v = (
                    "keeps"
                    if sp is not None and sp >= 0.50 and diff >= 0.20
                    else ("partly" if sp is not None and sp >= 0.30 and diff >= 0.10 else "does not")
                )
                verdicts.setdefault(arm, []).append(v)
            else:
                v = "control"
            out.append(
                f"| {tag} | {s} | {VOICE if twin else 'none'} | {f(sp)} / {f(wh)} | {f(tsp)} / {f(twh)} | {f(diff)} | {v} "
                f"| {st['rms_db']} | {st['peak']} | {st['clipped_samples']} | {st['noise_floor_db']} | {st.get('speech_share')} |"
            )
    text = "\n".join(out) + "\n" + json.dumps(verdicts) + "\n"
    (rows / "table.md").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "table":
        table(sys.argv[2])
    else:
        sys.exit("usage: rows1942.py prep <out dir> <rows dir> | table <rows dir>")
