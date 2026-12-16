# Task 1942 sound check of the voice encoder's time split, on (vs8) against off (vs), same seed and voice, on the clips of
# the timing job.
#   snd1942t.py prep <job folder with voice/ and voice8/> <rows dir> <voice wav>
#   (then: rows1886.py ecapa <rows dir> <ecapa model dir>)   snd1942t.py table <rows dir> [plan letters]
# The measures are task 1905's, unchanged (rows1886 functions through rows1942.prep): level, peak, clipped samples, noise
# floor, speech share, and the ECAPA cosine of each clip against the sent voice (loud span / whole track). A second pair
# per seed sets the on arm's track against the off arm's.
# Holds: each arm's mean span cosine against the sent voice at or over rows1886's keep line (a clip that does not follow
# the voice cannot show the split keeps it), the on arm's not more than 0.05 under the off arm's, no more clipped
# samples, level within 1 dB, noise floor within 3 dB.
import importlib.util
import json
import os
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("rows1942", Path(__file__).with_name("rows1942.py"))
r42 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r42)


def _seeds(job):
    on = {p.stem.split("-s")[1] for p in (Path(job) / "voice8").glob("audio-vs8-s*.npy")}
    off = {p.stem.split("-s")[1] for p in (Path(job) / "voice").glob("audio-vs-s*.npy")}
    return tuple(sorted(int(s) for s in on & off))


def prep(job, rows, wav):
    os.environ["VOICE_WAV"] = wav
    r42.VOICE, r42.SEEDS = "voiceB", _seeds(job)
    r42.ARMS = {"vs8": ("voice8", "vs"), "vs": ("voice", None)}
    assert r42.SEEDS, "no seed has a clip in both voice arms"
    r42.prep(job, rows)
    # the off arm's pairs against the sent voice too (rows1942.prep gives a twinless arm only that one: keep it)
    (Path(rows) / "seeds.json").write_text(json.dumps(r42.SEEDS))


def table(rows, plan="w,w,a,a,a,b"):
    rows = Path(rows)
    cos = json.loads((rows / "ecapa.json").read_text())["cos"]
    stats = json.loads((rows / "stats.json").read_text())
    seeds = json.loads((rows / "seeds.json").read_text())
    letters = plan.split(",")
    f = lambda v: "-" if v is None else "%.2f" % v  # noqa: E731
    out = [
        "| seed | clip | arm | voice span / whole | level dB | peak | clipped | noise floor dB | speech share | on against off, span / whole |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    m = {"vs": [], "vs8": []}
    worst = {"level": 0.0, "noise": 0.0, "clipped": 0}
    for s in seeds:
        i = s - 42
        what = {"w": "untimed, the job's voice", "a": "new voice", "b": "the job's voice, new file"}.get(
            letters[i] if i < len(letters) else "?", "?"
        )
        for arm in ("vs", "vs8"):
            tag = f"{arm}-s{s}"
            st, d = stats[tag], cos.get(f"after/{tag}~voiceB") or {}
            x = cos.get(f"after/{tag}~vs-s{s}") or {} if arm == "vs8" else {}
            if d.get("span") is not None:
                m[arm].append(d["span"])
            out.append(
                f"| {s} | {what} | {'split on' if arm == 'vs8' else 'split off'} | {f(d.get('span'))} / {f(d.get('whole'))} "
                f"| {st['rms_db']} | {st['peak']} | {st['clipped_samples']} | {st['noise_floor_db']} | {st.get('speech_share')} "
                f"| {f(x.get('span')) + ' / ' + f(x.get('whole')) if arm == 'vs8' else ''} |"
            )
        a, b = stats[f"vs8-s{s}"], stats[f"vs-s{s}"]
        worst["level"] = max(worst["level"], abs(a["rms_db"] - b["rms_db"]))
        worst["noise"] = max(worst["noise"], abs(a["noise_floor_db"] - b["noise_floor_db"]))
        worst["clipped"] = max(worst["clipped"], a["clipped_samples"] - b["clipped_samples"])
    mean = {k: (sum(v) / len(v) if v else None) for k, v in m.items()}
    drop = None if None in mean.values() else mean["vs"] - mean["vs8"]
    keep = r42.r86.PASS
    holds = (
        drop is not None
        and min(mean.values()) >= keep
        and drop <= 0.05
        and worst["clipped"] <= 0
        and worst["level"] <= 1.0
        and worst["noise"] <= 3.0
    )
    line = (
        "sound check, encoder split on against off, %d seeds: mean span cosine against the voice off %s, on %s (drop %s; %.2f keeps "
        "the voice); largest level gap %.1f dB, noise floor gap %.1f dB, clipped samples added %d: %s"
        % (
            len(seeds),
            f(mean["vs"]),
            f(mean["vs8"]),
            f(drop),
            keep,
            worst["level"],
            worst["noise"],
            worst["clipped"],
            "holds" if holds else "does NOT hold",
        )
    )
    text = "\n".join(out) + "\n\n" + line + "\n"
    (rows / "snd-table.md").write_text(text)
    (rows / "snd-line.txt").write_text(line + "\n")
    print(text)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "prep" and len(a) == 4:
        prep(a[1], a[2], a[3])
    elif a and a[0] == "table" and len(a) in (2, 3):
        table(*a[1:])
    else:
        sys.exit("snd1942t.py prep <job folder> <rows dir> <voice wav> | table <rows dir> [plan letters]")
