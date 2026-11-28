"""t940: each clip's audio after sulphur's served export, and whether its speech is understood. Every arm alike.

The export is task 863's (export863.py: sulphur's own audio_limit module at its HEAD, lift to -15 dB, limiter, AAC
192k as h3.py does). The speech check is task 863's too (Whisper distil-large-v3, offline): the script is the
prompt's quoted lines of five words or more; read the uncached clip beside the cached one, not the absolute number.
Lip sync is not measured. Writes <out folder>/audio.json and prints one line per clip and one per job kind and arm.
Run inside post940.sh, or: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t940/audio940.py <frames>
"""
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "t863")]
import export863 as E  # noqa: E402
import speech863 as S  # noqa: E402

KEEP = ("lufs", "lra", "peak", "clipped", "crest_db", "flatness", "range_db", "raw_level", "lift_db", "lift_at_bound", "limited_share")


def main():
    frames = int(sys.argv[1])
    out = Path(os.environ.get("T940_O") or f"/home/smarton/fasth3/data/t940/out/f{frames}")
    cases = json.loads((Path(os.environ.get("T940_CASES", "/home/smarton/fasth3/data/t769/cases")) / "cases.json").read_text())
    E.OUT = E.SHEET = out / "audio"  # export() writes export/<key>.m4a and mp4/<key>.mp4 under these
    for sub in ("export", "mp4"):
        (E.OUT / sub).mkdir(parents=True, exist_ok=True)
    mod, served = E.served_module()
    asr, clips = S.Asr(), {}
    for mp4 in sorted(out.glob("*_s[0-9]_*.mp4")):
        tag = mp4.stem
        m = re.fullmatch(r"(t2v|fl2v)_(\w+?)_s(\d)_(.+)", tag)
        if m is None or not mp4.with_suffix(".npy").exists():
            print(f"skip {tag}: no raw waveform or an unknown name")
            continue
        mode, case, seed, arm = m.groups()
        a = E.export(tag, str(mp4)[:-4], mod)
        text, spans = asr(S.wave16k(E.SHEET / "mp4" / f"{tag}.mp4"))
        lines = [q for q in re.findall(r'"([^"]+)"', cases[case][mode]) if len(q.split()) >= 5]
        clips[tag] = dict(mode=mode, case=case, seed=int(seed), arm=arm, bed_db=a["pct"]["10"], text=text,
                          speech_s=[spans[0][0], spans[-1][1]] if spans else None, **{k: a[k] for k in KEEP}, **S.score(text, lines))
        print(tag, json.dumps({k: v for k, v in clips[tag].items() if k != "text"}))
    tmp = out / "audio.json.tmp"
    tmp.write_text(json.dumps(dict(served=served, target_db=E.TARGET_DB, clips=clips), indent=1))
    tmp.rename(out / "audio.json")
    groups = defaultdict(list)
    for c in clips.values():
        groups[(c["mode"], c["arm"])].append(c)
    mean = lambda v: sum(v) / len(v)
    for (mode, arm), g in sorted(groups.items()):
        heard = [c["hits"] / c["script_words"] for c in g if c.get("script_words")]
        print(f"AUDIO {mode} {arm} n={len(g)} lufs={mean([c['lufs'] for c in g]):.2f} peak_max={max(c['peak'] for c in g):.2f} "
              f"clipped_max={max(c['clipped'] for c in g):.5f} bed_db={mean([c['bed_db'] for c in g]):.1f} "
              f"flatness={mean([c['flatness'] for c in g]):.3f} lra={mean([c['lra'] for c in g]):.1f} "
              f"script_heard={mean(heard) if heard else float('nan'):.2f} wer={mean([c['wer'] for c in g if 'wer' in c] or [float('nan')]):.2f}")


if __name__ == "__main__":
    main()
