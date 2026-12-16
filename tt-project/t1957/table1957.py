"""Task 1957: the rows of one job folder (rows.jsonl of drive1957.py). python3 table1957.py <out/label> [more]

Per process: the byte pairs (pictures and sound, on against off: same seed, same inputs), then per arm the set-up
(first step end minus the median forward), the forward, the denoise section and the clip's wall seconds of the
timed clips (letters a and r; d is the off arm again at the end), and the first request on the short buffer (f).
"""
import json
import statistics as st
import sys
from pathlib import Path


def rows(path):
    out = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("kind") == "load":
            out = []  # a resent job starts the process again: only its last run counts
        out.append(row)
    return out


def split(row):
    ends = row["step_end_s"]
    fwd = st.median(b - a for a, b in zip(ends, ends[1:]))
    return ends[0] - fwd, fwd


def main(folders):
    for folder in folders:
        for path in sorted(Path(folder).glob("*/rows.jsonl")):
            got = rows(path)
            clips = [r for r in got if r.get("kind") == "clip"]
            load = next((r for r in got if r.get("kind") == "load"), {})
            ends = [r["kind"] for r in got if r.get("kind") in ("done", "failed", "stopped", "cut")]
            print(
                f"== {path.parent}: {len(clips)} clips, ends {ends}, load {load.get('load_s')} s, "
                f"{load.get('pipeline')}, split {load.get('audio_t_shard')}, short {load.get('short_rows')}"
            )
            off = {(r["seed"], r["shift"]): r for r in clips if r["arm"] == "off"}
            for r in clips:
                twin = off.get((r["seed"], r["shift"]))
                if r["arm"] == "on" and twin:
                    print(
                        f"pair s{r['seed']} shift {r['shift']} ({twin['tag']} | {r['tag']}): pictures "
                        f"{'equal' if r['sha'] == twin['sha'] else 'DIFFER'}, sound "
                        f"{'equal' if r['audio_sha'] == twin['audio_sha'] else 'DIFFER'}, "
                        f"rows {twin['cond_rows']} | {r['cond_rows']}, seq {r['seq']}"
                    )
            for r in clips:
                setup, fwd = split(r)
                den = r["sections_s"].get("denoising")
                print(
                    f"{r['tag']:16s} set-up {setup:.3f} fwd {fwd:.3f} denoise {den} wall {r['wall_s']:.2f} "
                    f"load1 {r['before']['load1']} sections {json.dumps(r['sections_s'])}"
                )
            for arm, letters in (("off", "ar"), ("on", "ar"), ("off", "d")):
                pick = [r for r in clips if r["arm"] == arm and r["plan"] in letters]
                if pick:
                    ups = [split(r)[0] for r in pick]
                    print(
                        f"mean {arm} {letters}: n {len(pick)} set-up {st.mean(ups):.3f} ({min(ups):.3f}-{max(ups):.3f}) "
                        f"fwd {st.mean(split(r)[1] for r in pick):.3f} "
                        f"denoise {st.mean(r['sections_s']['denoising'] for r in pick):.3f} "
                        f"wall {st.mean(r['wall_s'] for r in pick):.3f}"
                    )


if __name__ == "__main__":
    main(sys.argv[1:])
