"""t1700: is this task's stock clip the clip task 1693's stock arm made? Per seed the latent sha256, the frames
sha256 and, when both records carry it, the audio sha256 of the two records are compared. The first line printed is
the verdict:
  STOCK_EQUAL      every compared hash equal on every seed                           (exit 0)
  STOCK_DIFFERENT  a hash differs, or 1693's record is not the one this file knows   (exit 1)
  STOCK_MISSING    a record of this task's stock arm is not there or has no hashes   (exit 2)
1693's side is its record `<1693 folder>/<1693 label>-<case>-s<seed>.json` when it is there (the frames and audio
hashes are then compared at full length); without it the 16-hex prefixes below (latent and frames alone; task 1693's
stock records hold the same values as task 1686's, from which they were first read).
A record's latent hash is a 16-hex prefix as the driver writes it. The noise hashes are shown, not judged. The audio
hash is judged when both records carry it; when one lacks it, it is shown in the info line and not judged.
Usage: python3 -I stockeq1700.py <1700 folder> <1700 label> <case> <1693 folder> <1693 label> [seed ...]
  e.g. stockeq1700.py /home/smarton/fasth3/data/t1700/out/fl1700a-stock fl1700a-stock mos-n243-f6-t \
         /home/smarton/fasth3/data/t1693/out/fl1693a-stock fl1693a-stock
"""
import json
import sys
from pathlib import Path

# task 1693's stock arm (fl1693a-stock; the same values as task 1686's fl1686b-stock), case mos-n243-f6-t:
# seed -> (latent sha256, frames sha256), 16-hex prefixes
KNOWN = {
    44: ("73e4c51f503360d3", "c126f1c4565da800"),
    42: ("f5dc2dd20023943c", "0c2afa7c3514daa5"),
    43: ("a73b953323c10b77", "271a81ad431ebe84"),
}
KNOWN_CASE = "mos-n243-f6-t"


def load(folder, label, case, seed):
    p = Path(folder) / f"{label}-{case}-s{seed}.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def same(a, b):
    """Two hex strings of maybe different lengths: equal over the shorter one, which is at least 16 long."""
    n = min(len(a), len(b))
    return n >= 16 and a[:n] == b[:n]


def compare(mine_dir, mine_label, case, ref_dir, ref_label, seeds):
    lines, verdict = [], "STOCK_EQUAL"
    for seed in seeds:
        m, r = load(mine_dir, mine_label, case, seed), load(ref_dir, ref_label, case, seed)
        known = KNOWN.get(seed) if case == KNOWN_CASE else None
        ml, mf = ((m or {}).get("latent_sha256") or ""), ((m or {}).get("frames_sha256") or "")
        if not ml or not mf:
            verdict = "STOCK_MISSING"
            lines.append(f"s{seed} MISSING  no record with both hashes: {mine_dir}/{mine_label}-{case}-s{seed}.json")
            continue
        ma, ra = "", ""
        if r and r.get("latent_sha256") and r.get("frames_sha256"):
            rl, rf, src = r["latent_sha256"], r["frames_sha256"], "1693's record"
            ma, ra = (m.get("audio_sha256") or ""), (r.get("audio_sha256") or "")
            if known and not (same(rl, known[0]) and same(rf, known[1])):
                if verdict == "STOCK_EQUAL":
                    verdict = "STOCK_DIFFERENT"
                lines.append(
                    f"s{seed} REF-CONFLICT  {ref_dir}/{ref_label}-{case}-s{seed}.json has latent {rl[:16]} frames"
                    f" {rf[:16]}, this file knows {known[0]} / {known[1]}: not 1693's stock record"
                )
        elif known:
            rl, rf, src = known[0], known[1], "the 16-hex prefixes kept in stockeq1700.py (1693's record is not here)"
        else:
            if verdict == "STOCK_EQUAL":
                verdict = "STOCK_DIFFERENT"
            lines.append(f"s{seed} NO-REFERENCE  no 1693 record and no kept value for seed {seed}, case {case}")
            continue
        judged = [("latent", ml, rl), ("frames", mf, rf)]
        if ma and ra:  # both records carry the audio hash: it is judged as the third item
            judged.append(("audio", ma, ra))
        for name, a, b in judged:
            eq = same(a, b)
            if not eq and verdict == "STOCK_EQUAL":
                verdict = "STOCK_DIFFERENT"
            lines.append(
                f"s{seed} {name} {'equal    ' if eq else 'DIFFERENT'}  1700 {a}  1693 {b}"
                f"  ({min(len(a), len(b))} hex compared; from {src})"
            )
        if r:
            info = []
            for name, get in (
                ("noise video", lambda x: (x.get("noise_sha256") or {}).get("video")),
                ("noise audio", lambda x: (x.get("noise_sha256") or {}).get("audio")),
                ("audio", lambda x: x.get("audio_sha256")),
            ):
                if name == "audio" and ma and ra:
                    continue  # judged above
                a, b = get(m), get(r)
                word = "equal" if a is not None and a == b else "not equal"
                if name == "audio":
                    word += ", not judged (a record has no audio_sha256)"
                info.append(f"{name} {word}")
            lines.append(
                f"s{seed} info: {', '.join(info)}; jobs {m.get('job')} / {r.get('job')}; builds {m.get('build')} /"
                f" {r.get('build')}; trees {(m.get('overlay_commit') or '')[:12]} / {(r.get('overlay_commit') or '')[:12]}"
            )
    return verdict, lines


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    mine_dir, mine_label, case, ref_dir, ref_label = argv[:5]
    seeds = [int(s) for s in argv[5:]] or [44, 42, 43]
    verdict, lines = compare(mine_dir, mine_label, case, ref_dir, ref_label, seeds)
    print(verdict)
    print(
        f"1700 stock {mine_dir}/{mine_label}-{case}-s<seed>.json against 1693 stock {ref_dir}/{ref_label}-{case}-s<seed>.json"
    )
    print("\n".join(lines))
    return {"STOCK_EQUAL": 0, "STOCK_DIFFERENT": 1}.get(verdict, 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
