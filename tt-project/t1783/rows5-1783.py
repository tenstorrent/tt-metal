#!/usr/bin/env python3
"""rows5-1783.py: FastH3 task 1783: the seconds table of jobs 5 and 6 (labels sv5, sv6; tree 3eac3ce13fc9) beside the
same arms of jobs 3 and 4 (tree 264031bf5552), from their records (no device, no clip opened), and the picture twin of
each man-scene clip by the record's frames hash. `rows5-1783.py > .../split-voice/rows/SECONDS-sv5.md`."""
import json
import os
import statistics as st

O = "/home/smarton/fasth3/data/split-voice/out"
ARMS = [  # (job, file prefix of the clip, token part, arm, what, the job of its picture twin)
    ("sv3", "em", "manfl-10-f2r2-2p-va-s", "A", "served file, 2 + 2, first pass's sound (job 3)", None),
    ("sv5", "em", "manfl-10-f2r2-2p-va-s", "AF", "served file, 2 + 2, full-sound", "sv3"),
    ("sv5", "em", "womfl-10-f2r2-2p-vb-s", "AF-w", "served file, 2 + 2, full-sound, woman scene", None),
    ("sv3", "ec", "manfl-10-f2r2-2p-va-s", "D1", "card file, 2 + 2, first pass's sound (job 3)", None),
    ("sv5", "ec", "manfl-10-f2r2-2p-va-s", "D1F", "card file, 2 + 2, full-sound", "sv3"),
    ("sv5", "ec", "womfl-10-f2r2-2p-vb-s", "D1F-w", "card file, 2 + 2, full-sound, woman scene", None),
    ("sv4", "ec", "manfl-10-f3r2-2p-va-s", "D2", "card file, 3 + 2, first pass's sound (job 4)", None),
    ("sv5", "ec", "manfl-10-f3r2-2p-va-s", "D2F", "card file, 3 + 2, full-sound", "sv4"),
    ("sv5", "ec", "womfl-10-f3r2-2p-vb-s", "D2F-w", "card file, 3 + 2, full-sound, woman scene", None),
    ("sv6", "ec", "womfl-10-f3r2-2p-vb-s", "D2F-w", "card file, 3 + 2, full-sound, woman scene (job 6)", None),
    ("sv3", "em", "manfl-10-f4-eu-va-s", "C", "served file, one pass 4 (job 3)", None),
    ("sv6", "em", "manfl-10-f6-eu-va-s", "C6", "served file, one pass 6", None),
    ("sv6", "em", "manfl-10-f8-eu-va-s", "C8", "served file, one pass 8", None),
    ("sv3", "ec", "manfl-10-f6-eu-va-s", "D0", "card file, one pass 6 (job 3)", None),
]


def load(lab):
    f = f"{O}/{lab}/results.jsonl"
    return [json.loads(x) for x in open(f)] if os.path.exists(f) else []


def main():
    recs = {lab: load(lab) for lab in ("sv3", "sv4", "sv5", "sv6")}
    pre = lambda r: os.path.basename(r.get("clip") or "")[:2]
    print("# Task 1783: seconds per clip of jobs 5 and 6 (tree 3eac3ce13fc9) beside jobs 3 and 4, yyz2-d30u08, 12-13\n")
    print(
        "10 s clip, 1344x768, start + last pictures and a voice reference; the first clip of each arm in a process is a"
    )
    print(
        "warm-up and is not timed. load = the host's 1-minute load at the clip's start. twin = the frames hash equals the"
    )
    print("same token's of job 3 or 4 (the picture is bit-equal).\n")
    print(
        "| arm | what | seed | clip s | load | prompt | pictures | ref | small fwd | upscale | full fwd | between | sound dec | video dec | rest | sound from | twin |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    means = {}
    for lab, px, key, arm, what, twin in ARMS:
        got = []
        for r in recs[lab]:
            if key not in r["token"] or pre(r) != px or r.get("warm_up_clip"):
                continue
            s = r["stages"]
            low = s.get("lowres_forward_s") or []
            ref = (s.get("refine_forward_s") or []) if low else (s.get("forward_s") or [])
            f = lambda v: "+".join(f"{x:.2f}" for x in v) if v else "-"
            tw = "-"
            if twin:
                t = [x for x in recs[twin] if x["token"] == r["token"] and pre(x) == px]
                tw = "no record" if not t else ("yes" if t[0]["frames_sha256"] == r["frames_sha256"] else "differs")
            mark = " (load 20 or over)" if r["load1"] >= 20 else ""
            print(f"| {arm} | {what} | {r['seed']} | {r['call_s']:.2f}{mark} | {r['load1']:.1f} | {s['prompt_encode_s']:.2f} | "
                  f"{s['picture_encode_s']:.2f} | {(s.get('reference_prepare_s') or 0) + (s.get('reference_encode_s') or 0):.2f} | {f(low)} | "
                  f"{s.get('upscale_s') or 0:.2f} | {f(ref)} | {s['between_forwards_s']:.2f} | {s['audio_decode_s']:.2f} | "
                  f"{s['vae_decode_s']:.2f} | {s['rest_s']:.2f} | {r.get('sound_from') or '-'} | {tw} |")  # fmt: skip
            got.append(r)
        if got:
            means[(lab, arm)] = (st.mean(x["call_s"] for x in got), got)
    print("\n## Means of the timed clips and the split (seconds)\n")
    print(
        "| job | arm | clips | clip s | min - max | load | prompt | pictures + ref | forwards | upscale | between | decodes | rest | sum | clip s - 8.0 |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (lab, arm), (m, got) in means.items():
        g = lambda fn: st.mean(fn(x["stages"]) for x in got)
        parts = [g(lambda s: s["prompt_encode_s"]), g(lambda s: s["picture_encode_s"] + (s.get("reference_prepare_s") or 0) + (s.get("reference_encode_s") or 0)),
                 g(lambda s: sum(s["forward_s"])), g(lambda s: s.get("upscale_s") or 0), g(lambda s: s["between_forwards_s"]),
                 g(lambda s: s["audio_decode_s"] + s["vae_decode_s"]), g(lambda s: s["rest_s"])]  # fmt: skip
        c = [x["call_s"] for x in got]
        print(f"| {lab} | {arm} | {len(got)} | {m:.2f} | {min(c):.2f} - {max(c):.2f} | {st.mean(x['load1'] for x in got):.1f} | "
              + " | ".join(f"{p:.2f}" for p in parts) + f" | {sum(parts):.2f} | {m - 8.0:+.2f} |")  # fmt: skip
    print("\nB (served file, 2 + 2 plain, job 1): 7.71 s. Rule line 10: the full-sound arm within 0.40 s of it.")


if __name__ == "__main__":
    main()
