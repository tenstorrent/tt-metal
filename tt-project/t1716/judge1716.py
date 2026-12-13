"""Task 1716: the device before/after rows of the reference-rows cut, read from out/<tag>-<arm>/results.jsonl, and the
verdict by the rule written before the jobs (NOTES.md): per request the latent, frames and audio hashes equal between
the arms, no failure, and no request slower in the after arm. Usage: judge1716.py <before label> <after label> [box].
Writes DEVICE-ROWS-1716.tsv (whole) and prints one short line (the ROWS note). Exit 0 pass, 1 miss, 2 not readable."""
import json
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

D = "/home/smarton/fasth3/data/t1716"
TREE = {"before": "2714361fe8e8", "after": "2e1ce1686eb7"}
REQ = ("a5-s42", "a5-s42-r2", "a8-s42")
WHAT = {
    "a5-s42": "first request",
    "a5-s42-r2": "same request again",
    "a8-s42": "new soundtrack",
    "anc-s42": "no audio ref (twin)",
    "a5-s43": "seed 43, kept reference",
    "anc-s43": "seed 43, no audio ref (twin)",
    "a5-s44": "seed 44, kept reference",
    "anc-s44": "seed 44, no audio ref (twin)",
}
# seeds 43 and 44 with their twins (order of message id 5048, 16:06 PST 12-12): rows and the line "over its twin" only; the pass rule below is as fixed at 15:38 PST
TWINS = (("42", "a5-s42-r2", "anc-s42"), ("43", "a5-s43", "anc-s43"), ("44", "a5-s44", "anc-s44"))
COND_TOL, CLIP_TOL = (
    0.15,
    0.5,
)  # s: what counts as slower (conditioning per request: over before + max(0.15 s, 10% of before), the spread of a loaded host; whole clip on the two warm requests). Set 15:38 PST 12-12, before any device row existed (was 0.05 s flat).


def load(label):
    clips, events = {}, []
    try:
        with open(f"{D}/out/{label}/results.jsonl", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and "total_s" in r and r.get("name"):
                    clips[r["name"]] = r
                elif isinstance(r, dict):
                    events.append(r)
    except OSError:
        pass
    return clips, events


def sec(r, key):
    v = (r.get("sections") or {}).get(key)
    if isinstance(v, dict):
        v = v.get("s")
    if v is None:
        t = (r.get("timers") or {}).get(key)
        v = t.get("s") if isinstance(t, dict) else None
    return v


def cond(r):
    parts = [sec(r, "prepare_references"), sec(r, "encode_references")]
    return round(sum(p for p in parts if p is not None), 3) if any(p is not None for p in parts) else None


def cond_full(r, arm):
    # The before tree prepares (reloads) the audio encoder ahead of the timed encode_references call; the after tree
    # does it inside that call, and only when the rows are not kept. Count it on both arms, or the same work reads as
    # 2 s of extra conditioning on the after arm alone.
    c = cond(r)
    if c is None:
        return None
    p = sec(r, "_prepare_audio_encoder") if arm == "before" else None
    return round(c + (p or 0.0), 3)


def main():
    lb, la = sys.argv[1], sys.argv[2]
    box = sys.argv[3] if len(sys.argv) > 3 else "blx04"
    now = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST %m-%d")
    (cb, eb), (ca, ea) = load(lb), load(la)
    out = [
        f"# task 1716 device rows, written {now} by judge1716.py; box {box}; before = {lb} (tree {TREE['before']}), after = {la} (tree {TREE['after']})",
        "# base H3 + LightX2V ref2v 4 forwards, 10 s 1344x768, first+last + 5 s audio ref (a5) or 8 s (a8), seed 42, then seeds 43 and 44 with their twins while time is left; each arm its own process",
        "# cond_full_s = cond_s + the audio encoder prepare (reload) where it runs outside the timed encode call (before tree: always; after tree: it runs inside encode_references, only on a miss); the slower-check uses cond_full_s",
        "# cond_s = prepare_references + encode_references; pic_s / aud_s = the encoder forwards with their host round trips (timers ref_encode:picture / ref_encode:audio)",
        "arm\ttree\trequest\twhat\tcond_full_s\taud_prepare_s\tcond_s\tprepare_s\tencode_s\tpic_fwd_s\taud_fwd_s\tclip_s\trequest_s\tload1\tjob\tlatent_sha256\tframes_sha256\taudio_sha256",
    ]
    for arm, label, clips in (("before", lb, cb), ("after", la, ca)):
        for name in list(REQ) + [n for n in clips if n not in REQ]:
            r = clips.get(name)
            if r is None:
                out.append(f"{arm}\t{TREE[arm]}\t{name}\t{WHAT.get(name, '')}\tno row")
                continue
            out.append(
                "\t".join(
                    str(x)
                    for x in (
                        arm,
                        TREE[arm],
                        name,
                        WHAT.get(name, ""),
                        cond_full(r, arm),
                        sec(r, "_prepare_audio_encoder"),
                        cond(r),
                        sec(r, "prepare_references"),
                        sec(r, "encode_references"),
                        sec(r, "ref_encode:picture"),
                        sec(r, "ref_encode:audio"),
                        r.get("total_s"),
                        r.get("request_s"),
                        r.get("load1_end"),
                        r.get("job"),
                        str(r.get("latent_sha256"))[:16],
                        str(r.get("frames_sha256"))[:16],
                        str(r.get("audio_sha256"))[:16],
                    )
                )
            )
    fails = [
        f"{arm}:{e.get('name')}:{str(e.get('error'))[:120]}"
        for arm, ev in (("before", eb), ("after", ea))
        for e in ev
        if e.get("event") == "clip_failed"
    ]
    missing = [f"{arm}:{n}" for arm, c in (("before", cb), ("after", ca)) for n in REQ if n not in c]
    differ, slower, short = [], [], []
    for n in REQ:
        b, a = cb.get(n), ca.get(n)
        if not b or not a:
            continue
        for k in ("latent_sha256", "frames_sha256", "audio_sha256"):
            if b.get(k) is None or b.get(k) != a.get(k):
                differ.append(f"{n}:{k}")
        c0, c1 = cond_full(b, "before"), cond_full(a, "after")
        if c0 is not None and c1 is not None and c1 > c0 + max(COND_TOL, 0.10 * c0):
            slower.append(f"{n} cond+prepare {c0}->{c1}")
        if n != "a5-s42" and a["total_s"] > b["total_s"] + CLIP_TOL:
            slower.append(f"{n} clip {b['total_s']}->{a['total_s']}")
        short.append(
            f"{WHAT[n]}: conditioning with the audio encoder prepare {c0}->{c1} s, clip {b['total_s']}->{a['total_s']} s"
        )
    over = []
    for seed, ref, twin in TWINS:
        parts = [
            f"{arm} {c[ref]['total_s'] - c[twin]['total_s']:+.2f} s ({c[ref]['total_s']} against {c[twin]['total_s']})"
            for arm, c in (("before", cb), ("after", ca))
            if ref in c and twin in c
        ]
        if parts:
            over.append(f"seed {seed}: " + ", ".join(parts))
    if over:
        short.append("warm audio-ref clip over its twin with no audio ref, " + "; ".join(over))
        out.append("# warm audio-ref clip over its twin (clip_s, same arm and job): " + "; ".join(over))
    ok = not fails and not missing and not differ and not slower
    verdict = "PASS" if ok else "MISS" if (fails or differ or slower) else "NOT COMPLETE"
    out.append(
        f"# verdict {verdict}: hashes (latent, frames, audio) {'equal on all three requests' if not differ and not missing else 'differ: ' + ', '.join(differ) if differ else 'not all read'}; "
        f"failures {fails or 'none'}; missing {missing or 'none'}; slower (cond_full over before + max({COND_TOL} s, 10%), warm clip over before + {CLIP_TOL} s) {slower or 'none'}"
    )
    dst = (
        os.environ.get("T1716_ROWS_OUT") or D + "/DEVICE-ROWS-1716.tsv"
    )  # the override is for a dry run of this script
    tmp = dst + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(out) + "\n")
    os.replace(tmp, dst)
    print(
        f"{verdict} box {box}, before {TREE['before']} ({lb}) -> after {TREE['after']} ({la}): "
        + "; ".join(short)
        + f"; hashes {'equal' if not differ and not missing else 'DIFFER ' + ','.join(differ) if differ else 'incomplete'}"
        + (f"; failures {fails}" if fails else "")
        + (f"; missing {missing}" if missing else "")
        + (f"; slower {slower}" if slower else "")
    )
    return 0 if ok else 1 if verdict == "MISS" else 2


sys.exit(main())
