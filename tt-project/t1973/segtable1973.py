#!/usr/bin/env python3
"""Task 1973: the tables over seg1973.py's rows (the sound outside the line by stretches), with the mouth rows.

  python3 segtable1973.py SEG.jsonl [SEG.jsonl ...] [--mouth MOUTH.jsonl] [--clips] [--json OUT.jsonl]
"""
import os, json, statistics, sys

FULL = len(os.environ.get("LINE1973", "the quick delivery arrives on tuesday morning before the market opens").split()) - 1  # a full line: all its words but one at most
from collections import defaultdict
from pathlib import Path


def med(v):
    return round(statistics.median(v), 2) if v else None


def opt(name):
    if name in sys.argv:
        v = sys.argv[sys.argv.index(name) + 1]
        return v
    return None


def main():
    mouthp, outp = opt("--mouth"), opt("--json")
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in (mouthp, outp)]
    rows = {}
    for a in args:
        for l in Path(a).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                rows[r["tag"]] = r
    mouth = {}
    if mouthp:
        mouth = {json.loads(l)["tag"]: json.loads(l) for l in Path(mouthp).read_text().splitlines() if l.strip()}
    rows = sorted(rows.values(), key=lambda r: (r["kind"], r["prompt"], r["fwd"], r["seed"]))
    groups, slim, mk = defaultdict(list), [], defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["prompt"], r["fwd"])].append(r)
        st = r["stretches"]
        lines = [s for s in st if s["kind"].startswith("line")]
        other = [s for s in st if not s["kind"].startswith("line")]
        t0 = min((s["a"] for s in lines), default=None)
        r["_before"] = round(sum(s["b"] - s["a"] for s in other if t0 is not None and s["b"] <= t0 + 0.01), 2)
        r["_after"] = round(sum(s["b"] - s["a"] for s in other if t0 is not None and s["a"] >= t0), 2)
        r["_out"] = round(sum(s["b"] - s["a"] for s in other if s["kind"] == "voice"), 2)
        r["_inline"] = sum(s.get("full_read_extras", 0) for s in lines)
        r["_line_s"] = round(sum(s["b"] - s["a"] for s in lines), 2)
        s = {k: r.get(k) for k in ("tag", "kind", "prompt", "fwd", "seed", "keep", "cut", "full_read_n_extra")}
        s.update(line_stretches=[[x["a"], x["b"]] for x in lines],
                 other_stretches=[{k: x.get(k) for k in ("a", "b", "kind", "text", "n_words", "prob", "det_share", "level_db_rel", "own_line_hit")} for x in other],
                 voice_outside_line_s=r["_out"], before_s=r["_before"], after_s=r["_after"], extras_inside_line_stretch=r["_inline"])
        m = mouth.get(r["tag"])
        if m:
            fps, d = m["fps"], m["d_mouth"]
            def mean(a, b):
                v = d[int(a * fps) : max(int(a * fps) + 1, int(b * fps))]
                return sum(v) / len(v) if v else None
            ml = [mean(x["a"], x["b"]) for x in lines]
            mo = [mean(x["a"], x["b"]) for x in other if x["kind"] == "voice"]
            ends = sorted([x["a"], x["b"]] for x in st)
            mp = [mean(p + 0.1, q - 0.1) for (_, p), (q, _) in zip(ends, ends[1:]) if q - p >= 0.4]
            s["mouth"] = {"line": med([v for v in ml if v]), "other_voice": med([v for v in mo if v]), "pause": med([v for v in mp if v])}
            for k, v in s["mouth"].items():
                if v is not None:
                    mk[k].append(v)
            if s["mouth"]["line"] and s["mouth"]["other_voice"]:
                mk["other_voice / line"].append(s["mouth"]["other_voice"] / s["mouth"]["line"])
        slim.append(s)
        if "--clips" in sys.argv:
            c = r.get("cut", {})
            print(f"{r['tag']}: line {[[x['a'], x['b']] for x in lines]}"
                  + "".join(f" | {x['kind']} {x['a']}-{x['b']} ({x['level_db_rel']:+.0f} dB, detector {x['det_share']}): '{x.get('text', '')}'" for x in other)
                  + f" | words outside the line in the full read {r.get('full_read_n_extra')}"
                  + (f" | extras inside the line's stretch {r['_inline']}" if r["_inline"] else "")
                  + f" | cut: {c.get('line_hit')}/11, {c.get('n_extra')} extra, detector outside {c.get('det_outside_keep_s')} s"
                  + (f" | mouth {s['mouth']}" if "mouth" in s else ""))
    print("\ngroup: clips | with voice-like sound outside the line (0.5 s or more) | its seconds each seed | of those, clips where the full "
          "read gave 0 extra words | line stretch s (median) | after the cut: full line (10+ of 11), 0 extra words, no detector speech outside")
    tot = defaultdict(int)
    for g, rs in groups.items():
        w = [r for r in rs if r["_out"] >= 0.5 or r["_inline"]]
        silent = [r for r in w if not r.get("full_read_n_extra")]
        ok = [r for r in rs if r.get("cut") and r["cut"]["line_hit"] >= FULL and r["cut"]["n_extra"] == 0 and r["cut"]["det_outside_keep_s"] <= 0.1]
        print(f"{g[0]} {g[1]} f{g[2]}: {len(rs)} | {len(w)} | {[(r['seed'], r['_out']) for r in rs]} | {len(silent)} | "
              f"{med([r['_line_s'] for r in rs])} | {len(ok)} of {len(rs)}")
        for k, v in (("clips", len(rs)), ("with", len(w)), ("silent", len(silent)), ("cut_ok", len(ok))):
            tot[(g[0], k)] += v
            tot[("all", k)] += v
    print("totals:", {f"{k[0]} {k[1]}": v for k, v in tot.items()})
    if mk:
        print("mouth-box change a frame, median over clips:", {k: (med(v), len(v), round(min(v), 2), round(max(v), 2)) for k, v in mk.items()})
    if outp:
        Path(outp).write_text("".join(json.dumps(s) + "\n" for s in slim))


if __name__ == "__main__":
    main()
