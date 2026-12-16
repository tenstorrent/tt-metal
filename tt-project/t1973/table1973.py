#!/usr/bin/env python3
"""Task 1973: the tables over words1973.py's rows.

  python table1973.py ROWS.jsonl [ROWS.jsonl ...] [--clips] [--json OUT.jsonl]
"""
import os, json, statistics, sys

FULL = len(os.environ.get("LINE1973", "the quick delivery arrives on tuesday morning before the market opens").split()) - 1  # a full line: all its words but one at most
from collections import Counter, defaultdict
from pathlib import Path


def med(v):
    return round(statistics.median(v), 2) if v else None


def words(ws):
    return " ".join(f"{w[0]}" for w in ws)


def src_counts(ws):
    c = Counter()
    for w in ws:
        s = w[4] if len(w) > 4 else "none"
        c["stop" if s.endswith("*") else ("prompt" if s.startswith("prompt") else s)] += 1
    return dict(c)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    clips = "--clips" in sys.argv
    out = None
    if "--json" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--json") + 1])
        args.remove(str(out))
    rows = {}
    for a in args:
        for l in Path(a).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                rows[r["tag"]] = r
    rows = sorted(rows.values(), key=lambda r: (r["kind"], r["prompt"], r["fwd"], r["seed"]))
    slim = []
    groups = defaultdict(list)
    for r in rows:
        g = (r["kind"], r["prompt"], r["fwd"])
        groups[g].append(r)
        if "line_span" not in r:
            s = {"tag": r["tag"], "line": None, "text": r["text"]}
            slim.append(s)
            if clips:
                print(f"{r['tag']}: NO LINE FOUND | {r['text']}")
            continue
        t0, t1 = r["line_span"]
        b, a = r["extra_before"], r["extra_after"]
        s = {"tag": r["tag"], "kind": r["kind"], "prompt": r["prompt"], "fwd": r["fwd"], "seed": r["seed"],
             "line_span_s": [t0, t1], "line_hit": r["line_hit"], "line_s": round(t1 - t0, 2),
             "extra_before": words(b), "before_span_s": [b[0][1], b[-1][2]] if b else None,
             "extra_after": words(a), "after_span_s": [a[0][1], a[-1][2]] if a else None,
             "n_before": len(b), "n_after": len(a), "sources": src_counts(b + a), "quotes": r.get("quotes", []),
             "gap": r.get("gap", {}), "speech_end_s": r.get("speech_end_s"), "extra_prob": r.get("extra_prob"),
             "line_prob": r.get("line_prob"), "detector_segments": r.get("detector_segments"),
             "cut_line_hit": r["cut"]["line_hit"], "cut_n_extra": r["cut"]["n_extra"], "cut_text": r["cut"]["text"]}
        slim.append(s)
        if clips:
            print(f"{r['tag']}: line {t0:.2f}-{t1:.2f} s ({r['line_hit']}/11)"
                  + (f" | before {b[0][1]:.2f}-{b[-1][2]:.2f}: '{words(b)}'" if b else "")
                  + (f" | after {a[0][1]:.2f}-{a[-1][2]:.2f}: '{words(a)}'" if a else "")
                  + f" | src {src_counts(b + a)} | quotes {[(q['src'], q['words']) for q in r.get('quotes', [])]}"
                  + f" | gap {r.get('gap')} | det {r.get('detector_segments')}"
                  + f" | cut: {r['cut']['line_hit']}/11, {r['cut']['n_extra']} extra")
    print("\ngroup: clips, with extras, extra words (each seed), where, line length s (median), speech end s (median), "
          "after the cut: clips with the full line and 0 extras")
    for g, rs in groups.items():
        ok = [r for r in rs if "line_span" in r]
        ne = [r["n_extra"] for r in ok]
        where = Counter()
        for r in ok:
            if r["extra_before"]:
                where["before"] += 1
            if r["extra_after"]:
                where["after"] += 1
        cut_ok = sum(1 for r in ok if r["cut"]["line_hit"] >= FULL and r["cut"]["n_extra"] == 0)
        print(f"{g[0]} {g[1]} f{g[2]}: {len(rs)}, {sum(1 for n in ne if n)}, "
              f"{[(r['seed'], r['n_extra']) for r in ok]}, {dict(where)}, "
              f"{med([r['line_span'][1] - r['line_span'][0] for r in ok])}, {med([r['speech_end_s'] for r in ok])}, "
              f"{cut_ok} of {len(ok)}" + (f", no line in {len(rs) - len(ok)}" if len(ok) < len(rs) else ""))
    src = defaultdict(Counter)
    for r in rows:
        if "line_span" in r:
            for k, v in src_counts(r["extra_before"] + r["extra_after"]).items():
                src[r["kind"]][k] += v
    print("\nsource of the extra words, by kind:", {k: dict(v) for k, v in src.items()})
    sec = defaultdict(list)
    for r in rows:
        for k, v in r["seconds"].items():
            sec[k].append(v)
        if "cut" in r:
            sec["whisper_on_cut"].append(r["cut"]["whisper_s"])
    print("seconds a clip, median (min-max):",
          {k: f"{med(v)} ({min(v)}-{max(v)})" for k, v in sec.items()})
    if out:
        out.write_text("".join(json.dumps(s) + "\n" for s in slim))


if __name__ == "__main__":
    main()
