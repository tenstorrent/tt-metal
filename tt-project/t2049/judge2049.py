#!/usr/bin/env python3
"""Task 2049: PASSLINE.md's bars 1, 2, 4 and 7 from the rows of after2049.sh pic (t2040/pic2040.py's rows).

  judge2049.py <rows-small1.jsonl> [D S]

Prints one line a seed and frame and a verdict a bar. Bars are per seed; a bar is missed when any seed is over.
luma lines are read on raw clips; the serving host corrects them for users.
"""
import json
import statistics as st
import sys

rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
L, R = (sys.argv[2:4] + ["D", "S"])[:2] if len(sys.argv) > 3 else ("D", "S")
FR = ("0", "8", "24", "120")
sd = lambda v: st.pstdev(v) if len(v) > 1 else 0.0
miss = {1: [], 2: [], 4: [], 7: []}
print("luma lines are read on raw clips; the serving host corrects them for users")
for f in FR:
    for name, get in (("lap", lambda s: s["lap"][f]), ("hair", lambda s: s["bands"][f]["hair"])):
        dsd = sd([get(r[L]) for r in rows])
        for r in rows:
            d, a = get(r[L]), get(r[R])
            bad = a < d - dsd
            if bad:
                miss[1].append(f"{r['tag']} f{f} {name} {a} against {d} (dense SD {dsd:.3f})")
            print(f"bar1 {r['tag']} f{f} {name}: dense {d} arm {a} sd {dsd:.3f}{' MISS' if bad else ''}")
    dsd = sd([abs(r[L]["luma_fit"][f]) for r in rows])
    for r in rows:
        d, a = r[L]["luma_fit"][f], r[R]["luma_fit"][f]
        bad = abs(a) > abs(d) + max(dsd, 1.0)
        if bad:
            miss[4].append(f"{r['tag']} f{f} luma offset {a} against {d}")
        print(f"bar4 {r['tag']} f{f} luma offset: dense {d} arm {a}{' MISS' if bad else ''}")
for r in rows:
    b = r.get("bg") or {}
    own = (b.get("left") or {}).get("cam_px", 0) >= 0.5 and (b.get("right") or {}).get("cam_px", 0) >= 0.5
    ratio = b.get("ratio_own") if own else b.get("ratio_mean")
    bad = (not b.get("valid")) or ratio is None or ratio > 1.10
    if bad:
        miss[2].append(f"{r['tag']} background ratio {ratio} (valid {b.get('valid')})")
    print(f"bar2 {r['tag']} background: ratio_mean {b.get('ratio_mean')} ratio_own {b.get('ratio_own')} read {'own' if own else 'mean'}{' MISS' if bad else ''}")
    sl, sr = r[L].get("sound") or {}, r[R].get("sound") or {}
    if sl and sr:
        bad = abs(sr["lufs"] - sl["lufs"]) > 1.0 or sr["clip_share"] > sl["clip_share"]
        if bad:
            miss[7].append(f"{r['tag']} LUFS {sr['lufs']} against {sl['lufs']}, clipped {sr['clip_share']} against {sl['clip_share']}")
        print(f"bar7 {r['tag']} loudness: dense {sl['lufs']} arm {sr['lufs']} LUFS, clipped {sl['clip_share']} / {sr['clip_share']}{' MISS' if bad else ''}")
    p, fl, fr = r.get("pair") or {}, r[L].get("flick1923") or {}, r[R].get("flick1923") or {}
    print(f"info {r['tag']}: PSNR {p.get('psnr_mean')} (min {p.get('psnr_min')} at frame {p.get('worst_frame')}), PCC {p.get('pcc')}, "
          f"audio cosine {p.get('audio_cosine')}, still-quarter flicker dense {fl.get('still_quarter')} arm {fr.get('still_quarter')}")
for k in sorted(miss):
    print(f"BAR {k}: {'MISS: ' + '; '.join(miss[k]) if miss[k] else 'holds'}")
