#!/usr/bin/env python3
"""t1041: README.txt for the look-10s pairs. Every score is copied as text from gate.txt and cam.txt
and bg.jsonl of the scoring run (nothing recomputed); only the order of the top three is derived, from the copied delta."""
import re, sys, os, json, datetime, zoneinfo
SRC = "/home/smarton/fasth3/data/t927/out_cam10_f243"
OUT = "/home/smarton/fasth3/private/t927-stepcache/look-10s"
img, bg = {}, {}
mean_img = mean_bg = None
for l in open(f"{SRC}/gate.txt"):
    m = re.match(r"t2v_(cam\d)_s(\d+) imaging (\S+) -> (\S+) \((\S+)\)", l)
    if m: img[int(m[2])] = (m[1], m[3], m[4], m[5])
    m = re.match(r"MEAN imaging (\S+) -> (\S+) \((\S+)\)", l)
    if m: mean_img = m.groups()
own = {}
for l in open(f"{SRC}/bg.jsonl"):
    if l.startswith("{"):
        d = json.loads(l); m = re.match(r"t2v_(cam\d)_s(\d+)$", d["label"])
        own[int(m[2])] = (m[1], "%.3f" % d["dense"]["swim_mean"], "%.3f" % d["arm"]["own"]["swim_mean"], "%.3f" % d["ratio_own"], str(d["valid"]))
for l in open(f"{SRC}/cam.txt"):
    m = re.match(r"t2v_(cam\d)_s(\d+)\s+counts=(\S+) .*swim_mean (\S+) -> (\S+) \(x(\S+), own mask x(\S+)\) p95 (\S+) -> (\S+)", l)
    if m and int(m[2]) not in bg:
        s_ = int(m[2]); bg[s_] = own[s_]
        assert own[s_][1] == m[4] and own[s_][3] == m[7] and m[3] == "True", (s_, own[s_], m.groups())  # bg.jsonl and cam.txt agree
    m = re.match(r"counting pairs (\d+): swim_mean (\S+) -> (\S+) \(x\S+\); off arm seed-to-seed SD/mean (\S+); own-mask ratio mean (\S+) max (\S+)", l)
    if m and mean_bg is None: mean_bg = m.groups()
seeds = sorted(s for s in img if s in bg and os.path.getsize(f"{OUT}/pair_s{s}.mp4") > 0)
assert len(seeds) == 20 and mean_img and mean_bg and mean_bg[0] == "20", (len(seeds), mean_img, mean_bg)
assert all(img[s][0] == bg[s][0] == ("cam2" if s % 2 else "cam1") and bg[s][4] == "True" for s in seeds)
kind = {"cam1": "pan     ", "cam2": "tracking"}
def row(s):
    c, a, b, d = img[s]; _, x, y, r, _ = bg[s]
    return f"  pair_s{s}.mp4".ljust(16) + f"{kind[c]}  imaging {a} -> {b} ({d})   background {x} -> {y} px a frame (x{r})"
worst = sorted(seeds, key=lambda s: float(img[s][3]))[:3]
now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST %Y-%m-%d")
check = open(sys.argv[1]).read().strip().splitlines()[-1] if len(sys.argv) > 1 else "not run"
L = [
 "Base MiniMax H3 (50 steps), step cache off against on: 20 playable side-by-side pairs, 10 s text-to-video, 1344x768.",
 f"Built {now} (task 1041) for the user's look; order o174.",
 "",
 "LOOK AT THESE THREE FIRST: the largest VBench imaging drops with the cache on",
] + [row(s) for s in worst] + [
 "  pair_s2 is also the one pair of 20 outside the background pair rule (x3.674); ../VERDICT.txt says its stills",
 "  and x-t slices show no swim, but nobody had played it back.",
 "",
 "HOW TO READ A PAIR",
 "  Left = cache off (MINIMAX_H3_STEP_CACHE=0, every step computed, 109.7 s a clip).",
 "  Right = cache on (threshold 0.06276, the default on ltx-rt since 14ba7cfd9dda; 22 of 49 steps reused, 62.6 s a clip).",
 "  Same seed, same prompt, the same frame of both at each moment; labels are in the picture. Sound: the left clip's.",
 "  Each half is 640 px wide (the clips are 1344x768), so fine softening shows less than at full size: the full-size",
 "  clips are /home/smarton/fasth3/data/t927/out_cam10_f243/t2v_<cam>_s<seed>_off.mp4 and ..._default.mp4.",
 "  The two arms drift apart in content over 10 s (LPIPS 0.208), so judge quality, not equal pixels.",
 "  Even seeds = cam1, a slow pan along an old-town street. Odd seeds = cam2, a sideways tracking shot past market stalls.",
 "",
 "ALL 20 PAIRS (scores copied from out_cam10_f243/gate.txt, bg.jsonl and cam.txt, scored 20:51 PST 11-29; nothing recomputed here)",
 "  imaging = VBench imaging quality, off -> on (difference). background = motion of the static background that is not",
 "  the camera's (bgstab.py swim_mean, each arm in its own mask), off -> on, and in brackets on over off: over 1 = the",
 "  cache arm's background moves more.",
] + [row(s) for s in seeds] + [
 f"  Mean of 20: imaging {mean_img[0]} -> {mean_img[1]} ({mean_img[2]}); background ratio mean {mean_bg[4]}, max {mean_bg[5]};",
 f"  off's own seed-to-seed spread of the background number is SD/mean {mean_bg[3]}.",
 "",
 "FILES",
 "  pair_s<seed>.mp4: 1280x366, 24 fps, 243 frames, x264 crf 23 preset medium, 1.5-3.7 MB each.",
 f"  ffprobe check against the sources (duration within 0.2 s, 1280 wide, 243 frames, sound equal to the off clip): {check}.",
 "  Verdict and all other numbers: ../VERDICT.txt. Stills and sheets: ../cam-10s/. Built by tt-project/t1041/build_pairs.sh.",
]
tmp = f"{OUT}/README.txt.part"
open(tmp, "w").write("\n".join(L) + "\n"); os.replace(tmp, f"{OUT}/README.txt")
print("\n".join(L))
