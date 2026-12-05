"""mkanswer1321.py ROWS.jsonl STATE [V12.md]: writes the chat answer of task #1321 to stdout (ANSWER.md).
The figures come from the rows file; the prose on adapter v1.2 comes from V12.md when the arm has rows, else a
'not rendered yet' line. STATE is the 'state at HH:MM PST' text."""
import json
import sys

rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    rows[r["label"]] = r
STATE = sys.argv[2]
V12 = open(sys.argv[3]).read().strip() if len(sys.argv) > 3 else None
SEEDS = [s for s in (44, 42, 43) if f"v13-s{s}-pin" in rows]
FR = ("0", "1", "4", "8", "24", "120")
HAS12 = any(f"v12-s{s}-raw" in rows for s in SEEDS)


def three(fn):
    return " / ".join(fn(s) for s in SEEDS)


def d(label, f="0", k="D"):
    return rows[label]["export"][f][k]


def m16(label):
    return sum(rows[label]["export"][f]["D16"] for f in ("8", "24", "120")) / 3


def line(name, label, k="D"):
    r = rows[label]
    ds = " ".join(f"{r['export'][f][k]:.2f}" for f in FR)
    s = r["export"]["8"][k] / r["export"]["0"][k]
    if k != "D":
        return f"{name:<28}{ds} | {s:.2f} |"
    p = r.get("P") or {}
    f0 = f"{r['export']['0']['L']:+.2f} {p.get('pcc', float('nan')):.4f} {p.get('psnr', float('nan')):5.2f}"
    fl = r["F"]
    m = r["mean_8_24_120"]
    return (f"{name:<28}{ds} | {s:.2f} | {f0} | {fl['0-24']['text']:.2f} {fl['0-24']['leaves']:.2f} | "
            f"{fl['all']['text']:.2f} {fl['all']['leaves']:.2f} | {m['D']:.2f} {m['Hfur']:.2f}")


out = []
w = out.append
w(f"**LightX2V frame 0: the pin, Console's first frame, adapter v1.2 against v1.3** (task #1321, order o496; {STATE})")
w("")
w("Hedgehog start picture ex4, 10 s (243 frames), 1344x768, seeds 44, 42, 43, base H3 + LightX2V (4 forwards) as serving "
  "runs it, rendered on blx04. Detail = the chat's measure (fixed perframe.py, true units) as a share of the start picture's.")
w("")
w("**Recommendation**")
sp = three(lambda s: f"{d(f'v13-s{s}-pin', '8') / d(f'v13-s{s}-pin'):.2f}")
sn = three(lambda s: f"{d(f'v13-s{s}-nopin', '8') / d(f'v13-s{s}-nopin'):.2f}")
w(f"1. The pin stays. By the rule written before any clip, 0 of 3 seeds vote to drop it. Without the pin the clip still "
  f"sharpens over its first 8 frames (detail at frame 8 over frame 0: {sn} without the pin, {sp} with it; seeds 44 / 42 / 43), "
  f"so dropping the pin would not remove the ramp. The rule's other three parts pass: without the pin frame 0 still is the "
  f"picture (level {three(lambda s: format(d(f'v13-s{s}-nopin', '0', 'L'), '+.2f'))} grey levels, PCC "
  f"{three(lambda s: format(rows[f'v13-s{s}-nopin']['P']['pcc'], '.3f'))}), is not softer than it, and flickers no more. "
  f"The level match is not needed for frame 0 by the rule either (raw frame 0 is "
  f"{three(lambda s: format(d(f'v13-s{s}-raw', '0', 'L'), '+.2f'))} grey levels off, limit 2.0).")
w("2. One thing around the pin to fix, from the look and outside the rule: the pin's 8-frame hand-off leaves a faint outline "
  "of the picture (the edge of the mouth) standing still over frames 1-4 while the hedgehog moves, on all three seeds. "
  "The export without the pin does not show it. A shorter hand-off is the thing to try; that change is sulphur's and is "
  "not measured here.")
w(f"3. Console sharpens nothing. Its frame 0 is a frame the model rendered; ours is the user's picture. On our stack a "
  f"rendered frame 0 reads {three(lambda s: format(d(f'v13-s{s}-raw'), '.2f'))} times the picture as well, and "
  f"{three(lambda s: format(d(f'v13-s{s}-raw23'), '.2f'))} at crf 23, against Console's "
  f"{three(lambda s: format(d(f'console-s{s}'), '.2f'))}. Of Console's figure 0.12 is a line at the right edge of the test "
  f"picture, which Console's stretch keeps and our crop cuts: with a 16-pixel margin left out Console reads "
  f"{three(lambda s: format(d(f'console-s{s}', '0', 'D16'), '.2f'))} and ours "
  f"{three(lambda s: format(d(f'v13-s{s}-raw23', '0', 'D16'), '.2f'))}. So: a rendered frame 0, which we replace by the picture.")
w(f"4. Against the complaint that ours is blurrier than Console: on this scene it is not after the first frames. Mean detail "
  f"of frames 8, 24, 120: ours as served {three(lambda s: format(rows[f'served-s{s}']['mean_8_24_120']['D'], '.2f'))}, "
  f"Console {three(lambda s: format(rows[f'console-s{s}']['mean_8_24_120']['D'], '.2f'))} (whole frame, MARGIN=0); with the "
  f"16-pixel border left out (MARGIN=16) ours {three(lambda s: format(m16(f'served-s{s}'), '.2f'))}, Console "
  f"{three(lambda s: format(m16(f'console-s{s}'), '.2f'))}. Console reads higher only at the start, where ours shows the picture and the hand-off: with the "
  f"margin out at frame 0 only ({three(lambda s: format(d(f'console-s{s}', '0', 'D16'), '.2f'))} against "
  f"{three(lambda s: format(d(f'served-s{s}', '0', 'D16'), '.2f'))}); whole frame also at frame 1, and up to frame 8 on "
  f"seed 44. My Console rows at MARGIN=16 average over the seeds to the chat's blur line ("
  f"{' / '.join(format(sum(d(f'console-s{s}', f, 'D16') for s in SEEDS) / len(SEEDS), '.2f') for f in ('8', '24', '120'))} "
  f"at frames 8 / 24 / 120); ours as served is above it at each of these frames on every seed (lowest "
  f"{' / '.join(format(min(d(f'served-s{s}', f, 'D16') for s in SEEDS), '.2f') for f in ('8', '24', '120'))}). "
  f"One scene, three seeds.")
w("5. Speed: 11.3-11.5 s on the device per warm clip (blx04 job 733: 4 forwards 9.3-9.5 s, VAE decode 1.3 s, audio 0.4 s; "
  "no export or upload in it), 155.6 s for a process's first clip with its set-up, 127.4 s model load. Console: 22 s from "
  "submit to done (the figure I was given; a wider span than ours).")
if HAS12:
    def mm(label, k="D"):
        return rows[label]["mean_8_24_120"][k]

    def below(k):
        return three(lambda s: format(100 * (mm(f"v12-s{s}-raw", k) / mm(f"v13-s{s}-raw", k) - 1), "+.0f") + "%")

    def fl(label):
        return three(lambda s: format(rows[label.format(s=s)]["F"]["all"]["text"], ".2f"))

    w(f"6. Adapter v1.2 (Console's file) against v1.3, on our stack from the same start noise: v1.3 stays. By the rule v1.2 is "
      f"softer on 3 of 3 seeds. Mean detail of frames 8, 24, 120: {three(lambda s: format(mm(f'v12-s{s}-raw'), '.2f'))} "
      f"against v1.3's {three(lambda s: format(mm(f'v13-s{s}-raw'), '.2f'))} ({below('D')}); hair-scale detail in the fur "
      f"window {three(lambda s: format(mm(f'v12-s{s}-raw', 'Hfur'), '.2f'))} against "
      f"{three(lambda s: format(mm(f'v13-s{s}-raw', 'Hfur'), '.2f'))} ({below('Hfur')}). Raw exports, MARGIN=0; detail reads "
      f"the same within 0.02 at MARGIN=16. With v1.2 our stack reads like Console: at Console's export recipe "
      f"{three(lambda s: format(mm(f'v12-s{s}-raw23sf'), '.2f'))} against Console's "
      f"{three(lambda s: format(mm(f'console-s{s}'), '.2f'))} at MARGIN=0, and "
      f"{three(lambda s: format(m16(f'v12-s{s}-raw23sf'), '.2f'))} against "
      f"{three(lambda s: format(m16(f'console-s{s}'), '.2f'))} at MARGIN=16. Its flicker is near Console's too, most clearly on seed 43 "
      f"(text window, whole clip: v1.2 {fl('v12-s{s}-raw')}, Console {fl('console-s{s}')}, v1.3 {fl('v13-s{s}-raw')}). So the "
      f"adapter file is what separates our clips from Console's after the first frames, and v1.3 is the sharper of the two. "
      + (V12 or ""))
else:
    w("6. Adapter v1.2 (Console's file) against v1.3 on our stack: not rendered yet.")
w("")
w("**Who looked:** an AI (this task's worker), at the page's 2x fur crops of frames 0, 1, 2, 4, 8 and 0, 8, 24, 120 on all "
  "three seeds, the v1.2 row with them. No person has looked.")
w("")
w("**Rows**")
w("Columns: detail at frames 0 1 4 8 24 120 | frame 8 over frame 0 | frame 0: level offset (grey levels), PCC, PSNR dB | "
  "still-area flicker over frames 0-24: text, leaves | whole clip: text, leaves | mean of frames 8, 24, 120: detail, "
  "hair-scale detail in the fur window. Rows are whole frame (MARGIN=0) unless marked MARGIN=16 (a 16-pixel border left "
  "out, the chat tools' default since 05:09 PST 12-05). Served clip = serving's own clips from the chat's batch.")
w("```")
for s in SEEDS:
    w(f"seed {s}")
    w(line("pin (as served, my copy)", f"v13-s{s}-pin"))
    w(line("no pin (level match)", f"v13-s{s}-nopin"))
    w(line("raw (as decoded)", f"v13-s{s}-raw"))
    w(line("raw, crf 23 ultrafast", f"v13-s{s}-raw23"))
    w(line("raw, Console's recipe", f"v13-s{s}-raw23sf"))
    if f"v12-s{s}-raw" in rows:
        w(line("v1.2 raw (as decoded)", f"v12-s{s}-raw"))
        if f"v12-s{s}-raw23sf" in rows:
            w(line("v1.2 raw, Console's recipe", f"v12-s{s}-raw23sf"))
    w(line("Console, MARGIN=0", f"console-s{s}"))
    w(line("Console, MARGIN=16", f"console-s{s}", "D16"))
    w(line("served clip, MARGIN=0", f"served-s{s}"))
    w(line("served clip, MARGIN=16", f"served-s{s}", "D16"))
w("```")
w("Console's recipe = x264 superfast, film tune, crf 23, as its clip header says; the rule's crf 23 ultrafast row counts "
  "block edges as detail. Console's PCC and PSNR at frame 0 are low because it stretches the picture where we crop it. "
  "Our rows read the same with the margin left out (within 0.02). The served clips read -0.65 grey levels and 47.1 dB at "
  "frame 0 where my copy of serving's pin reads +0.02 and 49.5 dB: a difference in the export I did not track down.")
w("")
w("**The rule** (RULE-PIN.txt, written 03:30 PST 12-05 before any clip, sha256 87d39df8551d...): a seed votes to drop the pin "
  "only if (a) the pin export shows a step, frame 8 over frame 0 at least 1.15; (b) the export without the pin has at most "
  "half that step; (c) its frame 0 stays the picture (level within 2.0, PCC at least 0.98, detail and fur detail at least "
  "0.90); (d) its flicker over frames 0-24 is not higher by more than 0.07. Dropping needs 2 of 3 seeds and a look. "
  "Result: (a) yes, (b) no, (c) yes, (d) yes on every seed. Console's frame 0: 'a rendered frame 0' if our raw crf 23 frame 0 "
  "is within 10% of Console's on 2 of 3 seeds: "
  f"{three(lambda s: format(100 * (d(f'v13-s{s}-raw23') / d(f'console-s{s}') - 1), '+.1f') + '%')}, 3 of 3. "
  "v1.2 is 'sharper' if mean detail and fur detail of frames 8, 24, 120 are each 10% above v1.3's on 2 of 3 seeds, and "
  "'the better file to serve' only if flicker, level and VBench hold and a look finds no new artifact; 'softer' if each "
  "is 10% below. Result: softer on 3 of 3 seeds, v1.3 stays.")
w("")
w("**Files** (blx04): page `/home/smarton/fasth3/private/lx-frame0-pin/index.html` (per seed: pin, no pin, raw, raw v1.2, "
  "raw at Console's recipe, Console; the difference video under each colour video; 2x fur crops). Beside it `tables3.txt` "
  "(all tables: detail whole frame and margin out, hair and edge scale in the fur window and on the whole frame, level, "
  "flicker), `decide3.txt`, `check-perframe3.txt` (my detail column against the chat's perframe.py on seed 44: equal within "
  "0.01), `RULE-PIN.txt`. Rendered on blx04, tree "
  "[1f60777b73a1](https://github.com/tenstorrent/tt-metal/commit/1f60777b73a1718de9c4b0f5ce8f29cd6f610751) (on ltx-rt): "
  "adapter v1.3 (sha256 97b775707bb5...) 05:14-05:15 PST 12-05 in job 733, adapter v1.2 07:29-07:30 PST in job 757. Tools: "
  "the chat's perframe.py 21c036a2dd36... (it changed once more at 05:58 PST; the re-check on seed 44 at 07:34 PST gives the "
  "same figures as at 05:29 PST), bands.py e0f68d664f08..., first.py c743bdcf3acc...; every figure here was read after "
  "05:15 PST 12-05. Nothing changed on a serving box. Step 0 (the file list of run 4807) is answered: run 4837 rebuilt the "
  "list, 32 names, and no file that is not ours was a write target.")
print("\n".join(out))
