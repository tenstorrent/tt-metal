LCM against Euler on blx04, for your order of 05:12 PST. Kept as a low-priority record since your 06:28 PST message. Short answer: on the hedgehog start-picture clip LCM moves the luma by 0.5 to 2.5 grey levels (ErosMax at 8 and 6 forwards, Mystic at 8; nothing at 4), about the size you saw on f301; it does not fix the blur, it flickers 1.11x to 1.16x more, and it costs 0.1 to 0.17 s a forward. With first+last frames and with a reference at 4 forwards it is safe by our rule.

**R. Rows.** Hedgehog case ex4, seed 44, 10 s, 1344x768, same start noise in each pair (checked by hash), tree ltx-rt 51a4e808fa4c, switches as serving 875cd5289. Every row: frame 0 as rendered, no serving pin; measured on the served export (x264 crf 17, no sharpen). Luma offset is in grey levels against the picture; detail is Laplacian variance as a share of the picture's.

```
arm                        sampler  luma offset f0 f8 f24 f120    detail f0 f8 f24 f120   flicker (still pixels)
ErosMax 8, start picture   Euler     -5.7  -5.1  -6.1  -7.1       0.93 0.92 0.86 0.85     0.37
ErosMax 8, start picture   LCM       -5.2  -4.1  -5.0  -5.0       0.93 0.89 0.90 0.92     0.41 (1.11x)
ErosMax 6, start picture   Euler     -6.1  -5.4  -6.5  -7.4       0.88 0.86 0.80 0.82     0.38
ErosMax 6, start picture   LCM       -5.7  -4.7  -5.5  -5.8       0.89 0.87 0.84 0.84     0.44 (1.15x)
ErosMax 4, start picture   Euler     -6.6  -5.7  -7.0  -7.5       0.83 0.81 0.78 0.80     0.41
ErosMax 4, start picture   LCM       -6.7  -5.9  -6.8  -7.0       0.82 0.82 0.86 0.79     0.47 (1.16x)
ErosMax 4, first+last      Euler     -6.8  -5.9  -6.8  -7.8       0.83 0.83 0.85 0.81     0.65
ErosMax 4, first+last      LCM       -6.5  -5.4  -6.3  -7.2       0.81 0.81 0.83 0.82     0.64 (0.98x)
ErosMax 4, reference       Euler    -11.1 -10.2  -9.8 -10.6       1.04 0.86 0.77 0.87     0.52
ErosMax 4, reference       LCM      -13.7 -13.0 -12.3 -13.3       1.04 0.91 0.94 0.97     0.51 (0.97x)
ErosMax + Mystic 8, start  Euler     -6.2  -5.5  -7.0 -11.6       0.88 0.83 0.73 0.67     1.08
ErosMax + Mystic 8, start  LCM       -5.6  -4.7  -4.6  -7.0       0.90 0.84 0.85 0.70     1.20 (1.11x)
Reference row, not ours: ComfyUI's own 8-forward LCM run of ErosMax sits about -5.5 from frame 0 on (task #1231's read of job 168).
```

The reference rows show a new scene, so their offset against the picture only compares the two clips with each other.

**S. Safe or not** (rule file written before the clips, never changed).
- First+last frames, 4 forwards: safe, all five points. Frame 0 offset -6.5 (Euler -6.8), last frame -5.4 (-5.9), detail within 5% of Euler's, no dark stretch, no flash (largest step from the neighbours' mean 0.59, Euler 0.61), flicker 0.98x.
- Reference (ref2va), 4 forwards: safe. No dark stretch, no flash (0.50, Euler 0.65), flicker 0.97x, stills clean, detail higher than Euler's. One thing to know: the whole LCM clip is 2.5 to 2.8 grey levels darker than Euler's. Our rule only reports that for a reference; held to the 2-level line of anchored frames it would fail by 0.6.
- Start picture, darkening: no visible change. LCM is nearer the picture than Euler after frame 0 at 8 forwards (by 1.0, 1.1, 2.1 levels) and at 6 (0.7, 1.0, 1.6), not at 4. But Euler's own frames stay within 1.4 levels of its frame 0, so this clip has no drift after the start to remove: both samplers sit 5 to 7 levels under the picture from frame 0 on, as ComfyUI's own run does. The stills show no brightness difference.
- Start picture, blur: not removed at 8, 6 or 4 forwards.
- Start picture, flicker: more than Euler at 8, 6 and 4 forwards (1.11x, 1.15x, 1.16x on still pixels; 1.47x, 1.39x, 1.30x on the sign text).
- Mystic 8, start picture, darkening: no visible change. LCM is nearer the picture by 0.8 and 2.4 levels at frames 8 and 24; the stills look alike there. The 4.6 levels at frame 120 are a different shot, not drift: both clips cut to a new shot (Euler at frame 102, LCM at frame 108), and Euler's has a darker background (mean luma 119.0 to 113.0 in one frame, then flat). On still pixels neither clip moves more than 2 levels from its frame 0. The rule's figures alone would say "darkening removed"; I do not use the word because the stills do not show it.
- Mystic 8, blur: not removed (0.84, 0.85, 0.70 at frames 8, 24, 120; frame 8 is 1% above Euler's).
- Mystic 8, flicker: more than Euler, 1.11x on still pixels; less on the sign text (0.83 against 1.13), more on the leaves (0.92 against 0.69). Only 7 to 8% of the pixels are still in this clip, so these figures are rougher than ErosMax's.
- Serving 875cd5289 also gave LCM to 4-forward jobs and to non-stream first+last jobs (h3.py line 1550); reference jobs and stream clips stayed on Euler. Sulphur has this.

**T. Time and warm traces** (from these jobs' own logs, never a job's first clip).
- A forward: 1.91 to 1.95 s under LCM against 1.82 to 1.83 s under Euler on the start-picture clips; 1.98 against 1.89 s with first+last; 1.98 against 1.81 s on the reference job and 2.00 against 1.83 s on the Mystic job (host loaded on both). So 0.1 to 0.17 s more a forward.
- A clip: 4 forwards 9.64 against 9.40 s, 6 forwards 13.54 against 13.34 s, 8 forwards about 0.65 s more.
- The 4-forward clip adds up: Euler steps 7.52 + text 0.02 + picture encode 0.09 + audio 0.38 + decode 1.28 = 9.29 of 9.40 s; LCM 7.77 + 0.02 + 0.09 + 0.37 + 1.29 = 9.54 of 9.64 s; 0.10 s between stages is unnamed in both.
- The last LCM forward of each clip takes Euler's time, so the extra is in the re-noise between steps.
- Warm traces: the first LCM clip after Euler clips had no program cache miss and a first step of 2.06 s (Euler 2.03 to 2.04 s), so nothing recompiles. blx04 runs the denoise untraced, so "drops warm traces" is answered from code only: both samplers make the same forward call and no trace release names the sampler.

**P. Paths** on blx04, under /home/smarton/fasth3/private/lcm-erosmax/:
- pairs/ (Euler beside LCM): v1t-ex4s-10-f8-euler-lcm.mp4, v1t-ex4s-10-f6-euler-lcm.mp4, v1t-ex4s-10-f4-euler-lcm.mp4, v1t-ex4fl-10-f4-euler-lcm.mp4, v1tref-ex4r-10-f4-euler-lcm.mp4, v1tm025-ex4s-10-f8-euler-lcm.mp4
- stills/ (frames 0, 8, 24, 120 beside the picture, and crops), stills/look/ (the frames around the Mystic shot cuts), clips/ (each clip alone)
- rows/rows-v1t.txt, rows/rows-v1tref.txt, rows/rows-v1tm025.txt (full tables with the checks and times)
- the rule: /home/smarton/fasth3/tt-metal/tt-project/t1230/RULE.txt

**The two sets of text-clip figures, squared.** They measure different things.
- Ours (+4.9 ErosMax 8, +3.7 ErosMax 6, +6.7 Mystic 8) is the whole-clip mean luma, LCM minus Euler, averaged over the kept text pairs (12, 4 and 4 pairs). It reproduces exactly. Our 1.05x is fine-detail RMS from the shimmer record, not Laplacian variance.
- The chat's 1.39x is frame 0 of one pair (ErosMax 8, case 4, seed 44; luma +8.2 there). Its +8.6 and +10.8 stand in LCM.txt as the dim-bedroom case of Mystic 6 and Mystic 8, a shifted row. +20.5 is in no record, and no whole-frame mean on a kept pair reaches it (largest single frame +12.2).
- Sturdier set for text clips: LCM is about 4 to 7 grey levels brighter and 1.1x to 1.2x in Laplacian variance over whole clips (1.19x ErosMax 8, 1.08x ErosMax 6, 1.16x Mystic 8).

**X. Not done.** Every cell of the order was rendered and read. Not covered:
- Joins of a chained stream: not tested. The first+last cell is one non-stream clip; no render went through serving.
- Warm traces on a device: not tested, blx04 runs untraced.
- One case, one seed for every cell.
- Part 3 of your order (what else differs from the card's workflow) is task #1231's.
- Arms worth a next job only if LCM comes back: the reference cell on a second picture and seed (is 2.6 levels darker the rule or this clip), and Mystic at 6 and 4 forwards.
- Used 3 of the 6 allowed jobs (430, 433, 436; 546 s of the box).
