LCM step on the device (MINIMAX_H3_LCM_DEVICE_STEP), cell by cell: the table, {{TIME}} PST 12-16. This task turned nothing on; each default was landed by [task #1991](http://127.0.0.1:18701/#task=1991) after its cell's go.

{{HEADLINE}}

Luma lines are read on raw clips; the serving host corrects them for users.

How to read it: every cell is ErosMax at 1344x768, switch on against off from the same noise. Seconds are from blx04, lowest to highest over the job orders (off arm first, on arm first). VBench is the device backend's seed mean, off / on (S subject, B background, M motion, I imaging). Background is the swim ratio on / off a seed (bar 1.25). Sound is gated loudness on minus off a seed (bar 1 LU), from the re-read on the trees that return the second pass's sound. Seeds 42-44 unless nine are named. Sheets: /home/smarton/fasth3/private/lcm-device-step-cells/<cell>/ (seeds 45-50 in <cell>n/).

| cell | saved a clip | VBench off / on | background | look | sound | verdict | default on ltx-rt |
|---|---|---|---|---|---|---|---|
| fl10: 8 + 3, first + last, 10 s | 0.77-0.80 s | S .9701/.9697 B .9755/.9761 M .9937/.9936 I .7369/.7359: pass | 1.00 0.93 0.91: pass | pass | -0.45 +0.00 -0.34: pass | pass | on, [92747ceb1666](https://github.com/tenstorrent/tt-metal/commit/92747ceb1666792c0388abb43ccb88cc3de13c34) |
| st10: 8 + 3, start picture, 10 s | 0.76-0.86 s | S .9657/.9662 B .9588/.9595 M .9933/.9932 I .7283/.7302: pass | 1.00 1.02 1.07: pass | pass | +0.42 +0.05 +0.43: pass | pass by the coordinator's call (raw-clip luma at frame 0, seed 42: +0.38 against 0.08) | on, [7f6a6f2d757a](https://github.com/tenstorrent/tt-metal/commit/7f6a6f2d757aaa96c51961444c3339e44af28e52) |
| tx10: 8 + 3, text, 10 s | 0.72-0.82 s | S .9836/.9842 B .9739/.9736 M .9941/.9942 I .7629/.7628: pass | 1.13 0.70 0.98: pass | pass | 42-44: +0.75 +0.04 -1.90, miss on seed 44. 45-50: {{TX10_J21}} | {{TX10_V}} | on, [c3aa12b56948](https://github.com/tenstorrent/tt-metal/commit/c3aa12b56948d8e4dc57859cbd2bf45964c4142c) |
| fl5: 8 + 3, first + last, 5 s (nine seeds) | 0.78-0.90 s | S .9755/.9736 (under its bar .9746) B .9750/.9750 M .9925/.9924 I .7273/.7288 | median 1.03, passes; seeds 42 and 44: 2.08 and 2.53 | pass | first read only: seed 46 -1.06, miss | miss: four single-seed misses at 1.5 times their bar or more (raw-clip luma, head shift, detail); the owner's word: 5 s first + last stays off | off |
| st5: 8 + 3, start picture, 5 s | 0.74-0.82 s | S .9716/.9711 B .9659/.9644 M .9924/.9921 I .7164/.7147: pass | 1.04 0.99 1.13: pass | pass | +0.62 +0.53 +0.37: pass | pass | on, [43af2ee2c2d5](https://github.com/tenstorrent/tt-metal/commit/43af2ee2c2d58c96111b3ab428e2e152ffe78824) |
| tx5: 8 + 3, text, 5 s | 0.78-0.87 s | S .9844/.9835 B .9699/.9762 M .9938/.9939 I .7498/.7579: pass | 1.19 1.03 1.14: pass | pass | +0.14 +0.32 -0.04: pass | pass | on, [b8e76868a126](https://github.com/tenstorrent/tt-metal/commit/b8e76868a126399105c3dbf92aff1208c0354efb) |
| fl6: 8 + 3, first + last, 6 s (nine seeds) | 0.81-0.87 s | S .9714/.9731 B .9752/.9735 M .9926/.9925 I .7290/.7330: pass | 0.96-1.13: pass | pass on 9 of 9; the lights differ between the arms on 7 seeds | seed 49 +2.73, the other eight within 0.83: miss | miss on sound (2.73 times the bar) | off |
| st6: 8 + 3, start picture, 6 s | 0.78-0.80 s | pass on device rows; CPU motion .99305/.99306 | 1.01 1.15 1.09: pass | pass | -0.12 +0.36 -0.09: pass | {{ST6_J20}} | on, [a24e689d67af](https://github.com/tenstorrent/tt-metal/commit/a24e689d67af0b204bd573d3baebef084fadcdc0) |
| fl15: 8 + 3, first + last, 15 s | 0.79-0.84 s | S .9699/.9690 B .9727/.9726 M .9936/.9935 I .7382/.7383: pass | 1.01 1.04 0.92: pass | pass | +0.59 -0.13 +0.11: pass | pass | on, [b583dde65f83](https://github.com/tenstorrent/tt-metal/commit/b583dde65f8395a2821d836c8495420c88bf6b35) |
| fl10p4: picker 4 + 3, first + last, 10 s | 0.52-0.54 s | B .9755/.9757 M .9937/.9937: pass | 0.98 0.98 1.02: pass | pass | -0.10 +0.52 +0.01: pass | {{FL10P4_J20}} | on, [1fc7ecd1a7bc](https://github.com/tenstorrent/tt-metal/commit/1fc7ecd1a7bc3720bedd93d061c22eaa8557e09b) |
| st10p4: picker 4 + 3, start picture, 10 s (nine seeds) | 0.45-0.57 s | seeds 45-50: S .9611/.9605 B .9621/.9638 M .9925/.9923 I .7269/.7258: pass | seed 47 1.30, miss; the other eight 0.88-1.07 | pass (seeds 45-50 not blind) | worst -0.74 (seed 42): pass | miss: head shift in frames 1-8 past its bar on 3 of 9 seeds (2 allowed; seed 42 at 1.83 times), background on seed 47 | off |
| st5p4: picker 4 + 3, start picture, 5 s (nine seeds) | 0.36-0.50 s | seeds 45-50: S .9632/.9633 B .9672/.9652 M .9922/.9921 I .7185/.7169: pass | 0.83-1.20: pass | pass (seeds 45-50 not blind) | worst +0.50 (seed 50): pass | miss: head shift on seed 44 at 3.67 times its bar, raw-clip luma at frame 24 on seed 42 at 2.84 times | off |
| tx10p4: picker 4 + 3, text, 10 s (nine seeds) | 0.40-0.48 s | seeds 45-50: S .9850/.9848 B .9744/.9744 M .9950/.9950 I .7340/.7335: pass; seeds 42-44 B .9761/.9752 against its bar .9756 | 0.93-1.08: pass | pass (seeds 45-50 not blind) | {{TX10P4_SND}} | {{TX10P4_V}} | off |
| fl5p4: picker 4 + 3, first + last, 5 s (nine seeds) | 0.39-0.51 s | seeds 45-50: S .9754/.9754 B .9714/.9702 M .9931/.9931 I .7277/.7284; dynamic 1.00/0.83, miss | median 1.04, passes; seeds 44 and 48: 1.60 and 1.25 | pass (seeds 45-50 not blind) | worst +0.51 (seed 50): pass | miss: raw-clip luma at frame 8 on seed 43 at 2.69 times its bar, frame 24 on seed 44 at 1.69 times, head shift on seed 44 at 1.90 times, dynamic degree | off |

Left out, and why:
- Voice forms and reference jobs: one pass Euler, so this switch does not act; held until the voice fix.
- Mystic one pass, ErosMax quality high, portrait and square: Euler, no LCM step.
- Stream and quality 'fast' forms on 3 + 1 Euler: the Euler step already runs on the device. Seconds only: 5.97 s and 6.48 s a clip.
- The text stream pair (one pass of 4 against 3 + 1) and the 6 + 2 and 4 + 2 arms of the web default: recipe choices, not switch pairs. Their rows are in the full table; all three miss their own lines, nothing lands.
- Old Eros: dropped at 10:57 PST.
- Served LCM cells with no job: the web default at 4 s and 8 s, text at 6 s, start picture and text at 15 s; the picker's 4 at 4, 6, 8 and 15 s and its 5 s text cell; quality 'fast' text; Mystic as adapter on 4 + 3. They are not in the table on ltx-rt, so they keep the host step.
- The background read against dense full-resolution steps: dropped by the owner's agent (on against off from the same noise is enough for this change).

Still open:
{{OPEN}}
- 109 CPU VBench lines have no scoring route (the near lines of tx10, fl6 and the picker cells, and tx10p4's nine-seed CPU background line). A follow-up carries them.
- The looks of seeds 45-50 of the four picker cells that stay off were not blind.

Full rows with jobs, bars and sources: /home/smarton/fasth3/tt-metal/tt-project/t1971/TABLE.md
