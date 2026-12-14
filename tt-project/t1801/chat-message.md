**Flash at 4 steps is on ltx-rt as a per-job choice since 18:28 PST 12-13.** Commit [e0173af8d3b3](https://github.com/tenstorrent/tt-metal/commit/e0173af8d3b393176cf8f71eff0062b0d8f336d0). 6 steps stay the default. By the rule of task #1801 no 4-step arm holds every line; 4-step dense goes forward as Flash's fast setting by your call of 17:44 PST (message id 5541).

**The key.** `MINIMAX_H3_FLASH_STEPS_JOB=4` or `6`, read per job. Unset: as today (6). Another value: an error before any device work. It wins over a step count the job passes. It reaches text, first + last and reference jobs (one call, one grid pick; a reference job at 4 steps has no device row yet). Attention stays dense. A warm-up does not read it, so the serving project warms a 4-step clip too. The serving project has this (note 05d44b317efbf6a9, 18:30 PST, in reply to its note ac674285e5f2364c).

**Checks.** New CPU test, 19 cases, passes; the project's checks 4 of 4; independent review pass. Device check on the landed head on yyz2-c21u08 (18:21-18:24 PST): with the key at 4 the clip has the same frames, sound, latent and mp4 hashes as the 4-step dense clip of the rows below; with no key, the same as the 6-step dense clip.

**Seconds on the device, 10 s 1344x768, median of seeds 42-44** (one job per kind on yyz2-c21u08, 16:18-16:32 PST, every arm from the same start noise as its 6-step twin):

| arm | text | first + last |
|---|---|---|
| 6 steps, dense (the twin) | 13.89 | 14.80 |
| 6 steps, T2 (forwards 2-4 sparse) | 11.52 | 12.75 |
| **4 steps, dense** | **9.79** (1.79 over 8.0) | **10.51** (2.51 over) |
| 4 steps, forwards 2-3 sparse | 8.23 | 9.13 |
| 4 steps, forwards 2-4 sparse | 7.46 | 8.47 |

TT Console LightX2V on record: 20.0 s / 19.3 s through its service on the text clips of seeds 42 / 43.

**Flicker on still areas, text** (cafe scene, still camera, the clip's own still area, flicker1634c.py on the crf 23 encode; grey levels a frame at seeds 42 / 43 / 44). Each seed is judged against 6-step dense of the same seed: it holds at or under 1.2x (the rule's bar for the measure's spread; the T2 review's bar is 1.10x). At or under Console alone is not a pass. Console's figures on its own clips of the same scene, same encode: 0.0367 / 0.0282 / no Console clip of seed 44.

| arm | grey levels | x 6-step dense | at or under Console |
|---|---|---|---|
| 6 dense | 0.0192 / 0.0111 / 0.0178 | 1 | yes / yes / no clip |
| 6 T2 | 0.0346 / 0.0246 / 0.0339 | 1.80 / 2.21 / 1.91: over 1.2x on 3 of 3 | yes / yes / no clip |
| 4 dense | 0.0310 / 0.0226 / 0.0341 | 1.61 / 2.03 / 1.91: over 1.2x on 3 of 3 | yes / yes / no clip |
| 4, 2-3 sparse | 0.0737 / 0.0590 / 0.0945 | 3.83 / 5.31 / 5.30 (2.38 / 2.61 / 2.77 x 4 dense) | no / no / no clip |
| 4, 2-4 sparse | 0.2250 / 0.1741 / 0.2559 | 11.71 / 15.65 / 14.36 (7.26 / 7.71 / 7.50 x 4 dense) | no / no / no clip |

**Flicker, first + last** (hedgehog start + last pictures; regions sign text / leaves, fine1781a.py on the crf 23 encode; same bars). Console: seed 42 0.1459 / 0.1386, seed 43 0.1482 / 0.1675, seed 44 0.1833 / 0.1482.

| arm | seed 42 | seed 43 | seed 44 | at or under Console |
|---|---|---|---|---|
| 6 dense | 0.0523 / 0.0404 | 0.0635 / 0.1150 | 0.0522 / 0.0961 | yes on all |
| 6 T2 | 0.0386 / 0.0550 (x 0.74 / 1.36) | 0.0397 / 0.0990 (x 0.63 / 0.86) | 0.0413 / 0.0596 (x 0.79 / 0.62) | yes on all |
| 4 dense | 0.0685 / 0.0959 (x 1.31 / 2.37) | 0.0667 / 0.0821 (x 1.05 / 0.71) | 0.0628 / 0.0880 (x 1.203 / 0.92) | yes on all |
| 4, 2-3 sparse | 0.0742 / 0.1091 (x 1.42 / 2.70) | 0.0850 / 0.1307 (x 1.34 / 1.14) | 0.0774 / 0.1415 (x 1.48 / 1.47) | yes on all |
| 4, 2-4 sparse | 0.5552 / 0.5805 (x 10.6 / 14.4) | 0.6555 / 0.6300 (x 10.3 / 5.5) | 0.5627 / 0.5845 (x 10.8 / 6.1) | no on all |

So 4 dense holds first + last flicker on seed 43 only (seed 42 over 1.2x in both regions, seed 44 at 1.203x on sign text); 6 T2 holds on seeds 43 and 44.

**The other lines for 4-step dense**, each against 6-step dense of the same seed:
- Background stability (bgstab.py on the exports, the arm in its own still area over the twin's; holds at or under 1.10x): text x 1.03 / 0.82 / 1.25, so 2 of 3 (seed 44 misses); first + last x 0.99 / 0.82 / 0.98, 3 of 3.
- Brightness against the start picture, first + last (raw clips; the serving host corrects luma for users; holds when not more than 0.2 grey levels under the twin): 1 of 3, 0.7-1.1 grey levels darker than the twin on seeds 42 and 44.
- VBench (holds at or above the twin's lowest clip): on text seed 43 misses on the device scores (subject consistency 0.0043 and background consistency 0.0107 under the bar); the other five clips are within 0.002 of their bars and wait for the CPU scores, still running at 18:40 PST; they go into the rows when the scoring ends.
- The look at frames 8, 60, 120, 180, 240, twin beside arm: ok on 6 of 6. Sound: holds on 6 of 6.

The sparse 4-step arms: background holds on 1 of 3 (2-3 sparse) and 0 of 3 (2-4 sparse) on text. Their rows stay as measured: no more device time, reads or scores on them.

**T2 on text is off for good.** Its row now reads: off for users since 17:07 PST 12-13 (still-area flicker 1.4-2.2x stock on 5 of 6 of our clips, served check up on 3 of 3, message id 5530). 4-step dense has the same flicker class (1.6-2.0x against 1.8-2.2x) and is 1.73 s faster. T2 stays only as the 6-step first + last option: 12.75 s against 14.80 s, flicker 2 of 3, background, brightness and look 3 of 3.

**Gap to 8.0 s.** 4-step dense: 9.79 s on text, 1.79 s to go (10.51 s on first + last, 2.51 s to go). A text clip is 4 dense forwards of 2.045 s = 8.18 s, the video decode 1.40 s, set-up 0.13 s and the sound decode 0.06 s, so the forwards alone are over 8.0 s. Open cuts on it: the dense attention kernel (task #1811) and the decode and host bundle (task #1812), both running; their seconds come from those tasks. The gap table has the 4-step dense row as Flash's fast setting and the T2 text row marked off.

**Open.** Which Flash jobs get 4 steps is the serving project's step on your word. A reference job at 4 steps has no device row yet.

**Message 5555.** The measure of 4-step dense with the first forward at two-thirds size was not run in this task: it needs a warm-up of the small shape and reads of its own, and this task was at its hand-off. It is handed on as its own task, with the kit, the staged tree on yyz2-c21u08 and the 4-step dense twins of the same noise ready for it. The split + voice warm-up is not this task's.

Rows: /home/smarton/fasth3/data/flash-4step/rows/rows.txt (blx04). Pairs, difference pages and sheets: /home/smarton/fasth3/private/flash-4step/. Gap table: /home/smarton/fasth3/private/best-timings/TABLE.md.
