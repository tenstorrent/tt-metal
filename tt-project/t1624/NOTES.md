# Task 1624 notes (Flash at 4 forwards: the author's branch on task 1616's rule rows)

Run 6137, started 2026-12-09 03:38 EST. no_push: measurement and notes only. No device job (the pair exists in records).

## Done
- Records read: the author's-branch 4 / 6 pair exists on task 1616's exact request (hedgehog ex4, first + last picture,
  243 frames, 1344x768, seeds 44, 42, 43). Clips of task 1445, rendered on blx04, tree
  4bf18ea1f1538661292cdb6167b1870b8fb50eb4 (label flashA): `/home/smarton/fasth3/data/t1445/out/flasha1/` (6 forwards,
  job 632), `flasha3/` (4 forwards seed 44, job 644), `flasha4/` (4 forwards seeds 42 and 43, job 654).
- Checked equal between the author's clips and task 1616's: start noise sha256 per seed, both sigma grids, start and
  last pictures, the export line (`measure1345.py export ... --arms raw`, tool unchanged between the two posts).
  So task 1445's `post/clips/flashA-*-raw.mp4` are the same encode as task 1616's raw clips.
- `qual1624.sh`: task 1616's qual1616.sh with paths settable and staged exports / frame-step records accepted.
- `cpu/job1624.sh`, `cpu/cpu19`: the job for yyz2-c31u02 (CPUs 44-55, nice 19).

## Results in hand (task 1445's own blx04-measured rows, FINAL.txt; 3-seed means, author 4 / 6)
text 0.203 / 0.161 (+26 %), leaves 0.207 / 0.161 (+28 %), pulse 0.097 / 0.043 (2.25x), Y8 121.2 / 122.2,
Y24 120.5 / 121.6, Y120 119.7 / 120.3, last frame 33.7 / 34.1 dB, frame 0 35.7 / 36.3 dB.
Ours (task 1616) 4 / 6: text 0.201 / 0.166 (+21 %), leaves 0.197 / 0.164 (+20 %), pulse 0.102 / 0.036 (2.9x),
Y8 121.2 / 122.3, Y24 120.6 / 121.8, Y120 119.9 / 120.8, last frame 33.70 / 34.24 dB, frame 0 35.91 / 36.64 dB.
So the misses are in the author's branch too (text within 5 points, pulse over 2x; leaves 8 points apart on the mean).

## State at 03:57 EST 12-09 (after the 4th compaction)
- `cpu1624.sh` (commit cea2a3b89c49) ran detached as `cpu1624` and ended `CPU1624 DONE rc=0` at 03:55 EST: the job on
  yyz2-c31u02 took 61 s (python of fasth3-checks, ffmpeg 4.4.2, host load 14.4), fail=0. Results copied to
  `/home/smarton/fasth3/data/t1624/post/` (`QUAL-a4-vs-a6.txt`, `a4-vs-a6/{method,pulse,pf-fur,dark,...,look}`, `log-host/`).
- Change ledger of yyz2-c31u02: entry 8527 (folder `/mnt/raid/smarton/fasth3-t1624`); still open.
- Obligation o639: one progress line recorded; the receipt is owed once TABLE.txt and the pairs are checked.
- Flash card (https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash, README fetched this run), its words on 4 forwards:
  "- **Sampling:** 4, 6, or 8 steps without classifier-free guidance (CFG). The default is 6 steps."
  "| `--steps` | `4`, `6` (`6`), `8` | `4` for speed, `6` balanced, `8` for quality |"
  "| `4` | Speed | `1, 0.681872, 0.205019, 0.036496, 0` |"  (no caveat on flicker or quality at 4 anywhere in the card)
- Rule file read: `/home/smarton/fasth3/private/flash/RULE-add-1616.txt` (flicker at most 1.03 x base; pulse not higher
  than base; fur not lower by 0.10; eyes not lower by 0.10; luma within 1.0 grey at frames 0, 8, 24, 120; last frame and
  frame 0 PSNR not more than 1.0 dB under base; background ratio_own mean at most 1.100; a line missed on 2 or 3 seeds).

## Next step
1. Parity of the host re-measure against task 1445's FINAL.txt rows (text, leaves, pulse, luma, held %, fur).
2. `table1624.py` (reads `/home/smarton/fasth3/data/t1624/post/a4-vs-a6/` and `/home/smarton/fasth3/data/t1616/post/d4-vs-b6/`)
   -> `/home/smarton/fasth3/private/flash-cuts/t1616-author/TABLE.txt`; copy `look/*-page.mp4` there as
   `flash-author-10s-first-last-6-left-4-right-seed<seed>.mp4`, plus QUAL-a4-vs-a6.txt and the crop pngs.
3. `ttp obligation receipt o639`; ROWS note; remove the host folder and the local stage, close ledger 8527;
   tp-commit; result.json (cells: author-pair, table; no_push).
