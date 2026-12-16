# Task 1994: ErosMax web default first + last 10 s, 8 small + 2 full against 8 + 3 (LCM, device step on in both arms)

## Rule (written 11:27 PST 12-16 before any clip of this task exists; never rewritten, message id 1701)
Copied verbatim from tt-project/t1971/NOTES.md lines 342-359 (task 1971's lines and bars for its 6 + 2 and 4 + 2 rows), with the arm and reference renamed for this task:
arm = 8 small + 2 full LCM (w82), reference = 8 small + 3 full LCM (w83), same job, same noise and pictures, device LCM step ON in both.
8 + 2 passes when on seeds 42-44 no line misses on more than one seed, no miss is at 1.5 times its bar or more, the background stays inside its limits, and the look passes on each seed.
Reader task (task 1971's): pairs1971.py, stage-pic1971.sh (pic1971.py measure + sheet), stage-flk1971.sh, crop1971.py, judge1971.py --forwards, secs1971.py; VBench by fasth3-score --device.

```
## Web default forwards: pass/miss lines (written 09:18 PST 12-16, before job j8 ran; no forwards clip exists yet; not to be rewritten)
Arm = 6 small + 2 full LCM (w62a) or 4 small + 2 full LCM (w42a), switch off. Reference = fl10 off, the 8 + 3 arm of
job 067 (out/j1), same seeds 42-44, noise and pictures. Rows only either way; nothing lands and no recipe leaves.
- VBench (device backend): arm's mean of each dimension not below 8 + 3's mean by more than 8 + 3's seed SD; a line
  within 0.002 of its bar is rescored on CPU.
- Background swim: ratio arm / 8 + 3 per seed inside 1 +- twice 8 + 3's seed spread (SD / mean), never over 1.25.
- Still-pixel flicker on a common mask: arm's value per seed not above 8 + 3's by more than 8 + 3's seed SD.
- Detail and hair band at frames 0 / 8 / 24 / 120 against the start picture: arm not below 8 + 3 by more than 8 + 3's
  seed spread.
- Luma at frames 0 / 8 / 24 / 120 against the start picture (raw clips): arm's offset not larger than 8 + 3's by more
  than 8 + 3's seed SD.
- Last frame against the last picture: arm's PSNR not below 8 + 3's by more than 0.5 dB a seed (8 + 3's own seed
  spread, 0.06 dB, is below what is visible).
- Head shift in frames 1-8: arm's largest luma shift against frame 0 not above 8 + 3's by more than 1.0 grey level.
- Sound: loudness within 1 LU of 8 + 3's per seed, no new clipping.
- Look: worst frame of each pair and 2x crops: no seam, tile edge, banding, smear or artifact that 8 + 3 lacks;
  visibly softer texture at 2x is a miss.
- PSNR / PCC against 8 + 3: first pass only (fewer forwards change the picture; a miss here is a row, not a drop).
```

## State
- 11:30 PST 12-16: kit copied from t1971 (names only; l82 recipe; job j1 = w83a, w82a (exported), w82r, w83r (seconds only), device LCM step ON in all; `python drive1994.py plan j1`: 17 clips, about 364 s, 1 job of 570 s). Tree = task 1971's (read only) tree-02551066d492; data in /home/smarton/fasth3/data/t1994 (ledger #11150); pairs folder /home/smarton/fasth3/private/web-default-forwards/w82a/.
- Chain `t1994-c1` (run 8022): `j1:2:1600` through the blx04 broker; submit waits behind other FastH3 jobs (tasks 1990, 1971, 1991 go first); rc tt-project/state/runs/8022/t1994-c1.rc; steps in data/t1994/chain-steps.log; rows in data/t1994/out/j1/{rows,clips}.jsonl.
- Order 6732 (11:28 PST): nothing lands and nothing goes to sulphur; name the pairs folder and its index in 'ROWS web default 8 + 2'; the owner's agent looks first.
- Next: when the chain ends, readers: pairs1994.py out/j1 w83a w82a <dest>; stage-pic1994.sh / stage-flk1994.sh under `ttp lock --cpu yyz2-c31u02`; crop1994.py; fasth3-score --device --list; judge1994.py w82a --forwards; secs1994.py; look at worst frame per seed; post ROWS + VERDICT per the rule above; fasth3-box-hours add blx04 1994 <s> j1.
- 12:05 PST 12-16 (run 8039): yyz2-c21u08 answered the one ssh test of the 11:55 PST update (rc=0 at 11:57:54 PST; its broker: no job, no HOLD, READY there): device scoring is open again. The box has no tree or build of 02551066d492 (build key 91b739f8f40b), so the device job stays on blx04 through its broker.
- Reads are mechanical now: `after-fw1994.sh` (detached as `t1994-after`, run 8039: log and rc tt-project/state/runs/8039/t1994-after.{log,rc}) waits for data/t1994/t1994-c1.done, then writes data/t1994/read/w82a/{pairs-w83a-w82a.tsv, rows-w82a.jsonl, table-w82a.md, flk-w82a.jsonl, judge-w82a.txt}, data/t1994/read/secs-j1.txt, data/t1994/read/vbench-route-j1.txt (which backend scored), score logs data/t1994/score/j1-w82a-{l83,l82}-s<seed>.log and the sheets + 2x crops in /home/smarton/fasth3/private/web-default-forwards/w82a/. Left = l83 (8 + 3), right = l82 (8 + 2). Rerun it without T1994_WAIT when a part failed (it keeps what exists).
- Next (the wake after it ends): read judge-w82a.txt and secs-j1.txt; CPU-rescore a VBench line marked NEAR (fasth3-score --list, no --device); look at the worst frame and the 2x crops of each seed; sound row (loudness, clipping) from the rows; per-seed table + index.md in the w82a folder; post 'ROWS web default 8 + 2' (folder and index named, device-backend header, luma line, reconcile, gap to 8.0 s with the 3.7 s line beside it) then 'VERDICT 8 + 2: pass|miss'; `tt-project/harness/bin/fasth3-box-hours add blx04 1994 <s> j1`; nothing lands, nothing to sulphur.
- 13:50 PST 12-16 (run 8097): DONE. Job 170 on blx04 (12:23-12:29 PST, 363 s booked in box-hours), exit 0; `t1994-after` ended rc=3 only because scoring returned 75.
  - Seconds (3 clips an arm and order, chip clock 1350 MHz, load 37-48): 8 + 3 13.642 s (13.668 / 13.616), 8 + 2 11.782 s (11.855 / 11.709): 1.86 s saved = one full forward (1.92 s). Unassigned 0.026 s a clip in both.
  - **VERDICT 8 + 2: miss.** Miss on all three seeds: lap and hair share at f0 / f8 / f24, luma off the picture at f0 / f8, last-frame PSNR -1.14 / -0.89 / -0.90 dB (bar 0.5); still-quarter flicker misses on seed 44; the look misses on each seed (softer and lighter at 2x; no seam, tile edge or banding). Pass: background 1.106 / 1.023 / 1.215 (limit 1.25), both flicker lines, f120, f24 luma, head shift, sound (same signal in both arms).
  - VBench: not scored, 0 of 6 clips. yyz2-c21u08 no answer at 12:30 PST (rc=124), yyz2-c31u02 stopped answering, yyz2-d26u08 not usable, exabox connection down; blx04 scoring needs a switch the spec does not name. Not retried: it cannot turn a miss of ten lines.
  - Posted: notes 'ROWS web default 8 + 2' and 'VERDICT 8 + 2: miss'. Index: /home/smarton/fasth3/private/web-default-forwards/w82a/index.md (with table-w82a.md, judge-w82a.txt, secs-j1.txt copied beside the pairs).
  - Nothing landed, nothing sent to sulphur (order 6732). Ledger entry 11150 on blx04 keeps data/t1994 and the pairs folder. No next step.
