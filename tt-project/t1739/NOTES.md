# Task 1739 notes (as-served rows on seeds 45, 46, 47; measure only, nothing for ltx-rt)

Written 2026-12-13 00:20 PST, before any clip of this task exists. Times are PST.

## Plan
- Rule: `tt-project/t1712/RULE.txt` unchanged (sha256 90219719...020bf); addendum `RULE-ADDENDUM.md` here names seeds 45, 46, 47.
- Lane yyz2-c21u08 (folder /mnt/raid/smarton/fasth3-c21u08, task 1712's staged tree tree-2714361fe8e8, build a29b7b89691c),
  jobs through task 1712's `job1712.sh flash <tag> 570 <label> <plan> <env> <first model>`, each under `ttp lock yyz2-c21u08`.
- Labels and plans (one model per label, as task 1712 ran them; `w...` is an untimed warm-up clip):
  - `t1739hf-served` (hyperflow, served env): whmos-n243-f8-t-s44, hmos-n243-f8-t-s44, ...-s45, -s46, -s47
  - `t1739fl-served` (flash, served env): wmos-n243-f6-t-s44, mos-n243-f6-t-s44, ...-s45, -s46, -s47
  - `t1739lx-served` (lightx2v, servedbuild env): wlmos-n243-f4-t-s44, lmos-n243-f4-t-s44..s47, wlex4s-n243-f4-e-s44, lex4s-n243-f4-e-s44..s47
- First clip of the chain: HyperFlow text seed 44 again. It must equal task 1712's record by bytes, else the chain stops.
  Twins on record (task 1712 outC results.jsonl: latent_sha256 / frames_sha256 prefix):
  - hf text s44: 2a7c852cb3318873 / 9b934177c64e119e
  - flash text s44: 73e4c51f503360d3 / c126f1c4565da800
  - lx text s44: 24ad7b0e709079d3 / f780e3e4b0a07376
  - lx first+last s44: faa7256947b0f124 / 8a14aa444058b6cb
- Line C references (the spec's step 3): no tt-metal main tree or build is on the lane and none may be built on the box,
  so HyperFlow 8 text is read on the clip's own still area (`bgstab.py --one`), at all six seeds (42, 43, 44 from task
  1712's clips in /home/smarton/fasth3/data/t1712/enc/). Flash text and LightX2V text at 45, 46, 47: reference = this
  task's HyperFlow 8 text clip of the same seed, as RULE.txt's line C names it.
- Line A: /home/smarton/chat-run/first.py (never edited) through `A1712_D=/home/smarton/fasth3/data/t1739 ruleB1712.sh`.
- Verdict per row per seed over six seeds, never on a mean. No person watches the clips.

## State
- 00:20 addendum written. Nothing rendered yet.

## State 00:27 PST 12-13: renders HELD by the coordinator's update of 00:22 PST (order o705, message id 5154)

Done: step 1 (RULE-ADDENDUM.md, commit a869bfddefca). Scripts written, syntax-checked and killscan-clean, nothing started:
no clip, no lane step, no ledger entry, no note to Quad yet.

The update (it wins over the spec): TT Console LightX2V is scored with our rule lines first by another task (rows by
about 03:00 PST). Wait check: `test -e /home/smarton/fasth3/data/console-lines/DONE`. When it exists:
1. Read the two Console columns of /home/smarton/fasth3/private/best-timings/TABLE.md, section 'On today's tree'
   (Console's figure per line; better / level / worse).
2. For each of the four rows: level with or better than Console on every line -> no more seeds, say so, skip it.
   Still worse than Console on its line in question (C for the three text rows, A for LightX2V first+last) -> render it.
3. `bash tt-project/t1739/launch1739.sh <rows>` with rows from: hf (HyperFlow 8 text), fl (Flash text), lxt (LightX2V
   text), lxe (LightX2V first+last). fl and lxt bring HyperFlow's text clips (their line C reference). It checks ssh
   (exit 75: lane host down, wait), adds the ledger entry (expires 12-15, --test) and starts chain1739.sh detached.
   No row left: no chain; write the verdicts from the Console columns and task 1712's rows.
4. Hand off waiting with `bash /home/smarton/fasth3/tt-metal/tt-project/t1739/probe1739.sh` (standard tier: that wake judges).

The chain (chain1739.sh): lane check (read only) -> per model one label, jobs of at most 570 s under `ttp lock
yyz2-c21u08`, lock released between jobs -> twin check of the seed-44 clip against twins.txt (first model not equal:
chain stops, STOPPED says so; later model: model left, TWIN-NOT-EQUAL) -> frames packed, fetched, unpacked into
/home/smarton/fasth3/data/t1739/outB/<hf|fl|lx> -> finish1739.sh: one encode (enc/), line A (measures/lx.rule.txt,
lx.lines.txt), line C pairs (measures/bg-flt.jsonl, bg-lxt.jsonl) and own still area (measures/bg-one-<m>-t-s<seed>.jsonl,
six seeds), measures/ROWS.txt (table1739.py: every row per seed, no mean), chain/MEASURED, then the scoring list
(fasth3-score; SCORE_RC 75 = no route, line D of the new clips then not read) -> chain/DONE.
Box hours are added per job by the chain (task 1739). One line to Quad goes out before the first device job (chain/QUAD-FIRST).

After the chain (the judging wake): read measures/ROWS.txt; verdict per row per seed over six seeds (42-47), never a
mean; name the reference of each line C read (pairs: this task's HyperFlow 8 text clip; HyperFlow itself: own still
area, no main-tree clip could be rendered on the lane); add the rows to TABLE.md (backup first); one note starting
'ROWS as-served more seeds:'; say no person watched; ledger entry stays until its expiry (or undo and close).
Line A on record (task 1712, LightX2V first+last): seed 44 text 0.15 leaves 0.16 MISSED; seed 42 0.14/0.15 holds;
seed 43 0.13/0.18 MISSED.
ssh from the project host to yyz2-c21u08 answered at 00:26 PST (it had failed at 00:18 PST per the coordinator).

## Run 6917 (12-13, from 03:07 PST): the 03:07 PST update, Flash arm added

JUDGING LINE, written 2026-12-13 03:12 PST (time from `date`), before any new clip is opened; never rewritten afterwards:
Flash text against TT Console LightX2V on line C over six seeds (42-47), for the arm "first forward dense, forwards
2-6 sparse, tau 1.25" (task 1736's sol5d1) and for its stock twin of the same job, noise and prompt: task 1745's
reading (tt-project/t1745/RULE-add-console-1213.txt, line C) unchanged, applied to the six-seed mean of ratio_own
(the row's clip over Console's clip of the same prompt and seed, bgstab.py --pairs with Console's clip as the
reference, task 1745's script and encode): mean at most 1.10 level, under 0.91 better, over 1.10 worse; static_frac
under 0.7 of Console's is worse. Each of the six seeds is listed with its ratio; a seed over 1.5 of Console's is named.
Seeds 42-44 are task 1745's figures as recorded (not read again), seeds 45-47 are new. No seed is dropped or replaced.

State at that time: nothing rendered yet in this run. Rows that render (00:22 PST update: only rows still worse than
Console on the line in question): HyperFlow 8 text and LightX2V text on yyz2-c21u08 (launch1739.sh hf lxt), Flash
text stock + arm in one job on yyz2-d35u02 with task 1736's staged driver (03:07 PST update). LightX2V first+last is
not rendered: its line A is better than Console's (0.13-0.18 against 0.17-0.18), settled from the record.

### State 03:18 PST 12-13 (run 6917, after the 4th compaction)
- chain1739 (rows hf lxt on yyz2-c21u08) runs detached since 03:12 PST: log `tt-project/state/runs/6917/chain1739.log`,
  rc `tt-project/state/runs/6917/chain1739.rc`, markers `/home/smarton/fasth3/data/t1739/chain/`.
  HyperFlow 8 text: seed-44 twin MATCH by bytes (latent 2a7c852cb3318873, frames 9b934177c64e119e), block done in 1 job
  (179 s on the device). LightX2V text block started 03:16 PST.
- Flash (stock + arm sol5d1, one job on yyz2-d35u02, labels fl1739-stock / fl1739-sol5d1): files not written yet.
  Plan: run1739.sh (box side, copy of t1736/run1736.sh with my labels), sendfl1739.sh, fetchfl1739.sh, chain flash1739.sh;
  seed-44 twins: stock latent 73e4c51f503360d3, arm cb0e61e184bfb549 (task 1736's records).
  Line C encode: task 1736's raw export (rows1736.sh in place on the lane, my root /home/smarton/fasth3/data/t1739/flash)
  so that seeds 45-47 are read like seeds 42-44 were by task 1745.
- Console clips at seeds 45-47: console1739.py (copy of t1745/console1745.py, seed list widened), out root
  /home/smarton/fasth3/data/t1739/console; then crf-17 encode as t1745/enc1745.sh, then bgstab.py --pairs (Console as reference).
- Next step: write and launch those two detached jobs, extend probe1739.sh, hand off waiting if they outlast the run.

### State 03:38 PST 12-13 (run 6917, after the 6th compaction)
- chain1739 (rows hf, lxt) on yyz2-c21u08: both device blocks done in one job each, both seed-44 twins equal by bytes.
  It now fetches the lossless frames (about 185-191 MB a clip, the link gives about 280 KiB/s: about 45 min a model),
  then finish1739.sh (encode, line C, ROWS.txt, MEASURED, VBench list), then chain/DONE.
- Console LightX2V text clips: seeds 46 and 47 made and encoded (03:26 PST). Seed 45: the service said `completed`
  after 16.8 s but gave no file; its record is kept in console/try1-ttc-lx-mos-t-s45; sent again 03:33 PST (cons1739b).
- Flash (stock + the arm 'first forward dense, forwards 2-6 sparse, tau 1.25'): yyz2-d35u02, where task 1736 ran the
  arm, is held by Quad task 15777's 12 h soak since 02:55 PST (ledger 9894), so nothing was staged or sent there.
  flash1739.sh and its files (sendfl1739.sh, run1739.sh, job1739.sh, drive_flash1739.py, fetchfl1739.sh) are ready
  for that box if it frees. Route now tried: yyz2-c21u08 on task 1712's staged tree (2714361fe8e8 is an ancestor of
  task 1736's a03c58046a92, 4 commits apart: references.py, tests and one dispatch kernel; the H3_SOL_* keys are in
  2714361fe8e8), stock through the unchanged job1712.sh, the arm through a copy that takes the arm's keys and task
  1736's all-blocks switch (job1739c.sh, drive1739c.py), both in one lock hold.
- Next: launch that job once chain1739's lane steps are over and the box lock is free; twin check at seed 44 (stock
  against task 1712's record 73e4c51f503360d3 / c126f1c4565da800; the arm against task 1736's record
  cb0e61e184bfb549 / dfd6eda4cbb584de, a difference is reported); then encode, line C against Console per seed
  (lineC1739.sh), pairs, VBench, the table and the two ROWS notes.

### State 03:57 PST 12-13 (run 6917, hand-off `waiting`; run-state order after 9 compactions)
- chain1739 (detached, rows hf lxt): both device blocks done, seed-44 twins equal by bytes (HyperFlow 8 text 19.017 s,
  LightX2V text 10.412 s). 03:51 PST: HyperFlow 8 frames here, LightX2V frames being fetched (about 280 KiB/s), then
  finish1739.sh (encode, line C, `measures/ROWS.txt`, `chain/MEASURED`, VBench list, `SCORE_RC`) and `chain/DONE`.
- Console clips of seeds 45, 46, 47: all three in `/home/smarton/fasth3/data/t1739/console/enc/` (`console/DONE`).
- Flash text, stock + arm 'first forward dense, forwards 2-6 sparse, tau 1.25' (task 1736's sol5d1 switches): chain
  `flashc1739.sh` launched detached 03:57 PST (job flashc1739, folder `/home/smarton/fasth3/data/t1739/chainF`).
  Box: yyz2-c21u08, not yyz2-d35u02, because yyz2-d35u02 is held by Quad's 12 h soak since 02:55 PST (ledger 9894).
  One lock hold: `job1712.sh` (stock, unchanged) then `job1739c.sh` + `drive1739c.py` (the arm; copies with task
  1736's `T1736_SOL_ALL` block; never run on this build before, so the first hold is also their test).
  Stock seed 44 must equal task 1712's record by bytes, else the chain stops. The arm's seed 44 is compared with task
  1736's record (tree a03c58046a92): `chainF/TWIN-t1739fa-served`; not equal is a caveat to report, not a stop.
  Then: frames of both labels after chain1739's fetches, the one encode, `chainF/lineC.list` through lineC1739.sh
  (stock and arm against Console's clip per seed 44-47, HyperFlow 8 and LightX2V text against Console at 45-47, arm
  against stock), `measures/psnr-fa-vs-fl.jsonl`, pairs in `pairs/`, VBench list `scoreF.list` (`SCOREF_RC`).
  Ledger entry for the box added (expires in 3 days). `flash1739.sh` (the d35u02 chain) stays unused.
- Padded length: task 1736's s44 records say `bucket` 73728 for both arms; the 03:07 order says 'pads to 77824'.
  Report what each new record says (`bucket`, `padded`) and name the difference.
- Next wake (probe `probeF1739.sh`): if `chainF/STOPPED`, read `chainF/chain.log` and the job log's last 20 lines
  first. Else read `measures/ROWS.txt`, `measures/console/bg-*.jsonl`, both `results.jsonl` (seconds, bucket, load),
  judge per seed over 42-47 with the JUDGING LINE above, table (backup first), the two ROWS notes, cells.
  LightX2V first+last line A: not rendered (already better than Console's on the record, order o705).
- Orders o715 (task 1740) and o717 (tasks 1754-1756): nothing in this task changed for them.

## Run 6952 (05:25 PST 12-13): route drop handled, the judging is prepared

- The route to yyz2-c21u08 dropped 04:44-04:55 PST and cut the fetch of the stock Flash packs (`chainF/FAILED`:
  "collect fl: 2 clips without frames"). All device jobs were done before it. `refl1739.sh` (detached, run 6952)
  collects the missing packs again and, if the chain measured without all clips, runs `flashc1739.sh` again (its
  markers skip the device jobs). Ends with `chainF/REFL_DONE` or `REFL_FAILED`; log `chainF/refl.log`.
- `post1739.sh` (detached, run 6952) waits for that helper's rc file, then: Flash line C by the rule's own reference
  (`measures/bg-flt.jsonl`), own still area of fl and fa at 45-47, `measures/ROWS.txt` again, and
  `judge1739.py > /home/smarton/fasth3/data/t1739/JUDGE.txt`. Ends with `chainF/POST_DONE`; log `chainF/post.log`.
- Figures already on file (ROWS.txt): by the rule's own reference LightX2V text reads 0.151 at seed 46 and does not
  read at seeds 45 and 47 (the HyperFlow 8 clip has no still area there: mask 0.001 and 0.0). Against Console at
  seeds 42-44 (task 1745): HyperFlow 8 0.845, 4.001, 3.394; LightX2V 0.634, 2.044, 0.774; Flash 0.951, 0.667, 1.479.
  Seconds: HyperFlow 8 text 18.99-19.05 s, LightX2V text 10.26-10.41 s, Flash stock seed 44 13.906 s; the record
  says the Flash clip pads to 73728 (rows 73475) where the order says 77824: name the difference.
- LightX2V first+last line A: not rendered (update 00:22 PST: level with or better than Console, 0.13-0.18 against
  0.17-0.18).
- Next step, one wake: read `/home/smarton/fasth3/data/t1739/JUDGE.txt` (if `REFL_FAILED` is there, read
  `chainF/refl.log` first). Verdict per row per seed over six seeds and the Flash arm by the JUDGING LINE above;
  back up and add the rows to `/home/smarton/fasth3/private/best-timings/TABLE.md` ('On today's tree'); the note
  `ROWS as-served more seeds:` and the Flash-arm ROWS note with `verdict:`, `background:` and `gap:` lines; say that
  no person watched; `fasth3-box-hours add` for the jobs if not yet added; result.json with `cells` and `message`.

## Run 6969 (06:53 PST 12-13): judged, table section added, two ROWS notes sent

- Read /home/smarton/fasth3/data/t1739/JUDGE.txt (post1739 rc=0, REFL_FAILED absent). Verdicts and the Flash arm read are in the last section of
  /home/smarton/fasth3/private/best-timings/TABLE.md (backup: /home/smarton/fasth3/data/t1739/TABLE.md.bak-run6969). Order o729 is task 1755's: nothing changed here.
- Open: the padded length (job log 73728 against the label 77824), eyes on the thin reads (seeds 45, 46).
