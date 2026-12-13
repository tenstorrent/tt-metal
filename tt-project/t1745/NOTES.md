# Task 1745 notes (TT Console LightX2V scored with our rule lines)

State at 00:35 PST 12-13 (run 6850):
- Done: rule addendum `RULE-add-console-1213.txt` (commit 98ad2161411a), written before any Console clip.
- Console call: `POST /v1/video/jobs`, model `tenstorrent/minimax-h3-fl2va-lightx2v` (the name the chat's calls of
  12-05 were accepted with; `MiniMaxAI/MiniMax-H3-FL2VA-LightX2V` and the bare name answer 404 model_not_found; the
  13 refused records of the first try are in `/home/smarton/fasth3/data/console-lines/refused-0036/`).
- Running: detached `console1745b` (log and rc in tt-project/state/runs/6850/), 13 tokens, clips into
  `/home/smarton/fasth3/data/console-lines/clips/ttc-lx-<token>/` with `record.json`.
- Next: one encode step per clip (`enc/`), first.py, dark.py, B3, bgstab pairs, stills, VBench by
  `fasth3-score --list` (detached), table into /home/smarton/fasth3/private/best-timings/TABLE.md, pairs into
  /home/smarton/fasth3/private/console-compare/lines-1213/, note `ROWS console lines:`, DONE file, result.json.

## State at 00:50 PST 12-13 (after the 5th compaction)
Done: addendum (RULE-add-console-1213.txt, before any Console clip was opened); 13 Console clips in
/home/smarton/fasth3/data/console-lines/clips/ (1344x768, 243 frames, 24 fps: same as ours; the repeat of seed 44 has the
same sha256, so the seed is honoured; first+last accepted); records in measures/console-records.json; the one encode of
all 13 in enc/.
Running detached (run folder tt-project/state/runs/6850):
- chain1745 (chain1745.sh; markers measures/CHAIN-<step>.done; a rerun resumes): lines-enc, b3-ours, bg (15 pairs),
  stills, lines-del, cam. Ends with CHAIN-END in chain1745.log.
- score1745b: VBench of the 12 encoded clips (measures/vb.list, logs measures/vb-t1745-ttc-<token>.log, a `VB {json}` line
  each). The first try (score1745) ended rc 75: the route to yyz2-c21u08 dropped (ssh forward refused), 0 scored;
  restarted 00:49 PST when `fasth3-score-bean up` named yyz2-c31u02. If no route: line D stays open, said in the table.
Next: table1745.py (parse both sides, tolerances of the addendum) -> measures/table1745.md; look at stills (line E);
TABLE.md section in /home/smarton/fasth3/private/best-timings/TABLE.md (state line under line 155's heading, new
`###` sub-section); pairs1745.sh -> /home/smarton/fasth3/private/console-compare/lines-1213/; note `ROWS console lines:`;
DONE file /home/smarton/fasth3/data/console-lines/DONE; obligation o705 receipt; result.json (message for chat c3897f6).

## State at 01:00 PST 12-13 (run 6850, after its 7th compaction)

Done: addendum (98ad2161411a), 13 Console clips, one encode, lines A/B/B3 on the encoded clips, B3 of our four
first+last rows, VBench of the 12 encoded Console clips (score1745b: 12 scored on yyz2-c31u02 in 546 s; logs
measures/vb-t1745-ttc-*.log), table script table1745.py (tested on the records present).
Running detached (run folder tt-project/state/runs/6850): chain1745 (bg pairs 6 of 15 at 00:56 PST, then stills,
lines-del, cam; ends with CHAIN-END in chain1745.log), pairs1745b (9 labelled pairs).
Pairs folder: the folder the spec names, /home/smarton/fasth3/private/console-compare/lines-1213, is a link onto
/mnt/MLPerf, which is 100% full (mkdir: No space left on device; first pairs job made 0 files). The pairs go to
/home/smarton/fasth3/private/console-lines-1213/ on /home. Say so in the note and the hand-off.
Update of 00:50 PST (order o706, message 5171) reached this task cut off after its point 2; its readable points are
tasks 1735 and 1736's; nothing changed here for it.

Preliminary readings (encoded once; D, E, C of most rows and the delivered-file readings still to come):
no picture row is level or better than Console on every line; Console's luma is very flat (B1 0.8, ends 0.3-0.7,
B3 0.4). LightX2V rows are better than Console on A and B2, worse on B1 (and B3 for first+last). Console misses
line A on both picture modes after the one encode step (start picture: text 0.19 at seed 44, mean 0.84 with seed 42
at 1.39; first+last: text 0.20 at seed 44, leaves 0.17).

Next step, exactly:
1. wait for CHAIN-END (ttp detach --check .../runs/6850/chain1745.rc) and pairs1745b.rc
2. look at stills/ttc-lx-*-s44.png, write tt-project/t1745/lineE1745.json (keys ttc-lx-ex4s-a, ttc-lx-ex4s-e,
   ttc-lx-mos-t, ttc-lx-ex4s-t; "" = nothing named)
3. python -I tt-project/t1745/table1745.py measures/table1745.md measures/table1745.json
4. put the section and a state line in /home/smarton/fasth3/private/best-timings/TABLE.md (task 1712 section, line 155 on)
5. ttp note "ROWS console lines: ...", touch /home/smarton/fasth3/data/console-lines/DONE, ttp obligation receipt o705
6. tp-commit, tp-commit --check, result.json (message = the answer for chat c3897f6; no_push)

## State at 01:10 PST 12-13 (run 6850, 8th compaction: handing off `waiting`)

Three detached jobs of run 6850 (logs and rc files in /home/smarton/fasth3/tt-metal/tt-project/state/runs/6850/):
- `chain1745` (bg pairs, then stills, lines-del, cam; ends with `CHAIN-END` in chain1745.log);
- `pairs1745b` (9 pairs into /home/smarton/fasth3/private/console-lines-1213/, ends with `PAIRS-END`; the folder the
  spec named is a link onto the full /mnt/MLPerf: nothing can be written there);
- `fd1745` (order 5176: Console's side of the Flash first-forward-dense row; ends with `FD-END`; files
  /home/smarton/fasth3/data/console-lines/measures/fd-*: method.py static_text/static_leaves and pulse1432 still amp on
  Console's first+last clips, flicker1634c own-mask and pulse1634c whole-frame on Console's text `mo` clips; `-enc`
  = encoded once like our rows (the like-for-like reading), `-del` = as delivered).

### Order 5176 (01:00 PST, update of 01:16 PST): the Flash first-forward-dense arm as its own row, FIRST
1. Read /home/smarton/fasth3/data/flash-sol/post/ROW-first-dense-for-console.md (task #1736 writes it; its first+last
   table is beside it: RULE-fl1736-sol5d1-vs-fl1736-stock-ex4s-n243-f6-e.txt, rows `1 FLICKER static_text (method)`,
   `1 FLICKER static_leaves (method)`, `2 PULSE still amp (pulse1432)`, arm/base per seed 44, 42, 43). Arm on
   first+last: text 0.322, 0.303, 0.353; leaves 0.326, 0.320, 0.362; pulse 0.1384, 0.1427, 0.1329.
2. The text prompt it names: if it is the `mo` prompt of tt-project/t1526/cases1526.json, Console's clips
   ttc-lx-mos-t-s{44,42,43} are the like-for-like ones (already rendered, scored, measured by fd1745). If it is another
   prompt: render it on Console (console1745.py takes only the mo and ex4 scenes: add the scene), encode once
   (enc1745.sh), then fd1745.sh's text calls and VBench through fasth3-score.
3. Reading the agent set: per job kind (text, first+last), the arm passes if Console's own clips sit at or above the
   arm's flicker and pulse figures AND the arm is level with or better than Console on the other lines (the addendum's
   tolerance). Add the arm to the Console table as its own row for text and for first+last (table1745.py: the rows are
   built from /home/smarton/fasth3/data/t1712/measures; the arm's figures come from task 1736's file, so the simplest
   is a small table of its own under the 14 rows, written by hand into under1745.md or a file appended to table1745.md).
4. Note starting `ROWS console lines, Flash first dense:` with pass / not pass per job kind in the first sentence, as
   soon as these figures are read, before the rest of the table if that is faster.
   First look (enc, first.py, line A of the table): Console first+last text 0.20, 0.17, 0.17, leaves 0.17, 0.16, 0.19:
   far under the arm's 0.30-0.36, so by this reading the arm's first+last flicker is NOT covered by Console (check with
   fd-method-*-enc.json, the same script as task 1736's).

### Then the 14-row table (all scripts ready and tested)
1. `grep -c CHAIN-END .../runs/6850/chain1745.log`; 9 files in /home/smarton/fasth3/private/console-lines-1213/.
2. Look at the 4 stills /home/smarton/fasth3/data/console-lines/stills/ttc-lx-{ex4s-a,ex4s-e,mos-t,ex4s-t}-s44.png
   (frames 0, 8, 24, 120, 242) and write tt-project/t1745/lineE1745.json: {"ttc-lx-ex4s-a": "", ...}; "" = no defect
   named, else the defect in words.
3. `bash tt-project/t1745/finish1745.sh`: final table (measures/table1745.md, .json, with the line under the table),
   the state line (measures/state1745.txt, from state1745.py) and the sub-section into
   /home/smarton/fasth3/private/best-timings/TABLE.md (section1745.py, between markers, idempotent; copy from before
   in /home/smarton/fasth3/data/console-lines/TABLE-before-t1745.md). Read the result once (the summary table and the
   under-the-table line) before the note.
4. `ttp note "ROWS console lines: ..."` (answer in the first sentence), `touch /home/smarton/fasth3/data/console-lines/DONE`,
   `ttp obligation receipt o705 "<evidence>"`, tp-commit of tt-project/t1745 files, `tp-commit --check`, result.json
   (message = the answer for chat c3897f6; cells; no_push; context_gaps: order 5171 reached this task cut off after
   point 2 and nothing was changed for it; order 5176 added the Flash first-dense row).

Reading at 01:05 PST (enc; C pairs and the delivered-file readings still coming in): no row is level with or better than
Console on every line. Console's luma is flat (B1 about 0.8, ends 0.3-0.7, B3 0.4), so every picture row reads worse on
B1; the LightX2V rows are better than Console on A, B2 and D and worse only on B1 (and B3 for first+last); row 12 is
worse only on figures that still hold RULE.txt's fixed threshold. Console itself misses line A (text and leaves) on
both picture modes after the one encode step: a line to re-set. Text rows 7, 10, 14 read worse on C (Console's text
clips have a much more stable background than our HyperFlow 8 reference).

## Update of 01:20 PST (message id 5177), taken at 01:08 PST: THREE Flash rows in the Console table
From task #1736's file /home/smarton/fasth3/data/flash-sol/post/ROW-first-dense-for-console.md (not there yet at
01:07 PST; check again): (1) the all-6 arm on first+last, (2) the first-dense arm on first+last, (3) the first-dense
arm on text. First+last figures of both arms: flicker 0.30-0.36 on the sign text and the leaves (stock 0.14-0.19),
pulse of the still area 0.12-0.14 (stock 0.04-0.07). Console is measured the same way by job `fd1745`; the pass
reading per job kind goes in the first sentence of the note `ROWS console lines, Flash first dense:`; this row first.
The hand-off of 01:10 PST waits on fd1745's encoded-clip files (measures/fd-pulse-ttc-e-enc.table.txt is the last of
them), not on the whole chain: the next run sends the Flash note first, then the 14-row table once `CHAIN-END` is in
chain1745.log (if the chain still runs then: hand off `waiting` on chain1745.rc with on-disk state as it is).

## State 01:40 PST 12-13 (run 6886, after the 5185 equal-encode order)
- Addendum line for the equal encode: committed 7cab868ca474. Console video bit rates (bit/s): picture a s42/43/44 1732303/1713331/1443279; first+last e 1486814/1420562/1523543; text ex4s-t 3079633/3035197/3137370; text mos-t 3583410/3683206/3511952.
- eqenc1745.sh (detached as eqenc1745b, log state/runs/6886/eqenc1745b.log) re-encodes ours (t1712 enc clips and the Flash arms and stock twins) at Console's rate of the same kind and seed to data/console-lines/eq/; jobs in eq/jobs.tsv, done list eq/LIST.tsv. It waits behind fd1745/chain1745 (fasth3-cpu is one process a task).
- eqmeas1745.sh (detached as eqmeas1745) starts when eqenc1745b.rc exists: figures to eq/m/.
- Next: fd1745 and chain1745 end; read stills, write lineE1745.json; extend the table (eq-enc and delivered columns, three Flash rows); ROWS notes; DONE.
- 5191 (voice overhead chain) does not touch this task.

## State 01:50 PST 12-13 (run 6886, 5th context)
- Running detached (state/runs/6886/): eqchain1745 (SET=flash eqenc, eqmeas, then SET=rest) and eqcons1745 (Console ex4s-t measures); fd1745 and chain1745 (state/runs/6850) still run. Two-pass encodes take ~5 min each at load 30, so not all 54 clips will finish by 03:00 PST.
- Files written: eqenc1745.sh, eqmeas1745.sh, eqchain1745.sh, eqcons1745.sh, eq1745.py (reads eq/m and measures/, writes eq1745.json/.md), lineE1745.json.
- Next: (1) when Flash eq/m figures exist run `python -I eq1745.py`; Flash pass = Console flicker and pulse at or above the arm's (eq-enc) AND arm level/better on other lines (figures in /home/smarton/fasth3/data/flash-sol/post/ROW-first-dense-for-console.md; arm absolutes are the first number of arm/stock); send note `ROWS console lines, Flash first dense:`. (2) Extend section1745.py/finish1745.sh with an eq block (eq1745.md + Flash rows + headers naming encodes). (3) At ~03:00 PST (11:00 UTC) send table as delivered, eq-enc "follows" where unfinished. (4) pairs, DONE, obligation receipt o705, result.json (no_push, cells, context_gaps; 5191 changed nothing).

## State 01:53 PST 12-13 (run 6893, 01:48 update: two encode streams)
- eqchain1745 stopped by pgid at 01:50 PST (its flash measures would only have started after all 18 Flash encodes). Replaced by eqstream1745.sh (encode one clip, measure it at once; per-clip lock dir eq/tmp/lock-<name>).
- eqstreamA: order eq/order-A.txt = Flash arms (first+last, then text), then order-B reversed (so A helps B's tail when it ends). eqstreamB: eq/order-B.txt, guard: waits while 1-min load > 30. Priority of B: start-picture rows whose delivered flicker is worse than Console's (ErosMax 1 pass, LightX2V... Flash a, Mystic), then first+last rows, text rows, then the other start-picture rows.
- 60 clips in all (18 Flash + 42 non-Flash); done at 01:53: 2 Flash encodes (sol6 s42, stock s42).
- Next: eq1745.py when Flash eq/m figures exist; table with what is in at 03:00 PST; DONE once delivered columns and the priority rows are in.

## State 02:08 PST 12-13 (run 6898, 02:05 update)
- yyz2-c31u02 checked (path, ~/ttb-spill, ~/t13330, /opt, libs, python av/cv2): no ffmpeg or libx264; none may be brought. Stay on the project host; nothing changed on that box (no ledger entry).
- Project host ffmpeg 4.4.2-0ubuntu0.22.04.1 with libx264. Load 39 at 02:03 PST, so stream B (guard >30) waits; stream A (Flash) alone runs.
- 3 of 60 equal-encode clips done at 02:03 PST. Estimate: Flash 18 end ~03:25 PST, all ~06:30-07:00 PST. 04:00 PST equal-encode line at risk for non-Flash rows (noted via ttp note + o705 progress).
- chain1745 still runs (lines-del 4 of 6 done 01:52 PST, then 6 camera reads); eqcons1745 runs.
- Next (02:35 PST): if chain1745 ended (CHAIN-END in state/runs/6850/chain1745.log): finish1745.sh, eq1745.py on eq/m, table with equal-encode columns as follows/in, ROWS notes, DONE when delivered columns and the Flash equal-encode rows are in.

## State 02:40 PST 12-13 (run 6905, after order 5201: encodes moved to yyz2-d35u02)
- Lane job `eqlane1745` on yyz2-d35u02 (folder /mnt/raid/smarton/fasth3-d35u02/t1745eq, ledger entry 9888): started 02:33:20 PST, EQLANE-END 02:34:36 PST, 60 encodes, 0 FAILED, 249 figure files. Copied back to /home/smarton/fasth3/data/console-lines/eq35/ (out/, m/, LIST.tsv), sha256 checked.
- Cross-check: the 6 clips both hosts encoded (em-ex4s-10-f6-eu-s42/43/44, fl1736-sol6-...-e-s42/43, fl1736-stock-...-e-s42) are the same files by sha256; their 16 figure files are the same (11 byte for byte, 5 pulse.jsonl differ only in the clip path). Goes in the table's notes.
- eq1745.py now reads eq35/m by default (EQM overrides). finish1745.sh ran 02:37 PST: table, state line, section in private/best-timings/TABLE.md (28 section lines, 14 rows).
- Readings at 02:37 PST: 0 of 14 rows level or better on every line; rows 4 (C open) and 7 (E open) on the lines that read. Console misses line A.
- Flash arms, equal encode vs Console delivered (mean of 3 seeds): sol6 first+last text 0.198 vs 0.235 level, leaves 0.234 vs 0.222 worse, pulse still 0.030 vs 0.008 worse; sol5d1 first+last text 0.192 better, leaves 0.235 worse, pulse 0.055 worse; sol5d1 text flick still 6.185 vs 7.926 better, pulse whole 0.302 vs 0.261 level; sol6 text flick 5.748 better, pulse 0.483 worse.
- chain1745 ended (CHAIN-END 02:31:05 PST). Project-host streams eqstreamA/B (pids 1649265, 1649730) end by themselves; check gone before hand-off.
- Next: Flash ROWS note (due 03:10 PST); add cross-check + line of order 5205 (source: task 1736, from data/flash-sol/post/LINE-seconds.md) to under1745.md, rerun finish1745.sh; ROWS console lines note; touch data/console-lines/DONE; o705 receipt; remove lane folder (find -xdev check) and close ledger 9888; tp-commit; result.json.

## State 02:47 PST 12-13 (run 6905, after the 4th compaction)

- Line C of the Flash first-dense text row against Console: done (`fdbg1745.sh`, records
  `measures/bg-sol5d1t-vs-ttc-s{44,42,43}.jsonl`).
- Lines A, B1, B2, B3 of the two Flash first+last arms and the stock twin on the delivered clips: `flarm1745.sh`
  (detached as `flarm1745` in run 6905; records `measures/flarm.rule.txt`, `measures/flarm.b3.txt`).
- `flash1745.py` builds the three Flash rows against Console on every line: `flash1745.block.md` and
  `measures/flash1745.json`. Line E of the arms: `lineE-flash1745.json` (keys `fl-sol6-e`, `fl-sol5d1-e`,
  `fl-sol5d1-t`; "" = nothing named), from stills of seed 44 in `/home/smarton/fasth3/data/console-lines/stills/`.
- Message 5211 point 1 (02:45 PST): every Sol arm's seconds carry 'short prompt (pads to 77824)'; stock seconds name
  their padded length; no Sol figure is called a served speed. No device job here.
- Next: run `flash1745.py`, send `ttp note "ROWS console lines, Flash first dense: ..."` (due 03:10 PST), put the Flash
  block, the both-host cross-check and task 1736's seconds line (word for word, 'source: task 1736') into
  `under1745.md` / the section, run `finish1745.sh`, send `ROWS console lines:`, touch
  `/home/smarton/fasth3/data/console-lines/DONE`, receipt o705, remove the lane folder on yyz2-d35u02 and close
  ledger entry 9888, `tp-commit --check`, result.json.

## State 02:55 PST 12-13 (run 6905, after the 6th compaction)
Done since 02:47 PST:
- flarm1745 ended rc=0 (02:50 PST): the three Flash rows' figures on every line are in `measures/flarm.rule.txt`, `flarm.b3.txt`.
- `flash1745.py` writes `flash1745.block.md` (the Flash rows' table) and `measures/flash1745.json`. Verdicts: NO arm passes on
  either job kind. First+last (all 6, first dense): leaves flicker and still-area pulse worse than Console at equal encode, B1 and
  B3 worse. Text (first dense): flicker better, pulse level, D better, E level, but line C worse (mean 1.15 > 1.10, from seed 44
  alone: 1.91, 0.95, 0.59). So by message 5211 the served-length timing job is not run.
- Line E CORRECTION (my own earlier error): the start picture itself reads "Greenfield Home & Ganden", "GREANEID HOMNEL HOME",
  price tag "94ss". That is the picture's own text, not a defect of a clip. `lineE1745.json`: Console start picture and first+last
  now "" (nothing named); Console text clips keep "shop sign text garbled". Main table E column must be rebuilt (finish1745.sh):
  rows 1, 3, 5, 6, 8, 9, 12, 13 E level (were better); rows 2, 11 E worse (were level). 0 of 14 does not change.
- `lineE-flash1745.json`: the Flash arms' seed-44 stills read (first+last "" both; text arm garbled shop sign text).
- `fdbgs1745` (detached, rc file in run 6905's folder): the stock twin's line C against Console, context for the text row.
Next, in order:
1. `ttp detach --check tt-project/state/runs/6905/fdbgs1745.rc`; re-run `python_env/bin/python tt-project/t1745/flash1745.py`.
2. Note `ROWS console lines, Flash first dense:` (due 03:10 PST), progress on o705 and o712.
3. Section: Flash block + notes (5211 wording on seconds, both-host cross-check, task 1736's line word for word) into
   finish1745.sh's block file; under1745.md gets the line E rule; run finish1745.sh; check TABLE.md.
4. Note `ROWS console lines:`; `touch /home/smarton/fasth3/data/console-lines/DONE`; receipts o705, o712 (my part: point 1).
5. Lane folder on yyz2-d35u02 removed after its check; `ttp machines change close 9888`; tp-commit --check; result.json.

## State 03:01 PST 12-13 (run 6905, after the 7th compaction)
- Done: line E read with one eye on both sides. The picture's own lettering counts on neither side (start-picture, first+last);
  the invented shop-sign lettering of the text clips is garbled on both sides and counts on neither (lineE1745.json,
  lineE-flash1745.json, under1745.md, flashnotes1745.md). Rows 10 and 14 read level on E (were better).
- finish1745.sh re-run at 02:59 PST: 0 of 14 rows level or better on every line; rows 4 (C open) and 7 (E open) on the
  lines that read. Flash arms: none passes on either job kind (text: C worse 1.15, stock twin 1.03 level; first+last:
  leaves flicker, still pulse, B1, B3 worse).
- Jobs flarm1745, fdbg1745, fdbgs1745 all ended rc 0.
- Next, in order: (1) `ttp note "ROWS console lines, Flash first dense: ..."` (due 03:10 PST), progress on o705 and o712;
  (2) `ttp note "ROWS console lines: ..."`, `touch /home/smarton/fasth3/data/console-lines/DONE`, receipts o705 and o712
  (o712: point 1 wording only; point 2 is task 1753's); (3) lane folder check and removal on yyz2-d35u02,
  `ttp machines change close 9888`; (4) tp-commit, `tp-commit --check`; (5) result.json (status done, message for chat
  c3897f6, no_push).

## State 03:04 PST 12-13: finished
- Notes sent: `ROWS console lines, Flash first dense:` (03:01 PST) and `ROWS console lines:` (03:02 PST).
- `/home/smarton/fasth3/data/console-lines/DONE` written 03:03 PST. Receipts filed on o705 and o712 (o712: point 1 only).
- Lane folder `/mnt/raid/smarton/fasth3-d35u02/t1745eq` on yyz2-d35u02 removed at 03:02 PST after the check (381 files,
  all ours, no symlink, no mount point, no process in it; the 60 encodes and 249 figure files equal by sha256 to the
  copy in `/home/smarton/fasth3/data/console-lines/eq35/`); ledger entry 9888 closed.
- Left: result.json only.

## State 03:09 PST 12-13: corrections after the two ROWS notes, then hand-off

- Row 7 (Flash text): line E read by this task from `/home/smarton/fasth3/data/console-lines/stills/ours-flt-s44.png` (level). The verdict now also counts
  pulse at equal encode (`table1745.py` reads `eq1745.json`): row 7 is worse on pulse alone (0.600 against 0.261), so 0 of 14 rows clear every line.
- Line A of start-picture and first+last rows is read at equal encode in the verdict (coordinator update 03:07 PST, message id 5154): dated line 62 of
  `tt-project/t1712/RULE.txt`. Row 1's A: worse to level; row 8's: level to better; no verdict changes.
- Message 5205's line (source: task 1736) stands in TABLE.md's section 'Against TT Console LightX2V' (the bullet 'The two stock first+last figures').
- Lane folder on yyz2-d35u02 removed 03:02 PST (checked again: gone), ledger change 9888 closed. DONE file's reading line updated.
- Correction note sent 03:09 PST. Nothing is left but the hand-off (result.json of run 6905).
