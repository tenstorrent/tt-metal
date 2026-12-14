# Task 1868: quiet kit for timing jobs, then clean re-times R1-R4

State at 02:25 PST 12-14 (run 7284). Part 1 (the kit) is done and committed. Part 2 (the re-times) has not started:
no box was touched, no job sent, no ledger entry, no clean row. Obligation o926: progress recorded with the kit's
commit; the receipt is owed once the clean rows exist.

## Part 1, done: harness commit 5e44b198fe8a (tt-project/harness, branch main)
- `templates/broker-box/quiet.sh` (new): `quiet.sh job --dir <lane>/quiet --tag <tag> -- <command>` inside the broker
  job. Stop: /proc walk (cwd, cmdline, stat only), own account, folder under `/mnt/raid/smarton/fasth3-*` (or
  `~/fasth3-*`), over 50 % of a core in a 1 s sample, not in the job's tree, not a check run, device job or copy;
  explicit pids, start time checked again before each signal. Registry: `quiet.sh reg add|keep <pid> [note] --dir D`.
  Load: `bash "$QUIET_SH" gate` (driver calls it before the first timed clip: waits for 1-minute load < 8, at most
  150 s from the job's start), `bash "$QUIET_SH" mark end` after each timed clip. Row (job log and
  `<lane>/quiet/rows.log`): `QUIET tag=.. box=.. load_start=.. load_end=.. aiclk=.. aiclk_end=.. wait_s=.. paused=N
  pids=.. window=<pst>-<pst> PST by=.. clean: yes|no [top: ...]`; `clean: no` also when the renders were continued
  before the last timed clip ended. Continue: trap (any end), detached helper (job gone, or 660 s), the sender's
  `quiet.sh cont <dir> <tag> sender` over ssh, and the next quiet job (leftovers). Pause log `<lane>/quiet/pause.log`.
- `templates/broker-box/send.sh`: `BROKER_BOX_QUIET=1 send.sh run ...` stages quiet.sh, wraps the command, sends the
  continue after collect (not while the job still runs) and at the 55-minute give-up. Usage lines 5-10 and collect()
  unchanged (task 1863).
- `templates/device-lint.sh`: one warning line (stderr, exit 0) when what-text or command says timing or seconds and
  the quiet option is missing.
- Rule lines: send.sh comment, `bin/fasth3-lanes.txt` (BROKER BOXES), `prompts/coordinator.md` (Device submit script).
- Tests, no device: `templates/broker-box/test-quiet.sh` (24 checks), `test-quiet-send.sh` (9, fake box),
  `test-collect.sh`. blx04's load was 80-91 during the tests; check 4 (`by=backstop` in the pause log) failed twice
  because the log line is written after the signal: the test now waits for the line.
- Kit files change only by temp file in the same folder + `mv` (coordinator's update 01:46 PST; task 1857's chain
  broke on an in-place edit of send.sh).
- Not proved: a real pause on a box, and whether the load gets under 8 there (other tenants were about 10+ of the
  load of 48.7 on yyz2-d30u08 at 01:24 PST).

## Part 2, to do (order R1, R2, R3, R4; box yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; P=tt-project)
Every job: `BROKER_BOX_QUIET=1 BROKER_BOX_STATE=/home/smarton/fasth3/data/t1868/broker
tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1868 <tag> <budget <= 570> "<what> timing" -- bash
$T/t1868/<script> ...` under `ttp detach --step none <name> --idle-ok "waits on the yyz2-d30u08 broker" -- ...`.
Never 1200; `-t 600` is the sender's. yyz2-d35u02 and yyz2-c21u08 take no FastH3 device job tonight.
Before the first job:
1. Read `ssh yyz2-d30u08 "sed -n 1,30p /mnt/raid/smarton/fasth3-t1841/bin/guard1841.sh"`: it watches render pid
   2060876 (ref1841.py). If it kills a stalled render, `quiet.sh reg keep <pid>` it or tell task 1841. Renders seen at
   01:24 PST: 2113660 (blk1843.py, task 1843), 2060876 (ref1841.py, task 1841).
2. Stage `$T/t1868` (job.env: `TT_METAL_HOME=$T/build-a29b7b89691c`; driver copies with new out folders) and the tip
   tree: `rsync -a -c --link-dest=$T/tree-dc803793a692 /home/smarton/fasth3/data/t1856/stage/tree-bd5ff4ccf50e/
   yyz2-d30u08:$T/tree-bd5ff4ccf50e/` (the tip is NOT on the box; it differs from dc803793a692 by
   pipeline_minimax_h3.py and one test). Ledger: `ttp machines change add yyz2-d30u08 ... --expires .. --undo ..` for
   `$T/quiet`, `$T/t1868` and the tree.
3. Drivers: call `bash "$QUIET_SH" gate` before the first timed clip and `bash "$QUIET_SH" mark end` after each
   timed clip; pass `QUIET_SH QUIET_DIR QUIET_TAG` through any `env -i`; read AICLK per clip.
Kits:
- R1 Flash text / first+last, 4 and 6 forwards (task 1847): `$P/worktrees/t1847/tt-project/t1847/{send1847.sh,
  run1847.sh,job1847.sh}`, on the box `$T/t1847/{drive1847.py,cases1847.json,run1847.sh}`. Plan tokens
  (`T1205_PLAN`): text `st1s-n243-f6-t-s42-d5`, `st1s-n243-f4-t-s42-d3`; first+last `ex4s-n243-f6-e-s42-d5`,
  `ex4s-n243-f4-e-s42-d3`; prefix `w` = warm clip. One load, 4 warm clips + 3 seeds x 4 cells is about 300 s. Rows
  `out/<label>/results.jsonl` have load1 but no AICLK: add the read. On record, not clean: 6f 13.89 / 14.80 s; 4f
  9.76-9.83 / 10.51 s.
- R2 Flash + voice against the plain twin (task 1842): `bash $P/t1842/send1842.sh send <job> <tree> <arms>`; arms
  `a` twin 6f, `c` voice 6f, `a4`, `c4`; two jobs (`a c`, then `a4 c4`). The process starts with `env -i`. Traps: a
  job name with a `.res` in `/home/smarton/fasth3/data/flash-ref-overhead/jobs/` is not sent again; an arm with
  `$Q/out/<tree>/<arm>/done` is skipped. Voice inputs `/mnt/raid/smarton/fasth3-t1793/in/voice/` (ROWS-floor.md names
  no voice file). On record: 6f twin 14.66, voice 15.98 s; 4f twin 10.35, voice 11.21 s. Say the padded length read.
- R3 ErosMax split + voice, tip against parent in one process (task 1856): `$P/worktrees/t1856/tt-project/t1856/`
  (send1856.sh, job.procs, rows1856.py), staged copies `/home/smarton/fasth3/data/t1856/stage/`. Token suffix `-ah` =
  tip, `-at` = parent. Box folders `$T/t1856`, `$T/in/t1856`, `$T/bin/job1856.sh` are gone: the stage step of
  send1856.sh puts them back. Cut the 36-clip plan to 20 tokens to end inside 500 s (job 066: ready at 183 s, clips
  11.4-12.9 s wall). On record at load 60-74: changed clip 9.87 against 9.94 s; table calls 0.070 against 0.132 s. If
  the table saving reads under 0.03 s, say so plainly.
- R4 LightX2V reference sheet + first+last, scene A, s7 (8 forwards) against tw (4) (task 1857):
  `bash $T/t1857/box1857.sh A-fl` (repo `$P/t1857/`); every seed in `$T/t1857/out/A-fl/{tw,s7}` is done: use a copy
  with a new out folder. Job 065 took 401 s. On record at load 63-66: 23.06-23.89 against 12.55-13.38 s. Reader
  `python $P/t1857/read1857.py <out root> <cell> [arms]`.
Reporting: `ttp note "DUE clean timing: ..."` at the start; `ROWS clean timing R1:` .. `R4:` the minute each is in
(seconds, forwards, padded length, box, chip clock, both loads, clean yes|no, paused pids and window, gap to 8.0 s);
clean rows into `/home/smarton/fasth3/private/best-timings/FLASH-LEFT.md` and
`/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md`; box seconds are booked by send.sh; then
`ttp obligation receipt o926 "<rows>"`.

## Hand-off of run 7284 (02:25 PST 12-14)
`waiting` with a time-only probe that passes at once: the next run of this task does part 2. A `done` hand-off is refused
while the 10 timing cells have no result, so no `continue:` follow-up was filed. Order 5751 (task 1843): nothing changed for it.
