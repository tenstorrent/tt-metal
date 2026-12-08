# Task 1525: Flash speed defaults on text requests, swim leg on a still, textured background

Continues task 1509 (verdict there: not decided; its scene had no still, textured background).
Rule: `RULE-1509.txt` (copied unchanged, sha256 begins 71986e74). Scene readings fixed first: `SCENE-1525.txt`.
Both were committed before any clip of this task existed (commits f71e2b6574e8, 8700d47c211f).

## Set-up (run 5704, 2026-12-08, done before the first submit)

- Scene `sc1` in `cases1525.json`: a slow sideways tracking shot along an old red brick wall with posters
  (the wall fills the frame; still, textured background). A changed prompt goes in as `sc2`, then `sc3`.
- Tree: ltx-rt land head 297e7379abb5 (the same as task 1509), staged by `prepp1525.sh` (ok).
- Arms by job label (`runp1525.sh`): S = `flashsb<K>` (speed defaults on), O = `flashob<K>` (dense, the off
  keys), O2 = `flasho2b<K>` (dense + `T1509_DROP_RUNG=76800`). Clips 10 s, 1344x768, 243 frames, 6 forwards,
  text request, seeds 43, 44, 45, same noise per seed.
- Box: blx04 for every job (all arms of a seed on the same box). yyz2-d35u08 was busy with task 1486's
  chain and would have needed a new tree and cold caches.
- Checks passed without the device: `runp1525.sh <sha> <label> check ...` ("T1205 check ok") for the three
  labels; `device-lint.sh g15blx04` rc 0 for the three job commands; `ttp killscan` clean on every script.

## Job count and box-minutes (written before the first submit)

- Pilot: 1 job (O at seed 43, seeds 44 and 45 as its optional clips), about 6.5 box-minutes. At most 3 pilot
  jobs in all (a new prompt each).
- Beyond the pilots: O2 (about 7 box-minutes), S (about 6), and only if the pilot job did not keep seeds 44
  and 45, an O top-up (about 6). One spare for a preempt or a resume. At most 4 jobs beyond the pilots
  (`chain1525.sh` enforces 3 pilot jobs and 4 others).
- Expected: 3 jobs, about 20 box-minutes. Hard bound: 7 jobs x 10 min = 70 box-minutes.
- Every job: blx04 broker, preemptable, 600 s at most (the driver's own budget 570 s).

## How it runs

`ttp detach seq1525 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1525/seq1525.sh 1`

`seq1525.sh <K>`: pilot chain (`pilot<K>`) -> pilot check (`post1525.sh pilot <K>`, writes `pilot<K>.valid`
or `pilot<K>.invalid`) -> chains `o2b<K>`, `sb<K>`, `ob<K>` (top-up, only if needed) -> `post1525.sh all <K>`
-> `fasth3-score --list`. It ends by writing `seq<K>.end` here. A rerun resumes (done chains are skipped).

State files here (untracked): `seq1525.log`, `seq<K>.end`, `<chain>.{state,log,results,ran,done}`,
`spec-<chain>.txt`, `score<K>.log`. Broker job ids: `<chain>.results` and `<chain>.state`.

Outputs: `/home/smarton/fasth3/data/t1525/out/<label>/` (`<clip>.mp4`, `<clip>.json` with `call_s`,
`frames/<clip>.yuv`), `/home/smarton/fasth3/data/t1525/post-sc<K>/` (`pilot.json`, `clips/`, `pairs/`,
`stills/`, `BG.txt`, `vb/`).

## Next step for the wake

1. Read `seq1.end`.
   - "pilot invalid": add `sc2` to `cases1525.json` (a different still, textured background), commit, launch
     `seq1525.sh 2` (at most 3 pilots).
   - "all done" or "renders and post done; scoring rc=...": go on with 2. (scoring rc 75: rerun
     `fasth3-score --list /home/smarton/fasth3/data/t1525/post-sc1/vb/list` detached).
   - anything else: read `seq1525.log` and the chain's `.results`; quote the job log's last 20 lines and
     first error line before naming a cause.
2. Look first: `post-sc1/stills/*-f{40,120,200}.jpg` and the pair videos, before `BG.txt` and the VBench rows.
3. Table per seed (seed, arm, subject, background, imaging, dS / d2, swim ratio against O, counts, `call_s`
   of S and O), pairs and table to `/home/smarton/fasth3/private/flash/background-text/`.
   The swim rows go in twice, side by side: the export reading (`BG.txt`, the one RULE-1509 and SCENE-1525
   name) and the lossless-luma reading (`BG-yplane.txt`, rows carry `reading=yplane`). `SAME.txt` says whether
   S and O2 differ from O at all (bytes, frames whose luma differs, mean |dY|): say it in the table. Where O2
   equals O byte for byte it shows no spread: NOT DECIDED by SCENE-1525, with the sheet-rule line beside it.
   The export reading alone moves by up to 0.03 swim_mean and 0.012 static share between clips of equal luma
   (task 1519): a gap inside that is no gap.
4. Verdict by RULE-1509 with SCENE-1525's readings. Pass on all legs: note to sulphur. Miss or not decided:
   sulphur keeps the off keys; proposal for the user with the pairs.

## Log

- 11:39 EST: set-up done and committed (abe024639363); no clip rendered or opened before that.
- 11:40 EST: `seq1525.sh 1` launched detached from run 5704 (pid 1206729; its rc file is
  `tt-project/state/runs/5704/seq1525.rc`). Pilot job submitted: blx04 broker job 169 (chain `pilot1`,
  label `flashob1`). Later job ids: `<chain>.results`.
- 11:44 EST: the coordinator cancelled queued blx04 job 169 (the pilot) for sulphur's users-first hold of blx04
  (hold file `blx04-chat.test-hold`, set 11:43 EST, gone 12:44 EST at the latest). No failed arm, no stop check.
- 11:49 EST (run 5718, read only): `seq1525.sh 1` is alive (pid 1206732, chain `pilot1` pid 1206750, process
  group 1206729). The chain wrote "pilot1.1 job=169 cancelled in the queue (no try)": no `pilot1.ran`, so the
  cancel counts against no cap and the pilot is neither failed nor skipped. It retries the submit every 60 s
  (up to 1000 tries); `blx04-submit.sh` refuses each one through `fasth3-box-health blx04` while the hold is
  open ("users first: sulphur holds the box"), so nothing reaches the broker before the hold lifts. Nothing
  was restarted or submitted by this run.
- Wait now: first `fasth3-blx04-users-first` (the hold), then `ttp detach --check .../runs/5704/seq1525.rc`
  as before. If the sequence is gone at the wake: relaunch the same command (`How it runs` above); the
  chain's state file adopts or skips what is done. yyz2-d35u08 takes no job until task 1486's note
  'FIRST: wrapper on yyz2-d35u08' says the wrapper is fixed; this task stays on blx04 for every arm.
- 13:13 EST (run 5755): the hold was lifted (`fasth3-blx04-users-first` rc 0, box health "broker up, device
  not held"). The live `seq1525.sh 1` had resubmitted the pilot itself: blx04 broker job 182, box blx04,
  13:11-13:14 EST, completed exit 0 (preemptable, 600 s limit). Kept: the warm clip and O seed 43 (call
  22.8 s; 6 forwards of about 3.2 s, denoise ends 19.6 s, decode ends 21.7 s). The chain's "3 clips kept" is
  its own count: the optional seeds 44 and 45 were not rendered (the driver does not read the optional plan).
  The sequence's top-up chain `ob1` renders O at seeds 44 and 45: O2, S and that top-up are 3 jobs, inside
  the cap of 4 beyond the pilots.
- 13:15 EST: pilot check valid: `valid=True cam_px=4.955 static_frac=0.936 swim_mean=0.0564` (58 frame pairs
  scored). Looked at frames 0, 120 and 240 of the pilot clip: a slow sideways move along a red brick wall with
  torn posters, painted letters, a drainpipe and a parked bicycle; nothing in the background moves by itself.
  Scene sc1 is the scene; pilots used: 1 of 3.
- 13:15 EST: chain `o2b1` (label `flasho2b1`, O2 at seeds 43, 44, 45) submitted blx04 broker job 189, queued
  behind other tasks' jobs. Then `sb1` (S), then `ob1` (O top-up), then post and scoring, all by the sequence.
- Box: every job of this task runs on blx04. The pilot's O clip of seed 43 is there and the arms of one seed
  stay on one box; yyz2-d35u08 would need its own tree, cold caches and a second O.
- Post step changed before any S or O2 clip existed (commit c61dcb53eb6d): `post1525.sh all` also writes
  `BG-yplane.txt` (bgstab `--yplane --size 1344x768` on the jobs' own `.yuv` frames; no device job added) and
  `SAME.txt` (`same1525.py`: do S and O2 differ from O, and by how much). The pilot check keeps the export
  reading, as SCENE-1525 wrote it.
- Wait now: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5704/seq1525.rc`. If the
  sequence is gone at the wake with no `seq1.end`: relaunch `seq1525.sh 1` detached (`How it runs`); the
  chains' state files adopt or skip what is done.

## Run 5801 (2026-12-08, from 15:05 EST): the reads after the renders

Done by the sequence before this run: O2 job 189 (13:15-13:40 EST), S job 198 (13:40-14:14 EST), O top-up job 207
(14:15-14:56 EST), all blx04 broker, exit 0, preemptable, 600 s limit; post done 15:01 EST. 3 jobs beyond the pilot
(cap 4). No more device job is planned.

Results (post dir `/home/smarton/fasth3/data/t1525/post-sc1/`):
- Swim ratio against O, ratio_own, export / lossless luma. All six rows count.
  s43: S 1.009 / 1.005, O2 1.163 / 1.179. s44: S 0.926 / 0.977, O2 0.979 / 1.000. s45: S 2.270 / 2.248, O2 4.401 / 4.564.
- Median of the 58 pairs (extra reading): s43 S 1.09 / 1.10, O2 1.18 / 1.21; s44 S 1.09 / 1.10, O2 0.94 / 0.98;
  s45 S 1.05 / 1.07, O2 0.90 / 0.92. Pairs over 1 px: s45 S 1, s45 O2 4-5, none elsewhere.
- Seed 45's high means are the measure slipping, not a swim to see: 1 pair in S (frames 208-220, 4.4 px) and 4-5
  pairs in O2 carry them; `bgviz-y/s45-O2vO.swim.jpg` shows bands along the brick rows (the 12-frame flow slips by
  one brick at a 115-125 px step); the stills show a rigid wall.
- Frame-by-frame reading (`flow1525.py`, `check/flow.json`, mean px a frame; frames 180-226 in brackets):
  O43 0.1454 (0.1452), S43 0.1454 (0.1541), O243 0.1486 (0.1503); O44 0.1906 (0.2437), S44 0.1700 (0.2057),
  O244 0.1714 (0.1973); O45 0.2075 (0.2455), S45 0.2050 (0.2453), O245 0.1948 (0.2192).
  Ratios S/O 1.00, 0.89, 0.99; O2/O 1.02, 0.90, 0.94.
- SAME.txt: every pair differs in every frame's luma (mean |dY| 16.5-21.6): three different pictures per seed.
- Seconds per clip (call_s, warm clip left out): S 14.28 / 14.12 / 14.10; O 21.71 / 21.53 / 21.70; O2 23.94 / 24.00 / 24.03.
- The look: all 18 stills (f40, f120, f200 of the six pairs) read; f120 before the tables, the rest after. Wall sharp
  and rigid in every arm; difference panels show the same brick-edge pattern on both sides; no seams. The arms show
  different pictures (posters, letters, doors differ). The look turned nothing.
- Side finding, all 9 clips (dense too): the pan steps twice as far once every 24 frames, at frames 52, 76, ..., 220
  (`camcheck1525.py` phase correlation and `step1525.py` template match agree; strip `check/step-O45-f192-199.jpg`).
  Cause not known. A `continue:` follow-up, no code change here.
- Verdict as it stands: the cause leg fails on the swim measure at every seed on both readings (rS <= r2 + 0.10), so
  "the defaults are the cause" is excluded. SCENE DIVERGENCE if VBench background gives dS >= d2 - 0.004 at all three
  seeds, else NOT DECIDED. VBench not scored yet: no scoring route (bean rc 75, exabox conn down) at 15:30 EST.

Private folder `/home/smarton/fasth3/private/flash/background-text/`: six pair mp4s, `stills/`, RULE-1509.txt,
SCENE-1525.txt, TABLE.txt (from `table1525.py`).

Exact next step:
1. `tt-project/harness/bin/fasth3-score-bean up` (rc read without a pipe). rc 0: `ttp detach vb1525 --idle-ok "waits
   on the scoring host" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1525/post-sc1/vb/list`.
   rc 75: hand off `waiting` on that command. Never score on blx04.
2. With the VB rows: `python3 tt-project/t1525/table1525.py /home/smarton/fasth3/data/t1525/post-sc1
   /home/smarton/fasth3/data/t1525/out > TABLE.txt` (post dir and the private folder); it prints the verdict.
3. SCENE DIVERGENCE: `ttp note --to sulphur` with the rows, the off keys may be dropped on Flash text requests, keys
   quoted. NOT DECIDED: sulphur keeps the off keys; proposal for the user with the pairs and what would decide it.

### 15:20 EST (run 5801): the look closed, the table written, scoring waits detached

- Frame 214 of both seed-45 pair videos read (`post-sc1/check/look/`): same brick-edge pattern in both arms, no patch
  of extra motion. The look is closed and turned nothing.
- `TABLE.txt` (head `TABLE-HEAD.txt` + `table1525.py`) is in the post dir and the private folder; VBench rows read
  "not scored yet", both VERDICT lines read "waits on the VBench background rows".
- No scoring route at 15:18 EST (`fasth3-score`: route none; yyz2-d26u02 does not answer, yyz2-d35u08 busy with
  Quad's smoke, exabox connection down). Detached job `vb1525` of run 5801 runs `tt-project/t1525/vb1525.sh`
  (`fasth3-score --list post-sc1/vb/list`, then the table into both folders), retried every 300 s on exit 75, up to
  72 times (6 h). Nothing is scored on blx04.

Exact next step at the wake (replaces steps 1 and 2 above):
1. `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5801/vb1525.rc`. rc 0: read the VERDICT
   lines and section 3 and 4 of `post-sc1/TABLE.txt` (`grep -n VERDICT`). Ended with 75 (retries used up): start it
   again the same way, or hand off `waiting` on `tt-project/harness/bin/fasth3-score-bean up`.
2. SCENE DIVERGENCE (on the export reading; say the lossless reading beside it): `ttp note --to sulphur` with the
   rows, the off keys may be dropped on Flash text requests, keys quoted (`runp1525.sh` has them). NOT DECIDED:
   sulphur keeps the off keys; proposal for the user with the pairs and what would decide it. "The defaults are
   the cause" is already excluded on the swim leg.
3. result.json: cells vbench-background and sulphur-note; follow-ups: the doubled pan step every 24 frames
   (`continue:`), bgstab's slip on repeating texture.

## Run 5869 (2026-12-08, from 18:15 EST): the VBench rows, the verdict, the proposal

State found: 8 of the 9 VBench rows scored on yyz2-d26u02 before the owner's stop (message id 4245; route off at
about 18:10 EST). Missing: S at seed 45 (`vb/flashS-sc1s-n243-f6-t-s45.log` is empty). `fasth3-score-bean up` exits 75.
No route option was passed and no scoring process was started or stopped by hand.

VBench background: s43 O 0.8859, O2 0.8680, S 0.8312; s44 O 0.9023, O2 0.9176, S 0.8737; s45 O 0.8934, O2 0.8851.
dS / d2: s43 -0.0547 / -0.0179; s44 -0.0286 / +0.0153; s45 not scored / -0.0083.

Verdict by RULE-1509 as written: NOT DECIDED on both readings, and the missing row cannot change it:
- the cause leg fails on the swim measure at every seed (rS <= r2 + 0.10);
- the scene-divergence leg fails on the background measure at seeds 43 and 44 (dS < d2 - 0.004).
So one measure misses and the other does not. `table1525.py` now prints this when a row is missing but cannot
change the verdict; TABLE-HEAD.txt has a third reading note on the VBench gap.

Extra read (no verdict): the fitted camera path (check/flow.json, `cam`) is the same length in the three arms of a
seed (S/O 1.015, 0.997, 1.023; O2/O 1.009, 0.994, 1.008), so a longer pan does not explain S's lower VBench score.
Which of the score's two terms carries the gap (frame against the one before, or against the first) is not measured.

Look again in this run: stills s43-O-S-f40, s43-O-S-f200, s44-O-S-f200: wall sharp in both arms, different pictures
(letters, posters), no seams, the difference panel shows brick edges only.

Written and sent:
- `/home/smarton/fasth3/private/flash/background-text/PROPOSAL.md` (verdict, rows, pairs, cost, what would decide it).
- TABLE.txt rebuilt in the post folder and the private folder.
- Note to sulphur (outbox number 6, id 79cde9a7022a4abd): keep the off keys on Flash text requests; rows quoted.
- No fourth device job: the verdict is not a clear miss by the rule. Jobs stay 182, 189, 198, 207.

Exact next step (a follow-up, not this run): once `tt-project/harness/bin/fasth3-score-bean up` exits 0, run
`tt-project/t1525/vb1525.sh` (it scores only the missing row and rebuilds TABLE.txt in both folders). Then the
term split of VBench background named in PROPOSAL.md, and the per-default job only if that split reads a real miss.

### 18:40 EST (run 5869): the done hand-off was refused; the task waits on the scoring route and finishes model-free

- The runtime's cell check refused a `done` hand-off while the cell `vbench-background` has one of nine rows
  missing (S, seed 45), even though that row cannot change the verdict. `cells_unrunnable` would be false (a run can
  produce the row), so the task hands off `waiting` instead, as the coordinator's update of 18:10 EST says.
- The detached retry job `vb1525` of run 5801 was stopped at 18:35 EST with `ttp detach --stop` (it called
  fasth3-score every 5 min while the route is off).
- Wait: `retry_when` is `tt-project/harness/bin/fasth3-score-bean up` (exit 75 while the route is off).
- `on_pass_cmd`: `tt-project/t1525/fin1525.sh`. Model-free, from the project root: (1) `vb1525.sh` scores the missing
  row through fasth3-score with no route option and rebuilds TABLE.txt in both folders; (2) `fin1525.py` checks the
  row is there and both VERDICT lines still read NOT DECIDED, patches the table head's sentence on the missing row
  and PROPOSAL.md (always from the copy `post-sc1/PROPOSAL.pre-s45.md` it makes on its first run), and writes the
  done hand-off to `$TTP_RESULT` from `final-result.json` (the refused done hand-off) with the row filled in and the
  term-split follow-up. Tested on a copy with a made-up row (0.8500 and 0.8900): the hand-off passes the runtime's
  `hook.handoff_problem` with the six cells, and `onpassdry.check` says ok.
- If a model run is woken instead (the script exited non-zero or timed out at 600 s): read the tail it was given.
  Exit 75: the route went off again; hand off `waiting` on the same check with the same `on_pass_cmd`. Exit 3:
  fin1525.py's line says which check failed (a verdict other than NOT DECIDED needs a new read of the table and a
  new message, by RULE-1509 as written). A timeout: run `tt-project/t1525/vb1525.sh` detached (it resumes), then
  `python3 tt-project/t1525/fin1525.py $TTP_RUN_DIR/result.json`, read the result and hand off.
