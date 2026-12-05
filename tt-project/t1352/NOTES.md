# Task 1352 notes (state at 09:33 PST 2026-12-05)

Goal: where the extra still-pixel flicker of Mystic 0.25 (v1tm025) start-picture two passes is made, and whether 4 small + 3 full
or a higher refine start sharpen the first second. Rule files: /home/smarton/fasth3/private/blur-mystic-1352/RULE-MYSTIC-ADD-3.txt
(written 08:46 PST before any clip; never rewritten, lines only added below with their time), RULE-MYSTIC-ADD-1.txt and
RULE-MYSTIC.txt in /home/smarton/fasth3/private/blur-mystic (pass line a-f, unchanged).

## What runs
- Chain `a` (detached from run 4879: `tt-project/state/runs/4879/chain1352.{log,rc}`; state `tt-project/t1352/a.state`), 2 jobs at most.
  - a.1 = blx04 job 994: submitted 09:01:30 PST, ended 09:24:42 PST with NO clip (exit 7, `stopped` = "signal: SIGTERM").
    Its log: weight load 238.2 s (job 750 of task 1334: 66.0 s; cold page cache: transformer 77 s, VAE decoder 94 s), then the
    first warm-up clip (896x512 one pass + 512p decode) was compiling kernels when the 600 s limit ended the job. No error line.
  - a.2 = blx04 job 006: submitted 09:26:05 PST, the chain's last job. The driver skips kept clips, so a later chain resumes.
- If a.2 ends with plan clips missing (`out/v1tm025/stopped` instead of `done`): start the same driver as chain `b`
  (`ttp detach chain1352b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1352/chain1352.sh b v1tm025 "$(cat PLAN.txt)" "$(cat OPT.txt)" 2`).
  It is a resume of the one planned job's clips (same model, same plan), not a further arm; say so in the hand-off.
- After each job the chain runs `fasth3-cpu bash post1352.sh v1tm025` (log `a.post.log`, `$R/log/post.log`): stage `first` (S, U, C, D
  clips, flicker rows, common still set, swim), `arms` (exports, fur rows, whole-frame rows, first.py, rows.jsonl, sound, as-served
  rows), then, only when `out/v1tm025/done` exists (or FORCE=1): sheets, pairs, bg, VBench, and `table1352.py` -> `$R/TABLE.txt`.
  R = /home/smarton/fasth3/private/blur-mystic-1352.
- 09:26 PST: the `first` stage on the control clips C and D ran clean; their flicker reads as task 1334's table has it
  (C 2.26 / 3.07 / 3.21, D 1.04 / 2.39 / 2.28 for seeds 44 / 42 / 43); through 512p it barely moves (C s44 2.25, D s44 1.03).

## Next steps (a wake that reads results)
1. `cat tt-project/t1352/a.state; tail -5 tt-project/state/runs/4879/chain1352.log; ls /home/smarton/fasth3/data/t1352/out/v1tm025`
   (clips: `<name>.yuv/.json`; `done` or `stopped`). Job state is not readable with `ttp devq` here.
2. If plan clips are missing and the chain has ended: chain `b` as above, hand off waiting on its rc.
3. When `done` exists and `$R/all.done` (or `main.done`) exists: read `$R/TABLE.txt` section 0 -> `ttp note "FIRST: ..."` (table and
   where the flicker is made); look at `$R/sheets/crops-s*.jpg` and `first12-*-s*.jpg` (AI looks) for lines c and e; verdict per arm.
   If the post step stopped before sheets (job ended `stopped` with all plan clips of some arms kept): `FORCE=1 fasth3-cpu bash post1352.sh v1tm025 all`
   detached.
4. An arm that passes a-f on raw, is at or under 14.10 s and needs request keys only: `ttp note --to sulphur` (keys, rows; ends
   "[Authored by AI]"); read how serving sends request keys in /home/smarton/sulphur (read only) first. No wait for the user's word (order o497).
5. `ttp obligation receipt o496 "<TABLE.txt path, commit>"` once the rows table is checked; result.json with `message` (the chat answer),
   `cells` small-decode, a-4p3, b-refine04, c-refine05, `no_push`, `conclusion`.

## Changes outside the plan
- blx04-submit.sh: the device-tag line removed (commit bde2422d6203; missing-entry note 08:56 PST), as settled for tasks 1203 and 1342.
- Order o497 (08:34 PST) changes no step; a passing arm goes to sulphur without the user's yes.
- Update 08:33 PST: as-served rows (task 1345's export, raw and as8) under each raw row: in post1352.sh `arms`.
- Ledger: #7406 data folder /home/smarton/fasth3/data/t1352, #7407 results folder, both end 2026-12-12.

## 09:42 PST: the resume runs by itself (follow1352.sh)

- `follow1352.sh` runs detached from run 4879 (log and rc: `tt-project/state/runs/4879/follow1352.log`, `.rc`). It waits
  for chain `a` (job 006 is its last) and its post steps. If plan clips are then missing, the last job ended by the clock
  (exit 7) or a preempt and at least one clip was kept, it runs chain `b`: ONE more 600 s job (the task's third and
  last, `T1352_CAP=3`), same plan, kept clips skipped. No new arm. Otherwise it does nothing and says why in its log.
- The wake's probe: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/4879/follow1352.rc`.
- At the wake: read `follow1352.log`, `a.state`, `b.state`, the job folder's `done` / `stopped`, then
  `/home/smarton/fasth3/private/blur-mystic-1352/TABLE.txt`. If `done` is missing but the arms' clips exist:
  `FORCE=1 tt-project/harness/bin/fasth3-cpu bash tt-project/t1352/post1352.sh v1tm025 all` detached. Do NOT start a
  fourth job: what is missing after three goes into the hand-off as not run.

## 11:20 PST: ended (run 4900)

- Jobs: 994 failed (exit 7 at the 600 s limit, no clip: cold weight load and kernel compiles); 006 completed (exit 0, 09:26 to
  10:19 PST), 15 clips kept. Chain `b` did not run (two blx04 jobs in all). Post steps ended 11:04 PST. Nothing of this task runs.
- TABLE.txt rebuilt 11:11 PST (290 lines, sha256 252d802188524058) after two fixes in table1352.py (commit 243c5d242cc7):
  an arm with only its block's first clip has no steady mean (d-euler-small); the U decode ran inside the pipeline call on the
  refine 0.4 clips, so it is taken off their seconds (rule ADD-3: outside the timed parts; both figures printed).
- Flicker source (section 0, through 512p, three-seed mean): S 2.78, U 2.75, C 2.84, D 1.90; E 0.95; small pass 94%, upscaler
  -4%, refine +10%. Same stage on each seed and on the one-still-set view. Made in the small pass. FIRST note sent 11:11 PST.
- Arms: none passes lines a to f. a-4p3 fur 1.25/1.29/1.74, flicker 2.10, 11.20 s, luma -5.0 at frame 120, head duck on seed 42.
  b-refine04 fur 0.99/1.33/1.94, flicker 2.87, 14.10 s. c-refine05 fur 1.04/1.11/1.69, flicker 2.67, 14.40 s, no head duck.
  d-euler-small seed 44 only (not judged): flicker 2.04, sign text 1.51, luma -13.5 at frame 120 against C.
- AI looks: crops-s{44,42,43}.jpg (no arm shows single strands at frames 8 and 24; Console does), first12-c-r0.5-s44.jpg,
  first12-a-4+3-s42.jpg.
- Not rendered: d-euler-small seeds 42 and 43, d-refine025, e-euler-both. No note to sulphur (no arm passes).
- Model cards: only task 1094's read of the card's workflow file is on record, no URL: written as an assumption.
- Order o497 (11:11 PST update) changed no step.
