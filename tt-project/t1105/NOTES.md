# t1105 notes (a worker's own resume file; times PST, 2026-12-01)

Task #1105: short two-pass (4 first-pass forwards, learned latent upscale on the device, 2 second-pass forwards) as ONE
request, beside dddd, 5 seeds a scene; cell 1344x768 first, then 1024x768. `no_push`: a measure and a look.
Serves o379: `ttp obligation progress o379 "<evidence>"` at least every 2 h (last: 12:21 PST; cpu1105.sh records one when
a reference report is posted), `ttp obligation receipt o379 "<evidence>"` at the end.

## Where things are
- Rule (never rewritten, only dated additions): `/home/smarton/fasth3/private/fine-noise/two-pass-seeds/RULE.txt`
  (11:46 PST; remark 11:58; ADDITION 12:10 with the two-arm choice and cell 1024's reading).
- Render tree: my detached worktree `tt-project/worktrees/t1105` at 131ab76fe28ea8fa19f000f41df68ad349704898 (task
  #1104's head; its `parity951:` line says PASS). Before each submit: #1104's notes for a `head1104:` line
  (`tt-project/state/runs/4012/progress.md`, read only), `git log -1 --format=%h origin/ltx-rt`,
  `ttp occupancy blx04 --step test`, `ttp machines change list blx04`.
- Scripts here: `drive_t1105.py` (job driver), `run1105.sh <commit> <label> [check]`, `blx04-submit.sh`,
  `chain1105.sh <commit> <label> [tag]` (one job a launch + one retry for a preempt or kill; then `cpu1105.sh`),
  `m1105.py ref|rest` (measures), `cpu1105.sh` (ref check -> `ttp notify` of `report-ref-<W>.txt` once -> rest).
- Data: `/home/smarton/fasth3/data/t1105/` : `out/` (job: results.jsonl, renders.jsonl, setup.jsonl, raw .yuv until
  exported, `choice-1344.json`), `exports/` (mp4, wav/, index.jsonl), `measures/` (measures.jsonl = shimmer, first.jsonl,
  sound.jsonl, bg/, ref-<W>.json, ref-<W>.done, rest.done, failed.jsonl), `tmp/` (scratch: remove at hand-off).
- Give folder: `/home/smarton/fasth3/private/fine-noise/two-pass-seeds/` : `pairs/` (dddd left, arm right; full size and
  `.1280.mp4`), `clips/`, `for-the-page/<scene>-s<seed>-<W>/` (stills: `.whole.jpg`, `.whole-f120-f242.jpg`,
  `.window.jpg`, `.ghost.jpg` for the alley, `.full-f80-f160.jpg`). TABLE.txt, index.html, README.txt: written by
  `table1105.py write` (tested on made-up data 12:45 PST; the follow-on writes a first one without the look).
- Table writer: `python_env/bin/python table1105.py vblist <W>` -> `measures/vb-<W>.list` (chosen arm and dddd, same
  scenes and seeds); `table1105.py write` -> TABLE.txt, index.html, README.txt in the give folder and
  `report-cell-<W>.txt` here. It reads three hand-written files beside itself: `look-<W>.txt` (first line
  `verdict: no artifact` or `verdict: artifact: <what>`, then what was looked at; without it the table says 'the look:
  not done'), `notdone.txt` (the NOT DONE list), `report-extra-<W>.txt` (optional lines added to the cell report).
- Ledger: blx04 entries #6858 (data folder) and #6859 (give folder).

## Arms (the 11:55 PST coordinator update; where it differs from the spec it wins)
- 1344x768: P4-672-S2-learned (scale 1/2, kind `arm`) and P4-896-S2-learned (scale 2/3, kind `up`) beside dddd (`d4`) on
  hedgehog seed 42 and alley seed 6; the 5 seeds go to ONE arm (fits 9.3 s, not over dddd on both numbers in both scenes;
  lower hedgehog whole-frame number; the faster on a tie). `m1105.py ref` writes `out/choice-1344.json`; the driver of the
  NEXT job reads it. Inside job 1 the gate is by time alone (one arm fits -> its further seeds; both fit -> only dddd's).
- 26x46 (736x416) and 30x40 (640x480) are refused by the device upscaler (heights not a multiple of 4): never rendered,
  never with the host upscaler; task #1101's numbers stand beside, named two calls / host upscaler / one seed.
- 1024x768: if the row-fix task's notes have `rows-parity:` pass with a head sha -> P4-640-S2-learned from that head in
  my own worktree (needs: a new label in run1105.sh/drive_t1105.py/m1105.py, kind for scale 5/8), full cell. Else the
  reference pair only: label `c1024` (P4-512-S2-learned, scale 1/2, beside dddd), the table says the 640x480 arm waits.
- Job limit: 6 preemptable 600 s jobs + 1 retry in all, never 1200 s, one of mine in the queue at a time.
  `chain1105.sh` has MAXJOBS=7 since 12:30 PST (6 and one retry).

## Jobs
| job | chain | label | commit | state |
|---|---|---|---|---|
| 969 | chain1105-c1344-a (detached from run 4010) | c1344 | 131ab76fe28e | submitted 12:06 PST; expired in the queue with the host reboot (about 12:27 PST), never started: no try |
| 983 | chain1105-c1344-a (detached from run 4019; rc file `tt-project/state/runs/4019/chain1105-c1344-a.rc`) | c1344 | 131ab76fe28e | submitted 12:31 PST behind quad job 982 (25 min limit) |

Follow-on (detached from run 4019 at 12:49 PST, pid 1092358; `follow1105.sh 131ab76f...`; log
`tt-project/state/runs/4019/follow1105.log`, rc file `.../runs/4019/follow1105.rc`, its own lines in
`follow1105.results`, VBench and table output in `follow1105.vb.log`): waits for chain a's reference check; needs
`report-ref-1344.posted` and a non-null arm in `out/choice-1344.json` (else it stops: the worker judges, exit 0 when the
choice names no arm = the stop condition); then runs `chain1105.sh ... c1344 b` and `c` (one job each) while the chosen
arm or dddd has fewer than 15 `.ok` markers in `out/`; then `table1105.py vblist 1344`, `fasth3-score --list`, and
`table1105.py write` (no look yet). Exit codes: 31-34 no reference check / not posted / no choice, 35 device fault,
36 a chain not clean, 37 chain a's CPU step over 2 h, 38 no VBench list, 39 cell short of 15 + 15 clips, 40 VBench or
table failed. It does NOT start cell 1024 and does NOT post the cell report.

Facts since the reboot: task #1104 landed on ltx-rt at 12:13 PST as 131ab76fe28ea8fa19f000f41df68ad349704898, the commit
my worktree renders from: no re-render, the table names it as the landed sha. Its later head 3158c263a249 (`head1104:`
12:21 PST) is not landed and has no device run: not used. The row-fix task is #1106 (its notes carry `rows-parity:`).
`m1105.py` and `cpu1105.sh` passed a dry run on made-up clips (12:37 PST); `git fetch` over ssh fails since the reboot
(agent), the local origin/ltx-rt is 131ab76fe28e.

## Next steps (in order)
1. When the follow-on ends (`ttp detach --check tt-project/state/runs/4019/follow1105.rc`): read `follow1105.results`,
   `chain1105-c1344-*.results`, `.cpu.log`, `.done`, `measures/ref-1344.json`, `report-ref-1344.txt` (+ `.posted`; not
   posted = a reference clip is missing: judge, post by hand with `ttp notify`), `out/setup.jsonl` (gate and end rows),
   `measures/failed.jsonl`. Stop condition met (no arm chosen): no further seeds, table + proposal with the numbers.
2. If seeds are missing and jobs are left (7 in all: `ls chain1105-*.ran`), one more chain launch with the next tag.
   If VBench did not run or is short: `table1105.py vblist 1344`, then detached `fasth3-score --list measures/vb-1344.list`.
3. The look (AI, on the stills in `for-the-page/`): alley ghost frames 120-200, swim, softness, seams; write
   `look-1344.txt` (first line `verdict: ...`; name the files looked at; stills, not the playing clip).
4. `notdone.txt`, `table1105.py write`, read TABLE.txt whole, `ttp notify` with `report-cell-1344.txt`,
   `ttp obligation progress o379`.
5. Cell 1024, only after 4: task #1106's notes for a `rows-parity:` pass line with a head (then P4-640-S2-learned from
   that head in a worktree of my own: new label/kind in run1105.sh, drive_t1105.py, m1105.py); else the reference pair
   only: `ttp detach chain1105-c1024-a --idle-ok "waits on the blx04 broker" -- bash chain1105.sh
   131ab76fe28ea8fa19f000f41df68ad349704898 c1024 a` after the pre-submit reads (origin/ltx-rt, #1104's state, ledger);
   its ref report is posted by `cpu1105.sh`; then `look-1024.txt`, `table1105.py write`, `ttp notify` report-cell-1024.
6. Hand-off: delete `data/t1105/jit`, `dit_cache`, raw frames, `tmp/`; tp-commit chain records, reports, look files;
   `tp-commit --check`; `ttp obligation receipt o379`; result.json with `message` (the deliverable), `no_push`.
