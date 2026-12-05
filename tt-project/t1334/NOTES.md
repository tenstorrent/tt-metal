# Task 1334 notes (Mystic 0.25 two passes against TT Console's fur-window detail row)

State at 06:53 PST 2026-12-05 (run 4833):

- Rule files (written before any clip of this task existed; never rewrite, only dated additions):
  `/home/smarton/fasth3/private/blur-mystic/RULE-MYSTIC.txt` (whole frame, now the second view) and
  `RULE-MYSTIC-ADD-1.txt` (the pass verdict: fur window BOX=100,330,320,240, MARGIN 16, raw export,
  three-seed mean at frames 8 / 24 / 120 at or above 2.09 / 2.15 / 2.01; sharpen-only = miss; strands look;
  flicker; pose jump at frames 1-2; luma, head row, sound).
- Step 0 (kept frames): only seed 44 of blx04 job 615 under `/home/smarton/fasth3/data/t1302/out/v1tm025/`
  (two passes 8+3 and one pass 8 Euler); `/home/smarton/fasth3/data/t1312` does not exist.
- Device job: blx04 job 750 (submitted 06:26 PST, 600 s, preemptable), queued first behind another project's
  job 741 (its cap ends about 06:56 PST). Chain `chain1334a` (detached from run 4833: log
  `tt-project/state/runs/4833/chain1334a.log`, rc file `chain1334a.rc`; state `t1334/a.state`, log `t1334/a.log`).
  Plan `t1334/plan-a.txt`: C = start picture 8+3 (served), A = 8+4, F = first+last 4+3, dense one pass 8 Euler
  for seeds 42, 43 (seed 44's dense clip is job 615's). Exit 7 = stopped, the chain resubmits it.
- After the job the chain runs `post1334.sh a` (log `t1334/a.post.log`, steps in
  `/home/smarton/fasth3/private/blur-mystic/log/post.log`): exports (raw and sharpened), rows, sheets, pairs,
  `TABLE.txt`, then the mark `main.done` and one note with the fur-row arithmetic; then background stability
  (`bg/rows.jsonl`, `bg.done`) and VBench (`vb/*.log`, `vb.done`) beside each other, the table rewritten after each.
- Dry run (Console's clips, job 615's dense clip, task 1317's ErosMax clip): the table reproduces Console's fur
  row 2.39 / 2.45 / 2.31, so `FURTOOL:` does not apply. The 3 px pose measure counts a jump on 3 of 3 Console
  seeds (ordinary fast motion): report Console's and C's counts beside each arm's.

Next step (a wake that reads and judges):

1. `cat t1334/a.state; tail -5 t1334/a.log; tail -20 t1334/a.post.log`. Job failed: quote its last 20 log lines
   and first error line before naming a cause.
2. Read `/home/smarton/fasth3/private/blur-mystic/TABLE.txt` in parts (sections 1-12, then VERDICT ARITHMETIC).
3. Look at the sheets in `/home/smarton/fasth3/private/blur-mystic/sheets/`: `window-s<seed>.jpg` (fur window,
   2x, frames 8/24/120 beside Console), `crops-s<seed>.jpg`, `grid-s<seed>-f{8,24,120}.jpg`,
   `sharp-s<seed>-f{8,24}.jpg`, `first12-A-s<seed>.jpg`, `first12-F-s<seed>.jpg`. Say it is an AI look.
   Subject out of the window at a frame: shift by its offset, report both figures.
4. Checks: seed 44's new 8+3 clip against job 615 (crc32 30d86deb, latent_sha256 74775ce74284f396);
   `refine_video_sigmas` of the 8+4 arm; seconds from timed clips with the reconcile.
5. Verdict per arm by RULE-MYSTIC-ADD-1.txt (passes on raw / with the sharpen only = miss / not at all), second
   view by RULE-MYSTIC.txt. A miss: playable pairs in `pairs/`. A note to sulphur only for an arm passing a to f.
6. `ttp obligation receipt o496 "<evidence>"` once the table and message are checked; `result.json` with `message`
   (at most 25 lines, PST), `cells`, `no_push`.
