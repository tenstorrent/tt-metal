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

## State at 14:25 PST (run 4028)
- Cell 1344 (job 983, commit 131ab76fe28e): P4-672-S2-learned 8.43 s (fits; dddd 9.73 s; P4-896 9.59 s over). Hedgehog keeps
  (0.56x / 0.35x, clearly), alley keeps (0.85x / 0.77x), ex1 does NOT keep (1.74x / 1.45x; worst seed 1 at 3.34x). Not
  servable by the rule. `report-cell-1344.txt` queued for the user 14:21 PST (`report-cell-1344.posted`); its VBench count
  was 8 of 15 pairs then.
- Why ex1 misses: `series1105.py` (per frame pair) -> `series1105.jsonl`, `series1105-more.jsonl`: on seeds 1, 2, 3 the arm is
  still for 80-120 frames, then one fast camera move (up to 10 px a frame); dddd moves steadily. In `look-1344.txt`
  (`verdict: artifact: ...`) and `report-extra-1344.txt`.
- Cell 1024 (job 995, commit 1e65a37d3ef8): P4-640-S2-learned 7.51 s against 7.0 s: stop condition, no further seeds;
  `report-ref-1024.txt` queued 14:05 PST. `look-1024.txt` (one sheet), `notdone.txt` written.
- Task #1106 landed 13:57 PST: origin/ltx-rt = 2c54fa19e0ee180289df918657bcdc39161b0286; it changes
  `latent_upscaler_minimax_h3.py` after both render commits. Update 13:45 PST item 3: `landed1105.sh <tip>` (detached as
  `landed1105` in run 4028) renders the two reference arm clips of each size again (labels r1024, r1344; records in
  `data/t1105/out-landed/results.jsonl`; `landed1105.results` gets `<name> sound samples: same|differ` and `landed done`).
  The worktree `tt-project/worktrees/t1105` is at that tip. Jobs used: 983, 995 of 6; the landed chain takes up to 2 more.
- The table writer has `landed_lines()` (section ON THE LANDED COMMIT) and `landed_word(w)` (one sentence in each report);
  both say "not rendered again yet" until out-landed has the clip.
- The follow-on of cell 1344 (run 4019, `follow1105`) is still scoring VBench (17 of 30 clips at 14:20 PST, about 3 min a
  clip); it runs `table1105.py write` at its end. Do not stop, restart or edit it.

## Final state at 15:25 PST (run 4033): parked by the 15:17 PST update, handed off as a proposal
- Both detached jobs ended rc 0. `follow1105`: VBench on 30 clips ended 15:10 PST. `landed1105`: jobs 998 (r1024) and 000
  (r1344; the id the broker gave after 999) on ltx-rt tip 2c54fa19e0ee: all four reference arm clips byte-equal to the
  first renders, frames and sound. Jobs used: 983, 995, 998, 000 (4 of 6; no retry; all 600 s limit, preemptable).
- Update of 15:17 PST (park; relayed message id 2220: the complaint is a repainted background on start-frame clips, which
  shimmer_p90 does not see): no further device job, no new scoring, the table written once, a proposal hand-off, the
  bicubic hedgehog clip beside the learned one. Done with `bic1105.py` from clips on record (no render): task #1102's
  one-request bicubic clip at 1024x768 and task #1101's two-call bicubic clip at 1344x768, each beside this task's
  learned clip (`pairs/*.bicubic-left.learned-right.mp4`); section BICUBIC BESIDE LEARNED in the table and the page.
- Final table: `/home/smarton/fasth3/private/fine-noise/two-pass-seeds/TABLE.txt` (338 lines, written 15:22 PST), with
  RULE.txt, README.txt, index.html, pairs/ (46 files), clips/, for-the-page/. Reports `report-cell-1344.txt`,
  `report-cell-1024.txt` regenerated with it.
- 1344x768, P4-672-S2-learned: 8.43 s (fits 9.3 s); keeps the gain on hedgehog and alley, NOT on ex1 (5-seed mean
  1.74x / 1.45x of dddd; seeds 1, 2, 3, 4 over 1.10x); VBench 15 pairs not worse; the look: late fast camera move on ex1
  seeds 1, 2, 3 (artifact); alley ghost crop checked on all 5 seeds, none. Not servable by the rule.
- 1024x768, P4-640-S2-learned: 7.51 s against 7.0 s: stop condition; reference pairs only.
- The spec's first arm P4-736-S2-learned (736x416) still cannot be asked for as one request after task #1106's landing:
  the request has one scale for both latent sides (`_lowres_stage`), and 48x84 gives only 24x42, 32x56 or 40x70.
- Clean-up done: the scratch folder, `data/t1105/{jit,dit_cache,tmp}` removed; data folder 752 M (ledger #6858, ends
  12-15); the give folder stays for the user's look (ledger #6859).
- Open: the user's look at the pairs. Nothing changed in serving, in any default or on ltx-rt.
