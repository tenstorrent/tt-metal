# Task 1280 notes

Times are PST. Host clock and logs are UTC (PST = UTC - 8 h).

## What the task is now (re-ordered 16:30 PST 12-03, user message id 2955)

1. First the pair: the served two-pass start-picture recipe (8 small + 3 full, "8+3") with the LCM step (as
   served) against the Euler step, from the same noise, on ErosMax (v1t) and on Mystic 0.25 (v1tm025).
   Cells: hedgehog ex4 seed 44, ex4 seed 42, ex2 seed 44. 10 s (243 frames), 1344x768, 8 forwards.
   Rule: `RULE-8P3.txt` (sha256 2432f7da06e5409a0c15fc3a0217a4a1be26852b9cc993e5a3206a34e590aace), written
   16:37 PST before any 8+3 Euler clip existed. Never rewrite it.
2. Then VBench on the pair's clips as an added row (harness/bin/fasth3-score --list, detached).
3. Then arm S (4 small + 2 full Euler on ErosMax stream chains against one pass 4), by `RULE-EULER.txt`
   (sha256 28a431ee7e94a42facf95acae2bb340a7c622e0b038ae5848c13e4854cf7a323; its section 6 is replaced by
   RULE-8P3.txt), with what is left of the limits.

Limits: at most 5 blx04 jobs that ran to their end and 50 box-minutes: 2 for the pair, 3 for arm S (cut arm S's
second scene first). blx04 only, broker, --preemptable, 600 s, never 1200. No code change, nothing pushed, no
request to a serving box. Report no seconds for the pair (arm S keeps its seconds per clip).

## Files here

- `run1280.sh`, `drive_t1280.py`, `chain1280.sh`, `blx04-submit.sh`: copies of task 1271's (labels v1te and
  v1tm025, case ex2, cap 5 jobs, notes with LINE: and progress:). A chain whose name starts with `pair` sets
  T1280_PAIR=1: the submit then goes straight to the broker (no WAIT_CAP/TASK_CAP, no wait for task 1253), as the
  update allows for the pair only. Arm S chains must not be named `pair*`.
- `prep1280.sh`: made the ex2 frames and `cases1280.json` in `/home/smarton/fasth3/data/t1280`.
- `post8p3.sh`, `k8p3.py`: the pair's export, measures, crops, pairs, table and page.
- Data: `/home/smarton/fasth3/data/t1280` (ledger #7241, test, undo rm -rf). Results:
  `/home/smarton/fasth3/private/stream-split/euler/` and `web-8plus3/` under it (ledger #7242, kept).

## Windows (native 1344x768)

- ex4: head (240, 328, 224, 208); fur (256, 464, 176, 176) fixed; sign text (1150, 300, 192); leaves (0, 270, 192).
- ex2: head (648, 96, 192, 192); hair (656, 96, 176, 112), moved by the head's measured shift at that frame.
  Arm S clip 2 / last picture head (784, 88, 208, 208).

## Pair jobs (same plan, one LCM warm-up, then per cell LCM then Euler)

Plan: `ex4s-10-f8-2p-s44-w,ex4s-10-f8-2p-s44,ex4s-10-f8-2e-s44,ex4s-10-f8-2p-s42,ex4s-10-f8-2e-s42,ex2s-10-f8-2p-s44,ex2s-10-f8-2e-s44`
(arm 2p = two-pass keys with MINIMAX_H3_SAMPLER=lcm, arm 2e = the same keys with MINIMAX_H3_SAMPLER=euler).

- chain `pair-eros` (label v1te): blx04 job 542, submitted 16:41 PST, place 5 in line.
  Output `/home/smarton/fasth3/data/t1280/out/v1te`. Done file `t1280/pair-eros.done`.
- chain `pair-mystic` (label v1tm025): blx04 job 543, submitted 16:42 PST, place 6 in line.
  Output `/home/smarton/fasth3/data/t1280/out/v1tm025`. Done file `t1280/pair-mystic.done`.
  The driver adds H3_SOL_DENSE_JOB=1 to Mystic's 8-forward start-picture requests, as serving does.

No per-pass sampler switch exists in the tree (only MINIMAX_H3_SAMPLER, policy.py:311-322), so the optional mixed
clip (LCM small pass, Euler full pass) is not rendered: it would need a code change.

## Update 2 (16:50 PST 12-03): head and sound row

- Head: jobs 542 and 543 were already in the line on ltx-rt 51a4e808fa4c, so no resubmit. The tip 68ead95632ea is one
  commit on top (the learned upscaler pads frame counts that do not fill the mesh columns; a shape it cannot run
  renders one pass with a log line). The 10 s 1344x768 shape fills the columns, so by the code the pair's clips take
  the same path on both heads. Named in RULE-8P3.txt's addendum (16:53 PST, before any clip; first 4524 bytes still
  2432f7da..., whole file now 76313271ce6e835ed7563afc332647caac54caa74b1fe1655c5027c5d675567e), in the table and
  page header (k8p3.py HEADLINE) and to be named in each report.
- Sound row: k8p3.py now prints per clip and sampler the samples at full scale (|x| >= 0.999, as
  t1253/measure1253.py counts them) and the peak, and one line per cell saying whether Euler changes the count.

## Detached jobs of run 4655

- `pair-eros`, `pair-mystic`: the chains (rc files in state/runs/4655/).
- `post-eros`, `post-mystic`: `waitpost8p3.sh <chain> <label>` waits for the chain's `.done`, then runs
  `post8p3.sh <label> all` through fasth3-cpu. Logs `state/runs/4655/post-eros.log`, `post-mystic.log`; rows in
  `/home/smarton/fasth3/private/stream-split/euler/web-8plus3/rows/rows-<label>.txt`.

## Next step

When `state/runs/4655/post-eros.rc` exists: read `post-eros.log` and `web-8plus3/rows/rows-v1te.txt` (if the job
failed: last 20 lines of `/home/smarton/fasth3/data/t1280/out/v1te/run.log` and its first error line), look at
`web-8plus3/crops/eros-*-f6.png, -f12.png, -f24.png` and `-head.png`, write the look into
`web-8plus3/rows/look-eros.txt`, rerun `k8p3.py table` and `k8p3.py page`, then report ErosMax: `ttp notify` in
numbered parts under 2000 characters (verdict first, rows, crops folder, page, limits, head 51a4e808fa4c and the
one-line difference, the sound line), `ttp note "pair: ..."`, on a PASS the keys there and in one
`ttp note --to sulphur` (MINIMAX_H3_SAMPLER=euler per request, policy.py:311-322; the other five keys unchanged;
Mystic keeps H3_SOL_DENSE_JOB=1; program_cache_misses of the first Euler clip; text jobs not tested). No seconds.
Then the same for Mystic (`post-mystic.rc`, rows-v1tm025.txt, look-mystic.txt). Then VBench on
`web-8plus3/clips/*.mp4` (fasth3-score --list, detached; rows/vbench.txt), then arm S (chains not named `pair*`,
at most 3 jobs, cut ex2 first), and hand off waiting on arm S's first job with PAIR-V/K/H/X/B lines first.

Arm S plan sketch (tokens as task 1271's job 518 ran them; per seed LCM warm-up is not needed, one warm-up per arm):
`ex4fl-10-f4r2-2e-s44-w, ex4fl-10-f4-eu-s44-w`, then per seed `...-f4-eu-sN-c1, -c2, ...-f4r2-2e-sN-c1, -c2`
for N = 44, 42, 43, 45, 46 on ex4fl and 44, 42 on ex2fl. Seconds by rule #866 (each arm's first clip dropped).

## Old next step (before update 2)

When `t1280/pair-eros.done` exists: `bash t1280/post8p3.sh v1te all`, look at the crops, report ErosMax
(ttp notify in parts, `ttp note "pair: ..."`, on a pass one `ttp note --to sulphur`). The same for
`pair-mystic.done` / `v1tm025`. Then VBench, then arm S.
