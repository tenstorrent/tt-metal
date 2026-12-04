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

## Pair result (run 4667, reported 17:35 PST 12-03): MISS for ErosMax and for Mystic 0.25, no key

- Jobs: 542 (ErosMax) exit 0, 243.0 s, ended 17:27 PST, log `/var/log/tt-device-broker/2026-12-04_004120_542.log`;
  543 (Mystic) exit 0, 209.2 s, ended 17:30 PST, log `/var/log/tt-device-broker/2026-12-04_004214_543.log`.
  2 jobs, 452 s = 7.5 box-minutes. Both on ltx-rt 51a4e808fa4c.
- Head dip D px in frames 1-8, LCM | Euler: ErosMax ex4 s44 13 | 0, ex4 s42 0 | 18, ex2 s44 23 | 14;
  Mystic ex4 s44 14 | 0, ex4 s42 0 | 16, ex2 s44 24 | 8. Euler moves the dip to the other seed (and softens the fur
  there at frames 6-12); ex2 is a camera push-in under both samplers, not a dip. Texture and brightness rows, the
  look and the sound row: `web-8plus3/TABLE-8P3.txt`, `rows/look-eros.txt`, `rows/look-mystic.txt`, crops in
  `web-8plus3/crops/`, page `web-8plus3/index.html`.
- Reported: three `ttp notify` parts (texts in `/home/smarton/fasth3/data/t1280/tmp/msg/p1.txt, p2.txt, p3.txt`),
  a `pair:` note and a `progress:` note. No note to sulphur for the pair (a MISS sends no key); the pair's result
  goes into arm S's note as a finding if that note is sent.
- Order o487 (message id 2976, 17:32 PST) is about task 1284's chunk-join fix: nothing changes here.

## Detached jobs of run 4667

- `vb8p3`: `harness/bin/fasth3-score --list web-8plus3/rows/vb/vb-8p3.list` (12 pair clips, five dimensions, logs
  `web-8plus3/rows/vb/<clip>.log`, each ends with a `VB {json}` line). rc `state/runs/4667/vb8p3.rc`. A rerun of the
  same list resumes. When all 12 logs have their VB line: write `web-8plus3/rows/vbench.txt` (LCM | Euler per cell
  and model, a miss reported), then `fasth3-cpu python_env/bin/python -I tt-project/t1280/k8p3.py table` and `page`.
- `s-ex4`: chain `s-ex4` (label v1te, plan `plan-s-ex4.txt`, at most 2 jobs): blx04 job 553, submitted 17:46 PST,
  place 3 in line (behind 550 quad, 551 t1284, 552 sulphur). Done file `t1280/s-ex4.done`.
- `s-ex2`: `waitchain1280.sh s-ex4 s-ex2 v1te plan-s-ex2.txt 1`: starts chain `s-ex2` (at most 1 job) only when
  `s-ex4.done` holds 0; else it writes 20 into `s-ex2.done` and submits nothing. Done file `t1280/s-ex2.done`.

## Arm S jobs (RULE-EULER.txt (1): each arm a block behind a dropped clip of its own arm; tree 51a4e808fa4c)

- Job A (ex4): `ex4fl-10-f4-eu-s44-w`, then `ex4fl-10-f4-eu-sN-c1, -c2` for N = 44, 42, 43, 45, 46 (one pass 4 as
  served), then `ex4fl-10-f4r2-2e-s44-w` and `ex4fl-10-f4r2-2e-sN-c1, -c2` (4 small + 2 full, Euler): 22 clips.
- Job B (ex2): the same shape with `ex2fl` and N = 44, 42: 10 clips.
- Sized from records: job 518 (task 1271) took about 160 s to its first kept warm-up, then about 11 s a 4+2 clip;
  job A is estimated at about 420 s, job B at about 300 s (one-pass-4 clip time not measured here yet).
- Clips land in `/home/smarton/fasth3/data/t1280/out/v1te/v1te-<token>.yuv|.json|.aud.npy` beside the pair's.
- Jobs so far: 2 ended (7.5 box-minutes); cap 5 jobs and 50 box-minutes in all.

## Next step

When `t1280/s-ex4.done` exists: read `s-ex4.results` and the job's Runtime (`tt-device-mcp status -j <id>`; if it
failed: last 20 lines of the broker log and of `out/v1te/run.log` and the first error line). Then write arm S's
post scripts from task 1271's (`t1271/post1271.sh, k1271.py, measure1271.py, join1271.py, joinwin1271.py`):
export (x264 veryfast crf 17 from the lossless frames), E1-E12 of RULE-EULER.txt per clip, seconds per clip by its
section 5 (each arm's first request and warm-up left out; text encode paid or reused), the background-stability row
(`/home/smarton/fasth3/private/background-stability/TOOL`, row added to the sheet beside it), VBench on the exports
(`fasth3-score --list`, four dimensions: subject_consistency, background_consistency, imaging_quality,
motion_smoothness), TABLE-EULER.txt, the pairs (base left, arm right, about 1280 px wide) and index.html with each
difference video under its colour video, all in `/home/smarton/fasth3/private/stream-split/euler/`. Look at the head
strips and join strips before any figure is quoted as a pass (E12). Verdict per scene by section 4. Both scenes
pass: one `ttp note --to sulphur` with the keys, the rows and the limits as the proposed stream pick, the pair's
MISS in it as a finding, ending `[Authored by AI]`. Else no pick: the numbers come back as a proposal.
Also then: the VBench row of the pair (see `vb8p3` above). Hand-off lines: V, S, F, D, T, B, W, N, J, P, X.
