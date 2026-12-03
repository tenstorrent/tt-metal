# Task 1183: ErosMax full (v1n) at 20 and 30 steps on the hedgehog start frame

Order o426 (message id 2385). No push: renders, a rule, a page and notes only.

## State at the hand-off of run 4317 (17:50 PST 2026-12-02)

- Rule written first, before any job or clip: `/home/smarton/fasth3/private/erosmax-full-ref/steps-20-30/RULE.txt`
  (sha256 in `RULE.sha256` beside it). Never rewrite it.
- One device job holds both arms in one model load: **blx04 job 307**, submitted 17:25 PST, 600 s, preemptable,
  spec `spec-s2030.txt` (`run1183.sh 4e1ea29b1714... v1n.d 570 ex4s-10-f19-d-s44,ex4s-10-f29-d-s44`).
  Its broker log: `/var/log/tt-device-broker/2026-12-03_012515_307.log` (job ids repeat across dates: use this path).
  At 17:43 PST it was 5th in line behind FastH3 jobs 301, 302, 304, 305 (300 running).
- Follower chain `chain1183.sh`, detached as `chain1183` from run 4317 (pid 991717; log and rc in
  `tt-project/state/runs/4317/chain1183.{log,rc}`). It adopted job 307 through `s2030.state`. It writes
  `s2030.results` (one line per event), `s2030.ran` (job ids), `s2030.post.log` (post stages), `s2030.done` (its exit
  code; 0 = both arms kept and post stages ran). A job that kept part of its plan (exit 7) or was preempted is
  followed by one more, at most 3 jobs in all. Any other end stops it for the worker.
- After each job the chain runs `post1183.py refs export` (x264 veryfast crf 17, no sharpen, from the lossless
  frames; one `ttp notify` at low, one `ttp note` and one progress report per new clip), and at the end
  `proof measure diff crops tcrops table page`.
- `post1183.py` is tested on task 1143's two clips (C50 = ErosMax full 50 steps, job 159; E = base H3 full, job 231):
  every stage but `export` ran; `proof` was dry-run on C50's record. The outputs now under `steps-20-30/` hold only
  C50 and E; they are rebuilt when the arms exist.
- Reference numbers (sharpness as a share of the start picture's, C50 | E): whole frame f0 0.86 | 1.16,
  f8 0.83 | 1.26, f16 0.82 | 1.24, f24 0.79 | 1.22; W1 sign text f8 1.20 | 1.45, f24 1.17 | 1.47. The rule's line a
  asks an arm for E's value minus 0.15 at frames 0, 8, 16, 24, whole frame and inside W1.
- Ledger: #7041 (data folder `/home/smarton/fasth3/data/t1183`, ends 2026-12-04), #7042 (result folder, kept).
- No weight-cache leaf built. No crop viewed yet.

## Next steps for the wake (it reads and judges: standard tier)

1. `cat tt-project/t1183/s2030.results tt-project/t1183/s2030.done; tail -30 tt-project/t1183/s2030.post.log`.
   A failed job: quote the last 20 lines of its broker log and its first error line before naming a cause. The cap
   is 3 jobs and 30 box-minutes in all (`s2030.ran` counts them).
2. `steps-20-30/proof.json`: every check of S20 and S30 must pass (`all: true`). If one fails, say which and fix the
   job, not the rule.
3. If the post stages did not all run: from `/home/smarton/fasth3/data/t1183/tmp`,
   `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1183/post1183.py <stage>...`.
4. Read the sheets in `steps-20-30/read/` (W1, W2 at frames 8 and 24; T1, T2 at 24 and 120) and the rule crops in
   `crops/`. Write `steps-20-30/BYEYE.txt`: one line per arm on what the stills and crops show, saying an AI read
   them and no person watched the motion.
5. Write `steps-20-30/CONCLUSION.txt` by RULE.txt (PASS, SOFT or NOT DECIDED per arm, the named-apart items, the
   card's settings beside ours from `tt-project/t1166/SOURCES-card.md`, what was not checked: one seed, one scene,
   no VBench, no sound check). If neither arm passes: no recipe named anywhere makes ErosMax full a sharp baseline;
   no further arm.
6. `post1183.py table page` again (the page embeds BYEYE.txt and CONCLUSION.txt).
7. `ttp note`, `ttp obligation receipt o426 "<evidence>"` once checked, `result.json` with status done, `no_push`,
   cells rule-first, v1n-20, v1n-30, conclusion, the job ids with device seconds from the records.
