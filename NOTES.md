# Task 1429 notes (fast HyperFlow for streaming)

State at 05:15 PST 2026-12-07 (run 5184; nothing measured yet, `out/` empty). No code change on the task branch yet; drivers live in the project
root, `tt-project/t1429/` (commits 9f8df6a7b0ac and f371863e0d34 on fasth3-opt).

## Done
- RULE: `/home/smarton/fasth3/private/fast-hyperflow/RULE.txt` (sha256 80d01834ed11...; never edit).
- S rows, timing reconcile, model-card table, arm D (none found safe), estimates:
  `/home/smarton/fasth3/private/fast-hyperflow/ROWS-S.txt`; note `ROWS fast-hyperflow S` sent 04:17 PST.
  Served HyperFlow 10 s 1344x768: 20.3-21.2 s warm (8 x 2.29 s forwards + 0.82 s decode device), gap 12.3-13.2 s.
- Data folder `/home/smarton/fasth3/data/t1429` (blx04 machine change 7784).

## In flight (blx04 broker, each chain = one 600 s preemptable job, one model load)
- chain hffe1 -> job 517 (4th in line at 05:15 PST, behind 511 running, 514, 515, 516): stream clip (first+last
  frame), seed 44: S, C31, C32, C42, C62.
- chain hffe5 -> job 526 (6th): stream clip, seed 44: S, B4, B5, B6, A1, A2, A3 (B runs before Sol here; the
  04:58 PST update wants Sol before fewer forwards: not resubmitted, to keep the place in line).
- chain hffm1 -> job 528 (7th): motion scene (case `mo`, text alone), seed 44: S, C31, C32, C41, C42, C62.
- 04:58 PST update (`qwait-1429-own`): post `ROWS fast-hyperflow arms (1/n)` as soon as one arm is measured and
  looked at; if a job ends with no clip (exit 7 near 570 s), split the next into a build-only job (fills caches for
  the small shape and the upscaler) and a clips job, with a one-line note; all jobs on blx04, 600 s, no exabox.
- Load evidence 05:10 PST: job 508 loaded in about 140 s, first 10 s clip 60.6 s cold; job 505 loaded in 226 s.
- detached `post1` (`tt-project/t1429/after1429.sh hffe1 hffe5 hffm1`): when a chain ends it runs
  `post1429.sh` (CPU) and writes `/home/smarton/fasth3/data/t1429/post/done-<chain>`.
- Chain logs: `tt-project/t1429/<chain>.log`; job logs `/var/log/tt-device-broker/*_<job>.log` (cap every read).

## Next step at the wake
1. `tail -c 1500 /home/smarton/fasth3/data/t1429/post/TABLE.txt` and the per-clip records
   `/home/smarton/fasth3/data/t1429/out/<label>/<name>.json` (device seconds, noise sha, warnings).
2. Look at crop sheets `/home/smarton/fasth3/data/t1429/post/crops/<label>-<mode>-s44-<window>.jpg` (S row on top)
   and diff videos `post/clips/<name>-diff.mp4`; a number is posted only when the crops show the same thing.
3. Post `ROWS fast-hyperflow <arm set>` (at most 3 parts, each under 1,100 characters; long table to
   `/home/smarton/fasth3/private/fast-hyperflow/`): device seconds warm, RULE lines 1-5, pulse amp beside S
   (served +0.103), TT Console row 2.39/2.45/2.31 ('rewards grain'), switches-off row (t1419 `hfo` clips),
   Parshwa-branch row when t1419's `pshah-hf-*` clips exist, gap to 8.0 s, reconcile.
4. Next waves (at most 3 jobs in the line, 14 jobs for the task; 3 used):
   - `hffa1`: start-picture clip seed 44: S + the C arms that held (plan tokens `ex4s-n243-<arm>-a-s44`).
   - `hffe6`: stream clip seed 44: S, E31, E32, E42 (+ C41 if C31 fails and C42 holds).
   - seeds 42 and 43 (`ex4s-n243-<arm>-e-s42`, `-s43`) for the 2-3 arms that hold; noise sha per clip is in
     its record.
   - VBench through `tt-project/harness/bin/fasth3-score --list` for arms that hold lines 1-5 on seed 44.
   Launch: `ttp detach <chain> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1429/chain1429.sh
   <chain> <label> <plan> <optional plan|->`, then `ttp detach post2 ... after1429.sh <chains>`.
5. If the best arm needs tree code (a HyperFlow cell for sub-grid nodes or small-first): one small commit per
   cell with a CPU test, device test on the exact head, `ttp checks --target origin/ltx-rt`, review, `ttp push`.
   Else `no_push` (drivers and notes only) and hand the request keys to sulphur as a candidate
   (motion scene beside the hedgehog scene required).
6. `ttp obligation progress o569 ...` every 2 h; `ttp obligation receipt o569 ...` when the ranking is posted.
