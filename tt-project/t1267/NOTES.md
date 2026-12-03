# t1267 notes (state at 14:35 PST 12-03, written in run 4613)

Read this first. Output /home/smarton/fasth3/private/lx-fl-cpu (RULE.txt sha256 1910cbd1..., never rewrite; later text
only appended under a dated line). Data /home/smarton/fasth3/data/t1267. Budget is short: read little.

Done: rule (commit 35ab030c43c4), hf-cadence (commit 381f66f73d4a; rows in table-notes.txt).

Running:
- CPU chain `chain1267` (detached; the harness resumed it at 13:20 PST after the 13:16 PST reboot; log and rc are
  tt-project/state/runs/4607/chain1267.log and .rc). Steps: cpu448 (4 forwards of about 20 min; forward 2 ended 14:20 PST)
  -> read A (only if the 448x256 twin is on disk then) -> cpu1344 (about 72 min a forward, each saved and replayed after
  a reboot; 8 h cap) -> read all (post1267.sh all: both parts, VBench's three fast dimensions, TABLE.txt). End about
  20:30-21:00 PST. Exit 0 ok, 3 cap, 4 memory floor, 6 failed twice, 75 no room. An arm is complete when its
  record.json exists.
- Twin chain `twin1267` (detached 13:58 PST; rc tt-project/state/runs/4613/twin1267.rc; log t1267/twin1267.log; results
  t1267/twin1267.results, last line "chain done fail=<n> jobs=<n>"). blx04 job 519 submitted 14:00:56 PST: both sizes in
  one 600 s preemptable job on ltx-rt tip 51a4e808fa4c; if it keeps only part, the chain itself submits the second and
  last allowed job. At most 2 jobs and 20 box-minutes. Clips: data/t1267/out/lx/lx-ex4s-w448x256-n124-f4-e-s44.{yuv,json}
  and lx-ex4s-w1344x768-n39-f4-e-s44.{yuv,json}. The record's noise.result must be "equal" or "replaced by the
  reference's", else the pair is VOID. Its timing fields are never reported (optimization pause).

Noise files are positional, do not rename: noise-condition.pt = draw 1 (keyframe 1), noise-video.pt = draw 2
(keyframe 2), noise-audio.pt = draw 3 (video latents), noise-draw4.pt = draw 4 (audio rows).

Read: post1267.sh <A|B|all> (post1267.py). Self-tested 14:25 PST on a synthetic pair; the PNG to YUV step has no luma
bias (0.001 level). Writes pairs/<X>/part.txt, numbers.json, pictures, vb-*.log, and TABLE.txt (parts, VBench lines,
table-notes.txt). Logs: data/t1267/post-A.log and post-all.log. By hand: `nice -n 19 tt-project/t1267/post1267.sh all`
(fasth3-cpu's per-task lock is held while an arm runs).

Left for the final wake: twin records (warnings empty, noise line), the VERDICT lines of both parts, VBench lines,
TABLE.txt; a look at stills and crops; CONCLUSION.txt; commit t1267 files (tp-commit: the chains' logs changed);
`ttp obligation receipt o413`; hand-off with the V/B/S/E/C/J/P/X lines, cells rule, hf-cadence, cpu448, twin448,
cpu1344, twin1344, read, table, and no_push. If a twin job failed: its last 20 log lines and first error line before a
cause. CPU hours for the J line: the forwards' seconds in cpu448/progress.jsonl and cpu1344/progress.jsonl (cost only).
