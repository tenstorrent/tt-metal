# Task 1318: two passes for portrait and square on three seeds (order o497, message id 3131)

Cells (8): ErosMax (file v1t) 768x1344 at 4, 5, 6, 8 s and 768x768 at 4, 8, 10, 15 s; one pass (6 forwards, Euler,
as served) against the card's two-pass recipe (8 small + 3 full, LCM, learned upscaler); seeds 42, 44, 43, the same
start noise per seed for both arms; start picture and prompt of the shapes runs (hedgehog case ex4).
The 768x768 8 s cell was added by the coordinator's update of 02:45 PST 12-05; the sound line (ii) c is read as in
/home/smarton/fasth3/private/two-pass-shapes/RULE-SHAPES-READING.txt (no run of 3 or more full-scale samples in a row
in one channel). RULE-SHAPES.txt is never rewritten.

Tree: ltx-rt landing f08d45a1ebf1 (python tree copy /home/smarton/fasth3/data/t1318/tree-f08d45a1ebf1, build of
worktree t1140-land). ltx-rt has three later commits (d38be857ad21, 988af3f8762d, 1f60777b73a1: the memory fix and
the chunk-join fix); they are not in these clips, as the spec names f08d45a1ebf1.
Seed 44 is rendered again: the seed-44 clips of tasks 1257 and 1286 are from tree 68ead95632ea and their lossless
frames are gone.

## Files
- prep1318.sh: made the data folder (ledger #7342 on blx04).
- run1318.sh: the job script (copy of t1302/run1302.sh; plan from @file; a warm-up kept by an earlier job is rendered
  again when a timed clip of its shape and arm is missing). Driver: t1253/drive_t1253.py, unchanged.
- plan-a.txt (portrait), plan-b.txt (square): per shape and arm one warm-up (seed 42, untimed), then 42, 44, 43.
- blx04-submit.sh, chain1318.sh: submit and chain (copy of t1302's chain; task cap 4 jobs; one WAIT20 note a job).
- Clips: /home/smarton/fasth3/data/t1318/out/v1t/<v1t-token>.yuv/.aud.npy/.json, renders.jsonl, progress.jsonl.

## Jobs (times PST, 12-05)
- chain a (ttp detach chain1318a, run 4803): job 716 submitted 02:58, behind ltx-host's job 715.
- chain b (ttp detach chain1318b, run 4803): job 717 submitted 02:59, behind 716.
- Chain state: a.state/a.log/a.results/a.ran/a.done (and b.*) in this folder; a.done holds the chain's exit (0 ok).

## Next steps
1. When a.done and b.done exist: read a.results and b.results; `ls /home/smarton/fasth3/data/t1318/out/v1t/*.json | wc -l`
   must be 64 (48 timed + 16 warm-ups); any *.error file is a failed clip.
2. Run post1318.sh (measure through harness/bin/fasth3-cpu): exports to
   /home/smarton/fasth3/private/two-pass-shapes/three-seeds/clips, rows, pairs, crops, page, TABLE-3SEEDS.txt.
3. Judge per RULE-SHAPES.txt per seed and in the mean; write the table, the page, the hand-off (result.json with
   cells and the chat message), `ttp obligation receipt o497`.
