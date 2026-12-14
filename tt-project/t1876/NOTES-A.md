# Task 1876, authors' side (CPU, yyz2-d26u08) — notes of subagent A

State at 03:04 PST 12-14 (first version; updated below at each milestone).

## What runs on yyz2-d26u08 (folder /home/smarton/fasth3-t1876, ledger #10314)
All started with `ttp detach --remote yyz2-d26u08 --dir /home/smarton/fasth3-t1876/detach <name>`; logs and .rc in
`/home/smarton/fasth3-t1876/detach/<name>.log|.rc`. Check form (run 7313 launched them):
`ttp detach --check --host yyz2-d26u08 --mirror /home/smarton/fasth3/tt-metal/tt-project/state/runs/7313 /home/smarton/fasth3-t1876/detach/<name>`

| name | what | driver pid | started PST |
| --- | --- | --- | --- |
| fetch1876 | base transformer, 16 files 62 GB, curl from public MiniMaxAI/MiniMax-H3 (no token), 2 at once, 50 MB/s each, sha256 vs blx04 list | 3639364 | 02:53 |
| fetchlx1876 | adapter v1.3 from public lightx2v/Minimax-h3-Turbo (no token) after fetch1876 ends, sha256 97b77570... | 3709301 | 02:56 |
| prep1876 | sha256 of small parts (21 files) and inputs (7 files vs task 1825's MANIFEST), modular_model_index.json of 1825, venv import | 3852860 | 03:02 |
| blk-fp32 | `bin/run1876.sh fp32`: forward 1, all fp32, CPUs 0-7,32-39, 16 threads, nice 19 | 3856848 | 03:02 (waits for weights) |
| blk-bf16 | `bin/run1876.sh bf16`: forward 1, bf16 split, CPUs 40-55, 16 threads, nice 19 | 3859351 | 03:02 (waits for weights) |

Progress: one line per block `blk1876: block NN (k/50) done at Ns of forward 1` in `detach/blk-<arm>.log` (and
`out-<arm>/run.log`, `out-<arm>/progress.jsonl`). Markers: `out-<arm>/blocks-f1/B0-DONE`, `out-<arm>/DONE-f1`.

## Files written (blx04, tt-project/t1876/)
- mkblk1876.py -> blk1876.py (= t1740/fold/ref1770.py + --dtype, --blocks-dir, --ref-forward, recorders, stop after forward 1)
- run1876.sh, prep1876.sh, fetch1876.sh, fetchlx1876.sh, SHA256SUMS.tf1876
- sub1876.py, cmpsub1876.py (row-subset writer and subset compare)

## Facts
- venv: local copy of 1841's venv (`cp -a`), torch 2.14.0+cpu, diffusers 0.40.0, peft 0.20.0 -> the PEFT adapter
  (unmerged, ref1770.py's own route) is used, no hand-written adapter.
- The transformer class is diffusers' MiniMaxH3Transformer3DModel: packed sequence, 50 blocks, each block's output is
  one packed [1, 34892, C] tensor (rows in the authors' packed order; inputs.pt holds text/video/audio_indices).
- bf16 run: loaded fp32, then transformer_blocks, context_embedder, token_refiner, norm_out cast to bf16 before the
  adapter is added (PEFT then makes A/B in bf16); proj_in, proj_out, audio_proj_in/out, time_embedder stay fp32.
- fp32-arm forward 1 of task 1825's inputs: blx04 keeps none under t1740/lx107; used
  /home/smarton/fasth3/data/t1740/swap/ref/forward00.pt (task 1740's fp32 r3 run: same prompt sha f5588a0c, same three
  noise sha256, same adapter, shift 6.0, 24 threads) as in/ref1825/fp32/forward00.pt.
- Inputs staged from /home/smarton/fasth3/data/fold-check/stage/in (task 1825's stage; MANIFEST.sha256 checked on the box).

## 03:09 PST
- prep1876 ended 0 at 03:03 PST: 21 small model parts and 7 inputs equal the sha256 lists; venv copy imports
  (torch 2.14.0+cpu, diffusers 0.40.0, peft 0.20.0).
- fetch1876: all 14 shards + config + index fetched and sha256 ok by 03:06 PST (13 min for 62 GB, 2 x 50 MB/s);
  a last full sha256 pass runs, then fetchlx1876 fetches the adapter, then both runs start by themselves.
- Copy lane blx04 -> d26u08 (ttp copy rsync), as seen: 44 MB of inputs in 171 s, forward00.pt 25.6 MB in 155 s and
  another in 64 s: 0.17-0.4 MB/s with the waits for the lane's turn.
- in/ref1825/fold/forward00.pt (fold arm, fold-check/read/out-rest) and in/ref1825/fp32/forward00.pt (t1740/swap/ref)
  are on the box, each with its record.json.
- Tools tested on the box with a made-up dump in both formats (bin/selftest1876.py): sub1876.py (resumable) and
  cmpsub1876.py (3 arms, 2 arms, fed arm) run and print sane tables.

## 03:13 PST
- fetch1876 ended 0 at 03:11:02 PST (all 16 files sha256 ok twice: per file and in a last full pass of 5 min).
- Adapter: fetched on the box from the public repo lightx2v/Minimax-h3-Turbo (no token); sha256 97b77570... ok at
  03:12:11 PST (fetchlx1876 rc 0). My own hand-started curl at 03:10:57 raced with the job's first try on the same
  file (the job saw a wrong sha256, deleted it and fetched again by itself; the file on disk is the checked one,
  1,383,677,808 bytes).
- Both runs started by themselves at 03:12:2x PST (blk-fp32, blk-bf16), loading the 14 shards.

## 03:22 PST (state at hand-back of subagent A)
- Jobs fetch1876, fetchlx1876, prep1876: all rc 0. Running: blk-fp32 (driver 3856848, python 3856855) and blk-bf16
  (driver 3859351, python 3859358), both started 03:12:21 PST.
- bf16 run: forward 1 started 03:13:09 PST; block 00 out at 03:14:21 (72 s), B0-DONE written; 70 s per block
  (block 06 at 03:21:21); expected end of forward 1 about 04:12 PST. Dtype split as ordered (log line "parameter
  dtypes by part": context_embedder, token_refiner, transformer_blocks, norm_out and their adapter weights bfloat16;
  proj_in, audio_proj_in, time_embedder, proj_out, audio_proj_out float32).
- fp32 run: model load took 5 min; forward 1 started 03:17:22 PST; block 00 NOT out yet at 03:21:41. Cause: its CPUs
  0-7,32-39 are also used by task 1870's two jobs (pids 3577752 and 3966564, same affinity, about 95 threads, nice 19)
  and by root's wekanode (CPUs 1 and 2). The run gets about 3.3 of 16 CPUs (top: 333 %). At 03:22:34 (5 min into
  the forward) not even token_refiner.pt was out (the bf16 run had block 00 out after 72 s): at this rate the forward
  takes many hours (token_refiner.pt came out about 03:23, block 00 was then running; no block time measured yet: read it from the
  first block line). I did not re-pin (rule: fp32 on 0-7,32-39). Possible
  without restart, if the coordinator allows other CPUs (free now: 56-63, siblings of 1841's 24-31; 40-55 after the
  bf16 run ends about 04:12 PST): `ssh yyz2-d26u08 taskset -a -pc 40-55 3856855`.
- Both runs fed the same inputs: all 11 entries of the two inputs.pt are bit equal.
- Against task 1825's kept forward-1 input (forward00.pt x): this run's x differs in 114 of the 1008 condition rows
  (video rows 4..1005; max abs 0.0020, rel L2 0.004 % over those rows, 0.00024 % over all of x); video rows 1008..
  (the noise) and xa are bit equal. So the start picture's VAE encode is not bit equal to 1825's (likely thread
  count: 16 here, 24 there; cause not checked). The noise files, text-state.pt, picture and adapter hash equal.
- forward00.pt (both of 1825's, same keys): x [1,33264,96] f32, xa [1,356,32] f32, timestep [2] f32 = [0.0, 0.999],
  v [1,33264,96] f32, va [1,356,32] f32, seconds (2080.57 for the fp32 arm). Fold arm vs fp32 arm: x and xa equal;
  v rel L2 0.556 %, PCC 0.9999847; va rel L2 0.249 %, PCC 0.9999969. sha256 on blx04 = on the box:
  fold b6680327...1d5e80e7, fp32 0cc2651f...de571b81.
- Authors' packed row order (inputs.pt index lists): text 0..1271 | video condition rows (video stream 0..1007) at
  packed 1272..2279 | audio 356 rows at 2280..2635 | video target rows at 2636..34891. timestep [0.0, 0.999]; the
  condition rows use index 1 of timestep_indices, all other rows index 0.
- sub-bf16/ on the box: subset of the bf16 dump so far (12 points, stored bfloat16; kept rows video 363, text 80,
  audio 45).

## Left to do
1. Progress: `ssh -o BatchMode=yes yyz2-d26u08 'cd /home/smarton/fasth3-t1876; for a in fp32 bf16; do grep -a "blk1876: block" detach/blk-$a.log | tail -1 | cut -c1-120; ls out-$a/DONE-f1 detach/blk-$a.rc 2>/dev/null; done'`
2. When the fp32 run ends: `ssh -o BatchMode=yes yyz2-d26u08 'grep -a "blk1876: CHECK" /home/smarton/fasth3-t1876/detach/blk-fp32.log | cut -c1-700'`
   (v/va against 1825's fp32 arm and fold arm; x_equal will say false for the reason above).
3. Subsets (resumable, run again as blocks arrive; same for fp32 with out-fp32/blocks-f1 sub-fp32, without --bf16 if
   fp32 storage is wanted): `ssh -o BatchMode=yes yyz2-d26u08 'cd /home/smarton/fasth3-t1876 && nice -n 19 taskset -c 40-41 env -i PATH=/usr/bin:/bin HOME=$PWD/home OMP_NUM_THREADS=1 venv/bin/python -I -B bin/sub1876.py out-bf16/blocks-f1 sub-bf16 --bf16'`
4. Compare: `venv/bin/python -I -B bin/cmpsub1876.py --ours <device subset> --fp32 sub-fp32 --bf16 sub-bf16 [--ours-fed <subset>] --out TABLE.md`
   (the device subset comes from `sub1876.py <device blocks-f1> <out> --layout text:a:b,audio:c:d,video:e:f`; our
   order text | audio | video must list the video rows in the authors' video-stream order, condition rows first).
5. Dump sizes: bf16 run 0.375 GB per block (about 20 GB in all), fp32 run 0.75 GB per block (about 39 GB); /home has 426 GB free.
