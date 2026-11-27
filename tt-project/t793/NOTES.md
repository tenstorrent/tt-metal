# t793: same-clip scoreboard for the 3.7 s target (o93, plan #775 task A; continues #784)

Status 01:55 PST 11-27: the 10 s rows are measured and reconciled (below). The rows left run as batched jobs, both
arms of a row interleaved in one job with one model load (section "Plan for the rows left"): the 10Eros-Max rows on
exabox (chain `exachain793`), LightX2V and standard H3 on blx04 (chain `chain793alt`). The old one-arm blx04 chains
are stopped and not restarted. Nothing lands from this task: measurement and notes only.

## Measured so far (blx04, node g15blx04, one Blackhole Galaxy 4x8; 10Eros-Max, 4 forwards, 1344x768, t2v with audio)

Mean of the 2 warm timed reps of each job (the first timed rep of a process is shown apart); seconds unless marked.

| clip | arm | gen wall (reps) | first rep | text encode | preamble | forward 1 | later forwards (each) | VAE decode (reps) | audio decode | other | job |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 s (243 f) | dense | 10.05 (10.43, 9.68) | 10.21 | 0.33 | 0.14 | 1.88 | 1886 ms | 1.95 (2.25, 1.65) | 0.06 | 0.05 | 730 |
| 10 s (243 f) | Sol (default: first step dense) | 9.68 (10.46, 8.90) | 10.36 | 0.25 | 0.13 | 1.87 | 1428 ms | 3.00 (3.76, 2.24) | 0.07 | 0.08 | 736 |

- Against NVIDIA's 3.73 s (8 B300) for this clip: dense 2.70x their time (+6.32 s), Sol 2.60x (+5.95 s).
  Text encode + denoise + VAE decode alone: 9.97 s dense, 9.57 s Sol.
- Per-step line (1.55x over dense): Sol's later steps are 1.32x faster (1886 -> 1428 ms); the line is 1217 ms,
  211 ms per step still to cut.
- 0 program-cache misses in every timed rep. Step times repeat within 1%.
- The VAE decode is slow and uneven in these jobs: 1.65-3.76 s per rep, against 1.34-1.37 s for the same decode in
  job 685 (21:06 PST 11-26). #772's 10 s job at the same hour shows the same spread (1.61-3.62 s). The host was busy
  (load average 31-42 on 64 cores, other tasks' CPU work), and the decode's host side is what moves. With a 1.35 s
  decode the clip would be about 9.4 s dense and 8.0 s Sol (derived, not measured). The batched 10 s cell (both arms
  in one process, host load logged with each gen) is the check; `s2.plan`'s one-arm repeats are dropped.
- Job 730 ended "failed, exit 7": that is `run793.sh`'s own out-of-time code, not a fault. The dense arm took 279 s
  (first kernel compile at 243 frames), the Sol arm then loaded for 109 s and no gen fit before the 570 s budget.
  Log tail: `[t793] sol: out of time, progress kept` / `T793_EXIT=7` / `STATUS: failed EXIT CODE: 7 RUNTIME: 402.0s`;
  the broker's post-job gate found the device healthy (32/32 chips, no reset). Job 736 finished the Sol arm.
- 6 s rows already on record from #772 (same tree and box, jobs 720 and 723; wall and later steps only):
  t2v dense 5.80 s, 1048 ms per step; t2v hf1 (Sol without sinks) 5.53 s, 765 ms (1.37x); fl2v dense 6.40 s, 1136 ms;
  fl2v hf1 5.57 s, 890 ms (1.28x). #772 has no default-Sol or LightX2V row at 6 s, so the batched cells measure them here.

## Reconciliation of the 10 s 4-forward row

Question (user, msg 1050): Sol saves 458 ms per forward (1886 -> 1428), about 1.8 s over 4, but the clip only drops
10.05 -> 9.68 s (0.37 s). Where are the other 1.46 s?

Answer: 0.46 s is real (forward 1 runs dense under Sol, so only 3 forwards save), 1.05 s is VAE decode running slower
in the Sol job on a busy host (noise: the decode is the same code in both arms), and the rest nets to -0.05 s.
The arms ran in two broker jobs 10 minutes apart (730 at 23:46 PST, 736 at 23:56 PST), not in one job.

Per run and arm, seconds, from `/home/smarton/fasth3/data/t793/out/eros4_f243_t2v/{dense,sol}/results.jsonl` (every
row sums to its clip time within 1 ms; 0 program-cache misses; no file export inside the timed clip):

| run (seed) | arm | clip | text encode | preamble | forward 1 | forwards 2-4 (each) | denoise tail | VAE decode | audio decode | other |
|---|---|---|---|---|---|---|---|---|---|---|
| first timed (0) | dense | 10.205 | 0.268 | 0.144 | 1.860 | 5.594 (1.864, 1.863, 1.867) | 0.026 | 2.190 | 0.056 | 0.067 |
| first timed (0) | Sol | 10.361 | 0.226 | 0.135 | 1.860 | 4.267 (1.425, 1.419, 1.423) | 0.019 | 3.736 | 0.057 | 0.062 |
| | Sol - dense | +0.156 | -0.042 | -0.009 | 0.000 | -1.328 | -0.007 | +1.546 | +0.001 | -0.005 |
| repetition 1 (1) | dense | 10.427 | 0.405 | 0.147 | 1.873 | 5.650 (1.883, 1.888, 1.878) | 0.016 | 2.249 | 0.056 | 0.033 |
| repetition 1 (1) | Sol | 10.459 | 0.255 | 0.116 | 1.870 | 4.291 (1.430, 1.428, 1.433) | 0.043 | 3.760 | 0.078 | 0.047 |
| | Sol - dense | +0.032 | -0.151 | -0.031 | -0.003 | -1.359 | +0.028 | +1.511 | +0.023 | +0.014 |
| repetition 2 (2) | dense | 9.681 | 0.257 | 0.123 | 1.877 | 5.669 (1.892, 1.894, 1.883) | 0.016 | 1.649 | 0.056 | 0.034 |
| repetition 2 (2) | Sol | 8.903 | 0.239 | 0.147 | 1.877 | 4.275 (1.432, 1.423, 1.420) | 0.019 | 2.244 | 0.056 | 0.046 |
| | Sol - dense | -0.778 | -0.018 | +0.023 | -0.001 | -1.394 | +0.003 | +0.595 | 0.000 | +0.012 |
| mean of repetitions 1-2 | Sol - dense | -0.373 | -0.084 | -0.004 | -0.002 | -1.376 | +0.016 | +1.053 | +0.011 | +0.013 |

The expected 4 x 0.458 = 1.834 s against the measured 0.373 s leaves 1.461 s:

| part | s | kind | lever |
|---|---|---|---|
| Forward 1 runs dense in both arms (1.87 s; default `H3_SOL_DENSE_STEPS=1`), so 3 forwards save, not 4 | 0.458 | real | 445 ms per clip if forward 1 runs sparse too (`H3_SOL_DENSE_STEPS=0`, as job 685 ran: first step 1400 ms). Quality decides it: #772 (Sol defaults per model) |
| VAE decode slower in the Sol job (3.76, 2.24 s) than in the dense job (2.25, 1.65 s) | 1.053 | noise, busy host | Against the quiet 1.35 s (job 685: 1.35-1.37 s dense, 1.34 s Sol, one job) the decode lost 0.3-2.4 s per clip here: on average 0.6 s in the dense job and 1.65 s in the Sol job. Lever: keep the decode's host part off contended cores (#792 splits device and host time) |
| Text encode (one slow dense run, 0.405 s against about 0.25 s) | -0.084 | noise | none (text encode itself is 250 ms) |
| Preamble, forward 1, denoise tail, audio decode, other | +0.034 | noise | none |
| Sum | 1.461 | | |

- Repetition 1 shows no gain because the 1.359 s saved in forwards 2-4 (plus 0.18 s in text encode and preamble) was
  eaten by a VAE decode 1.511 s slower (3.760 against 2.249 s). Repetition 2 shows 0.78 s because the decode was only
  0.595 s slower (2.244 against 1.649 s) against 1.394 s saved in the forwards.
- Mask pre-pass: no cost outside the sparse forwards. Forward 1 costs the same in both arms (within 3 ms), and the
  first sparse forward costs the same as the later ones (1425-1432 against 1419-1433 ms). The pre-pass sits inside
  each sparse forward's 1428 ms (attention with pre-pass about 730 ms of it, t764/NOTES.md).
- Warm-up: none in the steps (the first timed run's forwards match the later runs within 1.5%). The first timed
  run of each process is kept out of the table mean anyway.
- Real cost Sol does not touch, at quiet-box values: forward 1 1.87 s, VAE decode 1.35 s, text encode 0.25 s,
  preamble 0.13 s, audio decode 0.06 s, other 0.05 s = 3.7 s of a Sol clip that would be 8.0 s on a quiet box
  (9.4 s dense). Inside each sparse forward about 690 ms is not attention (cross-chip matmuls 527, other kernels 93,
  idle and dispatch about 65; t775/NOTES.md section 2): #769's and task B's levers.
- Levers by size: decode back to its quiet time 300-2400 ms per clip on a busy box; sparse forwards to the 1.55x
  line 3 x 211 = 633 ms; forward 1 sparse 445 ms.
- Not proven by these logs: that the Sol job's extra decode time is only host load, since the arms ran in
  different jobs. Job 685 (both arms in one quiet job, decode equal within 30 ms) says it is. The rerun with both
  arms alternating in one exabox job settles it.

## Plan for the rows left (batched; replaces the one-arm plans `s1.plan` and `s2.plan`)

Rule (coordinator updates of 00:55 and 01:20 PST, user msgs 1050, 1057, 1064): every row has both arms in ONE job,
alternating, one model load, at least 3 timed reps each, stage times per rep; median and range are reported, and a row
only when its stage differences add up to its clip difference. Device work goes to exabox; blx04 is shared with
users, who go first.

How one job runs (`test_t793_alt.py`): the model is loaded once and runs the cells that fit into the job's 600 s.
A cell is one clip length and request shape with two arms. Inside a cell the arms are interleaved in mirrored order
(cycle 0: a b, cycle 1: b a, cycle 2: a b), seed = cycle, 3 timed traced gens per arm. This is the reading of
"alternating (dense, Sol, dense, Sol)" taken here, for two reasons: the pipeline drops its traces whenever the Sol
setting of a request changes (`pipeline_minimax_h3.py:3419-3443`), so every arm switch needs one untimed eager gen
before a timed one, and the mirrored order needs 4 such switches per cell instead of 6; and each arm sits equally
early and late in the job, so a drift of the box over the job cancels. A row uses only the gens of one process (the
cell's `done` file names it); a cell cut short is run again from its start by the next job.

Arms: `dense` (no `H3_SOL_*`), `sol` (`H3_SOL_ATTN=1` alone: forward 1 dense, 2 dense layers, tau 1.0, sinks on;
#772 calls it `d1`), `solall` (`H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=0`: every forward sparse, the lever the
reconciliation above names). Dropped: tau 0 and tau -100 (ruled out by #772's tau sweep), and the one-arm repeats
of the 10 s rows (`s2.plan`'s 3 more reps). The batched 10 s cell is not a repeat of jobs 730 and 736: it is the
paired row the rule asks for, and it settles whether the Sol job's slower VAE decode was host load.

| where | model | cells (frames:request:arms), in job order | jobs expected | box time expected |
|---|---|---|---|---|
| exabox, node bh-glx-120-a07u08, one run of `tt-project/exabox/submit.sh` (`--time 10 --repeat 12`) | 10Eros-Max, 4 forwards | 243:t2v:dense+sol, 158:t2v:dense+sol, 124:t2v:dense+sol, 158:fl2v:dense+sol, 243:t2v:solall+sol | 1 CPU build job, 2-4 jobs that compile kernels for the new tree, 4-5 measuring jobs | 60-90 node-minutes on one node |
| blx04 (g15blx04), broker jobs through `blx04-submit.sh`, preemptable | LightX2V (4 forwards) | 243:t2v:dense+sol, 158:t2v:dense+sol (one model load for both) | 2-3 | 20-30 min |
| blx04 | standard H3 (50 steps) | 158:t2v:dense+sol, 3 cycles wanted, counted from 1 whole cycle, switch gens at 2 steps | 1-2 | 10-20 min |

Against the one-arm plan (11 jobs left in `s1.plan` and `s2.plan`, each with its own model load, about 110
box-minutes of blx04): 5 jobs or fewer on blx04 (30-50 min) and one exabox run on one node.

Why this split: exabox holds the converted weights of 10Eros-Max only (complete since Slurm job 240095 rendered the
6 s clip warm on bh-glx-120-a07u08: 10.43 s and 10.49 s for 8 forwards). The LightX2V LoRA and the standard-H3
converted weights are not staged there, and staging them is a cache fill this task was told not to start, so those
two models run on blx04. Rows of one cell always share a node; an exabox row is never set against a blx04 row as an
A/B (different AI clock and host), only against NVIDIA's figures and the 1.55x line.

Standard H3 at 50 steps: one timed gen is about 55 s or more, so three cycles (6 timed gens and 4 switch gens) do not
fit one 600 s job. The cell asks for 3 cycles, counts when at least 1 whole cycle is in, and runs its untimed switch
gens at 2 steps; the notes will say how many reps the row has, and the timed gens' `cache_misses` show whether a
2-step switch gen left compile work to a timed gen.

The exabox run uses its own remote tree (`trees/t793`, from the local worktree `tt-project/worktrees/t793` at
60a701ca0a6f) because a tree with a queued job cannot take a second run and another task's tree must not be moved.
Its kernel cache starts empty; the first jobs compile kernels and end with exit 75, which `--repeat` reruns. It was
submitted before #800's recipe note because it only reads the 10Eros-Max weight cache, which is complete.

HyperFlow is in acceptance line 2 but not in this task's cell list; its dense and sparse rows are #772's
(`tt-project/t772/NOTES.md`).

## What runs

- `exachain793.sh` (detached as `exachain793`, run 3027): submits the exabox run, waits for it, fetches it to
  `/home/smarton/fasth3/data/exabox/<run>` and merges its `out/` into `/home/smarton/fasth3/data/t793/out_exa`.
  State `exa.state`, log `exa.log`, one line per run in `exa.results`, end marker `exa.done` (0 = every cell done).
  One more run on the same node if cells are left and the last job still made progress. Job script `exa793.sh`.
- `chain793alt.sh alt1.plan` (detached as `chain793alt`, run 3027): one blx04 broker job per plan line
  (`run793alt.sh`), each 600 s or below and preemptable. It submits only while the broker shows no running or queued
  job (so its job starts at once and is not cancelled in the queue by sulphur's users-first guard), and tries a line
  up to 12 times while it makes progress or was preempted. State `alt1.state`, results `alt1.results`, end marker
  `alt1.done`. Tree `tt-project/worktrees/t772` at 60a701ca0a6f, caches `/home/smarton/fasth3/data/t772/{jit,dit_cache/all}`.
- What changed for user msgs 1057 and 1064 (orders o126, o128): the blx04 jobs no longer wait for 03:00 PST or for
  sulphur's stream-proof file; they run in the gaps as preemptable batch jobs after `ttp occupancy blx04 --step test`
  (inside `blx04-submit.sh`), and the bulk (5 of 8 cells) is on exabox.

## Stage lines (method of #697, tt-project/t697/NOTES.md:286-293)

Per gen, from the pipeline's own section events and a stamp at each step's start (a class-level wrap of
`set_sol_dense_step`, logging only): `encoder_s` (text encode), `vae_encode_s` (first frame, fl2v), `preamble_s`
(denoise start to first step start), `step1_s`, `step_ms` (steps 2..n), `denoise_tail_s`, `audio_s`, `vae_s`,
`other_s` (wall minus all sections), `cache_misses`. Together they are the gen's wall time, so the differences of a
cell's two arms must sum to its clip difference; `table793alt.py` checks this per cell (tolerance 0.03 s) and prints
the cell as not reported when it fails.

## Where results are

- Batched cells: `<root>/<model>_f<frames>_<task>/<arm>+<arm>/` with `results.jsonl` (one line per gen: `kind`
  switch or timed, `cycle`, `arm`, `run` = job.pid, `box`), `done` (JSON: run, cycles) and one mp4. Roots:
  `/home/smarton/fasth3/data/t793/out_exa` (exabox) and `/home/smarton/fasth3/data/t793/out_alt` (blx04; job logs in `logs/`).
- Table of the batched cells: `python3 tt-project/t793/table793alt.py` (median and range per stage, job and node per
  row, the reconciliation line per cell, the distance to both acceptance lines).
- One-arm rows of the first night (10 s, jobs 730 and 736): `/home/smarton/fasth3/data/t793/out/`, table
  `python3 tt-project/t793/table793.py` (also reads #772's 6 s arms).
- Exabox job rows (Slurm id, node, start, end): `tt-project/exabox/JOBS.md`.

## Rows already on record from #772 (same tree, blx04; wall and later steps only, no stage lines)

- 10Eros-Max 4 forwards, 6 s (158 f), t2v and fl2v: dense = blx04 job 720, hf1 = job 723
  (`/home/smarton/fasth3/data/t772/out/eros4_f158/{dense,hf1}/`). They stay in the table as #772's rows until the
  batched 6 s cells are in.

## Next step

1. Wait: `tt-project/t793/probe793.sh` (passes when both chains have ended, or 90 min after the first one ended,
   or at the time limit in `probe.limit`).
2. Read `exa.results` and `alt1.results`; for a failed job quote its last 20 log lines and first error line
   (exabox: `job-<id>.out` in the fetched run folder; blx04: `out_alt/logs/` and `tt-device-mcp logs`).
3. `python3 tt-project/t793/table793alt.py` -> the full table here, with each row's distance to NVIDIA's figure
   (3.73 s at 10 s; 1.65 s at 5 s; 6 s not published, 2.25 s by interpolation) and to the 1.55x per-step line.
4. Replace the remaining derived rows in `tt-project/t775/NOTES.md` (5 s, 6 s, 50 steps, LightX2V; the 10 s row is done).
5. `ttp obligation progress o93` (receipt once the table is checked), tp-commit, result.json with the table as `message`.
No picture compare between Sol runs at 10 s (#773: two runs of one seed differ by 18-25 dB there).
