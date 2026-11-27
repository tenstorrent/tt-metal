# t793: same-clip scoreboard for the 3.7 s target (o93, plan #775 task A; continues #784)

Status 00:30 PST 11-27: the 10 s rows are measured (below). The chain is still in the blx04 queue for the other
rows; `chain793b` (run 3011) runs `s2.plan` after it. Current table at any time: `table.md` here (rewritten after
each job) or `python3 tt-project/t793/table793.py`. Nothing lands from this task: measurement and notes only.

## Measured so far (blx04, node g15blx04, one Blackhole Galaxy 4x8; 10Eros-Max, 4 forwards, 1344x768, t2v with audio)

Mean of the 2 warm timed reps of each job (the first timed rep of a process is shown apart); seconds unless marked.

| clip | arm | gen wall (reps) | first rep | text encode | preamble | first step | later steps | VAE decode (reps) | audio decode | other | job |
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
  decode the clip would be about 9.4 s dense and 8.0 s Sol (derived, not measured). `s2.plan` adds 3 more reps per
  arm, and the driver now logs the host load with each gen.
- Job 730 ended "failed, exit 7": that is `run793.sh`'s own out-of-time code, not a fault. The dense arm took 279 s
  (first kernel compile at 243 frames), the Sol arm then loaded for 109 s and no gen fit before the 570 s budget.
  Log tail: `[t793] sol: out of time, progress kept` / `T793_EXIT=7` / `STATUS: failed EXIT CODE: 7 RUNTIME: 402.0s`;
  the broker's post-job gate found the device healthy (32/32 chips, no reset). Job 736 finished the Sol arm.
- 6 s rows already on record from #772 (same tree and box, jobs 720 and 723; wall and later steps only):
  t2v dense 5.80 s, 1048 ms per step; t2v hf1 (Sol without sinks) 5.53 s, 765 ms (1.37x); fl2v dense 6.40 s, 1136 ms;
  fl2v hf1 5.57 s, 890 ms (1.28x). #772 has no default-Sol or LightX2V row at 6 s, so `s2.plan` measures them here.

## Still to measure (in queue order)

`s1.plan`: 5 s (124 f) dense and Sol; LightX2V 10 s dense and Sol; fl2v 6 s dense; standard H3 50 steps 6 s dense.
`s2.plan`: 10Eros-Max 6 s dense and Sol with stage lines; LightX2V 6 s dense and Sol; 3 more reps of the 10 s rows.
About 8 FastH3 chains share blx04's one slot tonight (2 of our jobs ran in the first 30 minutes), so the rest is
likely done 03:00-04:30 PST, at the latest about 06:00 PST.

## What runs

- Chain: `chain793.sh s1.plan`, detached as `chain793` (run 3005), then `chain793b.sh` (run 3011) with `s2.plan`; one blx04 broker job per plan line, each 600 s or
  below, `--preemptable`, up to 4 tries per line while it still makes progress (cold kernel caches for 243 and 124 frames).
- Plan (`s1.plan`): `eros4 243 t2v dense,sol 3` (NVIDIA's 3.73 s clip), `eros4 124 t2v dense,sol 3` (their 5 s clip),
  `lightx2v 243 t2v dense,sol 3`, `eros4 158 fl2v dense 3`, `base 158 t2v dense 2` (standard H3, 50 steps).
- One job = each arm in its own pytest process (`run793.sh` -> `test_t793_drive.py`): a cold eager gen, then timed traced
  gens (seed = rep). Dense and its Sol row share one job, so one box state. `sol` = `H3_SOL_ATTN=1` alone (the hookup
  default: 1 dense step, 2 dense layers, tau 1.0, sinks on; #772 calls it `d1`).
- Tree: `tt-project/worktrees/t772`, code at 60a701ca0a6f (ltx-rt f5a3c0431f34 plus the Sol schedule env change);
  `run793.sh` refuses any other code. Caches: `/home/smarton/fasth3/data/t772/{jit,dit_cache/all}` (shared with #772).
- All rows on blx04 (g15blx04, one Blackhole Galaxy 4x8). Exabox not used: no H3 gen proven there yet, no LightX2V
  LoRA staged, and its numbers do not compare with blx04's.

## Stage lines (method of #697, tt-project/t697/NOTES.md:286-293)

Per gen, from the pipeline's own section events and a stamp at each step's start (a class-level wrap of
`set_sol_dense_step`, logging only): `encoder_s` (text encode), `vae_encode_s` (first frame, fl2v), `preamble_s`
(denoise start to first step start), `step1_s`, `step_ms` (steps 2..n), `denoise_tail_s`, `audio_s`, `vae_s`,
`other_s` (wall minus all sections), `cache_misses`. Rep 0 is the first traced gen (its decode is still warming);
the table uses the later reps and shows rep 0 beside them.

## Where results are

- Per arm: `/home/smarton/fasth3/data/t793/out/<model>_f<frames>_<task>/<arm>/results.jsonl`, `run.log`, `done.r<reps>`.
- Per job: `s1.results` here (key.try, job id, status, exit, gens, done); chain log `s1.log`; final rc `s1.done`.
- Table: `python3 tt-project/t793/table793.py` (reads the files above and #772's 6 s arms).

## Rows not measured again (already on record from #772, same tree, same box)

- 10Eros-Max 4 forwards, 6 s (158 f), t2v and fl2v: dense = blx04 job 720, hf1 = job 723
  (`/home/smarton/fasth3/data/t772/out/eros4_f158/{dense,hf1}/`). #772's chain still has `eros4 d1 158` (= `sol`) and
  `lightx2v dense|hf1|d1 158` ahead. If those are missing when the table is built, run
  `s2.plan`: `eros4 158 t2v dense,sol 3` and `lightx2v 158 t2v dense,sol 3`.

## Next step

1. Wait: `tt-project/t793/probe793.sh s1` (s1 ended) and `probe793.sh all` (s2 ended too).
2. Read `s1.results` and `s2.results`; for a failed job quote its last 20 log lines and first error line.
3. `python3 tt-project/t793/table793.py` -> the full table here, with each row's distance to NVIDIA's figure
   (3.73 s at 10 s; 1.65 s / 1.43 s at 5 s) and to the 1.55x per-step line.
4. Replace the remaining derived rows in `tt-project/t775/NOTES.md` (5 s, 6 s, 50 steps, LightX2V; the 10 s row is done).
5. `ttp obligation progress o93` (receipt once the table is checked), tp-commit, result.json with the table as `message`.
No picture compare between Sol runs at 10 s (#773: two runs of one seed differ by 18-25 dB there).
