# t793: same-clip scoreboard for the 3.7 s target (o93, plan #775 task A; continues #784)

Status 23:45 PST 11-26: the measurement chain is running on blx04 (first job 730). The table is not written yet.
Nothing lands from this task: measurement and notes only.

## What runs

- Chain: `chain793.sh s1.plan`, detached as `chain793` (run 3005), one blx04 broker job per plan line, each 600 s or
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

1. When `s1.done` exists: read `s1.results`; for a failed job quote its last 20 log lines and first error line.
2. `python3 tt-project/t793/table793.py` -> paste the table here, with the distance of each row to NVIDIA's figure
   (3.73 s at 10 s; 1.65 s / 1.43 s at 5 s) and to the 1.55x per-step line.
3. Replace the derived rows in `tt-project/t775/NOTES.md` sections 1, 2 and 6 with the measured ones.
4. `ttp obligation progress o93`, tp-commit, result.json with the table as `message`.
No picture compare between Sol runs at 10 s (#773: two runs of one seed differ by 18-25 dB there).
