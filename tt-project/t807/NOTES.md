# t807: the 10Eros-Max card's sparsity arms beside dense and d1 (o130, user msg 1075)

No product code lands from this task (`no_push`). Everything here is drivers, measurements and notes.

## Where things are

- Code: `tt-project/worktrees/t807` at `COMMIT.t807` = 57a5048bffc1 (local tag `t807-run-tree`): 60a701ca (the code
  #772 runs) plus #794's two Sol pre-pass commits a182fbb4a6a5 and 9142aca30618 (cherry-picked 04:21 PST 11-27,
  before job 803 started; Python only, the K gather waits on a ring barrier; its host test passes here). Every
  t807 device job ran this tree, so every Sol row of this task, 6 s and 10 s, has the fix. #772's beta7 d1 clips
  that are reused here are pre-fix. Binaries from `worktrees/t772`.
- Data: `/home/smarton/fasth3/data/t807/` (`out/<ckpt>/<model>_f<frames>/<arm>/`; job logs in `out/<ckpt>/batch/`).
  blx04 change #6403 records it and the worktree.
- v1.0 file: `/home/sulphur/models/v1/v1t.safetensors`, 40,222,982,712 bytes, sha256
  `204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b` (own sha256sum; equals sulphur's SHA256SUMS
  line and the public `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors`). Read in place, never copied.
  Converted weights: a reflink copy of sulphur's cache leaf under `dit_cache/minimax-h3/`.
- Sulphur's note fa7db2a59cf39a2f (which file it serves): `ttp note --status fa7db2a59cf39a2f`.
- beta7 dense and d1 (seeds 0, 1; 8 and 4 forwards): #772's clips, linked under `out/b7/` (not rerun).

## Arms (driver `test_t807_drive.py`)

| arm | H3_SOL_TAU | dense steps (8 fwd / 4 fwd) | dense layers | what it is |
|---|---|---|---|---|
| dense | - | - | - | Sol off, as sulphur serves |
| d1 | 1.0 | 1 / 1 | 2 | this project's schedule |
| card13 | 1.13 | 2 / 1 | 0 | card: "13% SLA sparsity on all blocks with start at 0.2" |
| card10 | 1.28 | 2 / 1 | 0 | card: "10% VSA sparsity on all blocks with start at 0.2" |
| wf10 | 1.28 | 0 / 0 | 2 | tau 1.28 from the first step, 2 dense layers |
| p@T | T | 2 / 1 | 0 | probe: cold gen only, measures the share of key blocks kept |
| c@T | T | 2 / 1 | 0 | card schedule at the tau `fit807.py` finds for 13% or 10% kept |

The share kept is read from the block masks in each Sol arm's cold (eager) gen: every 5th pre-pass call, the 8 SP
devices of TP rank 0 (#764's method).

## Chain (`chain807.sh`, detached as `chain807`)

Lines in order: `v1` (6 s, all arms and probes, 8 and 4 forwards, seeds 0-4) -> `fit807.py` -> `hit` (c@T arms, only
where card13 or card10 is more than 3 points off 13% or 10%) -> `eval807.py --ckpt v1 --pick 4` (writes `eval-v1.md`,
`eval-v1.done`) -> `p10` (10 s, 8 forwards, seed 0, dense and the picked arms, 3 reps alternating) -> `b7` (beta7, 6 s,
card13, card10, wf10, seeds 0-1) -> `eval807.py --stills` (`eval-final.md`). Results per job: `chain807.results`;
end marker `chain807.done` (0 = all ok). A failed line stops the chain. Relaunch unchanged after a reboot.

Job count planned: about 7 broker jobs (v1 3, hit 1, p10 2, b7 1), each at most 600 s; at most 8.

## Read-out

`eval807.py` (from #772's eval772.py): PSNR and PCC against the dense clip of the same seed and checkpoint, audio
cosine, mean and minimum of the seeds; gate PSNR >= 23 dB and audio cosine >= 0.88. Later-step ms = median of the
steps after the arm's dense steps. Whole clip = to_step1 + later steps + after_denoise (residue printed).

10 s row (#794, coordinator update 04:19 PST 11-27): without #794's fix two Sol gens of one seed differ at 243
frames. This task's jobs all run with the fix applied (see Code above), so the 10 s row's quality figures are valid
and the row says so. #794 measured the fix at 0 to 4 ms a step. One clip length per job (v1 and b7 lines 158 frames,
p10 line 243).

## Partial VBench (`vb807.sh`, detached as `vb807`; CPU only, nice 19)

Runs beside the chain in #707's VBench venv (`/home/smarton/fasth3/data/t707/vbench_env`, read-only use). It takes
the v1.0 dense clips as soon as the dense arm is done, and after `eval-v1.done` every Sol arm of `out/v1/eval.json`
that misses the gate (5 seeds, both forward counts). "Partial" = subject_consistency, background_consistency and
imaging_quality for both forward counts, plus motion_smoothness at 8 forwards; dynamic_degree (19 min a clip) is
left out. Results `/home/smarton/fasth3/data/t807/vb/<cell>_<arm>_s<seed>.<set>.log`; summary `vbench-v1.md` and
`vb/vbench.json` (`vbsum807.py`); end marker `vb807.done`. Rule (#707's, fixed before any figure was seen): within
spread if |gap| <= dense's seed sd; lower or higher if beyond it and over 2 x the gap's standard error.
beta7 has seeds 0-1 only, so no VBench there: PSNR, PCC, audio cosine and stills only.

## Jobs

- blx04 broker job 803: `v1` line, try 1 (submitted 04:16 PST 11-27). Later ids: `chain807.results`.

## Wake probe

`wake807.sh v1|final` (read-only, model-free): passes when the v1.0 read-out (or, for `final`, the chain and the
VBench runner) is done, when `chain807.results` has a failure line not yet counted in `wake807.known`, when a Sol
cold row has no density, when the VBench runner ended non-zero, or at 10:30 PST 11-27 (report before 12:00 PST).

Known deviation: `run807.sh` uses #772's kernel JIT cache (`/home/smarton/fasth3/data/t772/jit`) as #772's env does,
so a t807 job may add kernel entries there (hash-keyed, the same binaries; FastH3 jobs never overlap on the broker).

## Next step at a wake

1. `cat tt-project/t807/chain807.results`; `cat tt-project/t807/eval-v1.md` once `eval-v1.done` exists; `fit.json`.
   In the first v1 job's log (`out/v1/batch/run.log`) check that the weight cache hit and the density read-back worked.
2. `cat tt-project/t807/vbench-v1.md`; contact sheets: `eval807.py --ckpt v1 --stills` (sheets under
   `out/v1/stills/`), view them. 'Quality-safe' = VBench within dense's seed spread and no visible loss in stills.
3. After `chain807.done` and `vb807.done`: `eval-final.md`, then the report (result.json `message`) and
   `ttp obligation receipt o130`. If `vb807` or the chain died: relaunch the same command (both skip finished work).
