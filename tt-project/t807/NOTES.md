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

- blx04 broker jobs (all exit 0 so far): 803 and 805 (`v1` line, ended 04:30 and 04:40 PST 11-27), 807 (`hit`,
  ended 04:48 PST), 809 (`p10`, submitted 04:52 PST). Later ids: `chain807.results`.

## Results so far (05:00 PST 11-27; v1.0, 6 s, seeds 0-4; full tables `eval-v1.md`)

- Share kept (`fit.json`): tau 1.13 keeps 21.1%, tau 1.28 keeps 18.5% (theory said 13% and 10%), so both card arms
  are 8 points off and the `hit` line ran `c@1.68` (13.0% kept) and `c@1.97` (10.0% kept).
- Every Sol arm misses the gate on v1.0 (PSNR 15.5-21.0 dB, audio cosine mean 0.68-0.81). 8 forwards: card13 21.0 dB,
  card10 20.6, c@1.68 19.5, c@1.97 18.8, d1 17.6, wf10 15.5. Sparse step 1.36x (d1) to 1.50x (c@1.97) of dense;
  whole 6 s clip 9.85 s dense, 7.66-7.92 s sparse at 8 forwards; 5.83 s dense, 4.26-4.62 s sparse at 4 forwards.
  No arm reaches the 1.55x a step of msg #999. 10 s row arms (best PSNR, none passes): card13 and card10.
- Stills (sheets under `out/v1/stills/`, made 04:53 PST; viewed: all twelve sheets and
  card13's seed-0 still; the 4-forward sheets read the same as the 8-forward ones): no arm shows blur, blocks or
  broken shapes. card13 and card10 keep dense's layout in every seed (small changes in pose and breath steam);
  c@1.68 and c@1.97 drift a little more (fox moved in seeds 1 and 3); d1 drifts more (fox smaller or moved in seeds
  1-3); wf10 is a different take of the scene in every seed (other trees and pose, seed 4 face darker). So the low
  PSNR is mostly a different but clean clip, not a damaged one; VBench decides the rest.
- Audio differs from dense in every arm (cosine mean 0.72-0.79 at 8 forwards, minimum 0.51-0.71). Nothing in this
  task says whether it is worse or only different: VBench has no audio score and nobody has listened.
- Sulphur's answer (note 0484ba9786aed1f2, coordinator update 04:32 PST): the motion clause is prompt text only;
  sharpening is an ffmpeg filter in the streamed mp4 encode, after decode; it serves
  `/mnt/sulphur/models/v1/v1t.safetensors` on OM-F3-GBH01/02 (not our boxes: never touch them), not checked
  byte-identical to any blx04 copy, and advises TenStrip's public file for the A/B. Rule for the report: name the
  weights file of each row; beta7 rows are `10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors`, 'identity with the
  served file unverified'.

## Report (`report.md`, `mkresult807.py`)

`report.md` is the report for result.json `message` with the fixed parts written (arms, both v1.0 6 s tables,
reconcile, sources, card table, weights, files) and `{{marks}}` for what is still open: `ANSWER` (first paragraph:
which setting is quality-safe, what it saves, the gap to NVIDIA's 3.7 s on the 10 s clip), `vb8.<arm>` and
`vb4.<arm>` (VBench against dense, from `vbench-v1.md`), `v8.<arm>` and `v4.<arm>` (verdict), arms `d1 card13 card10
c168 c197 wf10`, `V10S` (the paired 10 s row from `eval-final.md`, 'with #794's fix'), `BETA7` (two beta7 tables,
seeds 0-1, d1 rows marked pre-fix, weights line), `STILLS_B7` (the beta7 sheets; v1.0 stills text is written), `JOBS`, `FOLLOWUPS` (top-k mode and per-step tau list,
only if an arm is quality-safe or clean in stills: the stills are clean, so both are proposed). At the final wake:
write the fill values and the other result fields as two JSON files in the run folder, then
`python3 -I tt-project/t807/mkresult807.py <fill.json> <fields.json> $TTP_RUN_DIR/result.json` (it refuses while a
mark is left).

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

## Run 3167 (09:20-09:50 PST 11-27): new verdict rule, audio by its own quality, side-by-side sheet

- Rule now (user msgs 1143, 1179): PSNR, PCC and audio cosine are a first pass, reported as numbers, never a verdict or a drop.
  Video: VBench not worse than dense plus a side-by-side look. Audio: its own quality (loudness, clipping, floor, speech).
  The user passed the card13 cell (v1.0, 6 s, seed 0) by eye.
- `sheet807.py` (run as `harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t807/sheet807.py`; `--page` rebuilds only the page):
  audio measures of every clip (`/home/smarton/fasth3/data/t807/audio.json`, `audio-summary.json`, table `audio807.md`) and the sheet
  `/home/smarton/fasth3/private/card-sparsity-sheet/` (`index.html`, `play.html`, `sheets/`, `look/`, `mp4/`; 920 MB, clips hardlinked).
- Audio: no clipped sample in any clip, floors within 3 dB of dense and never higher, every Sol arm 1.7-4.8 LU quieter than dense
  (wf10 most). Nobody listened.
- Look: `look807.json` (an AI viewer read all 20 `look/*.png` and the seed-0 sheets of the v1.0 8-forward and 10 s arms; I read
  card13 v1.0 8f myself): no seam, block or broken shape in any arm; possible mild softness on single seeds, unsure. Stills only.
- VBench at 09:44 PST: fast set 70/70 scored; motion smoothness 3/35 (round started 09:29 PST, through `fasth3-score --list`).
  4 forwards is final: d1, c@1.68, c@1.97 within spread on all 3; card13 and card10 lower on background (-0.007, -0.009; dense
  0.975, sd 0.006); wf10 lower on imaging (-0.012; dense 0.710, sd 0.010). 8 forwards: nothing lower on the 3 fast dimensions.
- `final807.py` rewritten to the new rule (no gate wording), fills `{{ANSWER}}`, `{{VBNOTE}}`, `{{AUDIO}}`, `{{LOOK}}` and the verdict
  cells; a dimension counts only when all 5 seeds are scored. Dry run: `T807_DRY=1 TTP_RESULT=<file> python_env/bin/python -I tt-project/t807/final807.py`.
- `wake807.sh final` now prints what it waits for (VBench scoring, with counts) and passes when `vb807.done` exists or at 11:30 PST.
- Next step: none for a model. The wait's `on_pass_cmd` runs `final807.py`, which writes the final hand-off (report as `message`)
  and files the o130 receipt. If motion smoothness is still partial then, the hand-off carries a `continue:` follow-up.

## Run 3215 (#867, 15:20-15:40 PST 11-27): motion smoothness complete, 8-forward verdicts amended

- Relaunch of `vb807.sh` (`ttp detach --idle-ok "waits on scoring" vb867`, 15:25:10 PST): rc 0, "end: 0 ready clips without a
  result"; `vb807.done` 15:25:11 PST. The scoring had already ended at 11:33 PST, 3 min after `final807.py` wrote #807's report
  with 33 of 35. Now 35 of 35 `vb/*.ms.log` have a `VB` line.
- Motion smoothness, v1.0 8 forwards, n=5, dense 0.99215, seed sd 0.00048 (the rule's threshold): card13 -0.00040 and d1
  -0.00044 within spread; card10 -0.00049, c@1.68 -0.00053, c@1.97 -0.00054, wf10 -0.00083 lower. Every arm is lower than dense
  on 5 of 5 seeds (d1 4 of 5), so the threshold cuts through one common shift: d1 and card10 are 0.00004 apart. The other three
  dimensions are within spread for every arm. 4 forwards unchanged.
- Scoring host is no confound: `tt-project/t849/NOTES.md` (same clip, blx04 and exabox, equal to the last digit).
- `final807.py`: motion gaps print with 5 decimals (3 hid them: "-0.000", "-0.001"); new sentence in `{{ANSWER}}` on the common
  motion shift and the narrow split; `{{VBNOTE}}` cites #849; `{{AUDIO}}` no longer leaves the loudness gap "for an ear": quieter
  raw audio alone is no fail (user msg #1202), and #853's result on #828's clips is cited (gap stays after sulphur's export,
  3.7 -> 3.2 LU for card13). It now also writes `report-final.md` (the filled report) and `verdicts-final.md` (verdict table only).
- `sheet807.py`: the sheet's VBench column prints motion gaps with 5 decimals; page rebuilt
  (`/home/smarton/fasth3/private/card-sparsity-sheet/index.html`).
- o130 receipt filed by `final807.py` at 15:29 PST. Next step: none.
