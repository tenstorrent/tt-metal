# t979: Sol on Mystic and 10Eros-Max reference jobs (o176)

Head under test: c4776d4f357 (origin/ltx-rt at 09:20 PST 11-28). Build: worktrees/t889 (its ttnn and tt_metal equal the head).

## Device-job plan (written before the first job, 09:35 PST 11-28)

4 blx04 broker jobs in all, each one model load on a ref2va pipeline set up as sulphur's F3 worker (yuv420, eager
audio, no warm-up, MINIMAX_H3_DYNAMIC_LENGTH=0), dense (`H3_SOL_ATTN=0`) beside Sol (`H3_SOL_ATTN=1`), each arm a
block, one untimed clip per cell and arm, then 3 seeds (sulphur's bench cases ex2/ex3/ex6, seeds 4243/4244/4245):

| job | label | model | cells | limit | expected |
|---|---|---|---|---|---|
| 1 | m4 | Mystic v1tm | mystic-r2v-10s-4, -6s-4, -4s-4 (2 seeds); then mystic-t2v-10s-4, mystic-i2v-10s-4 | 900 s | about 540 s |
| 2 | m8 | Mystic v1tm | mystic-r2v-10s-8, -6s-8; then mystic-t2v-10s-8, mystic-i2v-10s-8 | 900 s | about 670 s |
| 3 | t4 | Turbo v1t | turbo-r2v-10s-4, turbo-r2v-6s-4; then the trace-counter proof | 600 s | about 300 s |
| 4 | land | landing head, Mystic | no switch set, each shape once warm; then the trace-counter proof | 600 s | about 450 s |

Box-minutes: at most 15 + 15 + 10 + 10 = 50, expected about 33.

Why 900 s for jobs 1 and 2: a 600 s job has about 530 s of use (it ends itself 40 s early, start-up 30 s). Job 1 needs
about 540 s (load 71, 28 exported clips 322, 11 untimed clips 145) and job 2 about 670 s (24 clips at 8 steps). Cut
into 600 s jobs the Mystic cells need 3 loads, and with the Turbo and landing jobs that is 5 jobs, over the cap of 4.
Each job ends as soon as its plan is done. 4-step and 8-step cells sit in separate jobs because their AdaLN rows
(48 + 96) pass the 128 the device holds.

A job a user's job preempts is resubmitted and resumes (clips kept). A job out of its own time is not resubmitted.

## Findings before the first job

- Converted weights (update c): the Mystic leaf (531 files, own cache_dict.json) and the Turbo leaf (531 files, through
  #828's links) are complete; no rebuild. The VAE-encoder leaf the code loads (`..._fp32_c438824acc5c7`, as #960's job
  log shows) resolves; the unsuffixed link beside it in #828's folder is dead since the 07:08 clean-up and is not read.
- Trace counter (update d): on a 4x8 mesh `trace_denoise` is off (the pipeline's (4, 32) preset), so the denoise
  captures no trace there at all and #960's count of 0 was true. The driver logs programs, captured tracers of any
  module and the transformer's denoise traces before and after every gen, and jobs 3 and 4 end by capturing one
  audio decode trace to show the counters move.

## Files

- prep979.sh (CPU: tree snapshot, cache links, kernel cache copy, fixtures), run979.sh (the broker job),
  drive_t979.py (the driver), blx04-submit.sh, chain979.sh. Data: /home/smarton/fasth3/data/t979.
