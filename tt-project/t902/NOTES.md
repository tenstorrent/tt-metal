# t902: 10Eros-Max Sol audio, 3 and 4 dense steps on three more sound-event prompts (order o93)

Follow-up of task 863 (page /home/smarton/fasth3/private/sol-audio-cause/index.html). Measurement and notes only: no push.

## The device run (launched 17:49 PST 2026-11-27)

- Chain `chain902` (run 3273): `ttp detach chain902 --idle-ok "waits on the blx04 broker" -- bash tt-project/t902/chain902.sh`.
  Its log and state are here (`chain902.log`, `chain902.state`, `chain902.results`, `chain902.done`); the detached
  job's rc is `tt-project/state/runs/3273/chain902.rc`.
- One plan line, one model load: `dense:door+dog+glass,d3:door+dog+glass,d4:door+dog+glass`, seeds 0 and 1 =
  18 timed clips and 9 untimed first clips (one per prompt per arm: with Sol on, the first clip at a new prompt
  length compiles inside the clip). Expected: one 600 s preemptable job, about 8 to 10 box-minutes; a second job only
  if the first runs out of time or is preempted (the chain resubmits what is left, up to 5 tries).
- Tree: the same as task 863 (tt-project/worktrees/t863 at 57a5048bffc1, build of t772), so the clips compare with
  863's. Arms: dense (Sol off); d3 = H3_SOL_ATTN=1, tau 1.13, 3 dense steps, sinks on; d4 = the same with 4 dense steps.
- Output: /home/smarton/fasth3/data/t902/out/v1/<arm>/<prompt>_s<seed>.mp4, .npy (waveform), .lat.npz and
  results.jsonl (one line a gen: wall_s, to_denoise_s, step_ms, denoise_tail_s, decode_s, hook_s, kind cold/timed,
  load1, mem_free_gb). Job log: /home/smarton/fasth3/data/t902/out/v1/batch/run.last.log.
- Prompts: tt-project/t902/prompts.json (door slam, dog barks, glass breaking; sulphur's motion clause added to all
  three by its own rule, sulphur head 1d0dd07f1dff).

- Job 928 was submitted at 18:02 PST, 7th in the broker's queue (quad's 921 running, FastH3 jobs 922 to 927 ahead).
  State of the box before it: jobs 911 (t875), 912 (t893), 913 (t884) had failed in about 40 s on their own
  drivers' `ModuleNotFoundError: No module named 'fasth3_ab'` (not this task's; run902.sh does not import it).
- Change ledger: #6487 on blx04 (the data folder and this task's files in 863's sheet folder; ends in 14 days).

## Post-processing (detached job `post902b`, run 3273)

`ttp detach post902b --idle-ok "waits on the blx04 broker chain and on exabox Slurm jobs" -- bash tt-project/t902/post902.sh`.
It waits for the chain's end, then, all CPU only:
- `export902.py` (through fasth3-cpu): every clip's audio through sulphur's served export (export863.py's code, read
  from sulphur's HEAD with git show); writes /home/smarton/fasth3/data/t902/audio902.json and the mp4s with exported
  audio to /home/smarton/fasth3/private/sol-audio-cause/mp4/<arm>_<prompt>_s<seed>.mp4.
- `frames902.py` (through fasth3-cpu): first-pass PSNR/PCC (psnr902.json) and the look images in
  /home/smarton/fasth3/private/sol-audio-cause/png902/ (a strip per prompt and seed, two full frames an arm).
- `vblist902.py` + `fasth3-score --list` (18 clips x 3 lines, sent to exabox CPUs by the driver); logs in
  /home/smarton/fasth3/data/t902/vb/; `vbsum902.py` writes vbsum902.json.
- `time902.py`: clip times, the stages + 8 steps reconcile, the fourth dense step's cost beside 863's step times
  (fasth3-reconcile bucket); writes time902.json.
- `page902.py`: the two page fragments top902.html and data902.html in the data folder; `tt-project/t863/page863.py`
  puts them into 863's page when they exist (the reading comes from tt-project/t902/reading902.html).
- Printed tables: /home/smarton/fasth3/data/t902/post/{time,vbsum,page}.txt; logs post/{export,frames,score}.log.
  End marker: /home/smarton/fasth3/data/t902/post.done ("<rc> <score lines left>"); the job's rc is
  tt-project/state/runs/3273/post902b.rc (a first start, `post902`, was stopped
  after 1 min and started again with result reports for order o93: `ttp progress report result`).
- Self-test of all of these on 863's clips as stand-ins (27 Nov, 18:00 PST): export902 gave 863's fox numbers again
  (-1.0 and -0.4 LU after export, loud moments -2.7 and -1.9 dB); time902 gave 863's steps (dense 1046 ms, sparse 751 ms).
- Wake probe: `bash tt-project/t902/probe902.sh` (0 when post902 ended, the chain failed or stopped for a device
  fault, or at 21:30 PST 11-27).

## Next step (the wake)

1. Read `chain902.results`, /home/smarton/fasth3/data/t902/post.done and post/*.txt. A failed job: quote the last 20
   lines and the first error line of /home/smarton/fasth3/data/t902/out/v1/batch/run.last.log (`tt-device-mcp logs <id>`)
   before naming a cause. Scores still missing: rerun `bash tt-project/t902/post902.sh` detached (it resumes).
2. Look at the strips and full frames in png902/ (visible artifacts or tile seams fail).
3. Write `tt-project/t902/reading902.html`: does 3 dense steps hold on the new prompts (LU after export, loud-moment
   level, loud-to-background range, clipping); what the fourth dense step buys and costs per 6 s clip; the preset to
   recommend; the reconcile line; the gap line for the 10 s clip against 3.7 s (gap table:
   /home/smarton/fasth3/private/gap-table/index.html; the preset's 10 s cost is another task's measurement).
   Update the "Evidence limits" sentence of tt-project/t863/reading.html to point at the update.
4. `python3 -I tt-project/t902/page902.py && python3 -I tt-project/t863/page863.py`; check the page; tp-commit;
   `ttp obligation progress o93` with the page; the hand-off (table per prompt and seed, page path, recommendation,
   follow-ups incl. the preset change for sulphur if the verdict passes; no_push).
