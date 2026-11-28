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

## Next step

When the chain has ended (`chain902.done` holds 0 and `chain902.results` shows no entries left): the audio export
through sulphur's audio_limit.py, the tables per prompt and seed, the times, the side-by-side look and VBench
(only through fasth3-score), then the new section on 863's page and the hand-off. A failed job: quote the last 20
lines and the first error line of run.last.log before naming a cause.
