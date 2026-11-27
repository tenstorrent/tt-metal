# t863 notes

Task: 10Eros-Max Sol audio: why sound events weaken, and speech/music prompts through sulphur's export.

## Device side (blx04 broker, chain863)
- Driver `test_t863_drive.py` (copied into `worktrees/t863` per job, removed after), job script `run863.sh`, chain
  `chain863.sh`, submit `blx04-submit.sh`. Code: `worktrees/t863` at COMMIT.t863 (the tree #828 ran), binaries from
  `worktrees/t772`. Data: `/home/smarton/fasth3/data/t863/out/v1/<arm>/`, job logs in `out/v1/batch/run.log`.
- Plan (one line, resubmitted while entries are left): dense:fox, card13:fox, d3:fox, dense:ex1+ex3+ex5+music,
  card13:ex1+ex3+ex5+music, ns:fox; seeds 0 and 1; 6 s text jobs (158 frames, 1344x768, 8 forwards).
  Arms: card13 = dense steps 2, dense layers 0, tau 1.13, sinks on; d3 = card13 with 3 dense steps; ns = card13
  with H3_SOL_SINKS=0.
- Prompts: `prompts.json` (from `prompts863.py`): fox = the Sol sheet's; ex1, ex3, ex5 = sulphur's comparison set
  6 s text jobs (speech), rendered with sulphur's motion clause as its pipeline would; music = this task's own
  prompt (the set has none with music).
- Per gen: `<prompt>_s<seed>.mp4`, `.npy` (waveform), `.lat.npz` (audio latents before step 1 and after each step,
  final audio and video rows, step coefficients). `probe/<arm>.npz`: block masks of the Sol arm's cold gen.
- Chain state: `chain863.state`, `chain863.results` (one line per job), `chain863.done` (exit code at the end).

## Next step
See the end of this file (updated before each wait).
