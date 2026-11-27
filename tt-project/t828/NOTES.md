# t828 notes (run 3132, state 08:30 PST 11-27)

Sheet: /home/smarton/fasth3/private/sol-sheet/index.html (png/, thumb/, mp4/ beside it). The verdict is the user's
(message id 1143): the page, these notes and every message show numbers and what the frames show, nothing more.

## State
- 12 of 16 cells are on the sheet (inventory.md). Missing: 10Eros-Max image cells, 6 s and 10 s, seeds 0 and 1.
  The HyperFlow 10 s pairs shown are task 772's; this task remakes them on tree 57a5048bffc1 (chain line hf).
- Looks are written for the 14 cell-arms with final clips (look828.py TEXT; look.json is built from it).
- VBench: task 807's scores for 10Eros-Max 6 s text are on the page (it also scores their motion_smoothness itself);
  every other cell is still to score. `score828` runs detached, 2 lines a round while state/fasth3-score/exabox-off
  exists, through harness/bin/fasth3-score only (4 places for all tasks).

## Detached jobs of run 3132 (state/runs/3132/)
- chain828 (`bash t828/chain828.sh`): lines v1main (10Eros-Max: 10 s text, 6 s image, 10 s image), hf (HyperFlow
  10 s text and image, dense+hf), v1second (10Eros-Max 10 s c@1.97). After each job: a line in chain828.results,
  then refresh828.sh (sheet828.py for new clips, look828.py, page828.py). Ends with chain828.done.
  Check: `harness/bin/ttp detach --check state/runs/3132/chain828.rc`.
- score828 (`bash t828/score828.sh`): check `harness/bin/ttp detach --check state/runs/3132/score828.rc`.
- If either is gone without its end marker: relaunch the same script with
  `ttp detach --step none --idle-ok "waits on the blx04 broker" chain828 -- bash t828/chain828.sh` (chain_job adopts
  a job it had submitted) or `ttp detach --step none --idle-ok "waits on the 4 shared scoring places" score828 -- bash t828/score828.sh`.

## Findings
- Job 828 (blx04, 212.9 s, exit 1): the 10 s text cell finished all its gens (12 lines in results.jsonl), then the
  first 6 s gen in the same process died with `RuntimeError: audio CCL is not prepared for this decoder/shape; warm
  before capture` (vocoder_ltx.py:497). One job process runs one clip length. test_t828_drive.py now ends cleanly
  at a change of length; the chain's resubmits do the next length. Broker health after the job: all 32 chips fine.
- Timing, 10Eros-Max 10 s text (job 828, timed gens): dense 16.885 s = to step 1 2.268 + steps 2-8 13.142 +
  after 1.475; card13 13.837 s = 2.227 + 10.164 (step 2 dense 1876.7 ms, steps 3-8 about 1381 ms) + 1.446. mp4
  export is outside the timer.
- Grid check (gridcheck828.py -> /home/smarton/fasth3/data/t828/gridcheck.json): the dense clips have a 16 px
  block-edge ratio above 1 themselves (mp4 macroblocks). For 10Eros-Max card13 and the HyperFlow image cells the
  luma step ON the 16 px lines is the same in Sol as in dense (about 1%), and the step inside the blocks is 1-4%
  lower. At c@1.97 every step is 3-9% lower. On the HyperFlow text cells Sol has 4-7% larger steps on and off the
  lines alike (different content).

## Next wake
1. `python -I t828/cells828.py`: which cells came in; `cat t828/chain828.results`. For a failed job: last 20 log
   lines and first error line (`tt-device-mcp logs <id>`).
2. Rerun the grid check: `ttp detach --step none gridcheck828 -- harness/bin/fasth3-cpu <python> -I t828/gridcheck828.py`.
3. View the look tiles of each new cell-arm (/home/smarton/fasth3/data/t828/look/<cell>_<arm>/, six PNGs), add its
   text to look828.py TEXT under `<cell>_<arm>@<source>`, then `bash t828/refresh828.sh`.
4. All 16 cells in from final sources: second `ttp notify` (full sheet up, the path), `ttp obligation receipt o144`.
5. Update status.html (temp file + rename), commit with tp-commit, hand off.

## Run 3165 (09:27 PST 11-27): full sheet up; msg 1179 additions made; VBench still scoring

- All 16 cells in from final sources (inventory.md): blx04 jobs 828, 839, 841, 842, 844 (chain828 ended, chain828.done). 28 looks written.
  Second notify sent, o144 receipt given.
- Msg 1179 (order o152) additions, on the page: audio quality per clip (audio828.py -> /home/smarton/fasth3/data/t828/audio.json,
  tracks in sol-sheet/audio/), eyes verdict per cell and arm (eyes.json: user, fail, borderline, remark), spot crops (spot828.py ->
  sol-sheet/spots/), cosine relabelled "first pass only". Run audio828.py and spot828.py through harness/bin/fasth3-cpu.
- Findings so far: eyes: card13 7 pass + 1 borderline (6 s text seed 1, slightly softer fur); hf 8 pass; c@1.97 fails both 6 s text
  cells (softer), passes the other 6; d2 passes 4. Audio: no clipping, peaks far from full scale; 10Eros-Max Sol quieter than dense in
  all 16 pairs (card13 mean -3.7 LU); HyperFlow hf mixed (mean -1.1 LU). Cause of the 10Eros-Max level drop not looked into.
- VBench: scored = 10Eros-Max 6 s text (task 807's) and HyperFlow 6 s text seed 0 (fast three). In flight: scorex828.sh (detached as
  score828x in run 3165: 68 lines on exabox, Slurm 241679 and 241680, pending at 09:19 PST) and score828.sh (run 3132, blx04, 2 lines a round).
- Next wake: read t828/refresh.log and the VBench cells (python -I t828/cells828.py), run bash t828/refresh828.sh, write the final
  16-cell table (eyes, VBench against dense, audio) and the line "holds up the same way", update status.html, commit, hand off.

## Run 3208 (15:20 PST 11-27): scoring complete, final table on the page: task finished

- Scoring ended 11:30 PST: scorex828 68 of 68 lines (exabox Slurm 241679, 241680), score828 round 2 six lines (241684). All 44 clips
  have the four VBench dimensions. Both detached drivers exited 0; nothing of this task runs any more.
- New: final828.py (reads eyes.json, the VBench logs and task 853's /home/smarton/fasth3/data/t853/export853.json; writes nothing).
  page828.py shows its block() under the status box (summary table: every pair by eyes, VBench against dense, audio raw LU, audio after
  export, task 853's verdict; links to task 853's two pages) and a column "Audio after sulphur's export" in the main table.
  `python -I t828/final828.py` prints the same as text. Audio was not measured again (coordinator update 10:40 PST).
- VBench rule (final828.py docstring): a dimension is "lower" when Sol is below the dense clip of the same seed by more than the two
  dense seeds differ in that model and job type (the larger of 6 s and 10 s). Image jobs share first and last frame, so their dense
  seeds differ far less (10Eros-Max imaging: 0.0009) than text jobs (0.0201).
- Result, main arms. 10Eros-Max card13: eyes 7 pass + 1 borderline (6 s text seed 1); VBench lower on imaging_quality in the 4 image
  cells (-0.5% to -1.3%; lower in 7 of 8 cells, mean -0.0044), text cells within the dense seed spread; audio after export still
  quieter in 8 of 8 (task 853). HyperFlow hf: eyes 8 pass; VBench within the dense seed spread in 7 of 8 (6 s image seed 0: motion
  -0.0005; motion lower in 8 of 8 cells, mean -0.0007); audio after export level in 3 of 8.
  Second arms: c@1.97 eyes fail both 6 s text cells (softer), VBench lower on imaging in the 4 image cells (-0.9% to -2.9%), audio
  quieter 8 of 8; d2 eyes 4 pass, VBench same, audio quieter 4 of 4.
- These are cell results for the user's own verdict; no line here says what a model does next.
