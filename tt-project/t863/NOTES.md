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

## Jobs (PST, 27 Nov 2026)
- blx04 broker job 883: submitted 15:39:00, ran 15:41:10 to 15:49:30, exit 0. 27 gens: dense and card13 on fox, ex1,
  ex3, ex5, music (seeds 0, 1); d3 on fox. Left: ns:fox.
- blx04 broker job 890: submitted 15:57:22 (after 8 refused submits while #769's and #864's jobs held the FastH3
  place). Runs ns:fox and the extra entry in `plan.extra` (d3 on ex1, ex3, ex5, music: the proposed setting on
  speech and music, beyond the spec's cells).
- Chain: `ttp detach chain863` (log and rc in state/runs/3210/), results in `chain863.results`.

## CPU side
- `export863.py` (sulphur's export, measures, page mp4s) -> /home/smarton/fasth3/data/t863/audio863.json
- `latent863.py` (latents against dense, mask shares, timing) -> latent863.json
- `speech863.py` (Whisper on the exported speech clips) -> speech863.json
- `page863.py` -> /home/smarton/fasth3/private/sol-audio-cause/index.html (reads `reading.html` beside it)
- All through `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I <script>` (speech with HF_HUB_OFFLINE=1).

## Results so far (job 883)
- fox (quiet scene, sound events): card13 exported -2.9 and -7.4 LU against dense, loud moments -7.1 and -12.9 dB,
  background unchanged; d3 exported -1.0 and -0.4 LU, loud moments -2.7 and -1.9 dB.
- speech (ex1, ex3, ex5) and music: dense raw -11.7 to -13.6 LUFS, lift 0 to 0.7 dB; card13 within 0.2 LU of dense in
  8 of 8; Whisper hears the same words from both arms in 6 of 6 speech pairs.
- Latents: card13 is bit-identical to dense through step 2 and parts at step 3; d3 through step 3, parts at step 4;
  the gap about doubles per step. Mask: with sinks on only video-to-video pairs are sparse (20.5% exact); audio
  rows read every full key block exactly; the 32-token tail of each shard (255 video tokens) is pooled for all rows.
- Time, fox, 2 gens per arm: 8 steps dense 8.48 s, card13 6.69 s, d3 6.99 s: one more dense step = +0.30 s.
- Side fact: with Sol on, the first clip at each new prompt length compiled inside the clip (+2.4 to +4.1 s; the
  pre-pass is keyed on the sequence length and the sink count); dense did not.
- Rejected: a linear loudness readout of the latents (R2 0.27 on its own clips, -0.27 leaving a prompt out).

## Results, job 890 (read 16:25-16:40 PST)
- blx04 broker job 890: ran to 16:13 PST, exit 0, 12 gens (ns on fox; d3 on ex1, ex3, ex5, music). 39 gens in all.
- ns (no sinks) on fox: exported -1.7 and -7.8 LU against dense (card13 -2.9, -7.4): no better. Loud moments -4.6 and
  -13.3 dB raw. Mask without sinks: audio rows read 13% of video keys and 95% of audio keys exactly, video rows 44%
  of audio keys; a sparse step 743 ms against 751 ms with sinks. Latents part at step 3 as card13.
- d3 on speech and music: 8 of 8 within 0.2 LU of dense after export (speech -0.03, music +0.05 LU mean), no clipping
  in any of the 32 clips; ex5 seed 1 flagged on loudness range alone (-0.5 LU), as with card13.
- Message id 1248 (Sol on video tokens only): that is the card setting already. One joint attention per block;
  sink_tokens = text, condition and audio rows (origin/ltx-rt pipeline_minimax_h3.py:3498); prefix query rows keep
  every key block (sol_prepass.py:141-148), prefix key blocks kept for every query (sol_prepass.py:149-154). Probe:
  audio>audio, audio>video, video>audio 1.000; video>video 0.205. Remainder: each shard's last part-filled block
  (255 of 47,376 video tokens) is pooled for all rows.
- Time, fox, 2 timed gens per arm (denoise steps only; decode 1.16-1.69 s moves with host load 100): dense 8.480 s,
  card13 6.686 s, d3 6.986 s, ns 6.662 s. Step: dense 1047 ms, sparse 751 ms, first step 1.13-1.16 s.
- Proposal: H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, H3_SOL_DENSE_LAYERS=0, sinks on. No code change.
- Not run: d3 at 10 s (cost estimated +0.49 s from earlier 10 s step times); lip sync by ear; video look of d3.

## Next step
None: the hand-off of run 3236 is final. The ship task measures 6 s and 10 s on its own job.
