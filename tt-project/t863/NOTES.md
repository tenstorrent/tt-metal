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

## Next step
State at 16:05 PST: job 890 queued on the blx04 broker behind sulphur's serving worker (job 889, a user job: it goes
first). The page exists with job 883's 22 clips and `reading.html` (written reading; it has a `<!--NS-->` mark where
the no-sinks paragraph goes, and its speech/music paragraph does not yet cover the 3-dense-step arm).
After job 890 ends (`chain863.results` has an `all.2` line; `ttp detach --check state/runs/3210/chain863.rc` exits 0):
1. Rerun export863.py, latent863.py, speech863.py (run forms above).
2. Read the ns arm (fox: loudness after export, latents against dense, kept share for audio rows without sinks, step
   times) and d3 on ex1, ex3, ex5, music (level? same words?). Fill the `<!--NS-->` paragraph and the d3 sentence in
   `reading.html`; adjust the proposal if d3 is not level on speech or music.
3. Run page863.py, check the page (every mp4 exists), commit with tp-commit.
4. `ttp obligation receipt o100 "<page path, commit>"`, write result.json (PST times; cells; no_push).
If job 890 fails: quote its last 20 log lines and first error line; report what exists (cell cause_nosinks unrunnable).
Side fact for the hand-off: the per-prompt-length compile under Sol is known and fixed by #822's 08faf0b67c09, which
is not in the tree these clips ran on (57a5048bffc1) and not on origin/ltx-rt.
