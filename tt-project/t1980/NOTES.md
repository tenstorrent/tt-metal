# Task 1980: audio artifacts (underwater, distorted speech)

Run 7965 (started 08:48 PST 12-16). Obligation o1043: export-path receipt filed 09:03 PST; stage-match due 10:15 PST.

## Check A (export): DONE, 15 min (08:48-09:03 PST), note 'ROWS audio export'
- Vocoder makes 32 kHz stereo fp32; the +-1 clamp is also in the authors' code. No resample. Gain exact. Limiter 0% at
  Flash's level; on the ErosMax fast clip (-15 dB lift) it turns down 5.28% of samples by at most 3.25 dB, band levels
  within 0.23 dB. AAC 192 kb/s correlation 0.9995 (Flash), 0.9992 (ErosMax); 0 clipped. No step low-passes, resamples
  or clips.
- Pairs: /home/smarton/fasth3/private/audio-artifacts/export/ (flash-voice-a2-s42-*, erosmax-fast-line25-s43-*).
- Scripts: export1980.py, bands1980.py.

## Check B (stage match): chain running since 09:19 PST
- Kit: drive1980.py (wraps tt-project/t1966/drive1966.py; saves lat-N.npy, proj-N.npy, wav-served-N.npy,
  wav-replay-N.npy, wav-untraced-sSEED.npy, stages.json), run1980.sh <budget> <erosmax|old10eros> <seed>,
  chain1980.sh, blx04-submit.sh, env1980.yaml, unset.inc. Staged in /home/smarton/fasth3/data/t1980/job/.
- Chain: `ttp detach chain1980`, rc file tt-project/state/runs/7965/chain1980.rc, log
  /home/smarton/fasth3/data/t1980/chain.log, steps chain-steps.log. erosmax first, then old10eros (seed 43, prompts/long.txt).
  At 09:18 PST the lint answered 75 (another FastH3 job on blx04): chain_job waits for the slot itself.
- Outputs: /home/smarton/fasth3/data/t1980/out/<model>/ (stage npy files, audio-<arm>-s43.npy, clip-<arm>-s43.mp4, run-*.log).
- H3 has no mel stage: the stages are latents -> dec_in_proj (32 -> 2048) -> BigVGAN waveform (800 samples a latent).

## Next step
1. Authors' fp32 decode on yyz2-c31u02 from lat-0.npy (ComfyUI comfy/ldm/minimax/audio_vae.py; paths from
   tt-project/t1841/ref1841.py): dump its dec_in_proj output and waveform. Script ref1980.py.
2. Rows (stages1980.py): per stage correlation, mel error dB (mean, per band), log-spectral distance, energy above
   4/8/12 kHz; first departing stage or none. Pairs (ours | authors', same loudness, 32 kHz, 16-bit) under
   /home/smarton/fasth3/private/audio-artifacts/stages/.
3. `ttp note "ROWS audio stages: ..."`, `ttp obligation receipt o1043 "<evidence>" --milestone stage-match`, result.json
   with `message` (the chat answer), cells export, stages-erosmax, stages-old10eros, no_push.

## Check B result (09:30 PST 12-16): no stage of our audio decode departs

Time: 27 min (09:03-09:30 PST). Device jobs on blx04 through the broker: 089 (ErosMax fast, 09:19:57-09:21:58 PST)
and 093 (old 10Eros, 09:22:05-09:24:06 PST), both exit 0, seed 43, 10 s 1344x768, spoken line of prompts/long.txt.
Authors' code: official Diffusers `AutoencoderKLMiniMaxH3Audio`, fp32, torch 2.14.0 CPU, on yyz2-c31u02 (venv and
model folder of task #1895; weights sha256 52c59e67... and config sha256 9a3c645f... equal to ours), on the same
denormalized latents (2, 32, 405) our device decoder got. Scratch folder on that box removed.

| stage | ErosMax fast | old 10Eros |
| --- | --- | --- |
| dec_in_proj (device vs authors'): residual | -70.1 dB, max diff 0.0008 at rms 0.23 | -70.1 dB, max diff 0.0007 |
| waveform (device vs authors'): correlation, residual | 1.00000, -65.2 dB | 1.00000, -63.0 dB |
| max sample diff | 0.0026 | 0.0042 |
| mel error mean (0-1 / 1-4 / 4-8 / 8-16 kHz) | 0.074 dB (0.031 / 0.072 / 0.094 / 0.117) | 0.070 dB (0.025 / 0.067 / 0.091 / 0.117) |
| log-spectral distance | 0.132 dB | 0.131 dB |
| energy above 4 / 8 / 12 kHz, ours | -16.9 / -24.7 / -38.4 dB | -18.2 / -22.1 / -37.3 dB |
| energy above 4 / 8 / 12 kHz, authors' | -16.9 / -24.7 / -38.4 dB | -18.2 / -22.1 / -37.3 dB |
| peak, ours / authors' | -0.65 / -0.66 dBFS, 0 samples at full scale | -0.71 / -0.71 dBFS, 0 |
| worst 0.5 s window residual | -39.2 dB (at 9.5 s) | -35.5 dB (at 1.0 s) |
| trace replay, and decode with the trace off | bit-identical to the served decode | bit-identical |
| pipeline result vs decoder output | identical (max diff 0.0) | identical |
| loudness of the pair | -13.6 / -13.6 LUFS | -15.6 / -15.6 LUFS |

- Denormalization before the decoder: same formula as the authors' (z * std + mean on the channel axis), same config.
- First departing stage: none. The sound Steve hears is already in the audio latents the transformer makes; the same
  latents through the authors' decoder give the same wave. That is task #1981's question (the model), not the decoder.
- Pairs (32 kHz stereo, 16-bit, no gain on either): /home/smarton/fasth3/private/audio-artifacts/stages/
  erosmax-fast-s43-ours.wav | erosmax-fast-s43-authors.wav, old10eros-s43-ours.wav | old10eros-s43-authors.wav,
  rows in erosmax-fast-s43-rows.json and old10eros-s43-rows.json.
- Raw files: /home/smarton/fasth3/data/t1980/out/<model>/ (lat-0, proj-0, wav-served-0, wav-replay-0, wav-untraced-s43,
  audio-*.npy, clip-*.mp4), /home/smarton/fasth3/data/t1980/ref/<model>/ (ref-proj, ref-wav, ref.log).
- Scripts: ref1980.py (authors' decode), stages1980.py (rows and pairs).
- Next step: none for this task; hand off done.
