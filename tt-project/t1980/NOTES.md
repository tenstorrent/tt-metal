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
