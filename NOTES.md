# Task 2003: Flash sound, measured per stage

Run 8063, started 12:3x PST 12-16. Rows promised in chat c3897f6 for about 14:15 PST.

## Depart line (written before any row was read; never rewritten)
A stage departs when a band is 1.5 dB or more off its reference arm, or samples clip, or words understood drop by 0.03 or more.

## Step 1: served Flash forms (serving h3.py FLASH_*, our pipeline_minimax_h3_flash.py), read 12:57 PST
All forms: one Flash DiT per task (t2va = fl2va_bf16, ref2va = ref2va_bf16), no CFG or audio guidance in the pipeline,
MiniMaxH3Scheduler at the base shifts (flow step), sigma grid per forward count, audio steps through its own schedule in
the same forwards as the picture (also across the low-res first stage), sound decoded after the last forward.
- default (6 forwards, h3-hyperflow-flash: t2v, i2v, first+last): grid 1.0,.825217,.471725,.147401,.049626,.015517,0;
  serving's text speed default: 1 low-res first forward (picture only), Sol-Attn on; first+last adds T2 sparse only where H3_FLASH_T2_FL=1.
- quality fast (4 forwards, FLASH_STEPS_ENV=4): grid 1.0,.681872,.205019,.036496,0; dense, low-res 0 ("lowres" variant: 1 low-res forward at 2/3 for text).
- stream: no recipe of its own; a realtime job of the above (6, or 4 with fast).
- voice (h3-hyperflow-flash-r2v, task ref2va, "high" only): 6 forwards, same grid, low-res 0, Sol-Attn 0; adds the voice as
  audio-condition rows (num_condition_audio_rows) and the picture reference.

## Progress (12-16 13:10 PST, run 8063)
- Drivers in tt-project/t2003/: drive2003.py (per-step audio latents, (a)/(b) decode, float wave peak), job2003.sh (blx04), run2003-box.sh (c21u08), stage2003.sh (stages tree on c21u08, detached, waits on the copy lane).
- blx04 lint refused (another owner's job waits): default and fast forms go to c21u08; voice stays on blx04.
- No device job run yet. Next: stage done -> job.env on c21u08 -> device-lint -> send.sh run default, then fast; voice on blx04 when its queue clears; CPU metrics on c31u02.

## 13:20 PST 12-16 (run 8063)
- Tree used on c21u08: existing tree-b8e76868a126 (stage2003 tree copy not needed; it may still run, harmless). Drivers + job.env staged in /mnt/raid/smarton/fasth3-c21u08/t2003.
- default form: broker job 304 (tag default1), running at 13:12. fast form queued (tag fast1, detach t2003-fast). voice: chain2003.sh waits on blx04 lint (another owner's job queued).
- Outputs: c21u08 t2003/out/<form>/ (dec-a-wave.npy, dec-b-wave.npy, stages.json); copy back for CPU rows with metrics2003.py (python -I, run on c31u02).
- Fact so far: task 1808's a2 s42 audio.npy: peak 1.0, 90 samples at full scale, -12.4 LUFS; the 1979 "raw" wav is 3.0 dB lower (-15.4 LUFS, peak -3 dBFS). Authors' BigVGAN decoder ends with a clamp to +-1 (ref1980.py:8): the clamp alone is not a departure; the level is the question.
- Next: collect rows (stages.json, metrics), then card-recipe arm + full H3 50 steps + the table-floor / LoFi / low-res arms in one job each; ROWS.md in /home/smarton/fasth3/private/audio-flash/.

## 14:25 PST 12-16 ROWS default (seed 42, t2va default 6 fw, low-res 1, c21u08 job 304, tree b8e76868a126)
- one denoise call, audio sigmas 1,.934,.728,.342,.135,.045,0; audio stepped at all 6 forwards; low-res stage does not step sound (lowres-out = initial noise).
- returned latents == last forward (max abs diff 0.0); (a) and (b) wave bytes equal (sha 236bb01eb9312565). No dropped pass.
- 10.12 s, peak 0.837 (-1.55 dBFS), 0 samples >=1.0, LUFS -16.5, side/mid -20.5 dB whole, -12.4 (1-2k), -12.7 (2-4k), floor -77 dBFS.
- Not hot: Steve's voice clip (ref2va) is -12.4 LUFS, peak 1.0, 90 samples at full scale. The hot level comes with the voice form.
- Files: /home/smarton/fasth3/data/t2003/default/. Words/likeness: still to read (CPU).
- fast: c21u08 job 308 queued 21:11 UTC. voice: blx04 chain retrying (blx04 busy with other owners' jobs); c21u08 has no ref2va_bf16.
