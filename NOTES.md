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
