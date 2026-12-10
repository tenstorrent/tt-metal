# Task 924, first device stage of the Sol-H3-VAE decode port: the rule, written before any device job

Written 05:30 EST 2026-12-10, before the first device job of this port (none ran on 11-28: chain924.log holds 43
refused submits and no job id). It is not rewritten after the rows are read.

## PCC line

- Reference: the official Sol-H3-VAE decoder on CPU (`sol_h3_vae/model.py`, float32), stage dumps by `ref924.py`:
  the tokens after each of the 24 layers and the pixels.
- A stage passes at PCC 0.99 or more against its CPU dump. Stages: layers 0-23 (tokens `x`; the globals `g` are
  listed beside them) and the pixels.
- A stage under 0.99 is named with its number. One fix try; if the stage still misses, the stage ends with a report.

## Stop line

- Decode seconds: steady decodes of both decoders on the same 10 s 1344x768 latents (243 frames) in one job on
  yyz2-d30u08, alternating blocks, each process's first decode of each decoder left out, Sol's upload read apart
  from its mesh pass, the 1-minute host load beside each block.
- Saving = today's decoder's median whole decode minus Sol-H3-VAE's median whole decode (upload + mesh + read-back +
  host assembly: what a request waits for).
- A saving under 0.5 s a 10 s clip ends the stage with a report. So does a 243-frame clip that does not fit the
  chips' memory.

## What this stage never decides

- Nothing lands from it. H3_VAE_SOL goes on for no cell before a look at the pairs by the user's side and VBench
  not worse than today's decoder. PSNR, frame PCC, flicker ratio and the background-kept share are first-pass rows.
- At most 6 device jobs, each at most 600 s.
