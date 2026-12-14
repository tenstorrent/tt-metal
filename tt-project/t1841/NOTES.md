# Task 1841: Flash with a reference voice against the authors' code

Goal: is Flash not holding a reference voice (likeness 0.518 / 0.579 / 0.563, line 0.68, task 1808 arm a2) the
model's own limit or a fault of our port? The authors' code on CPU from the same start noise, compared after
forward 1 and at the end. no_push: measurement and notes only.

## Facts (2026-12-13, PST)
- Arrangement = task 1808 arm a2: Flash ref2va, 243 frames, 1344x768, 6 forwards dense
  (MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0), references = [first.png as a plain picture reference, voice.wav],
  no start/last picture, prompt.txt, seed 42. Our clip on record: project host
  /home/smarton/fasth3/data/flash-voice-arms/out/vpic/a2/s42 (noise sha rows in results.jsonl: video
  86f4a49fd5b0211e64e8, audio 0373310fab9b8f55dd36, sheet 38047242dbec3c7ca41e).
- Box (update of 21:10 PST, message 5636): yyz2-d30u08. Weights /mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16,
  inputs /mnt/raid/smarton/fasth3-t1793/in/voice (sha256 list in/SHA256SUMS.in), lane /mnt/raid/smarton/fasth3-d30u08
  (models/minimax-h3, build-a29b7b89691c). Dump job under `ttp lock yyz2-d30u08` (no broker there); render on CPUs
  32-55, nice 19, under `ttp lock --cpu yyz2-d30u08`, unless the drift task holds them.
- Authors' ref2va path: cli.py (--reference, load_references), pipeline.py (component transformer_ref, weights
  subfolder ref2va_bf16), blocks.py (flash_blocks("ref2va")). Wrapper base: tt-project/t1517/ref1517.py.
- Rig to copy: task 1792's stage on the project host /home/smarton/fasth3/data/flash-authors-ref/stage/fasth3-t1792.

## State
- 21:02 DUE note posted. 21:12 update acked (move to d30u08). Nothing on any box yet.

## Next step
1. ref1841.py (wrapper with --reference), noise by the a2 rule on the project host (sha-checked), text state.
2. Rig + venv on d30u08 in /mnt/raid/smarton/fasth3-t1841 (ledger entry), start the render detached.
3. Dump job of our port (per-forward outputs) on d30u08, forward-1 compare, then the full run and its likeness.
