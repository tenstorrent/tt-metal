# t395: is the t2va seed-4 double fox from the Turbo adapter, the model or the TT port?

## Setup
blx01 tree /var/tmp/fasth3/t288/b @ 931b486dce (same as #394), t2va 1344x768, 124 frames (5 s), 4x8,
CALIBRATED_FOX_PROMPT, seed 4. Base MiniMaxH3Pipeline, no adapter, at the base model's own working point:
50 steps (49 forwards, guidance-distilled so no CFG), video shift 12, audio shift 3 (Turbo 768p ran 6/3).
Same initial noise draw as the Turbo t2va run (same draw order for t2va). test_t395_base_seed.py is
copied into the tree only for the job (run395.sh removes it on exit). Weight cache: the existing
transformer_resident_adaln entry (dit_fsdp=False), so no cold conversion.

## Status
- 2026-10-10 23:30 PDT: chain395.sh (detached, run 1499) submitted blx01 job 652 (queued behind ltx-host 651).
  It waits, takes stills at 0/1.5/2.5/3.5/4.5 s, md5-copies mp4/stills/log into tt-project/t395/{mp4,stills,logs},
  deletes /var/tmp/fasth3/t395/out_* on blx01, retries once on failure. Last line of chain.log: T395_CHAIN_DONE <rc>.
- Step 2 (non-TT reference) skipped: no GPU on any box, and a CPU DiT run (50 blocks, ~37.7k tokens, 4+ forwards
  plus VAE) would take most of an hour on all 64 cores of a box serving live LTX.

## Next
Read chain.log. If PASS: make sheet_s4_base.jpg (2x2 of 1.5/2.5/3.5/4.5 s), compare with
tt-project/t394/stills/sheet_s4.jpg. One fox in base -> adapter (or its application); double fox in base ->
model/port, not the adapter. Then delete /var/tmp/fasth3/t395 on blx01 (scripts only after outputs).

## Result (2026-10-10 23:40 PDT)
blx01 job 652 PASSED (process wall 247 s; steady 1220 ms/step at the 900 MHz clamp, relative only). No drops.
Base pipeline, seed 4, no adapter: one clean fox, side view, in every still (0/1.5/2.5/3.5/4.5 s),
stills/sheet_s4_base.jpg. Turbo seed 4 (#394, tt-project/t394/stills/sheet_s4.jpg): two overlapping foxes.

Verdict: the double fox comes with the Turbo 4-step adapter path (the adapter itself or how it is applied:
weights merge, shift 6/3, 4-step schedule), not the base model or the TT port's DiT, which runs the same
blocks and produces a clean fox from the same noise draw. Caveat: base and Turbo give a different scene
from that noise (side view vs frontal), so this is a per-sampler verdict, not a pixel-level match; a port bug
that only shows under the Turbo weights is not strictly excluded. Non-TT reference skipped (no GPU).
blx01 cleanup done: /var/tmp/fasth3/t395 and the empty h3_t395_artifacts dir removed.
