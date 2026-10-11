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
