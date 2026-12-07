# Task 1422: the model card's settings beside what each arm runs (from records, 00:05 PST 12-07)

Nothing here is a new measurement. Each line names the record it comes from; the numbers are other tasks' and are
quoted only as the reason an arm differs from the card.

## Sources
- 10Eros-Max card: https://huggingface.co/TenStrip/10Eros-Max (read by task 1123, `tt-project/t1123/NOTES.md:647`).
  Its workflow file `H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json` is read in `tt-project/t1342/ref1342.py` (header).
- Base model: https://huggingface.co/MiniMaxAI/MiniMax-H3 and https://github.com/MiniMax-AI/MiniMax-H3
  (`tt-project/t1150/drive_t1150.py:80,83`); ComfyUI files: Comfy-Org/MiniMax-H3 (`tt-project/t1342/fetch1342.sh:8`).
- Not in our records: the CFG value for 10Eros-Max, the upscaler's own repo, a Civitai page.

## What the card says
- Turbo files "have a hybrid turbo delta fusion baked in"; "12/3 shift, 8 step Euler/Simple or Er/SGM" for the
  8stepTurbo versions; for beta_5 "Euler/simple 4-8 steps" and "res_multistep/simple 6-8 steps (my go-to for best
  motion quality)". Steps for the non-Turbo (full-steps) file: not stated.
- The card's two-pass workflow: shift 12/3; pass 1 LCM, simple grid, 8 steps at 896x512; the learned latent upscaler
  (`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`); pass 2 LCM, linear_quadratic grid, 3 steps at denoise
  0.3 at 1344x768; text-only prompt with the picture as the guide at frame 0; sparse attention (VSA 10%, CUDA only);
  video super resolution x1.3 and film grain after the decode; quantized files.

## What each arm runs, and why it differs
| arm | recipe | against the card | reason |
| --- | --- | --- | --- |
| S | one pass, 4 Euler forwards at 1344x768, v1t (the low-step file), serving's switches | 4 forwards on an 8-step file (the card: 8 steps Euler/simple, or its 8+3 LCM two-pass); no second pass; low-fidelity matmuls | what serves stream clips today; the card's 8+3 was 14.05 s against 9.27 s (`tt-project/t1249/TABLE-SPLIT.copy.txt:88`), over the 8.0 s target |
| F | 3 Euler forwards at 2/3 size, the card's learned upscaler, 1 Euler forward at full size | the card's two-pass shape with 3+1 forwards for its 8+3, Euler for LCM | the only measured cut under 8.0 s (7.10 s against 9.97 s, coordinator's decision of 08:22 PST 12-05) |
| 5 | one pass, 5 Euler forwards at full size | 5 forwards on the same 8-step file, no second pass | the full-size line for F at about the same detail budget |
| 50 | v1n (the full-steps file), 49 forwards, no CFG | the card gives no step count for this file | the full-steps line; no CFG as the task's spec orders (our records hold no CFG value for this file) |
| O | S with all-gather matmul accurate, FF-up, SDPA and QKV HiFi2, decode overlap 64, step cache off, assemble-beside-decode off | closer to the card on matmul fidelity | shows what the speed defaults cost |

All arms: dense attention (the card's VSA is CUDA only), no video super resolution, no film grain, the original
(not quantized) files, the tree's request form (task 1380: the picture in the prompt, where the card's workflow is
text-only). Earlier record of the same differences:
`tt-project/t1380/message-final.md:88,92`, `tt-project/t1123/NOTES.md:634,647`.

## An arm this task does not run
The card's own 8+3 LCM two-pass on the stream request (plan token `ex4fl-10-f8r3-2p-s<seed>`, about 14 s a clip) is
not among the spec's arms. If F misses a pass line that 5 and 50 hold, it is the first candidate for "the cheapest
arm that holds it" after arm 5, and would be a follow-up of its own.
