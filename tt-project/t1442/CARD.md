# Task 1442: the cards' settings beside what each arm runs (cards read 10:21 PST 12-07)

Nothing here is a measurement. The 10Eros-Max block of `tt-project/t1422/CARD.md` still holds (the two-pass
workflow, the 8stepTurbo line); this file adds the full-steps file and the two step adapters.

## Sources (read on 12-07 through a web fetch; quoted phrases are the cards' own)
- 10Eros-Max: https://huggingface.co/TenStrip/10Eros-Max (card and file list).
- HyperFlow: https://huggingface.co/VideoRebirthAI/hyperflow; its loader repo https://github.com/Video-Rebirth/hyperflow
  (cited by the card, not read here); it cites AnyFlow (https://github.com/NVlabs/AnyFlow) and Sol-Attn
  (https://github.com/NVlabs/Sana/tree/main/techniques/sparse_backends). No paper of its own: "Training code is not
  part of this release."
- LightX2V adapter: https://huggingface.co/lightx2v/Minimax-h3-Turbo (holds
  `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors`, 1.38 GB). The card points to
  https://github.com/ModelTC/Minimax-H3-Turbo and
  https://github.com/ModelTC/LightX2V/blob/main/scripts/minimax_h3/README.md for settings (not read here). No paper.
- Base model: https://huggingface.co/MiniMaxAI/MiniMax-H3 and https://github.com/MiniMax-AI/MiniMax-H3.
- Not read: the two GitHub repos above; the 4-step settings of the LightX2V file come from the tree
  (`models/tt_dit/pipelines/minimax_h3/weights_minimax_h3.py`, `ADAPTER_VIDEO_SHIFTS`: video shift 6.0 "at its
  vendor's recommendation") and from serving (`ltx_server/h3.py`, `TURBO_VIDEO_SHIFT = 6.0`).

## What the cards say
- 10Eros-Max, the non-turbo file: "\"raw\" version is non-turbo for use with pika or other turbos." Steps, sampler,
  shift and CFG for it: not stated. LightX2V and HyperFlow are not named; a strength for a turbo adapter is not
  stated. (For beta_6: "4step turbo loras can be run on top of it".) "Normal H3 loras at high rank on attn will work
  poorly" on v1. The 8stepTurbo files: "12/3 shift, 8 step Euler/Simple or Er/SGM"; "The 8 step turbo covers 6-12
  steps".
- HyperFlow: "8-step LoRA for MiniMax-H3, obtained by data-free flow self-distillation"; "8 forward passes on a fixed
  sigma grid stored in the file"; "video shift 12, audio shift 3"; "Do not pass `num_inference_steps`"; two-time
  `(t, r)` conditioning; "Not a generic LoRA" (its own loader). CFG and strength: not stated. Finetunes: not stated;
  "the base model is the only teacher".
- LightX2V: the card gives no steps, shift, sampler, CFG or strength for the 4-step file ("4step" and "768p" are
  only in the file name); `base_model: MiniMaxAI/MiniMax-H3`; finetunes: not stated.

## What each arm runs, and why it differs
| arm | recipe | against the cards | reason |
| --- | --- | --- | --- |
| L | 50-step file + LightX2V fl2v 4-step v1.3 at strength 1.0, 4 Euler forwards, shifts 6.0 / 3.0, serving's speed switches (QKV hifi2, AGMM balanced, FF-up lofi, SDPA lofi), decode overlap 32 | the 10Eros-Max card allows "other turbos" on the raw file and names none; the LightX2V card states no settings | steps and shift as the tree and serving run this adapter on base H3; strength 1.0 as the spec orders |
| Lo | L with AGMM accurate, FF-up, SDPA and QKV hifi2, overlap 64, step cache off, assemble-beside-decode off | same | shows what the speed switches cost under the adapter |
| H | 50-step file + HyperFlow v1.0 at strength 1.0, 8 forwards on the file's own grid, shifts 12 / 3, dense, the tree's accurate matmuls | as the HyperFlow card orders for base H3; the card says nothing on finetunes | as HyperFlow on base H3 is served |
| S | the served low-step file, 4 Euler forwards, one pass | 4 forwards on an 8-step file (card: 8 steps, or its 8+3 two-pass) | what serves stream clips today (task 1422's clips) |
| 50 | 50-step file alone, 49 forwards, no CFG | the card gives no step count | the dense line (task 1422's clips) |

All arms: the 50-step file as a regular H3 folder by task 1123's recipe (its AdaLN refit to about 1e-3 and base H3's
time embedder), dense attention (the card's VSA is CUDA only), no video super resolution, no film grain, the
original files, the tree's request form (task 1380: the pictures in the prompt).

## Differences that are not an arm
- CFG: no card states one; every arm runs without it (the adapters are distilled to run without).
- Adapter strength below 1.0 on the finetune: no card states one; the spec orders 1.0. A lower strength is a
  candidate next arm only if L or H shows the adapter overriding the finetune's look.
- HyperFlow's own loader and the diffusers pipeline: we run the tree's port (task 1123 checked it on base H3).
