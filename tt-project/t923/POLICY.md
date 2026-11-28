# t923: NVIDIA's Sol-H3 policy beside what ran on TT

`SANA/` is NVIDIA's repo as copied at `tt-project/state/runs/3048/src/sana/models/minimax_h3/` (Sol-H3 folder).
`ours/` is the code the jobs ran: commit 3d02500fd168 (ltx-rt 006e48b30d3 plus task #821's Sol schedule), files
under `models/tt_dit/`. The switches `H3_SOL_DENSE_STEPS`, `H3_SOL_DENSE_LAYERS` and `H3_SOL_SINKS` are not on
ltx-rt yet (only `H3_SOL_ATTN` and `H3_SOL_TAU` are); they come with #821.

## 1. The run NVIDIA timed at 3.732 s, setting by setting

| Setting | NVIDIA (cite) | Ours in this run | Same? |
|---|---|---|---|
| Checkpoint | full MiniMax-H3 + FastH3 Preview v1 adapter, merged (`SANA/Sol-H3/infer.py:34` `--lora-mode` default merged; `README.md:63`) | MiniMax-H3 + `dense-datafree/adapter_model.safetensors` (sha256 4ce198c8...), merged once on CPU | yes |
| Adapter alpha, strength | 64, 1.0 (`h3_runtime/engine.py:277-281`) | 64, 1.0 | yes |
| Size, length | 1344x768, 24 FPS, 243 frames (`engine.py:19-23`) | 1344x768, 24 FPS, 243 frames | yes |
| Steps | 5 scheduler points = 4 forwards (`engine.py:22`), one pass | the bundle's 4 rungs 999, 749, 500, 250: 4 forwards, one pass | yes |
| Scheduler shift | video 12.0, audio 3.0 (`engine.py:267-268`) | 12.0, 3.0 | yes |
| Guidance | none passed (`engine.py:407-415`); the adapter manifest says 1.0 | none (one pass a forward) | yes |
| Attention backend | `sol_bsa` (`infer.py:22-24` default) | Sol route kernel (`H3_SOL_ATTN=1`) | same policy, own kernel |
| tau | 1.0 (`engine.py:330`; `sparse_attention.py:17`) | `H3_SOL_TAU=1.0` | yes |
| Dense forwards | the first 1 (`engine.py:331`; rule `sparse_attention.py:345`) | `H3_SOL_DENSE_STEPS=1` (our default is 2) | yes |
| Dense blocks | blocks 0-1 (`engine.py:332`; rule `sparse_attention.py:349`) | `H3_SOL_DENSE_LAYERS=2` | yes |
| Sinks | prefix: every token in front of the target video (`engine.py:333`; `sparse_attention.py:296`) | `H3_SOL_SINKS=1`: the same range (`ours/pipelines/minimax_h3/pipeline_minimax_h3.py:3718`) | yes |
| Prefix query rows | routed to every K/V block, so exact (`sparse_attention.py:414-416`) | prefix query blocks forced dense (`ours/.../sol_prepass.py:259, 356`) | yes |
| Pooled term | on (`sparse_attention.py:729` `merge_sol_residual`) | on | yes |
| Block size | 64 tokens (`third_party/sol_attn/preprocess.py:11`; `sparse_attention.py:725`) | 64 tokens | yes |
| Exact-block rule | score > mean + tau x std of the diagonal (`preprocess.py:232-240`), or band \|i-j\| <= 1, or a sink column (`sparse_attention.py:876-885`) | the same three | yes |
| Compute | BF16 (`infer.py:28-30` `--compute-quant` default none; `README.md:63`) | BF16 weights; LoFi feed-forward and to_qkv matmuls (#769, default on ltx-rt), HiFi2 attention matmuls | close: see 3 |
| Image job | H3's first-frame path with the same adapter (`README.md:32-34`: a deployment check, not a training claim) | `image=key_first`: the same first-frame path | yes |
| What the time covers | no checkpoint load, warm-up or MP4 encoding (`README.md:34`); one warm-up request first (`README.md:43`) | the same: warm clips untimed, export untimed | yes |
| Hardware | 8 B300 (`README.md:55`) | 32 Blackhole chips (4x8 Galaxy) | no |

## 2. What we cannot set the same, and its likely effect

| NVIDIA's setting | Ours | Likely effect |
|---|---|---|
| Blocks of 64 tokens over the whole sequence | blocks cut per sequence shard; a shard's last block can be 32 tokens (`sol_prepass.py:30, 99-101`) | a few blocks differ at shard edges: small quality effect, none on time |
| A partial last block can be exact | a partial K block is never exact, only pooled (`sol_prepass.py:138, 148-149`) | at most 8 short blocks a layer go pooled: small |
| No forced block | block 0 of every shard forced exact (`sol_prepass.py:159-163`) | slightly more exact work than NVIDIA: a little slower, not worse |
| Block scores in fp32 (`sparse_attention.py:782`) | scores in bf16 on device (`sol_prepass.py:395`) | blocks near the threshold may flip: small |
| Padding blocks counted in the mean | padding left out of the mean (`sol_prepass.py:260`) | threshold moves slightly: small |
| INT8 QKV transport, FP8 output transport between GPUs (`README.md:64-65`) | none: our rings pass bf16 | theirs is lossy and faster; ours is exact and pays more transport |
| Head parallelism (Ulysses) over 8 GPUs | sequence split 8 x tensor split 4 with ring attention | different split of the work: the main source of the time gap, no quality effect |
| Parallel video and audio VAE decode (`README.md:65`) | video decode on device, then audio | their decode overlaps; ours is serial: part of our 1.3-1.9 s decode |
| MXFP8 compute | not available | off in NVIDIA's 3.73 s row too (`README.md:71-87`): no difference |

## 3. Matmul fidelity (ours only)

NVIDIA computes in BF16. Our matmuls take BF16 inputs; the device kernel's math fidelity is a TT setting with no
NVIDIA counterpart. This run uses ltx-rt's defaults: LoFi for the feed-forward and to_qkv matmuls (#769), HiFi2
for the ring attention matmuls. The extra arm sets `MINIMAX_H3_SDPA_MM_FIDELITY=LoFi` (attention matmuls LoFi too):
time and first-pass numbers only.

## 4. The model cards beside what ran

| Card setting | Card says | NVIDIA's row | Ours | Difference |
|---|---|---|---|---|
| FastH3 LoRA: forwards | 4 forwards, 5 scheduler points, timesteps 999, 749, 500, 250 (card `README.md:28`; `adapter_manifest.json:7-10`) | 4 | 4, the same timesteps | none |
| FastH3 LoRA: guidance | 1.0 (manifest) | none | none | none |
| FastH3 LoRA: strength | 1.0 (card `:63`) | 1.0 | 1.0 | none |
| FastH3 LoRA: attention | `dense-datafree` was trained with dense attention; the dense launcher turns VSA off (card `:76-78`; manifest `attention: dense`, `requires_vsa: false`) | Sol at run time | dense arm and Sol arm | the Sol arm is NVIDIA's setting, not the card's: the dense arm is the card's |
| FastH3 LoRA: task | text-to-audio-video preview (card `:79`) | text, plus image through H3's first-frame path | text and image jobs | the image job is outside the card, as in NVIDIA's README |
| FastH3 LoRA: hardware | "tested defaults use four B200 GPUs" (card `:64`) | 8 B300 | 4x8 Blackhole | hardware |
| FastH3 LoRA: resolution, frames, shift, negative prompt, refiner | not stated | 1344x768, 243, 12 / 3 | the same | none to compare |
| MiniMax-H3: resolution | shorter side 768 by default (card `:65`) | 1344x768 | 1344x768 | none |
| MiniMax-H3: length, rate | 4-15 s, 24 FPS (card `:63, :66`) | 10 s, 24 | 10 s, 24 | none |
| MiniMax-H3: passes | checkpoints are CFG-distilled: one pass (card `:181`) | one | one | none |
| MiniMax-H3: upscaler | H3-Regenerate-2K refiner for 2K (card `:65, :82`) | not run | not run | none: 768 output on both sides |
| MiniMax-H3: steps | not stated (NVIDIA's base rows use 50 points, `README.md:61-62`) | 4 with the adapter | 4 with the adapter | none |
| MiniMax-H3: sparsity | none (dense model) | Sol | dense arm, Sol arm | both run |

Card files: `/home/smarton/fasth3/data/t790/hf-meta/FastVideo-FastH3-4-step-Preview-v1-LoRA/README.md`,
`/home/smarton/models/fasth3-preview-v1-lora/adapter_manifest.json`, `/home/smarton/models/minimax-h3/README.md`.
