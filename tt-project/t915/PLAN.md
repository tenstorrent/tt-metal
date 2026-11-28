# Task 915: Sol-H3-VAE (NVIDIA's distilled H3 decoder) - port plan for 32 Blackhole chips

State 2026-11-27 20:05 PST: the plan and the cost arithmetic are done; the whole-frame CPU reference decodes are
running (see NOTES.md), so the quality section holds two crop checks only until they end.

## 1. Short answer

- A whole-clip port lands at **about 0.65 s (0.55-0.80 s)** for the 10 s clip on 32 chips, against 1.29 s today. It saves
  0.5-0.75 s. It does **not** reach 0.4 s on this arithmetic: with a perfect split over the chips and free exchange
  between them the floor is about 0.45 s.
- Task 894 put this route at 0.4-0.6 s. The difference: the split that keeps Sol-H3-VAE's windows on one chip is
  uneven (11,520 tokens on the fullest chip against 9,072 on average), and every second layer needs tokens from the
  neighbouring chips, which no test has timed on our boxes.
- Quality so far (two crops, not whole frames): 35.5-36.6 dB luma, 45 dB chroma, PCC 0.998 against our decode of the
  same latents. NVIDIA's card gives 38.2 dB on a generated 768p clip. The whole-frame numbers, the sheet and VBench
  come from the running decodes.
- The port is a new decoder module (windowed attention, shifted windows, block-wide tokens, exchange between chips),
  not a weight swap. The tiles, the stitch and the cuts B to F sized on today's decoder do not carry over.

## 2. What Sol-H3-VAE is (card and code read)

- 24 layers kept of the 36 of the H3 decoder (layers 0-17, 19, 20, 21, 31, 32, 35), distilled; 1.618 B parameters in
  297 tensors, fp32, 6.47 GB. Width 2048, 32 heads x 64, MLP 2048 -> 16384 (SwiGLU) -> 8192 -> 2048: the per-layer
  shapes are those of our decoder (`to_qkv` [6144, 2048], `to_out` [2048, 2048], `ff.w1` [16384, 2048], `ff.w2`
  [2048, 8192], `proj_out` [3072, 2048], `x_embedder` [2048, 24], 4 register tokens + 1 class token).
- Whole frames, no tiles. Attention is windowed: a window is 16 x 16 tokens x 5 latent frames = 1280 tokens. Even
  layers use the plain grid; odd layers shift the grid by 8 tokens in space and 2 latents in time. Each 5-latent
  block owns 5 extra tokens that see all tokens of their block (20,160 at 1344x768); every window also sees the
  extra tokens of the up to 2 blocks it overlaps (1280 queries x 1290 keys). Positions (RoPE) are window-local.
- One token gives 16 x 16 pixels x 4 frames; the first latent of a block keeps 1 frame of 4. 72 latents -> 243 frames
  (15 blocks, the last of 2 latents), 47 latents -> 158 frames (10 blocks). A block covers frames [17b, 17b + 17), the
  same boundaries as our chunks, but with no cross-fade between blocks.
- Noncausal: "it decodes a whole clip at once, so it cannot stream latent by latent" (card). No chunked or streaming
  mode in the code. Two engines: `fast` (CUDA only: kernels, CUDA graph) and `ref` (plain PyTorch).
- Card timings, one 5 s clip, one GPU: 768p on an RTX 5090 12.5 s (H3 VAE) -> 5.0 s (Sol-H3-VAE, eager); 720p on a
  GB200 6.16 -> 0.34 s; 2K on a GB200 14.5 -> 0.89 s (CUDA graph). No 10 s and no 8-GPU number on the card.
- Card quality: "PSNR is 45.4 dB on held-out latents (720p to 2K) and 38.2 dB on a generated 768p clip" against the
  H3 VAE decoder. Card memory: about 24 GiB at 720p and 48 GiB at 2K for a 5 s clip.
- License: code Apache-2.0; the weights "are distilled from the MiniMax-H3 VAE and are subject to the MiniMax-H3
  license". Repo public, not gated; revision 6a8a33fc61e092281f32bf28cde236760e2caaa4; weights sha256 8658f1e8...e77a1
  checked on disk (chain915b, 20:01 PST).
- NVIDIA's own use: optional decoder of its ComfyUI one-stage profile (`Sol-H3-ComfyUI/README.md:24`, `:63`,
  `docs/install.md:103`). Its 3.73 s 8-GPU run decodes with the original tiled decoder, sharded, batched and compiled:
  0.36 s for the 5 s clip (124 frames, 196 tiles; paper arXiv 2609.35110 section 3.6, `paper:246-257` in GAP.md).
  Nothing NVIDIA published shows a 0.4 s decode at 10 s with either decoder (0.34 s on a GB200 is 5 s at 720p).

## 3. Sizes at 1344x768

| | 6 s (158 frames) | 10 s (243 frames) |
|---|---|---|
| latent frames, blocks | 47, 10 | 72, 15 |
| tokens per latent frame | 84 x 48 = 4032 | 4032 |
| tokens per clip (+ block-wide tokens) | 189,504 (+50) | 290,304 (+75) |
| windows, even layers | 180 | 270 (15 blocks x 3 rows x 6 columns; the 6th column is 4 tokens wide) |
| windows, odd layers | about 250 | about 384 (16 x 4 x 6, with partial ones at the edges) |
| token-layers (tokens x 24) | 4.55 M | 6.97 M |
| ours today: tile-units x 1824 rows x 36 layers | - | 27.3 M (13 passes x 32 chips) |

Sol-H3-VAE at 10 s is 0.255 of today's token-layers.

Per-layer shapes on a chip holding N tokens (N = 11,520 below): x [N, 2048]; LayerNorm; q/k/v matmul -> [N, 6144];
heads [windows, 32, 1280, 64]; q/k RMS norm and RoPE; attention [9, 32, 1280 x 1290]; output matmul [N, 2048];
MLP up [N, 16384], SwiGLU -> [N, 8192], MLP down [N, 2048]. Last: `proj_out` [N, 3072], then 16 x 16 x 4 pixels a token.

Memory per chip (bf16): x 47 MB; the MLP-up output 377 MB (the largest tensor); weights about 3.2 GB (ours today:
36 layers, about 1.5x that). It fits where today's decoder fits; the 10 s clip needs a memory test all the same.

## 4. How to split the clip over the chips

| Split | Chips | Tokens on the fullest chip | Verdict |
|---|---|---|---|
| a. even, 9,072 tokens a chip (2.25 latent frames) | 32 | 9,072 | cuts through windows; the floor only |
| **b. one 5-latent block x half a frame (48 + 36 token columns)** | 30 (2 spare) | 11,520 | pick: every even-layer window on one chip, block-wide tokens on 2 neighbours |
| c. columns of the frame x time | 32 | about 9,100 | 75% of the tokens change chip in odd layers; no |
| d. one 5-latent block a chip | 15 | 20,160 | 0.52 s of matmuls alone; no |

A later refinement of b hands out whole windows (8 a chip, 10,240 tokens, 32 chips used): 11% less on the fullest chip.

## 5. Decode time at 10 s, built from task 894's measured costs

Task 894 (`tt-project/t894/VAE.md` 4b, 4c; blx04 jobs 894 and 702): 1.29 s a decode = chips computing 1.20 s + host and
transfers 0.09 s. Per chip 13 passes x 36 layers on 1824 rows = 853,632 row-layers: matmuls, norms and head split
0.922 s (MLP up 0.382, q/k/v 0.162, MLP down 0.139, q/k norm 0.080, LayerNorm 0.055, output 0.052, head split
0.052), attention 0.147 s, stitch 0.107 s, colour conversion and small ops 0.056 s.

| Part | Arithmetic | s |
|---|---|---|
| matmuls, norms, head split | 0.922 x (11,520 x 24) / 853,632 = 0.922 x 0.324 | 0.30 |
| attention | pairs: 9 windows x 1280 x 1290 x 24 = 3.57e8 against 13 x 36 x 1824^2 = 1.557e9; 0.147 x 0.229 | 0.03 |
| colour conversion, clamp, casts | same pixels as today | 0.06 |
| pixels out of tokens, frame trim (replaces the 0.107 s stitch) | estimate | 0.02-0.05 |
| host and transfers | same pixels as today | 0.09 |
| exchange between chips for the 12 odd layers | 0.28-0.6 GB a chip a clip at 2-5 GB/s, not measured | 0.08-0.20 |
| block-wide tokens (5 queries x 20,165 keys, a block lives on 2 chips) | estimate | 0.01-0.05 |
| **Total** | | **0.59-0.78; about 0.65 likely; quoted as 0.55-0.80 because the scaling with rows is not measured** |
| Floor: split a, free exchange | 0.922 x 0.255 + 0.03 + 0.06 + 0.02 + 0.09 | 0.43-0.46 (0.02-0.05 for the pixel step) |

What the estimate assumes and has not measured: that a matmul's time grows in proportion to its rows from 1824 to
11,520 rows an op (fewer, larger ops: about 290 block calls a chip against 5,806 ops today, which should help, not
hurt); the speed of chip-to-chip transfers in this pattern (the existing ops are the all-gather and
`neighbor_pad_async` of the conv VAEs). The exchange: in an odd layer 2 of a chip's 5 latents and 8 of its 48
columns sit in windows shared with a neighbour. Either re-split x at each layer boundary (about 27 MB out of a chip,
23 times: 0.61 GB), or send a border of x into the odd layers only (about 24 MB x 12: 0.28-0.33 GB, plus norm and
q/k/v for the border again, about 0.04 s), or send keys and values (twice the bytes).

Cuts that still add after the port, scaled to its smaller block time: matmul blocking and LoFi (up to about 0.1 s
together), host tail (up to 0.06 s), audio decode beside the video (up to 0.057 s): 0.45-0.65 s with all of them.

## 6. A cheaper variant to check on CPU first: Sol-H3-VAE's weights inside today's tiles

Each chip keeps decoding its own overlapping tile, with the 24 layers and their window pattern inside the tile. No
exchange between chips, the chunks keep streaming, the stitch stays. Blocks 1.069 -> about 0.71 s, decode about
0.93 s, and cuts B to F still apply on top (0.5-0.6 s at their ceilings). Quality is the open point: the two crop
checks here are this variant with no overlap at all (35.5-36.6 dB luma). A CPU check with real overlap takes minutes.

## 7. What a whole-clip decoder breaks in serving (read-only look at /home/smarton/sulphur and origin/ltx-rt)

- Served default: nothing. Chunk streaming of the export is off unless `H3_STREAM_MP4=1`
  (`ltx-server/ltx_server/h3_stream.py:30-36`); the commit that turns it on by default is on branches only. The
  default path waits for the whole clip, then writes the mp4 (`h3.py:684-698`).
- With `H3_STREAM_MP4=1`: the decoder hands each finished chunk to a running x264 encode (`h3.py:1101`,
  `h3_stream.py:104-134`), so the encode overlaps the decode; sulphur measured the export after the device going from
  0.88-0.99 s to 0.46 s at 10 s (its commit 52740a77). A whole-clip decoder gives all frames at the end and loses
  that 0.4-0.5 s unless it hands out blocks as their pixels are ready (the last layer can run block by block). The
  sharpening of 10Eros-Max Turbo and Mystic lives only in the streamed encode (its commit d5500978).
- In tt-metal: `on_frames` and the streaming assembly (`vae_minimax_h3.py:1623-1624`, `:1680-1691`,
  `temporal_minimax_h3.py:197-229`) and the host assembly beside the decode (`vae_minimax_h3.py:1678-1679`) assume
  clips arrive in order during the decode. A port keeps the callback by feeding one batch (the contract only needs
  `(T, H*3//2, W)` uint8 in order, 8 frames or more first, the total right: `h3_stream.py:105-113, 164-165`).
- The 6 s clip, image and video starts use the same decoder call; the encoder side is untouched.

## 8. Files and lines of a port (origin/ltx-rt)

V = `models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py`, D = `.../decoder_minimax_h3.py`,
P = `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`.

- New module beside D: the windowed block. Reuses `MiniMaxH3TransformerBlock.forward` (D:305) and
  `MiniMaxH3ViTAttention.forward` (D:189) with: window partition and its shifted twin (reshape and roll, static per
  resolution and length), window-local RoPE (`_norm_rope` D:168), the block-wide tokens as extra keys, the head split
  (`nlp_create_qkv_heads` D:207), `sdpa_compute_kernel_config` (D:120), `_proj_add_residual` (D:59-74), matmul
  configs for the new row counts (`get_matmul_config`, `models/tt_dit/utils/matmul.py`).
- The exchange between chips for odd layers: new, on the mesh ops the conv VAEs use; the item to prototype first.
- `MiniMaxH3Vae._make_decoder` (V:373) and `load_state` (V:442): a second decoder kind, the 24-layer state dict, the
  kept-layer list; `_decode` (V:1646): a whole-clip path beside `_decode_clips_strip_stitched` (V:1069), with no
  tiles and no stitch; pixels out through `_read_canvas_yuv` (V:1495) and `fast_device_to_host_yuv`
  (`models/tt_dit/utils/yuv_d2h.py`).
- Pipeline: the `MiniMaxH3Vae(...)` call near P:1097 (an environment switch, off by default), `_warm_vae_decode`
  (P:3139) for both lengths, `on_video_frames` (P:2766).
- Size: about 1.5-2.5 k lines with tests; the reference to test against is `tt-project/t915/solref915.py`.

Device tests a port needs: (1) a chip-to-chip exchange timing alone, before any model code: it decides between 0.55
and 0.80 s; (2) one block against the PyTorch reference, even and odd layer, partial windows, block-wide tokens
(PCC); (3) the whole decoder against this task's CPU reference on the saved latents, 6 s and 10 s (PSNR, sha256 of
repeat runs); (4) memory at 10 s; (5) decode time as blocks of arms with the set-up and joining apart (fasth3_ab.py);
(6) VBench and a side-by-side against today's decoder.

## 9. Required lines

- sources: Sol-H3-VAE's model card and its code (`model.py`, `template.py`, `decoder.py`, `fast*.py`, `kernels.py` at
  revision 6a8a33fc), NVIDIA's repo copy (`tt-project/state/runs/3048/src`), the Sol-H3 paper arXiv 2609.35110
  section 3.6, our decoder on origin/ltx-rt and task 894's `VAE.md` read; each vendor number above names its place.
- model card: Sol-H3-VAE's card recommends the `fast` engine on CUDA with a CUDA graph, whole clip, 720p to 2K, and
  times a 5 s clip. We ran the `ref` engine in fp32 on CPU (no CUDA on this box; `fast` is CUDA only), 1344x768 (the
  card's 768p row), 6 s and 10 s (the lengths we serve; the card times none of them: that is this test). Positions come
  from a re-implementation of the H3 RoPE class (the diffusers build here lacks it), checked by the crop decodes.
- target: NVIDIA's 3.73 s for the 10 s 1344x768 clip. Ours: 7.50 s measured (Sol, 4 forwards, exabox job 241550);
  `tt-project/t879/GAP.md` projects a best case of 4.7 s at 4 forwards (4.4 s with two unproven cuts), 0.7-1.0 s
  short, and 4.1-4.3 s (0.3-0.6 s short) once the VAE decode is at about 0.70 s (its row 7 of 9 by seconds).
  This port is one way to deliver row 7 (0.65 s estimated against 0.70 s planned), not time on top of it: the cuts B
  to F on today's decoder and this port do not add. With the port the clip stays 0.3-0.6 s short of 3.73 s.
- verdict: PSNR and PCC here are a first pass. VBench of Sol-H3-VAE's clips against ours and the side-by-side sheet
  decide; both come from the running chain. A first-pass miss is reported, never a drop.
- gap: 10 s clip 7.50 s measured against 3.73 s: 3.77 s to close. Open cuts at 4 forwards, by seconds a clip (GAP.md,
  2026-11-27): low-res first 2 forwards 1.37 (measured); non-attention matmuls 0.6-0.7 (measured on dense steps);
  VAE decode 0.6 (estimate; this port 0.5-0.75 estimated, in place of cuts B to F, not on top); 10% kept 0.5
  (measured a call); first stage of each step up to 0.36 (estimate); planning up to 0.33 (ceilings); A + A2 0.32
  (measured); small kernels 0.29 (profiled, nothing built). Best case with all of them 4.1-4.3 s: 0.3-0.6 s left.
  Inside the VAE row: 1.29 s today, 0.4 s wanted, 0.55-0.80 s with this port, 0.15-0.4 s left.
- cells: copy-or-download done; card-and-code done; plan-32chip done (this file); ref-decode-6s, ref-decode-10s,
  first-pass, sheet: running (chain915b).
