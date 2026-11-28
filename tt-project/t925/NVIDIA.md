# What NVIDIA's runtime does at each part outside the steps (task 925, step 3)

Read from the official repo copy under `tt-project/state/runs/3048/src/sana/models/minimax_h3/Sol-H3/` (paths
below are relative to it) and the paper text `/home/smarton/fasth3/data/t775/web/solh3.txt` (`paper:`).
A line without a cite is an assumption and says so.

## What the 3.732 s covers

- Timed: only `self.pipe(**request)`, between a `cuda.synchronize` and a `dist.barrier`
  (`h3_runtime/engine.py:421-427`). It holds the text encode, the denoise and the video and audio decode
  (`README.md:42-45`). Checkpoint load, warm-up and compile, and the MP4 encode are outside (`README.md:45`,
  `infer.py:136`).
- Median of 3 requests after 1 warm-up, the same prompt and seed each time (`README.md:42-43`): 3.732244 s.
- Our clip time covers the same span (pipeline call: text encode to decoded frames, no export).

## Part by part

| Part | NVIDIA | Cite | Ours |
|---|---|---|---|
| Text encode | the stock diffusers encoder, inside the timed call, on every rank, on every request; no cache across requests | `h3_runtime/engine.py:266`, `README.md:236-241` | one device pass a request on 32 chips; its host dispatch is the `encoder` section |
| Prompt projection (`context_embedder` + `token_refiner`) | inside every forward | `h3_runtime/cp_plan.py:16-19` | once a request (`prepare_static_sources`), then kept in the source table |
| Set-up at load, not in the span | scheduler shift, LoRA merge, CP plan, MXFP8, fused kernels, sparse attention and Ulysses hooks, VAE `torch.compile` | `engine.py:267-268`, `:272-282`, `:284-296`, `:301-304`, `:319`, `:326-340`, `:341-346`; `h3_runtime/vae_parallel.py:84-86` | weights, traces and tables at load and warm-up; also outside our clip time |
| AdaLN table | built at step 0 of the warm-up request, then kept | `h3_runtime/adaln.py:237-253`, `engine.py:145-146` | kept on device per step schedule; a new schedule writes its rows (2bf2a954ea5) |
| CUDA graphs | none | `adaln.py:80-82`, `vae_parallel.py:38-40` | traces for the transformer forward |
| RoPE | not precomputed | `cp_plan.py:29-30,59-62` | built per request size, kept on device |
| Per request, before step 1 | shard row counts by all_reduce and `.tolist()`; sink range when the layout changes | `h3_runtime/ulysses.py:95-131`, `h3_runtime/sparse_attention.py:215-222` | preamble: prompt projection, static rows, latents upload |
| Between forwards | `.item()` on the timestep, AdaLN cursor `fill_`; route density `.item()` once a request; routing on the GPU on every sparse call | `sparse_attention.py:203`, `adaln.py:59-63`, `sparse_attention.py:223,388,821-834`, `:705,753-816`, `h3_runtime/bsa_metadata.py:1` | Euler update (2 ops), next step's levels upload, one sync |
| First forward | dense, and blocks 0-1 dense on every forward | `engine.py:331-332`, `sparse_attention.py:345-350` | Sol arm: all forwards sparse on ltx-rt; the dense first forward is a gap-table row (#793, #880) |
| Video decode | 196 tiles over 8 ranks, 25 a rank, compiled decoder, `all_gather_into_tensor` and stitch | `vae_parallel.py:222-256,147-156` | 32 chips, tiled; owned by #894/#903/#913-#915/#924 |
| Audio decode | stock; the README says "parallel video/audio VAE decoding" but the repo has no code that overlaps the two | `README.md:65` | ahead of the video decode on the same devices |
| Output | stays a CUDA tensor; no host copy in the span | `engine.py:414`, `h3_runtime/encoding.py:5-7,46` | frames read back to the host inside our clip time |
| Export | not timed; fMP4 encode in the background, 36 x264 threads | `engine.py:97-125`, `encoding.py:80-116` | not in our clip time; sulphur exports in a separate process |

Vendor figures used: 3.732244 s (`README.md:42` table); GB200 3.350 s with MXFP8 (`paper:320,360,367`); VAE decode
at 124 frames 7.55 -> 1.16 -> 0.6021 -> 0.3593 s (`paper:247-254`); 94 ms of layout and collectives beside 341 ms
of attention in the baseline step (`paper:168`). No vendor figure exists for the text encode, the set-up or the
host gaps on their own: NVIDIA publishes only the whole span.

## Settings (card and NVIDIA) beside this task's timing job

The full table is `tt-project/t879/GAP.md` section 9. This task's clips: 10Eros-Max v1.0 Turbo as sulphur serves
it (`/home/sulphur/models/v1/v1t.safetensors`), 1344x768, 243 frames, shift 12, one DiT call a forward.

| Setting | Card (`tt-project/state/runs/3048/card/TenStrip__10Eros-Max/README.md`) | NVIDIA's 3.732 s run | This job | Difference |
|---|---|---|---|---|
| Steps | "8-12 steps" (`:25`); "8 step" on the Turbo versions (`:36`) | 4 forwards (`engine.py:22`) | 8 and 4 forwards | 8 is the card's and the served setting; 4 is the speed arm (#893 has its verdict) |
| Sparsity | "10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2" (`:25`) | `sol_bsa`, tau 1.0, first forward and blocks 0-1 dense (`engine.py:327-333`) | dense as served; one arm with Sol | arms: `4:0+sol` here; #807, #863, #900 |
| Passes | first pass at 0.4-0.6 MP, an upscale pass "is still optimal" (`:25`) | one pass, no upscaler (`engine.py:19-23`) | one pass at 1.03 MP; one arm with 2 first forwards at 896x512 | arm: `4:2@2/3` here; #832, #875 |
| Shift | "12/3 shift" (`:36`) | 12.0 / 3.0 (`engine.py:267-268`) | 12 | same |
| Upscaler | the card's workflows use one | none | none | reason: the like-for-like span has none; an arm is #832's |
