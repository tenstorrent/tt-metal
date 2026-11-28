# Task #869: can a VSA attention path beat Sol on TT? (user message 1212; written 11-27 16:50 PST)

## Answer

**No.** At the same share of blocks kept, a VSA mask is not faster than a Sol mask on our op, and its cube order
does not help. Measured on a Galaxy (exabox job 242165, 10 s shape, main's kernels, ms a call):

| mask | kept | ms a call |
|---|---|---|
| VSA 10% (fixed k, 64-token cubes, fine stage alone, as the ComfyUI node runs 10Eros-Max) | 12.1% of blocks | 9.10 |
| Sol thinned to 10%, with its pooled term | 10.0% | 9.14 |
| Sol thinned to 10%, pooled term off (the same terms as the VSA row) | 10.0% | 8.29 |
| VSA 20% | 21.8% | 14.67 |
| Sol as it is (real mask) | 21.8% | 11.65 |

Same share, same terms: the VSA mask is 0.4 ms a call slower at 12% kept and about 3 ms slower at 22%.
Why: the call's time is the kept share plus a floor of 7.2 ms for delivering K/V to every core. A cube mask lets a
core use only 41% of the K/V pieces, but the core still receives all of them, and its work bunches up on the few
pieces it uses (the likely cause of the extra time; not profiled).

**Against Sol as served today** (21.8% kept, 13.21 ms a call on ltx-rt) a 10% VSA path would save 3.8 ms a call,
183 ms a sparse step, about 1.1 s per 10 s clip at 8 forwards (0.55 s at 4). But Sol's own threshold at 10% on
main's kernels saves 196 ms a step, 1.17 s a clip, with nothing to build: the gain is the lower kept share and
main's kernels, not VSA.

It does not reach NVIDIA's 3.7 s: best case about 12.4-12.7 s at 8 forwards, 7.9-9.1 s at 4 (see "Gap").
1.55x a step over dense: the step model gives 1.53x for VSA 10%, 1.55x for Sol at 10% and 1.60x for Sol at 10%
without the pooled term (calls measured, steps modelled; no clip was run).

What it rests on: 14 measured calls with synthetic masks (cube masks built from a real Sol mask's scores, from
nearest cubes and from random cubes) beside the Sol controls, which repeat #840 within 0.05 ms. Not measured: a real
VSA selection on real activations, its selection cost on the device (0.3 ms assumed), and any clip or quality.
The one open reason to build VSA is quality at 10% kept, not speed. This is a sizing, not a close.

Correction to the premise: **NVIDIA's 3.7 s does not use VSA.** It runs Sol-Attn (threshold, tau 1.0, one dense
forward, two dense layers, prefix sinks) on the dense-datafree FastH3 adapter, four forwards, 8 GPUs
(`SANA/Sol-H3/h3_runtime/engine.py:22,330-333`, `README.md:55,63-65`, `h3_runtime/lora.py:9-10`,
`download_checkpoints.py:47-51`). Trained VSA at 90% sparsity is only stage 1 of their two-stage Spark / RTX 5090
pipelines, at 672x384 (`Sol-H3-Spark/runtime/stage1_ops/vsa.py:24-37`, `configs/default.json:5,8,12`; Sol-H3 paper
arXiv 2609.35110, copy `/home/smarton/fasth3/data/t775/web/solh3.txt:121`).
SANA = `tt-project/state/runs/3048/src/sana/models/minimax_h3`.

## The table (10 s clip, 1344x768, 243 frames, 4x8 Galaxy; 48 sparse calls a step)

Saved = against Sol as served on ltx-rt. Clip columns: 8 forwards with 6 sparse (the card's "start at 0.2"), all 8
sparse in brackets; 4 forwards with 3 sparse (NVIDIA's one dense forward), all 4 in brackets. Step = 758 + 48 x
(call + 0.45) ms (#764); dense step 1886 ms; dense call 23.17 ms. "main's kernels" = main's op with the row-max cut
(d149eaae9a9c); "ltx-rt" = f5a3c0431f34. Numbers: `model869.py` -> `/home/smarton/fasth3/data/t869/model.json`.

| row | ms a call | x dense a call | step ms | x dense a step | ms saved a step | s saved a clip, 8 fwd | s saved a clip, 4 fwd | memory fit | agent-days | measured or modelled |
|---|---|---|---|---|---|---|---|---|---|---|
| Sol as served, 21.8% kept, ltx-rt | 13.21 | 1.75x | 1414 | 1.33x | 0 | 0 | 0 | fits (runs) | 0 | measured (#840, #764; 13.17 here) |
| Sol 21.8% kept, main's kernels | 11.61 | 2.0x | 1337 | 1.41x | 77 | 0.46 [0.62] | 0.23 [0.31] | fits | port only | call measured (#840; 11.65 here), step modelled |
| Sol 10% kept, ltx-rt | 10.89 | 2.1x | 1302 | 1.45x | 112 | 0.67 [0.89] | 0.33 [0.45] | fits | 0 (a threshold) | call measured (thinned mask); 6 s clip measured 1.50x a step (#807) |
| Sol 10% kept, main's kernels | 9.14 | 2.5x | 1218 | 1.55x | 196 | 1.17 [1.56] | 0.59 [0.78] | fits | port only | call measured, step modelled |
| Sol 10% kept, pooled term off, main's kernels | 8.29 | 2.8x | 1178 | 1.60x | 236 | 1.42 [1.89] | 0.71 [0.94] | fits | under 1 (a switch; quality arm) | call measured, step modelled |
| **VSA 10% kept (fixed k, cubes, fine stage only), main's kernels** | **9.10** (9.4 with its selection) | 2.5x | 1231 | **1.53x** | 183 (178-188) | **1.10 [1.46]** | **0.55 [0.73]** | fits (ran at 9,664 rows a device) | 6-8 | call measured; selection +0.3 ms assumed |
| VSA 10% kept, same, ltx-rt kernels | 9.29 (9.6 with its selection) | 2.4x | 1240 | 1.52x | 174 (169-179) | 1.04 [1.39] | 0.52 [0.70] | fits | 6-8 | call measured; selection assumed |
| VSA 10% kept with the pooled term, main's kernels | 9.96 (ltx-rt 11.54) | 2.3x | 1258 | 1.50x | 156 | 0.94 [1.25] | 0.47 [0.62] | fits | | call measured, no selection cost added |
| VSA 90% sparsity, trained, with gates (paper case) | 10.9 (10.3-11.5) | 2.1x | 1303 | 1.45x (1.42-1.48) | 111 (82-140) | 0.66 [0.89] | 0.33 [0.44] | fits if DRAM has 963 MB a chip for the gates (not checked) | 12-14, and a VSA-trained checkpoint | call measured; gate path +1 to 2 ms assumed |
| VSA 20% kept (FastH3-8-Step-V2's setting), fine stage only | 14.67 | 1.6x | 1484 | 1.27x | -70 | -0.42 [-0.56] | -0.21 [-0.28] | fits | | call measured, no selection cost added |
| sparse ring (#840) | 0.55 less at most | | 26 less at most | | 26 at most | 0.16 at most [0.21] | 0.08 at most | fits | about 5 | bucket measured, design modelled |
| head-parallel layout (#840) | 1.0-3.8 more | | 48-182 more | | slower | 0.3-1.1 slower [0.4-1.5] | 0.14-0.55 slower | about 120 MB a chip | about 12 | modelled |
| floor: an almost empty mask, main's kernels | 7.19 | 3.2x | 1125 | 1.68x | 289 | 1.74 [2.31] | 0.87 [1.16] | | | measured (#840; 7.30 in the cube layout) |

- The VSA rows' step and clip figures include the assumed 0.3 ms selection (call 9.41 and 9.59).
- The floor row is the most any mask can give on today's op: 1.68x a step. 1.55x needs 9.11 ms a call or less.
- The sparse ring gains no more under VSA than under Sol: a device still needs 92-93% of all K/V blocks.
- The step model reads 33 ms above #828's measured card step (1381 ms): on that anchor every "x dense a step" is
  0.03-0.04 higher (VSA 1.57x, Sol 10% 1.58x). Either way the 1.55x of message 999 is not shown until clips run.
- The card pairs "10% VSA" with "13% SLA". Sol at 13% is about 9.7 ms a call on main's kernels (modelled from the
  10% row); VSA with its selection 9.4. Within the selection assumption: a tie.
- A random choice of cubes (no real selection; the even-load case) runs in 8.47 ms, 0.6 ms under the content-like
  and nearest-cube masks (9.10, 9.11). Spreading each core's cubes could give that back at most: the mask's shape
  moves the call by -0.3 to +0.4 ms at 12% kept. It is not a lever.
- Other models (HyperFlow, standard H3, LightX2V): the same transformer and op, so the same call cost at the same
  kept share (assumption: the standard H3 and LightX2V cards were not read in this task); none has VSA weights.
- Quality: this task made no clip. In #807 every Sol arm at 10-21% kept missed the first-pass gate on 10Eros-Max
  v1.0 (PSNR 15.5-21.0 dB, audio cosine 0.68-0.81). That is a first pass, not a verdict. Whether a fixed-k cube
  mask holds quality better at 10% needs VBench and a side-by-side look against dense, and audio on its own.

## Gap to NVIDIA's 3.7 s (10 s clip; user messages 1248 and 1254: which cuts close it, and by how much each)

Start: 13.84 s at the card's setting (8 forwards, first 2 dense, Sol about 21% kept, ltx-rt; #828 job 828).
Reconcile: 0.35 before + 2 dense steps x 1.877 + 6 sparse steps x 1.381 + 1.446 after = 13.84 s, residue 0.00.
A sparse step, 1381 ms = 48 sparse calls x 13.66 (656) + 2 dense layers (46) + the rest of the forward (679, the
remainder). Dense run: 16.89 s. Gap to 3.7 s: 10.1 s. This table covers the attention-mask cuts this task sized.

| cut | s closed per 10 s clip, 8 forwards | at 4 forwards | status |
|---|---|---|---|
| 4 forwards instead of 8 (needs a 4-step model; NVIDIA's 3.7 s is one) | 4.2-5.3 (Sol clips 8.56-9.68 s, #793) | | measured; a model choice, not an attention cut |
| kept share 21.8% -> 10% (Sol's threshold; a VSA mask gives no more) | 0.67 | 0.33 | call measured; 6 s clip measured (#807); quality verdict open |
| main's kernels on ltx-rt (#840 A, A2) | 0.46 at 21.8% kept, 0.50 at 10% | 0.23-0.25 | measured |
| one dense forward instead of two (NVIDIA's engine setting) | 0.50 | already 1 | step times measured; quality arm |
| pooled term off (what the VSA node does on 10Eros-Max; Sol's `tail=False`) | 0.24 on main's kernels | 0.12 | call measured; quality arm |
| #840's B to E (even out cores, member tables, pre-pass, first stage) | up to 0.48 / 0.22 / 0.40 / 0.52 | half | bucket ceilings, no design |
| sparse ring | 0.16 at most | 0.08 at most | modelled |
| **VSA cube mask instead of a Sol mask, same share and terms** | **-0.12 (0.2 s slower with its selection)** | -0.06 to -0.1 | call measured; selection assumed |
| head-parallel layout | 0.3-1.1 slower | 0.14-0.55 slower | modelled |
| left, no mask touches it: the forward outside self-attention | 5.5 remain (0.68-0.72 s a forward) | about 2.8 remain | measured (#828, #764) |
| left: dense attention in the two dense forwards | 2.3 remain | 1.1 remain (one forward) | measured |
| left: the K/V delivery floor in the sparse calls (7.64 ms x 288) | 2.2 remain | 1.1 remain | measured (#840) |
| left: VAE decode; the two dense layers; before and after | 1.35; 0.28; 0.45 remain | 1.35; 0.14; 0.45 remain | measured (#828) |

Best case at 8 forwards: 13.84 - 1.17 (10% kept on main's kernels) = 12.7 s; 12.4 s with the pooled term off;
about 11.9 s with one dense forward as well. At 4 forwards: 8.56-9.68 less 0.59-0.71 = 7.9-9.1 s. Still 4.2-5.4 s
above 3.7 s: what is left is the forward outside self-attention, the delivery floor and the VAE.
The 6 s figures in message 1248 (9.85 -> 7.66 s, 1.29x) are #807's: 7.66 s is already the 10%-kept arm on ltx-rt.

## What VSA computes (cell sources)

FV = FastVideo repo, copies in `/home/smarton/fasth3/data/t869/src/fastvideo/`; P = the VSA paper, arXiv 2505.13389
(copy `/home/smarton/fasth3/data/t869/src/vsa_paper/paper.txt`); NODE = `tt-project/state/runs/3048/src/comfyui/comfy_extras/nodes_sparse_attention.py`;
CK = `tt-project/state/runs/3048/src/ck/comfy_kitchen/backends/eager/sol_attn.py`.

- Cubes: `VSA_TILE_SIZE = (4, 4, 4)`, 64 tokens (FV `fastvideo/attention/backends/video_sparse_attn.py:30`; P Sec 2.2);
  tokens are reordered cube by cube (`:33-58`), edge cubes are partial (`:61-101`).
- Coarse stage: q, k, v mean-pooled per cube, softmax over all cubes, `out_c = attn @ v_c`
  (FV `fastvideo-kernel/python/fastvideo_kernel/ops.py:112-132`); output "O = Oc ⊙ Gc + Of ⊙ Gf" (P Sec 2.2;
  `ops.py:190`); the gate `to_gate_compress` is a bias-free linear, hidden -> heads x head_dim, one a layer
  (FV `fastvideo/models/dits/minimax_h3.py:386-393`).
- Selection: `K = max(1, min(ceil((1 - sparsity) * num_blocks), num_blocks))` (`video_sparse_attn.py:165-167`),
  per head, "exactly topk True per row" (FV `.../triton_kernels/fused_compress_topk.py:308-312`), recomputed in
  every layer and forward (`:368-411`). H3: prefix tiles always kept, the budget counts video tiles only
  (`video_sparse_attn_h3.py:595-598, 609`); "Non-video *queries* are always dense" (`:29-33`).
- ComfyUI node (what the 10Eros-Max card's "10% VSA" means in practice): it permutes into cubes itself
  (NODE:123-163, 299-311), `topk_ratio = keep_percent / 100` (:446), default 10 (NODE:406-410); own cube, block
  neighbours and sinks come on top of the budget (CK:99-102, 215-233); `tail=False` drops the pooled term
  (CK:143-149, 243-244). 10Eros-Max v1.0 has no `to_gate_compress` layers (#803): the fine stage runs alone.
- Trained settings: P Sec 3.2 "87.5% sparsity (K = 32 out of 256 cubes)"; FastH3-8-Step-V2 "VSA sparsity 0.8,
  64-token tiles" (FV `docs/inference/fasth3-distilled.md:13-14`); the FastH3 Preview v1 VSA card: trained "at 90%
  sparsity", four forwards (read through a summarising fetch: treat the wording as approximate).
- Vendor speed claims: fine kernel "over 85% of FA's MFU"; coarse stage under 0.2% of the compute but 14% of the
  runtime at 87.5% sparse (P Sec 2.4); "nearly 7x" over FlashAttention-3 at long sequences, "over 6x" with the
  coarse stage (P Sec 3.4). Sol3 Table A1 (FastH3 768p, 243 frames, one RTX PRO 6000; `/home/smarton/fasth3/data/t775/web/sol3.txt:1219-1279`):
  Sol-Attn 74.8% sparse, 2.64x attention, 1.48x denoising; no VSA row.
- Why those do not carry over: on one GPU every K/V block is local. On our 8 sequence shards the K/V gather (3.9 ms)
  and the two delivery passes to the cores set a 7.2 ms floor, 31% of a dense call, whatever the mask.

## Model cards beside what we run

| model | card says | we run | difference |
|---|---|---|---|
| 10Eros-Max v1.0 (card line 25, copy `tt-project/state/runs/3048/card/TenStrip__10Eros-Max/README.md`) | "8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2"; first pass at 0.4-0.6 MP, then an upscale pass | 8 forwards (4 for stream clips), one pass at 1344x768 (1.03 MP), no upscaler, dense as served, Sol behind a switch | sparsity: arms card13 and c@1.97 exist (#807, #828); VSA: this sizing; the low-res first pass is #832's arm |
| FastH3 Preview v1 VSA (NVIDIA / FastVideo) | 4 forwards, VSA trained at 90% sparsity, gates | no runs | stopped by the user (message 1212): sized on paper here |
| HyperFlow (from #853's notes, card lines 47, 149-152; not re-read) | 8 forwards, shifts 12 / 3; Sol optional: 2 dense steps, layers 0-1 dense, tau 1.0, no sinks | the same, served dense | none; no VSA on its card |
| standard H3, LightX2V | not read in this task | | assumption: no VSA setting |

## Mapping onto TT

**Cube map (cell cube_map).** Order `[prefix blocks | video, cube-major (t, h, w)]`; one cube = one 64-row block of
`sparse_ring_sdpa`, so no LLK sub-tiles and no 32x32 regrouping are needed; partial edge cubes go through the op's
`block_counts`. 10 s: 72x24x42 tokens -> 18x6x11 = 1188 cubes + 14 prefix blocks = 1202 blocks, 151 a shard, 9,664
rows a device (9,600 today). 6 s: 47x24x42 -> 12x6x11 = 792 cubes + 10 = 802 blocks, 6,464 rows a device (6,144
today, +5%: the 47 frames leave partial cubes). Patchify, the assembly index tables, RoPE position ids and
unpatchify are host-built (`pipeline_minimax_h3.py:636, 661, 2023`; `packing.py:352-378`): the permutation costs
nothing a call. The op took the cube masks as they are (job 242165; 10 s shape).
Effect on the ring (`stats869.py`, `/home/smarton/fasth3/data/t869/mask_stats.json`): a core needs 41-44% of the K/V
pieces (81-85% in raster order); a head group still needs 99.7% and a device 92-93% of the blocks, so today's
delivery and the sparse ring can skip nothing; device 0 carries 1.6x the mean load (the dense prefix rows), so the
balance step still runs, as with Sol.

**Coarse block selection (cell coarse_select).** Per layer, head and query cube: the top 119 of 1188 pooled scores,
2.54 M scores a chip a call. It has to run on the device (a host mask would be 11.5 MB a chip a call). Options:
(1) Sol's pool, gather and route ops with the threshold set for 10%: exists, about 0.45 ms a call (already in the
time between calls), k varies by row; (2) the same with one count-and-correct pass for a near-fixed k: +0.2 to
0.4 ms (assumption; the table uses 0.3); (3) exact sorted top-k: 2-4 ms (assumption), not needed. FastVideo shares
the selection across nothing (per head, layer and forward); sharing across layers or steps is a quality arm, not
sized. None of the three was measured: the job's masks were built on the host.

**Kernel at 10% kept (cell kernel_10pct).** Measured: exabox job 242165 (run `t869-vsa-1128T000707`, node
bh-glx-120-a06u08, 16:24-16:31 PST 11-27, unprofiled, median of 6 calls, the 6 within 0.1 ms of each other; copy in
`/home/smarton/fasth3/data/t869/run1`, rows in `out_cut/results.jsonl` and `out_rt/results.jsonl`).
Fixed k = 10% of the cubes plus sinks and neighbours keeps 12.1% of the blocks.

| case (ms a call) | kept | K/V pieces a core uses | kept blocks on a used piece | main's kernels | ltx-rt |
|---|---|---|---|---|---|
| Sol, real mask (control; #840: 11.61 / 13.21) | 21.8% | 85% | 26 | 11.65 | 13.17 |
| Sol thinned to 10%, pooled term on | 10.0% | 81% | 16 | 9.14 | 10.89 |
| Sol thinned to 10%, pooled term off | 10.0% | 81% | 16 | 8.29 | |
| VSA 10%, cubes chosen by the Sol mask's scores, pooled term off | 12.1% | 41% | 37 | 9.10 | 9.29 |
| VSA 10%, nearest cubes, pooled term off | 12.1% | 44% | 32 | 9.11 | |
| VSA 10%, random cubes, pooled term off | 12.2% | 100% | 15 | 8.47 | 8.69 |
| VSA 10%, by the Sol mask's scores, pooled term on | 12.1% | 41% | 37 | 9.96 | 11.54 |
| VSA 20%, by the Sol mask's scores, pooled term off | 21.8% | 55% | 41 | 14.67 | |
| almost empty mask, cube layout | 0.1% | | | 7.30 | |

Reading:
1. Same terms, same share (Sol's line taken from 10.0% to 12.1% at #840's 17.9-21.2 ms per unit share): the cube
   mask is 0.38-0.44 ms a call slower; random cubes are 0.21-0.28 ms faster.
2. From 12% to 22% kept the cube mask's time rises 5.6 ms, about three times Sol's slope. A core's 20 query cubes
   all want the same few K/V pieces (32-41 kept blocks on each piece it uses, against 16-26 for Sol), and the cores
   of a head group take each piece together, so the light cores likely wait on the heavy one. Not profiled.
3. The pooled term costs 0.85 ms a call on main's kernels and 2.25 ms on ltx-rt. On ltx-rt as it is, a 10% mask
   without the pooled term (9.29) beats Sol at 10% with it (10.89) for that reason alone.
4. My forecast before the job: Sol 10% 9.31 / 10.85 (measured 9.14 / 10.89); VSA 9.52 without selection (measured
   9.10: I had the pooled term at 0.2 ms).
5. The "thinned" Sol mask is the real mask's forced blocks plus a random share of the rest: a timing stand-in for
   Sol's threshold at 10%, not a real threshold mask.

A per-core K/V fetch that used the cube locality would read 1.9 GB of DRAM a chip a call against 0.55 GB today: no.

**Memory fit (cell memory_fit).** Fits at both lengths; the 10 s cube layout ran on the device (6 s was not run).
Gathered K and V a chip: 554 MB at 10 s (550 today), 371 MB at 6 s (352). Mask a chip: 11.5 MB at 10 s (as today),
7.3 MB at 6 s (4.1). L1: 20 query blocks a core over two K/V passes, as today (302 pieces a pass against 300); a
bitmap row is 160 bytes a query block. Host tables 0.6 MB each. The trained path adds 50 gate matrices, 963 MB a
chip (assumption that DRAM has room).

## Build cost and first step

- 10Eros-Max path (fine stage only): cube layout behind a switch 2 agent-days; selection through Sol's router on
  cube blocks 1 (3 with fixed k); pooled-term switch 0.5; device tests, a torch reference check and the quality
  verdict run 2-3. Total 6-8.
- Trained path with gates (coarse softmax, gate layers, adapter loading): 5-6 more, 12-14 in all, and it needs a
  VSA-trained checkpoint; runs on NVIDIA's are stopped.
- First step if VSA is built: the cube layout behind a switch (2 agent-days). Its only purpose would be the quality
  question at 10% kept; it buys no speed over Sol.
- For speed the order is: main's kernels on ltx-rt (0.46-0.50 s, measured), Sol's threshold at 10% (0.67 s, if the
  quality verdict passes), the pooled term off as a quality arm (0.24 s), then the 7.2 ms delivery floor and the
  5.5 s outside self-attention.

## Files

`model869.py` (the arithmetic), `stats869.py` and `vsa869.py` (masks and their statistics), `test_t869_vsa.py` and
`exa869.sh` (the device job), `NOTES.md`. Nothing here changes the pipeline or the op.
