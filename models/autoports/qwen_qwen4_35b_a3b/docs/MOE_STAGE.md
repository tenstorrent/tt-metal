# MoE stage (fused decode layer), per chip, TP=2

Files: `kernels/moe.hpp` (device functions, `namespace q4::moe`), `kernels/test_moe.cpp` (standalone program: roles,
data movement), `tests/test_fused_moe.py` (device test vs fp32 torch, timing, sweep).

## Math and split
xm [B, 2048] bf16 (same on both chips). Router logits = xm @ Wr (Wr [2048, 288] bf16 = gate^T | shared_gate^T | 0),
top-8 of the 256 logits, weights = softmax over the 8 selected logits (= renormalized top-8 of the full softmax: the
denominator cancels). Experts TP on the intermediate dim: chip c owns intermediate [256c, 256c + 256) of every
expert and of the shared expert. Output = partial [B, 2048] per chip; chip0 + chip1 = full MoE output. Router and
shared gate are replicated and computed by the same code on the same data on both chips: routing ids and logits are
bit-identical on both chips (checked by the test).

## DRAM layout facts (the design is built on these)
Interleaved DRAM, 8 banks, page p on bank p % 8 at bank offset (p / 8) * page_bytes. With the `tt/weights.py`
formats (no new weight format needed):
- Wegu [256*2048, 512] bfp8: page e*1024 + k*16 + n is on bank n % 8 at tile offset e*128 + 2k + n/8. So expert e's
  gate column tile b and up column tile b+8 (k = 0..63) are **128 contiguous tiles (139 KB) on bank b**.
- Wed [256*256, 2048] bfp8: page e*512 + k*64 + j on bank j % 8, offset e*64 + 8k + j/8: expert e's down rows
  k = 0..7 for output tiles j = b + 8m (m = 0..7) are **64 contiguous tiles (70 KB) on bank b**.
- Wsgu / Wsd: identical structure (= expert 0).
Every expert splits into 8 equal bank-local pieces: bank b's piece computes intermediate column tile b
(h_b = silu(g_b) * u_b * w, one tile) and, given all 8 h tiles, the 8 output tiles j = b + 8m.

## Cores and roles (11 x 10 grid, logical coords)
- Expert cores (8 banks x R, R = 3 default): bank b's cores sit next to the bank's NOC1-optimal worker
  (`get_optimal_dram_bank_to_logical_worker_assignment(NOC_1)` = (0,0) (0,8) (0,2) (0,5) (6,0) (6,8) (6,2) (6,5)):
  r=0 (x,y), r=1 (x+1,y), r=2 (x,y+1), r=3 (x+1,y+1). Columns 0,1,6,7.
  Items = [shared expert, union of the batch's routed experts in ascending id order]; core (b, r) takes items
  i = r (mod R) and reads only bank b. At B=1, 9 items: 3 per core with R=3 (balanced).
  Per item: BRISC (NOC1) streams the 139 KB gate/up piece (blocks of 2*KB tiles, GU_DEPTH blocks in flight via
  transaction ids); TRISC h = silu(x@Wg) * (x@Wu) * w (HiFi2, w = column e of the dense weight matrix W moved to
  column 0 by a selector matmul with P32, HiFi4); NCRISC sends h to slot (item, b) of the 8 peers (b', r) and
  receives theirs (ring of D_HX=4 items with per-slot count/credit semaphores); NCRISC streams the 70 KB down piece;
  TRISC acc[m] += sum_k h[k] @ Wd[k, m] (HiFi2, fp32 accumulation across items: previous acc unpacked to DEST
  in fp32, then the matmul accumulates on top). TRISC pipelines GU(t+1) before D(t).
  At the end core (b, r) sends its 8 fp32 partial tiles to HC cores j = b + 8m (slot r).
- HC cores j = 0..63 (`core(j)`): sum R fp32 partials (unpack-to-dest + SFPU add) -> bf16 tile j (the all-reduce
  input). In the microtest they write it to DRAM.
- Router cores (36): x = 2..5 (K quarter q = x - 2), y = 0..8 (N tile n = y). Each reads its 16 Wr tiles
  (32 KB, at program start) and computes the partial over K tiles [16q, 16q+16) (HiFi4, fp32 DEST); the q = 0 core of
  each N tile adds the other 3 partials exactly (unpack-to-dest + SFPU add) and writes the logit tile into the hub's
  cb_lg slot n.
- Distributed top-k: the q = 0 router core of logit tile n < 8 computes per-row top-8 of its 32 columns (BRISC even
  rows, NCRISC odd rows; fp32 bits -> order-preserving uint keys, integer compares since BH RISC-V has no FPU; ties ->
  lower id) and writes (8 keys, 8 ids) per row into the hub's cb_tk (sem_tk, 16 increments).
- Hub (9, 9): BRISC merges the 8 sorted candidate lists for even rows, NCRISC for odd rows. Forced routing: ids read
  from DRAM (fid [B, 8] uint32) instead, logits looked up at those ids. BRISC writes the 8 selected
  logits per row into a compact tile `sel` (pre-filled with -1e30 by TRISC), the ids, and the union list
  (rt[0] = U, rt[1..U]); multicasts the list to the expert columns (sem_rl). TRISC: ws = exp(sel) / rowsum (one tile),
  W tiles 0..7 zeroed, W tile 8 = sigmoid(logit 256) (shared gate, column 0); BRISC scatters ws into W[b, id] and
  multicasts W (9 fp32 tiles, sem_rw). The P32 selector tiles are multicast to the expert columns at program start.
- xm (microtest only): in each expert column rows 0..7 read 8 xm tiles each from DRAM and loopback-multicast them
  down the column; in router column q rows 0..7 read 2 tiles of quarter q each. In the fused layer xm comes from
  the HC cores (see Integration).

## CBs (one-shot unless noted) and L1 per core
All cores: xm 64 bf16 (128 KB), cst 33 bf16 (E0 + P32_0..31), W 9 fp32, rt 1 bf16, pin R fp32, out 1 bf16, ts 2.
Router: lg 9 fp32 (also hub), wr 16 bf16, rpo 1 fp32, rq 3 fp32. Hub: lg, sel, ws, p, s (1 fp32 each), fid, tok,
tok2, ido 1 bf16 (ids + 2 bitmaps), tk 8 bf16 (router+hub; 8 lists x 32 rows x 16 words); router: tks 1. Expert: gu ring NBLK x 2KB bfp8 (default 8 x 32 tiles = 278 KB), dn ring 3 x 64 bfp8
(209 KB), h 2 bf16 (FIFO), hx ring 32 bf16 (FIFO, 4 items x 8), acc 16 fp32 (FIFO ping-pong), po 8 fp32.
Unpack-to-dest fp32: rq, lg, sel, acc, pin (never fed to the FPU).
L1 for CBs per core (KB, R=3, KB=16, NBLK=8): all cores 250, router 352, hub 326, expert 890 (gu 278, dn 209,
xm 128, ...). Fits the ~1.4 MB BH L1; the fused layer must give expert cores ~640 KB on top of the common set.

## Semaphores
sem_xm 0, sem_rp 1 (hub: 9 logit tiles), sem_rl 2 (routing list), sem_rw 3 (W), sem_po 4 (HC partials, R),
sem_cnt0..3 5-8 (hx slot counts), sem_crd0..3 9-12 (hx slot credits), sem_rq 13 (router q=0: 3 partials), sem_tk 14 (hub: 16 candidate-list increments). 15 total.

## Accuracy (layer 0 real weights, fp32 torch reference on the same bf16 inputs)
| case | PCC (device routing) | PCC (forced) | ids vs fp32 | logit max err |
|---|---|---|---|---|
| B=1 random xm | 0.999929 | 0.999929 | 1/1 | 1.49e-3 |
| B=1 golden L0.moe_in | 0.999985 | 0.999985 | 1/1 | 1.02e-3 |
| B=32 random xm | 0.999928 | 0.999928 | 32/32 (1 near-tie row) | 2.27e-3 |
| B=32 golden | 0.999983 | 0.999983 | 32/32 (4 near-tie rows) | 2.20e-3 |
Chips bit-identical (routing ids + logits) in all cases. Shared-gate logit err <= 1.5e-4.

Router limit: the FPU matmul rounds each K-chunk partial to ~tf32 (10 mantissa bits) before the fp32 DEST
accumulation, even at HiFi4 with fp32 dest (emulation in the test reproduces this). Logit errors are ~1e-3..2.3e-3,
so near-ties with a 8th/9th gap < ~3e-3 can flip vs fp32 (TIE env, default 3e-3). Exact fp32 logits would need SFPU
dot products (bf16 -> fp32 on SFPU, ~2048x256 MACs per row: cheap at B=1, ~8x more at B=32), not done.

## Measured (chip0 stamps, 1.35 GHz ticks; program start -> last HC tile written)
Floor bytes/chip = Wr 576*2048*... + (1 + U) * 1536 tiles * 1088 B (B=1: U=8 -> 16.2 MB; B=32 random: U=122 -> 206.7 MB).
| B | measured | floor @480 GB/s | ratio |
|---|---|---|---|
| 1 | 65-68 us | 33.8 us | 1.94-2.0x |
| 32 | 558.8 us | 430.7 us | 1.30x |
B=1 breakdown: xm in L1 ~12-17 us (DRAM reads by 8 readers per column, contended), logits at hub ~14-17 us,
routing list multicast ~20-22 us, W ~25-27 us; expert GU streams finish 41-58 us, partials sent 54-67 us, out 68 us.
B=32: top-k done at 60 us (was 128 us with hub-only top-k), streams end 509-547 us (~380 GB/s aggregate), tail 11 us.
Sweep at B=1 (R / KB / NBLK / DEPTH): 3/16/8/1 best (65.8 us); deeper trid pipelines and R=4 did not help.

## Why B=1 is 2x floor (limits, next steps)
1. ~20 us before routing is known, during which only the shared expert (8 cores) and the router weights stream:
   DRAM sits mostly idle. In the fused layer xm comes from L1 (saves ~12 us) and the router/shared weights can be
   prefetched during the attention stage, which removes most of this.
2. Per-core stream rate is ~10-15 GB/s with 24 readers; 3 items per core in series -> 14-18 us per item. More readers
   per bank (spread each expert piece over 2 cores) or reading routed pieces into all 24 cores split by k would raise
   aggregate bandwidth; R=4 alone did not.
3. ~8-12 us tail after the last GU block (down projection + h exchange + partial send).
4. Router accuracy (above).

## Integration (fused layer)
- Input: xm must be in cb_xm (64 bf16 tiles) on every expert core and router core before sem_xm reaches its count;
  replace the DRAM-reader block (`xrect`) with the HC-core multicast of the layer.
- Output: HC core j holds the bf16 partial tile j in cb_out (1 tile) after hc_sum -> feed to allreduce directly.
- CB ids are named CT args (cb_*), sems ids 0..14 as above; common RT args: a_xm, a_wr, a_sgu, a_sd, a_egu, a_ed,
  a_cst, a_fid, a_out, a_ids, a_lg, a_ts, B, forced, R, hub_x, hub_y, exp_rects[10]; per-core: core_idx, j, ridx, b,
  r, peer[16], hct[16], xrect[20]. CT: gu_kb, gu_nblk, gu_depth.
- Helpers: mc_addr, read_pages, send_tiles, wait_sem, stamp/ts_flush used from common.hpp unchanged; trid read
  pattern adapted from deepseek_v3_b1 dram_streaming_experts_matmul.hpp; custom-fidelity matmul wrappers
  (mm_f / mmb_f over llk_unpack_AB_matmul + llk_math_matmul<F>) live in moe.hpp.
