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
- Hub (9, 9): NCRISC top-8 of logit columns 128..255 per row, BRISC columns 0..127 and the merge (fp32 bits -> order
  keys, integer compares; ties -> lower id). Forced routing: ids read from DRAM instead. BRISC writes the 8 selected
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
tok2, ido 1 bf16, tk 2 bf16. Expert: gu ring NBLK x 2KB bfp8 (default 8 x 32 tiles = 278 KB), dn ring 3 x 64 bfp8
(209 KB), h 2 bf16 (FIFO), hx ring 32 bf16 (FIFO, 4 items x 8), acc 16 fp32 (FIFO ping-pong), po 8 fp32.
Unpack-to-dest fp32: rq, lg, sel, acc, pin (never fed to the FPU).
L1 for CBs (KB): see "Measured" (printed by the test).

## Semaphores
sem_xm 0, sem_rp 1 (hub: 9 logit tiles), sem_rl 2 (routing list), sem_rw 3 (W), sem_po 4 (HC partials, R),
sem_cnt0..3 5-8 (hx slot counts), sem_crd0..3 9-12 (hx slot credits), sem_rq 13 (router q=0: 3 partials). 14 total.
