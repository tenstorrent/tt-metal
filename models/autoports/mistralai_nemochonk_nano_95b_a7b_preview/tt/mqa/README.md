# Sparse MQA (DSA) mixer stage

Eight blocks (idx 3, 7, 12, 17, 22, 27, 32, 36) use the sparse MQA mixer: 16 query heads x 256, one K/V head
(256), no RoPE, scale 1/16; a lightning indexer (4 heads x 128, relu, per-head weights) picks the top-2048 cached
positions per query (all positions while t < 2048). Math as in doc/ARCH.md §3; torch version in `golden.py`
(matches `reference/model.py` `Reference.mqa` exactly, max diff 0.0 on 2200 tokens).

Files: `golden.py` (fp32 parts), `cache.py` (paged caches, page copy kernel), `prefill.py` (ttnn ops),
`decode.py` + `kernels/mqa_decode_role.cpp` + `kernels/mqa_ccl_role.cpp` (fused decode stage),
`kernels/mqa_decode_common.hpp` (layout constants shared with decode.py), tests `tests/test_mqa_prefill.py`
(`long` mode: 32K selection check + timings), `tests/test_mqa_decode.py` (`time` mode), op probe
`tests/probe_mqa_ops.py`.

Package API (`tt/mqa/__init__.py`): `allocate_mqa_caches(mesh, mqa_blocks, num_kv_blocks, block_size=None)
-> {block_idx: MQACache}`, `prepare_mqa_weights(mesh, block)`, `mqa_prefill(...)`, `MQACache`, `num_blocks_for`.

## Caches: sharded by sequence (cache.py)

vLLM block size B = 32 x ND (128 on the 1x4 mesh). Chip c holds positions [32c, 32c+32) of every block; position
p lives on chip `(p % B) // 32` at local row `pt[p // B] * 32 + p % 32`. Per chip and MQA layer:

| tensor | layout | bytes / token (mesh) | per chip |
|---|---|---|---|
| `kv`  | ROW_MAJOR bf16 `[num_blocks * 32, 512]`, row = `K(256) \| V(256)` | 1024 | 256 |
| `idx` | TILE bfp8_b `[num_blocks, 1, 32, 128]` (indexer keys after LayerNorm) | 136 | 34 |

290 B per token per layer per chip, 2.32 KB per token per chip over the 8 layers: ~1.3 M cached tokens (all users
together) in ~3 GB per chip. `num_blocks_for(free_bytes_per_chip, reserve_frac, layers)` sizes the pool from measured
free DRAM; `allocate(mesh, num_blocks)`, `allocate_all`, `allocate_mqa_caches` allocate. A `kv` row is one 1 KB NoC
read (the decode gather); a key tile holds the chip's 32 positions of a block, so the indexer streams whole tiles.
Helpers (one generic_op each, `kernels/page_copy_role.cpp`): `fill_kv`, `fill_idx` (contiguous -> paged; every chip
writes only its own rows), `gather_kv`, `gather_idx` (paged -> contiguous in position order: local copy, then
all_gather on the row dim).

## Sharding decision (decode)

Bytes each chip must read per user per layer and step (indexer keys of all cached positions + K|V rows of the 2048
selected; t = context):

| layout | per token per chip (8 layers) | 4K | 32K | 1M | cross-chip exchanges per layer |
|---|---|---|---|---|---|
| R: replicated, chip = 4 of 16 heads | 9.28 KB (~0.5 M tokens in the free DRAM) | 2.65 MB (5.2 us) | 6.5 MB (12.7 us) | 144.6 MB (282 us) | 0 |
| D: sharded by head dim | 2.32 KB | | | | all-reduce of all T indexer scores before relu: not possible (relu is per head of the full dot product) |
| S: sharded by sequence (chosen) | 2.32 KB (~1.3 M tokens) | 0.66 MB (1.3 us) | 1.6 MB (3.2 us) | 36.2 MB (71 us) | 4 small ones (q heads, 2 histograms, partials) |

S has the capacity of a sharded layout and the smallest per-chip read; its cost is fixed latency (four fabric
exchanges per layer), independent of context. Replicated bfp8 K|V would hold only ~0.87 M tokens and still read 4x
the keys. No better layout with the same capacity found.

## Prefill (prefill.py)

`prepare_mqa_weights(mesh, block)` -> dict of device weights (disk-cached under `ckpt.CACHE/mqa`); the q-side
indexer LayerNorm affine is folded into wq_b (weight `W_q * w_qn`, bias `W_q b_qn`).
`mqa_prefill(w, h, caches, page_table_row, start_pos, n_valid=None, *, reduced=False)` -> per-chip partial
`[1, 1, T, 3072]` (sum over chips = the mixer output), as DESIGN.md "Shared helpers and the prefill stage API".
Any `start_pos` (a partial first tile is re-read from the cache), any `n_valid >= 1` (rows >= n_valid never reach
the caches); `page_table_row` is a host int32 row. `reduced=True` returns the replicated output (all_gather instead
of the caller's all-reduce). Ops: projections (ttnn.linear; wq/wo full copies per chip, ~27 MB per layer bfp8),
indexer scores as matmuls, top-2048 by `topk` + mask over [0, t], dense masked SDPA (k chunk 256), each chip computes
a slice of query rows; keys of the prefix are gathered across chips.

Accuracy (1x2 card, real block-3 weights, synthetic normed inputs, vs fp32 golden): fresh 256 / 2560 tokens y PCC
0.99994 / 0.99989; chunked 1536+1024 0.99992 / 0.99953; chunks [0,37) [37,38) [38,200) equal one prefill [0,200)
(y PCC 0.99998, caches bit-identical); padding rows untouched / zero; caches K, V PCC 1.0, kI 0.99997. 32K fresh
prefill on sampled rows (0, 1, 2047-2049, 5000, ..., 32767): PCC 0.996-0.99998 (selection over up to 32K keys).

Timings (1x2 card, one layer, host-dispatched ops, synchronized): 128 tokens 1.52 ms, 4096 10.4 ms, 32768 215 ms.
FPU floor of the stage on 4 chips at HiFi2 (950 MHz, 110 cores; projections 28.7 M MAC/token, indexer 256 t,
sparse attention 8192 min(t+1, 2048)): 9 us, 0.41 ms, 4.1 ms. The gaps: at 128 op dispatch (~60 ops); at 32K the
dense masked SDPA (computes all t keys, 8x the sparse work at 32K) and the dense indexer score matrix. A sparse
prefill attention kernel (gather the 2048 selected rows per query tile) is the next step there.

## Decode (decode.py, kernels/mqa_decode_role.cpp, kernels/mqa_ccl_role.cpp)

One program per chip; the kernel header comment has the per-RISC split. Per user a group of G = 64 / next_pow2(B)
cores (rectangle in the 8x8 area), core 0 its leader; one CCL core per chip (default logical (8, 0)).
Per step: the leader sends its 4 q heads to the other chips (fabric); every core scores the chip's key groups it
owns (j % G == g; 1024 fp32 scores per matmul tile); 16-bit radix select of the mesh top-2048 in two 8-bit
histogram rounds: slices merged over the NoC inside the chip, merged slices to the leader, chip histograms
all-gathered over the fabric, the leader multicasts the threshold; tie quotas by chip then core order (the owner of
the threshold bin's slice has every core's count; the leader finds the threshold from per-slice totals first,
then the bins of one slice). Each core gathers its selected K|V rows (1 KB reads) and runs flash attention for all
16 heads in passes of up to 2 chunks (64 keys); it sends its row maxima m (fp32) into each combiner's A tile and its
unscaled partials (O_k, l) as bf16 tile faces straight into the combiners' stack tiles (no untilize / tilize).
Combiners (one per d tile) need no max exchange: on TRISC, R_h = column max-reduce of the A tiles (row r of A holds
m of cores r and r+1, so each column half covers every core), W = exp(A - R), and the weighted selection tile
rt = Sel16 (x) row 2rt of W (row-indexed broadcast); one matmul pass then gives sum_g w_g O_g and sum_g w_g l_g.
All maxima are tf32-exact (outputs of the FPU max-reduce), so the FPU sees them without rounding and R is consistent
between the combiner and the mesh combine. Rows of chip d's heads go to chip d's leader as 32 B face rows straight
from the result tiles (one fabric packet per user and chip); the leader combines the chips flash-decoding style
with one normalized weight tile (WS[h, r] = w_r / sum_c w_{4c+h}, w_r = l_c exp(M_c - M)) and one matmul per d tile,
and writes [B, 4 heads x 256]. Inactive rows (pos < 0): no append, no page-table use, output row 0.
Appends (K|V row, patched indexer-key tile) happen on the chip and core that own position t.

Interface: decode.py docstring. Inputs per user: q [4 heads x 256] of this chip (unscaled), qi [4 x 128] after
LN + wq_b, wi [4] (x 128^-0.5 x 4^-0.5), K|V [512], kI_t [128] after k-LN; pos, page table. 31 CB ids, 12 program
semaphores, 4 global semaphores, one L1 staging tensor on the CCL core.

Accuracy (1x2 card, real weights): appends exact (kI bfp8 rel ~0.01); every selection a valid mesh top-2048 of the
16-bit keys and of the fp32 scores (margin <= 4e-4); out vs attention over the device set PCC >= 0.99999 in all
cases (b1/b2/b4/b16, t = 5 .. 9200, chips with no positions included); vs fp32 attention: PCC >= 0.9996 except where
the threshold falls inside a run of exactly-zero indexer scores (t=9200: 747 zero scores, 208 of them needed), where
the fp32 top-k itself is not unique (any choice among the ties is a valid top-2048).

Core map: `MQADecode(..., rects=[(x0, y0, x1, y1) per user], ccl_core=(x, y))`, every group G cores (a power of two),
core 0 the leader. Default: the 8x8 area split by `group_shape`. L1: CB region ~1.0 MB at G=64 (combiner stacks of 16 G
rows), ~0.6 MB at G <= 16.

### Role form (landing mode) for the fused mixer program

`MQADecode(mesh, cache, B, max_ctx, rects=line_rects(B, free_cores, 32), ccl_core=(10, 8), prog=P, land=dict(...),
ln=ln_consts(W, wqi_deployed), io=dict(pos=..., pt=..., const=...))` adds the stage's roles (worker cores + CCL core)
to the host program P (names prefixed "mqa."); `extra` lists the tensors the program touches.

- Placement: decode_layout leaves rows 2, 5, 8 free (33 cores); 32 workers in those rows, CCL core (10, 8). A user's
  group is a union of up to 3 line rectangles (group multicasts go out once per rectangle).
- Inputs (all [R,32] tiles, R = rows_for(B)): act (h, bf16, 96 tiles, relay multicast), mqa_idx (fp32: qi_raw 16 |
  ki_raw 4 | wi 1; streamed first), mqa_qkv (bf16: this chip's q 32 | K|V 16; streamed second). One semaphore
  (id, count) each on the worker cores.
- q-LayerNorm: LN(h) Wqi^T = rstd (h Wqi^T - mu c1) with c1 = row sums of the deployed gamma-folded Wqi, plus
  c2 = Wq_b beta. mu and rstd: each user's act row tile read as 3R 32x32 views (user r owns the face rows = r mod R),
  min(G, 3R) cores sum SelR x X and SelR x X^2 on TRISC, the leader adds the partial rows (ONES x A) and takes
  rstd on the SFPU. k-LayerNorm (128 values) on the leader too. The leader multicasts the 4 qI tiles and the kI
  tile to its group; the owner of position t places kI into its key-tile patch.
- Order: the indexer path only waits for act and mqa_idx; q / K|V are used after the selection (q exchange after
  the histogram rounds on the CCL core; K|V append right before the gather), so the q / kv projection streams
  under the selection.
- Output: the leader writes each head's 8 d tiles as 2 face rows of 32 B into the relay's mqa_o landing
  (tile 8h + k, row u % R), then +1 on the relay semaphore (B per chip).
- Precision of the indexer q: qi_raw and ki_raw (fp32 landing) unpack to DST in fp32 (`unpack_fp32_cbs`); through
  srcA they were truncated to tf32 (indexer q 1.3e-3 off, top-2048 margins up to 1.28e-3 vs fp32 on two b16 users).
  The q-LN runs on one tile (row 4k + h = head h, d chunk k) and four exact 0/1 matmuls (PT_k) place the q tiles.
- Constants: every core builds its constant tiles in its own L1 (zero / ones tiles and the leader's LayerNorm tiles
  from DRAM, the 0/1 patterns as zero copies plus single stores). Group traffic for them cost 9.6K ticks (leader
  reads, multicasts) or ~50K (every core multicasting a share: many sources into one rectangle serialize).
- Cross-chip: the CCL staging is a program landing (`prog.landing`, no L1 resident; 156 KB at B = 16). The CCL core's
  fabric writes go into the peers' leader CBs (cb_dm, cb_land) under the entry handshake (fused/README "Entry
  handshake"): the leaders signal the CCL core at kernel start, each CCL RISC announces to its direction, the waiter
  RISC consumes nd - 1 entries before the first send.

### Opt-in paths (NEMO_MQA_EXP, comma list; kernel EXP_*) and checks

A path lands opt-in and becomes the default after its device check (doc/AGENT_RULES.md). Before every commit:
`python tests/host_mqa_decode.py` (host-only construct of every path: CB / semaphore ids, runtime args, CB bytes vs
L1 top - 320 KB; a ttnn stand-in, no device) and the offline kernel compile.

| flag | what | expected (b1/32K) | status |
|---|---|---|---|
| (lscale) | core partials O x bf16(l)/l: one consistent l in the combiners' ratio | accuracy | default since 6b39e9c0b2d (`nolscale`: old path) |
| mask | attention mask tile by 32 stores + doubling NoC copies (was 1024 single L1 stores, 12.6K ticks) | -9..-15 us | **default** (`nomask` = old path): mqa_flags at 7a1a576e6d0 same fails as the default path (the known small-t / t=6748 gain fails, no new); mqa_times b1/32K land 108.5 -> 102.6 us (-5.9 us) |
| ksplit | qI multicast alone; the new key normalized by its owner core | -4 us | queued |
| spec | speculative round 2: previous step's round-1 bucket histogrammed in pass 1, one exchange on a hit; leader computes the tie quotas | -14 us on a hit | **HANGS on the hit path** (2nd run, mqa_hb4 at b4 [-1,3000,-1,40] G=16: leader waits s_merged; also b1/32K land rows): never default until fixed |
| outw | stateful one-packet NoC writes (combiner head rows, output rows), leader fm tiles by stores, combiner W rounded once | -3..-4 us | queued |
| fasth | pass 1 with 4 score loads in flight | -2..-3 us | queued |
| mcomb | mesh combine distributed over the combiners (each copies the leader's landing, combines and writes its d tiles); landing mode: min(G, 8) output increments per user (`MQADecode.out_incs`, caller's `land['out_incs']`) | -5..-6 us | mqa_flags: accuracy = default path (no new fails); mqa_times b1/32K land 108.5 -> 106.4 us (-2.1 us). Not default: the fused block's relay must count `out_incs` first. All six flags together hung in a 2nd run (mqa_flags at b4 [-1,3000,-1,40] G=16; mqa_times b1/32K land): bisected to **spec** (mqa_hb4: spec alone, 2nd run = the speculative-hit path, stalls; mcomb,outw run2 hb1, ksplit,outw,fasth run2 hb5 and all six in one run hb3 pass) |
| nsplit | (d): pass-1 keys and the round-1 histogram split between BRISC (key columns 0..15 of every group) and NCRISC (16..31); NCRISC reads the score tiles in place between its key-tile pushes, BRISC pops each after NCRISC's count (semaphore s_nsp, only with the flag) and merges NCRISC's histogram (X_SEND); matters at B=16 (4096 keys per core at 32K) | -3 us b1, more at B=16 | queued |
| dbgo | diagnosis only (debug runs, t < 512): core 0 dumps its partial tiles O~_0, l~ and its combiner output o_0 into the debug page; the test prints per-head gains per stage | - | queued |
| r7even | mesh-combine output rounded to 1+6 bits via the nearest bf16, ties to even (mqa_sfpu::round_r7_even): fixes the small-t gain defect | accuracy (defect fix) | **check PASSED** (mqa_r7e at 6be4517dda7): t=5 diag set (b1 G=4/8/32/64, b4, b16 t=5..20, b16 grid) no fails (t=5 0.99732 -> 0.99999); full case list no fails (incl. the old marginal t=6748 wo 1.00105); 168 users max abs(gain-1) 7.5e-4, wo 9.6e-4; r_b16g2 only the 2 known selection margins. **Default** (lead: into the RC; `nor7even` = old rounding) |
| kring | static L1 independent of max_ctx: the keys in an L1 ring of 16 KB (8192 16-bit / 4096 sel24 keys since 4eaa2e41296, was 32 KB; `NEMO_MQA_KL1` overrides, tests); a core owning more keys writes each score tile's 2 KB of keys to its DRAM page ([user, core] pages of KEYCAP keys, the debug layout) and round 2 / the compaction stream them back in 16 KB halves (next half in flight); the page table keeps only the core's own groups (j = g + i G), read 4 KB at a time. Spills only at B=16 G=2 past 128K per user (B=1 G=32 past 2M: never) | L1 (RC: served 1M) | opt-in 4e502dbe6e7; host: B=16 r16 1M MQA-role end 1181568 -> 935808 (fused + 249856 landings ~1185664 < top - 320 KB = 1220608), B=1 rows 1M 978816 -> 947072; not with nsplit (raises). Device: mqa_kring (default cases; KL1=1024 forced spill on r_b16g2 + b1 G=4 t=20000; t=140000 G=2 real spill), mqa_kringt (b7402ade271, land, shared pt; default -> kring): b1 32K 101.7 -> 103.1 us, b1 1M 405.6 -> 425.5 (no spill: the page-table load read the whole 32 KB max_ctx row 4 KB at a time, serially), B=16 32K 350.0 -> 372.8 (no spill, cause open), B=16 1M default build throws (CB region 1249280 vs L1 buffer 1221056 on (5,5)) / kring 6145.4 (spill). 8b918ab2e9d: page-table load only to the user's block, in half-ring chunks with the next in flight; b1 ring 32 KB (sel24 at 1M without a spill). DEFAULT (lead: B=16 32K +22.8 us/layer, ~1%, does not block; the fused B=16 1M build needs it): mqa_l1t (0d89a800686) kring cases bit-identical to the default's (291 RES / REF8 / DIFF8 lines), forced and real spills and the r16 dense / radix mixes without a hang; l1ctx3 (33f8077, framework) fused B=16 1M with fp8idx + kring + sel24 end 1199552, margin 20.6 KB; B=1 1041984 (+16 KB: the 32 KB b1 ring). `nokring` restores the key array; off with spec / nsplit (not built with them). mqa_kringd (cost diagnosis) still queued. L1 for fused B=16 at 1M (l1ctx at 4e502db, framework's allocate_dfb emulation: (0,0) end 1224576 with kring, +3.9 KB over, last CB mqa.land): 4eaa2e41296 -38 KB per MQA core (ring 16 KB; X_SEND 16 -> 2 KB on every path, the DRAM output staging repacked; PT16: 16-bit page-table entries when the pool has <= 65536 blocks, else 32-bit, build assert eea9561da8b). Host (static_cb_end, MQA role alone, B=16 r16 1M, fp8idx): kring 939456 -> 900544, kring+sel24 949696 -> 910784 (pool > 65536 blocks: 918976); with l1ctx's fused overhead (288768) ~1199552, margin ~20.6 KB. Device: mqa_l1t (eea9561da8b, correctness) and framework l1ctx2 (fused 1M fp8idx+kring+sel24) queued |
| kx | kring spill of only the keys past the ring: score tiles 0 .. KR/1024 - 2 stay in L1 (the ring's first KR - 1024 keys), later tiles go through the last 1024 keys (one tile) to the DRAM page; the scans read the resident keys from L1 and stream only the excess back in 512-key halves (was: every tile to DRAM, the whole key set streamed, 3 x 8 KB reads at B=16 t=32768 for 32 keys over) | speed (kringd: B=16 32K +24.5 us, all on the round-2 scan) | opt-in; host model of the layout (scratch: every key once at its index, KR 1K..16K, ngroups around each boundary), HOSTCHECK, offline compile (16-bit, sel24, KDUMP); mqa_kx (spill cases, outputs vs the ring) and mqa_kringm3 (lead's mixes: 1-2 users at 64K / 128K / 512K among 4K) queued after the RC run |
| sel24 | selection at 24 key bits (32-bit keys, a 3rd radix round on bits 15..8 inside the 16-bit threshold bucket in round 1's slots, + one CCL phase) and the scores with hi / lo bf16 head weights (I_WLO, wsel pages 4..7) and the ReLU operand split (SFPU: hi = 13 low bits cleared, exact in the tf32 source register; lo = x - hi): w_hi r_hi + w_hi r_lo + w_lo r_hi. Not with spec / nsplit | accuracy (the 16-bit select is out of bounds vs the fp8 golden) | opt-in d01da8c5fdf; CPU bound over mqa_fp8a's 91 rows: all 86 non-tie rows pass (worst 9.3e-8) vs 40 / 91 for the 16-bit select; mqa_sel24 (3d1d2e274cb) HUNG on its first case (b2 t=[20, 40]): every MQA core done, the CCL core polling its phases (mqa_ccl_role.cpp:72): round 3's phase waited for s_ch0 >= 2 NB, dense users add 1 only. Fix 39225384b18: round 3 on its own CCL semaphore s_ch2 (dense users add 1); a 2nd dense s_ch0 increment would release round 1's phase early. Hang checks in the case list (B=16 land: all dense, none dense, dense + radix mixed incl. 2047/2048/2049, -1, 32K; also on r16 in the job). Re-check in mqa_l1t. mqa_sel24t (3d1d2e274cb, fp8idx, land; -> sel24): b1 32K 122.4 -> 142.5 us, B=16 4K 233.9 -> 269.8, B=16 32K 381.3 -> 479.1 (+97.8; ticks: round-2 scan 53.5K -> 70.2K, round-3 scan ~57K + exchange ~25K, compaction 42K -> 69K: ~14-17 ticks per key word, one L1 load latency each). scan4 (7698249d13b, opt-in): the scans load 4 words ahead; mqa_scan4 / mqa_scan4t queued. Lead's rule (as prefill's SEL32): after scan4t, sel24 on vs off TT-vs-TT at the decode step (teacher-forced, ~200 steps, B=1 / B=16 at long positions): KL mean < ~1e-4 and top-1 > 99.5% -> sel24 stays opt-in (16-bit select precision a recorded limit), else default at its post-scan4 cost mqa_sel24m (c466286be3f, whole model on vs off, teacher-forced 200 steps): B=1 32K+ KL mean 6.96e-4 p95 2.10e-3 top-1 100 %; B=16 long user 4.73e-3, top-1 99.0 %; B=16 short users (2800..7000) KL mean 0.120, max 14.0, top-1 95.3 % (next-token acc off 71.6 / on 70.2 %): not a selection-precision size; off and on ran from separate snapshots with no off-vs-off floor. mqa_sel24m3 (a70901d5084, one snapshot, every run vs run (1)'s default logits; whole model, teacher-forced 200 steps) decides: (2) default again KL 0 exactly, top-1 100 % on all 3400 rows (the fused B=16 path is deterministic); (4) nokring (key array) vs kring KL 0 exactly on all 3400 rows, incl. B=1 at 32K+ (past the 16K ring: the spill path); (3) interim MQA all rows KL mean 9.83e-4 / top-1 99.03 % (B=1 7.19e-4 / 98.50 %, B=16 long 1.11e-3 / 99.50 %, short 9.92e-4 / 99.03 %); (5) sel24 all 9.89e-4 / 98.79 % (B=1 6.84e-4 / 99.00 %, B=16 long 9.18e-4 / 98.50 %, short 1.01e-3 / 98.80 %), next-token acc 71.12 -> 71.15 %; short-user KL flat over the steps in both (3.7e-4..1.2e-3). The worst rows are the same positions under interim and sel24 (slot 5 pos 4106: 5.3e-2 / 4.7e-2; slot 6 pos 4395; slot 5 pos 4110..4114; slot 15 pos ~7106): sensitive positions, not a faulty layer (lead: first-diverging-layer hunt dropped). sel24 stays opt-in (lead): ~1e-3 KL, no accuracy gain, +20..98 us per step; the script's DECISION line is not applied. mqa_sel24m's 0.120 is not reproduced on the current snapshot; cause unpinned (c466286be3f predates s_ch2 / qfast / klnx, and it ran interim B=16 with kring off). |
| qfast | fp8idx's in-stage qdq on the data movers in one pass of 32-bit loads (4 in flight) into static local memory, then word stores (qdq_bf16_group and the leader's 4-head loop; the old code in the else branches) | speed (fp8idx +19.5 us / MQA layer at b1 32K, mostly the leader BRISC's qdq) | opt-in c0c18c7abcb; mqa_qfast: 226 RES / REF8 lines identical to mqa_fp8a (fp8 case list + r_b16g2); mqa_qfastt: b1 32K 122.3 -> 115.9 us, B=16 32K 380.4 -> 375.0. **Default** 8899d0a2de0 (noqfast = old) |
| scan4 | the key scans (rounds 2 / 3, compaction) load 4 words before using them (each L1 load waited for the previous key's histogram store) | speed (sel24's scans; the 16-bit path too) | opt-in 7698249d13b; mqa_scan4 (case list = mqa_l1t's lines) / mqa_scan4t queued |
| klnx | the new key's LayerNorm statistics from fp32 sums: X, X (.) X and the row sums split hi / lo (SFPU; hi exact in tf32) into rows the same row-sum matmul also sums (0..3 -> 4..7, 0..7 -> 8..15) | accuracy (fp8 append: landing-mode kI rel 0.0207-0.0231 > 0.02 in 5 users: one element one e4m3 step off; cause the tf32 source registers of the row-sum matmuls (host_kln_emu: 28/40 users reproduced exactly; not double rounding: 0/40), not the rounding chain (bf16 nearest then e4m3, as the reference) | opt-in fa352a6c9cd; emulated rel 0 for all 40; APPEND8 per-element check (fe6e5d5c4f3, alongside the unchanged rel check); mqa_klnx queued. Decode append == prefill row: with the prefill agent's key path DEFAULT (noklnx restores the plain row sums) on mqa_klnx (fe6e5d5c4f3, fp8 land, 75 users each): rounding differences vs the reference's 93 -> 42 elements, kI rel > 0.02 4 -> 1, users with kI rel > 0 46 -> 27, APPEND8 non-neighbour elements 8 -> 5 (the same users with and without: u9 t=4718, u10 t=5241, b16 u1 t=132, u6 t=32767: not the stats); fp8-sel (28) and gain (1) fails unchanged; r_b16g2 13 / 47 users > 0. Not exact as emulated (rel 0 for all 40): a residual ~6e-5-relative stage error; mqa_apppf (1bd0cbf27ea): decode vs golden 27 -> 12 el over 17 rows. Next: 3-part bf16 split (the multiplier's coverage of a tf32 operand is not established), 1-pass vs 2-pass var ruled out on the host (mean/std <= 0.09). Cost not measured (4 SFPU passes on one tile, once per step). |
| klnx3 | klnx with 3 bf16 parts per operand (hi / mid / lo rows; the first matmul's part sums folded on the SFPU and split again): exact products at any fidelity-phase coverage of a source operand (klnx's tf32 hi / lo left 42 rounding differences on device vs 0 emulated) | accuracy (fp8 append) | opt-in 2304a38d4b4; host + offline compile; mqa_klnx3 / mqa_klnxt (klnx cost) queued after the RC run. Decode defaults frozen for the RC run (lead) |
| qlnx | landing-mode qI = rstd (qi_raw - mu c1) + c2 in fp32: exact bf16 hi / lo squares of the h views, hi / lo h-stat partials before each row-sum matmul (users in rows 0..7, lo in rows 8..15; leader rows NW + g), rstd / mu rstd through cb_corr as hi rows 0..15 / lo rows 16..31, c1 / c2 bf16 lo in const rows 16..31 (folded after each copy). Default: qI rel 2.3e-4 to 3.0e-4 from four sources (bf16 c2, bf16 squares, tf32 partials, tf32 rstd copy). Through the fp8 qdq that flips 1-8 of the 512 e4m3 qI values per row, and keys near zero score move by up to 4e-3 | accuracy (land selection: mqa_diag SC8 / REF8 overlap 0.9927-0.9995 on b8 land; host emulation of the default chain reproduces it: u3 0.9980, u4 0.9985, u5 0.9995, u6 0.9922, u7 0.9990) | opt-in bb6220bc943; emulated qI rel 5e-7, 0 flips, overlap 1.0000 (scratchpad lq/emu_qlnx.py); offline compile G=2/4, RR=1/4/8, sel24+kx, dbgo; 0 KB L1. Queued after the RC run: mqa_qlnx (land cases, r_b16g2 land, sel24 SC8 b8 land; default vs qlnx) and mqa_qlnxt (cost) |
| stglocal | the CCL staging (q, histograms, partial rows: 180 KB at B=16 nd=4) as a one-core landing on the CCL core instead of a program-wide landing (only the CCL core accesses it): -180 KB per MQA group core; needed for the fused B=16 build under the buckets {1,16} residents (decode_mqaf_b16g2 at 78da24a overran by 6-16 KB with 188 KB residents) | L1 | **default** since b1ea1f06514 (`nostglocal` = old): mqa_stgl at ea6f01d0394 (same fails as baseline, none new), decode_mqaf_b16g2d at 405b19bfb76 (fused B=16 + buckets 1,16), mqa_stdiag at 0596e392b7b (StepTrace: 0 stray words) |


Selection margins at large thresholds (mqa_g2dbg, r_b16g2 at b404fa16f8f): u15 t=14660 (DRAM form = the interim path's
kernel) margin 1.12e-3, u12 t=7000 (land) 1.34e-3 vs the test's 1e-3 bound; overlap 0.9985, out gain within 7e-5.
CPU (golden fp32 scores, scratchpad emu_margin.py): 2048th score 0.2005 / 0.1088, 1 ulp16 there 1.57e-3 / 8.5e-4;
16-bit keys alone allow a worst-case margin of 8.8e-4 / 4.4e-4; the device's extra is a +-1 ulp16 bucket flip at a
boundary (device score rounding ~1e-4 relative). The 1e-3 absolute bound bites only when the threshold score is large
(~0.1-0.2); the interim path (same selection kernel) has the same margins. Removing it needs a 3rd radix round on the
threshold bucket's fp32 low bits (not built).

### fp8 indexer (NEMOCHONK_MQA_FP8IDX=1 = cache.IDX_FP8; opt-in at 62723867426, one switch with prefill)

The checkpoint config runs the indexer q / k in fp8 e4m3 with a pow2 scale per 128 values (reference act_quant); the
bf16 qI / bfp8_b kI indexer was a deviation (lead). Past 2048 keys test_mqa_decode now scores the output against fp32
attention over the fp8-indexer selection (golden.fp8_indexer, |gain - 1| < 1e-3, also through wo; REF8 lines with
the fp32-select overlap / margin / gains alongside; 4042b4ff35c). The fp32-score margin is printed, no longer a gate.
- CPU emulation (real weights, the test's inputs; scratchpad emu_fp8*.py), gain vs the fp8 golden: today's inputs
  (bf16 qI, bfp8 kI) overlap 0.969-0.985, gain 0.986-1.0009 / wo 0.985-0.999 (fails everywhere); fp8 q, bfp8(fp8 k)
  overlap 0.995-0.998; exact fp8 q / k with bf16 w 0.997-0.9995, gain 0.9989-1.0017 (a few marginal keys move the
  attention by ~1e-3: the indexer score does not track the attention weight). qI quantized from bf16 instead of fp32
  changes ~13 / 512 values (double rounding) and costs 0.5-1.6% overlap: the landing path quantizes the fp32 LN output.
  The fp8 and fp32 selections overlap only 0.969-0.988: the r_b16g2 "margin" fails were 16-bit-key effects vs fp32.
- Device (62723867426): key cache bf16 tiles (IDXB 2048; bf16 holds e4m3 x pow2 exactly), kidx 32 bf16 pages (2
  sub-pushes of 16 tiles per S_r tile), kold / patched bf16 (+3 KB per core). qI and the new key quantized in the stage
  by integer code on the data movers (kernels/mqa_fp8.h): landing mode on the leader's BRISC (fp32 q-LayerNorm tile
  left by TRISC in cb_s, the PT placement done while writing cb_cout pages 0..3; the bf16 key from cb_cout page 0 ->
  page 4), DRAM mode on each core's NCRISC on the staged bf16 rows (qI: idempotent on qdq'd inputs; an interim
  producer with bf16 qI double-rounds). ksplit is not built for it (raises).
- tests/host_mqa_fp8.py: the kernel quantizer bit-exact vs fp8_qdq_groups on 5.7M values (random at 7 magnitudes,
  bf16 rows, heavy tails, exact e4m3 / subnormal ties, amax at the 1.75 boundary, the 1e-10 floor, zeros). The
  reference's scale is ceil(fp32 log2(fp32 amax / 448)): with amax's mantissa within ~|e - 8| 2^-24 above 1.75 that
  log2 rounds to the integer and the scale is half the exact ceil (559 crafted rows; never for bf16 amax, ~1e-6 per
  group for fp32 qI); the kernel (and prefill's qdq_rows_tt) take the exact ceil; those rows are compared against the
  exact-scale quantization and counted apart (REFLOG2).
- DRAM cost of bf16 keys: +120 B per position per chip per layer: b1/32K +7.9 MB/chip/step (+15 us, 0.27% of the
  5.73 ms step); B=16 with all rows at 32K +126 MB (+246 us at 512 GB/s, ~1.1-1.3%); KV pool +10% bytes per token.
- mqa_ref8 (4042b4ff35c, today's bfp8 path vs the fp8 golden; expected to fail): overlap 0.899-0.9995, gain
  0.946-1.0098 (wo 0.946-1.0089).
- mqa_fp8a (62723867426, fp8idx; case list + r_b16g2, 91 REF8 rows): overlap 0.996-1.0 in 86 rows; 44 / 91 pass
  |gain - 1| < 1e-3. Device-set attention gain within 7.9e-4 on all 135 rows (the misses are selection). Misses:
  (a) 5 rows in exact-zero tie runs (b1 t=5000 x2 overlap 0.970: 345 keys score exactly 0 and the 2048th score is 0;
  b16 u15 t=9200 0.925: 747 zeros; u6 t=2473 0.985 / u5 t=3070 0.990, margin8 0): any split of a tie run is a valid
  top-2048 (the reference's tie-break is implementation-defined; lead: Known limits, still scored); (b) 42 boundary
  rows, |gain - 1| up to 4.4e-3 (1-8 keys differ). CPU, exact fp8 q / k (scratchpad emu_k16.py): the 16-bit keys
  alone reproduce misses of that size (u5 t=4890 0.99732 / 0.99746 vs device 0.99666 / 0.99557; u1 t=3000 0.99750;
  u12 t=7361 1.00120), bf16 wI alone up to 1.5e-3, and swapping the golden's 2048th for its 2049th key moves wo-gain
  up to 1.1e-3. Lead: the 16-bit select is an accuracy-for-speed trade out of bounds: bound a 32-bit select + hi/lo
  wI on CPU over the 91 rows (emu_sel32.py) and build it if most misses close.
- Known limits, top-k ties (mqa_ties, 16-bit select, fp8idx; DIFF8 = the keys where the device and golden.fp8_indexer
  sets differ). Expected: inside an exact-zero tie run the device keeps the lowest positions per core / chip quota and
  the reference keeps its own order, so the swapped keys all score the threshold. Measured: b1 u0 t=5000 thr 0, 345
  keys at 0, 59 swapped (device-only 59 at thr; golden-only 57 at thr + 2 at <= 2.25e-4, 16-bit bucket), fp8-sel gain
  0.97066 / wo 0.96187; b16 u15 t=9200 thr 0, 747 at 0, 153 swapped (152 + 1 at 2.2e-4), 0.99530 / 0.99867; b16 u5
  t=3070 thr 0, 248 at 0, 21 swapped (all at thr), 0.99488 / 0.99571. The other DIFF8 rows (u4, u7, u9-u14) are
  boundary misses: 1-2 keys within ~1e-3 of a nonzero threshold, 1 key at thr (the 16-bit select; sel24 closes them on
  CPU). Still scored and printed, not excluded.
- CPU bound (scratchpad emu_sel32 / emu_sel24 / emu_tf32 / emu_split.py; 70 inputs, exact fp8 q / k, chunked dots,
  reversed head order; vs fp32 attention over the golden selection, chip 0's heads): 16-bit keys + bf16 w 40 / 91
  (non-tie 40 / 86, worst 7.4e-3); 32-bit keys + bf16 w 52 / 91 (4.9e-3); 32-bit + hi/lo w 91 / 91 (5.9e-8); 24-bit +
  hi/lo w 86 / 91, all 86 non-tie (9.3e-8; the 5 tie-run rows depend on the tie-break only); with the ReLU operand
  tf32-rounded (the source register of the weighted-sum matmul) 80 / 86 (2.6e-3); with the ReLU split 86 / 86: sel24.
- Lead: fp8idx default (with prefill's side) once mqa_fp8t shows its cost and prefill's fp8idx_p1 passes.

### StepTrace marks (decode_mqaf_b16g2d)

Negative starts / tens-of-ms spans in the B=16 fused StepTrace: the trace tensor [1260800, 1355520) sits right below
the B=16 residents; no static CB reaches it (tt-metal checks the CB regions against every L1 buffer at the first
enqueue, as it threw at 78da24a) and stglocal's staging lies low on the CCL core (CB base + landings). The tensor is
not zero-filled and timeline() reads every core for every slot (only a program's own cores init theirs): stale L1 of
earlier processes (the bucket-1 residents lived in that band) passes the 100 ms filter. tests/diag_step_trace.py
(0596e392b7b): zero-fill, run the 74 programs one at a time, diff the whole tensor per core after each (stray =
outside the program's slot, or in it on a core it does not use): mqa_stdiag queued.

### Timings (1x4 mesh, standalone program, trace replay of 10 x 5 steps)

Floor = bytes each chip must read per step / 512 GB/s: indexer keys of its (t+1)/4 positions (136 B each) + K|V rows of
its share of the 2048 selected (1 KB each), per user. G = cores per user (64 / next_pow2(B) by default; the fused
block will use G <= 32).

| batch | context | G | v2 f44e2e79956 us | v3a 7747bcc6e6a us | floor us | DRAM util (v3a) |
|---|---|---|---|---|---|---|
| 1 | 4K | 64 | 154 | 105 | 1.3 | 0.01 |
| 1 | 32K | 64 | 160 | 111 | 3.2 | 0.03 |
| 1 | 32K | 32 | - | 108 (452c85b92ce) | 3.2 | 0.03 |
| 1 | 128K | 64 | 183 | 142 | 9.7 | 0.07 |
| 1 | 1M | 64 | 435 | 384 | 70.7 | 0.18 |
| 16 | 4K | 4 | 218 | 184 | 20.7 | 0.11 |
| 16 | 32K | 4 | 340 | 314 | 51.2 | 0.16 |
| 16 | 128K | 4 | 850 | 708 | 155.6 | 0.22 |

Rows placement (the fused block's cores: rows 2/5/8, G = 32 at b1, G = 2 at b16), 06842ba2fe9, DRAM inputs: b1 4K 98.6,
32K 107.2, 128K 140.8, 1M 408.1; b16 4K 194.9, 32K 341.9, 128K 952.3 us. Landing mode (role form, LayerNorms in
the stage) eabcb1a9c6d: b1 4K 104.9, 32K 112.1 us (+5 us: the two LayerNorms; inputs land instead of DRAM reads,
which the standalone test cannot show since it writes the landings before the step).

v3a changes and their measured effect at b1/32K (est. -> measured): leader threshold scan over slice totals
(-15 us est. -> selection phases 114 K -> 74 K ticks, -30 us); max exchange removed (-13 us est.; first version
with a BRISC weight scatter +25 us, with the TRISC weight build -15 us); partials as tile faces (-5 us est. -> -10 us
incl. the combiner tilize).

### Critical-path floor of this design (b1, 32K, G = 32, 1x4)

The step is a chain of dependent phases; each crosses the NoC or the fabric at least once. Per phase: what it must do,
its floor from measured primitives (NoC hop + semaphore ~1 K ticks, fabric hop via the CCL core 4-6 K ticks, TRISC tile
op incl. init 0.3-0.8 K, BRISC L1 load ~10 ticks), and the measured time at 452c85b92ce (ticks at 1.35 GHz).

| phase | floor K ticks | measured K ticks |
|---|---|---|
| inputs land (fused block: from the streamers' landings; standalone: DRAM reads + constants) | 2 | 15 |
| indexer scores, 8 key groups per core (TRISC) | 4 | 12 |
| keys + local histogram, 256 keys per core (BRISC) | 2 | 10 |
| radix round 1: slice all-to-all, merged slices to the leader, fabric all-gather, threshold multicast | 5 | 10 |
| radix round 2 (histogram inside bucket b1, same exchange) | 6 | 21 |
| tie quotas + compaction | 2 | 5 |
| K\|V gather (64 rows of 1 KB per core) | 1.5 | 2 |
| attention, 2 chunks of 32 keys, 16 heads | 5 | 18 |
| partials to the combiners + weighted selection matmuls | 4 | 25 |
| rows to the chips' leaders (fabric) | 4 | 4 |
| mesh combine + output | 3 | 24 |
| total | ~39 K = 29 us | 146 K = 108 us |

So 30 us per layer is the floor of this phase chain, not a reachable target: every phase would have to run at its
primitive cost. A design under 30 us needs fewer cross-chip rounds (today: q exchange, 2 histogram all-gathers,
partials), e.g. a per-chip top-2048 candidate set merged in one exchange.


### Small-t gain defect (t < 32): root cause and evidence

- Symptom: gain 0.99732 at t=5 (b1 and every G and B), fails at t=5..16 in the b16 sweep. Per-head gains are always
  near -0.28% or +0.30%, e.g. u3 t=8 0.9975 0.9970 1.0024 1.0033 1.0032 1.0032 0.9973 1.0030. Large t passes.
- Stage dumps (NEMO_MQA_EXP=dbgo, debug runs):
  - mqa_g2dbg at b404fa16f8f: the core-0 partial O~/l~ and the combiner output o match fp32 per head (1.000 +- 2e-3),
    while the final out shows the pattern.
  - mqa_meshdbg at 9775fb74c6d: the leader's inputs are exact. U = diag(l_c) (bf16), the empty chip's w is 0, and the
    stack rows equal the combiner o. Yet out / ((U o)/(U 1)) per head is 0.9983 0.9954 0.9990 0.9969.
- Cause: with one chip holding all keys, out = o x w x tf32(1/w) = o (1 +- 2^-11) for bf16 o. Half of the bf16 values
  sit exactly on a 1+6-bit tie (their last bf16 bit). The rounding adds half an ulp and truncates (ties away) straight
  from fp32, so the per-head sign of w x tf32(1/w) - 1 sends every tie of that head the same way. With several chips
  mixed, the values are off the ties, so large t is unaffected.
- CPU emulation of the device sequence (scratchpad emu_tie.py) reproduces the per-head pattern: u0 t=5 emulated
  0.9971 1.0028 0.9970 0.9973 1.0029 0.9975 0.9971 0.9974, device 0.9993 0.9969 0.9974 0.9965 0.9969 0.9976 0.9972 0.9974.
  The magnitudes match; per-head signs follow the device's recip rounding. Snapped to bf16 and rounded ties-to-even,
  the emulation gives 1.000 +- 6e-4 per head.
- Fix: r7even (mqa_sfpu::round_r7_even, 7cf5cf7f6ee). Device check mqa_r7e passed: every gain fail of the default
  path gone (t=5 0.99732 -> 0.99999, b16 t=6748 wo 1.00105 -> pass); max abs(gain-1) over 168 users 7.5e-4 (wo 9.6e-4).

### Dense-row gain scatter (open, mqa_l1t 0d89a800686)

- B=16 rows-land mixed case u2 t=2047 (dense, 2048 keys, no selection): gain 1.00078, wo-gain 1.00101 > 1e-3 (bfp8 and
  fp8 identical); per head 0.9995 1.0023 1.0017 1.0010 1.0013 0.9992 1.0007 0.9999; rel vs the device set 0.0059;
  r7(o_set) alone 1.00006. The tail of a continuous scatter over the 88 dense rows (next 0.00096 u3 t=1240, 0.00075),
  not the dense boundary (b1 t=2047 0.99999 / 1.00032; t=2046 1.00005).
- Host emulation (scratchpad lb/emu_mix.py, 10 dense rows, G=2 1x2, LSCALE): O, l~, W and the chip weights in bf16
  plus P in tf32 give max |gain-1| 1.9e-4 and rel 0.0028: the combine's mix-weight rounding is not the cause (an
  l / W hi-lo split would buy <= 2e-4; not built). The device's rel 0.0059 is ~2x the emulation's: an unmodelled
  stage error. Over the 32 dense B=16 rows-layout rows of mqa_l1t (G=2), the emulation including the output's bf16
  chip rows and 1+6-bit rounding: std(gain-1) 1.74e-4, max 4.0e-4 (output rounding alone 1.16e-4 / 3.0e-4); device
  2.57e-4 / 7.8e-4. Unexplained ~1.9e-4 std. Next: the dbgo stage dumps on this row (MQA_DBGO_TMAX=2048: core
  partial, combiner, leader inputs; mqa_diag).
- mqa_diag (53cedef438a, MQA_DBGO_TMAX=2048): the run died at b16 u2 t=2047 with an IndexError (garbage selected
  index 1992653478). This was a defect in the dump layout: the dbgo dump wrote to words 272.. of the same DRAM debug
  page as core 0's selected-index list, so lists past 256 keys came back garbled. The kernel's own selection and
  output were unaffected: final out per head was 0.999-1.002 on the rows dumped before the crash. Fixed at
  91835f3a856: DBGW gives the dump its own 2064-word area after the list (debug only, DRAM). The cb_m page dumps
  were inconsistent (page 1 per-head 0.72 / 0.53; chip 1 page 1 all zeros, giving nan) while the final outputs
  were right. Reread these on a rerun before trusting them. The dense-row stage numbers still need that rerun.
- sel24 device scores vs golden (mqa_diag SC8, over the golden's top 4096; scores run about ±0.1, and the threshold
  is -0.086..+0.075 by row):
  - Non-land B=16: median |d| 1e-5 to 2e-5, max 7.8e-4.
  - Land b8 (the fused default form, tt/fused/mqa_block.py land=): median up to 1.7e-4; max 1.9e-3 (u3),
    1.1e-3 (u4), 3.7e-3 (u6 t=5867, where the threshold is about -4e-3; key 1139 is -2.60e-3 on the device vs
    -4.33e-3 in the golden).
  - The keys swapped in or out of the top 2048 lie within that error band, so sel24's misses come from the scoring,
    not from the select's resolution.
  - Land shows a few large outliers. Candidates: single kI elements on a different e4m3 value (mqa_klnx: 42
    rounding diffs, 5 non-neighbour), or the in-stage qI LN stats.
  - model_sel24's short users are 2800-7000 tokens, so selection applies to them. This is ranked above sel24 as a
    cause of the short-user divergence (lead).
- Rule incident (own): host emulation scripts imported tt.mqa.golden, whose package __init__ imports cache -> ttnn
  (05:29Z, and earlier host_kln_emu runs); no device opened (l1ctx3 running then passed). Scripts now stub the package
  and assert "ttnn" not in sys.modules.
