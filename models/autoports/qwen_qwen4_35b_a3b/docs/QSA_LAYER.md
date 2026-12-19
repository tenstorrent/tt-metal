# QSA decode layer, attention half (one fused program per chip)

Files: `kernels/qsa_layer.cpp` (unified kernel: NCRISC / BRISC / TRISC by role), `kernels/qsa.hpp` (QSA compute and
DM helpers, namespace `q4::qsa`), `tt/fused/qsa_layer.py` (packing, program builder, `QsaAttnLayer`),
`tests/test_fused_qsa_layer.py` (device test against fp32 torch with real layer weights).

One program per chip (mesh 1x2, TP=2): HC mix -> projection (q+gate, k, v, indexer q / raw key) -> QSA attention
(indexer scan, distributed exact top-512, sparse flash-decode, cache writes) -> o_proj (row-parallel) -> 2-chip
all-reduce -> HC combine -> hyper state out. Per chip: 8 q heads, kv head = chip index, indexer replicated (both chips
compute the same selection; checked bit-identical in the test).

## Roles and cores (110-core grid, core(i) = (i % 11, i // 11))

| role | cores | work |
|---|---|---|
| HC | 0..63 | HC mix (copied from the GDN layer), column tile j of o_proj^T (64 out-proj tiles), combine, hout write |
| HC leader | 0, 8, .., 56 | HC sum-of-squares / dot-product reductions (as GDN) |
| PROJ | 0..55 (overlap HC) | projection: x (bf16, 64 tiles, multicast) @ W (bfp8). N tile n on core n % 56: 164 N tiles = q head h: h*16+0..7, gate h*16+8..15, k 128..135, v 136..143, iq 144+4h+d, raw ik 160..163. 3 tiles on cores 0..51, 2 on 52..55 |
| ATT | 66..108 (43 cores) | attention; user u gets G = 43 // B cores (G = 43 at B=1, 1 at B=32): a = 66 + u*G + j. Leader = last core of the group |
| RED | 99..107 (ATT cores) | HC-mix down reducers (docs/HC_MIX.md v2): reducer n sums tile n of the 64 HC cores' down partials (rows < B), n = 8 also computes the inject tiles; results to the hub. Idle in the mix, so free for this |
| HUB | 109 | HC norm/mix hub (as GDN), projection-done fan-in, attention-ready multicast, attention-output gather + multicast, fabric all-reduce, optional position advance |

The ATT cores sit away from the HC/PROJ cores: their L1 (about 1 MB of CBs at B=1) does not collide with the HC
leaders' 288 KB reduction buffers.

## Data flow of one step

1. HC mix v2 as in the GDN layer (docs/HC_MIX.md): const tiles multicast by the hub, GO / SS polled together, rows-
   limited fp32 sends, down partials to the 9 reducers (cores 99..107), h / inj back via the hub's multicast, HC
   NCRISC polls the mix between 8-tile weight-read chunks (rd_cap 8 in flight, 1 of 2 chunks on the other NOC),
   dp on BRISC's NOC (x fp32 [32, 8192] per chip -> mixed x bf16 [32, 2048], inj). Hub multicasts x to the
   projection cores (XF rect 0..65).
2. PROJ cores: x @ Wqkvi columns -> fp32 tiles in `po` (rows = users). Each increments `sem_pj` on the hub; the hub
   multicasts `sem_pr` to the ATT rect when all 56 are done.
3. ATT cores (NCRISC) gather their user's rows straight from the projection cores' `po` (64 B row segments; the
   noc coordinates of all cores are in the common-arg table A_CT): q (8 tiles, heads in rows), iq (4), on the leader
   the gate (8); on the *tail owner* (owner of the page holding pos) also k (8), v and raw ik (compact fp32 rows).
4. TRISC: Gemma (1+w) RMS norm + NeoX RoPE (first 64 dims; RoPE as a matmul with per-position diagonal rotation tiles
   built by NCRISC from the fp32 rope table row) for q (post-scale 1/16), iq (layernorm (1+w), post-scale 1/sqrt(128)),
   k (tail owner), and when the 4th token of a group arrives the compressed key (mean of the 4 raw keys from the
   per-user raw-key buffer + the new one -> k_layernorm -> RoPE at 4*(nb-1)).
5. Tail owner (NCRISC): read-modify-write of one row in the K and V pages (whole 2 KB tiles, bf16), the raw-key
   buffer row (1 KB, slot pos % 4), and the compressed-key row (nb-1) % 16 of its page when the group completes.
6. Sparse (nb = (pos+1)//4 > 512): every ATT core scans the compressed keys of the pages it owns (page p of the
   user's logical pages -> core p % G; 1 KB reads per 16-key page half, 2 pages per tile), TRISC computes
   score_b = sum_h relu(iq_h . C_b) / sqrt(128) (matmul with C transposed, relu, SUM4 matmul), BRISC turns scores into
   order-preserving keys and runs a distributed exact radix select of the 512th largest (rounds of 8/8/8/7 bits; each
   core sends a sparse histogram (bin<<16|count) of its keys to the leader's mailbox, the leader scans and returns
   [done, T, prefix, need]; ends as soon as the boundary bin holds exactly the remaining count). Selected = key >= T
   (exact fp32 ties at T are all taken: more than 512 only on exact ties). Dense (nb <= 512): all tokens.
7. Chunk plan (identical on NCRISC for K and BRISC for V): fully selected 32-token tile rows are read as whole tiles
   (8 x 2 KB); other selected 4-token blocks are packed 8 per chunk with 128 B row-gathers (2 per tile per block);
   the incomplete tail group (tokens >= 4 nb) last. Masked / padded slots get bias -9984 in a bias tile (exp -> 0;
   larger magnitudes break the SFPU exp range reduction). A core with nothing selected runs one all-masked chunk.
8. TRISC flash-decode per chunk: S = q K^T + E0 @ bias, running max (staged in `mloc`), P = exp(S - m),
   l = alpha l + P @ E0, O = alpha O + P @ V. Then the group max M (leader gathers each core's m, 512 B, takes the
   max with an order-preserving float compare, multicasts back), rescale to O exp(m - M), l exp(m - M) (9 bf16 tiles),
   partials to the leader's fold buffer (8 rows per core, 4 cores per tile set).
9. Leader TRISC fold: L = sum over cores (F matmul folds rows 8k+i -> row i), out_d = (sum F @ xo_d) / L *
   sigmoid(gate_d), bf16 rows [head, 32 cols] -> hub `of` buffer, row u of tile h*8+d.
10. Hub: after B leaders: one multicast of `of` (64 tiles, [32 users, 2048]) to the HC rect; HC cores run o_proj
    column j (bfp8, 64 tiles) -> partial y; 2-chip all-reduce over fabric (packed at B <= 16: rows-limited pieces,
    32 / rows8 tiles per 2 KB packet to a carrier core that forwards to its neighbours; allreduce.hpp copy); combine
    hn = x + (y_own + y_remote) * inj in exact fp32 (x unpacked to DEST as fp32, SFPU add); hout fp32.
11. With advance=1 (last QSA layer of the step) the hub increments pos[u] for active u < B after all leaders are done
    (all ATT cores of valid users have read pos by then).
12. Active-slot mask (`active=`, [1, 32] int32 RM from `tt.fused.common.active_tensor`): every ATT core reads it with
    pos; a slot u < B with 0 is handled like an absent user (no K / V / raw-key / compressed-key writes, no attention,
    no pos advance; its hout rows are don't-care), except that its leader core still increments the hub's sem_of2.

## CBs per role (L1)

Common: `ts` (timestamps, every core), `xf` (64 bf16, XF rect + hub), `of` (64 bf16, HC rect + hub), r/h/inj.
HC: x (4 fp32), xe (4 fp32, exact copy for the combine), hcst, nw, wd (36 bfp8), wu (32 bfp8), sq, ss, xn, dp, g,
bin, tmp, wo (64 bfp8), yp, rr, ys, hn (4 fp32). HC leaders: ssr, dpr (72 fp32), ssl, dl. Hub: hs, gg.
PROJ: wp (192 bfp8), po (3 fp32).
ATT (all 43 cores; about 1.0 MB at B=1, CTX 4K): dm (DM scratch: pos, rope rows, flags, compact v/ik, raw row,
radix hist/messages, keys (64 B per owned page), page-table row, 16 KB RMW buffer), qc (5 const tiles), anw (24 norm
weight tiles), cs (8 rotation tiles), ctl (2), gq (28 fp32 FIFO: q, iq, k, gate), raw4, kn, ct, cn, asq, w2, atmp,
q (8 fp32), iq (4 fp32), c (32-tile ring of compressed keys), w1, sc, k (24 = 3 chunks), b (3), v (24), p, al,
m (2), l (2), o (16), mloc, M, ob (9), out (8). Leaders only: xo (ceil(G/4)*9 tiles + radix mailboxes G*1088 B +
max mailboxes G*512 B). 63 CB ids of 64.

Kernel text: the ATT group (5 RISCs) exceeds the 70 KB kernel config buffer at the default opt levels; DM kernels
are built at -Os and compute at -O2 (LLK does not build at -Os). A define (QSA_OPT=2) is added because the JIT hash
does not include the opt level.

## Semaphores

Program semaphores (ids reused on disjoint core sets): sem_ss, sem_dp, sem_r, sem_h, sem_xf, sem_of, sem_g, sem_xg,
sem_wr, sem_go (as GDN); sem_pj (hub: proj done, 56), sem_of2 (hub: leaders done, B), sem_pr (ATT: projection ready),
sem_ld (leader: cumulative G per radix round, +G max, +G partials), sem_cr (ATT: radix results / M), and on ATT cores
only sem_fpt, sem_ftail, sem_fsel (local NCRISC <-> BRISC flags, ids 0..2) and sem_sub (radix sub-leader, id 3).
sem_dp (HC partials on the reducers, reducer results on the hub) uses id 15, free on the ATT cores. Global semaphores for the all-reduce (2
parities) as GDN.

## Integration API

```python
from tt.fused.qsa_layer import QsaAttnLayer
layer = QsaAttnLayer(shared, L, li, B, hin, hout, state, advance=(li == last_qsa_layer), active=active_tensor)
layer.run(par=0)
```

- `shared`: `GdnShared` (const tiles, ts, debug outputs, all-reduce receive slots and global semaphores).
- `hin` / `hout`: [64, 8192] fp32 TILE, sharded over the mesh (per chip [32, 8192]).
- `state`: `tt.prefill.Qwen4State`. Used as is: `k[li]`, `v[li]` [num_blocks, 1, 64, 256] bf16 TILE (per chip: local
  kv head; K post k_norm + RoPE, V raw), `idx_comp[li]` [num_blocks, 1, 16, 128] bf16 TILE (replicated; the 16 rows of
  a block padded to 32), `page_table` (host int32 [32, max_blocks]). Added on first use (`qsa_step_tensors`):
  - `state.qsa_pos` [1, 32] int32 ROW_MAJOR: position (absolute index) of the token user u decodes this step. Written
    by the host once (after prefill: pos[u] = prompt length); afterwards advanced on device by the layer built with
    `advance=True` (no host write per step, traceable). Users u >= B are ignored.
  - `state.qsa_pt` [32, MB] int32 ROW_MAJOR: device copy of the page table (MB = max_blocks rounded up to 16). The
    page for position pos must be present before the step: pre-assign pages per user (e.g. all pages up to the user's
    max context) or refresh `qsa_pt` from the host when a user crosses a 64-token boundary (between traces).
  - `state.qsa_rope` [MB * 64, 64] fp32 ROW_MAJOR (cos 32 | sin 32, theta 1e7, from float64), `state.qsa_qc` constants.
  - `state.idx_rawbuf[li]` [32, 512] bf16 ROW_MAJOR: raw indexer keys of the current incomplete 4-token group,
    slot s = token % 4 at bytes s*256 of row u. Decode writes slot pos % 4 every step and reads all 4 when
    pos % 4 == 3.
- `active`: optional active-slot mask (see data flow step 12); None = all slots active.
- `state.qsa_pt` and `state.qsa_pos` are read on device every step; the program bakes in only their addresses and
  the page-table width, so in-place host writes (`write_page_table`, `write_positions`) take effect between traces.
- Weights: packed from the checkpoint (`L.raw`), disk cache `PACK_CACHE/L{li}.qsa_attn1.*`.

**Change needed in prefill (for the lead; not edited here):** prefill writes the full raw-key cache `idx_raw[li]`
([num_blocks, 1, 64, 128], +2.6 GB/chip at 1M) and reads prefix rows from it. Decode only needs the raw keys of the
incomplete group: after a prompt of length n, write rows n - n % 4 .. n - 1 of the raw keys into
`state.idx_rawbuf[li][u]` slots 0 .. n % 4 - 1 (bf16), and drop `idx_raw` (for chunked prefill keep only the last
< 4 raw keys of the previous chunk). Caches should be sized from free DRAM after weights load.

## Floors (per chip, 480 GB/s DRAM)

Weights: HC mix 4.7 MB + projection 11.4 MB + o_proj 4.4 MB = 20.5 MB (42.7 us). KV: B * min(pos+1, 2051) tokens
x 1 KB (K + V bf16 of the local head). Comp keys: B * ctx/4 x 256 B.

| case | DRAM bytes | floor |
|---|---|---|
| B=1, ctx 4096 | 20.5 + KV 2.1 + comp 0.3 = 22.9 MB | 47.6 us |
| B=1, ctx 32768 | 20.5 + KV 2.1 + comp 2.1 = 24.7 MB | 51.5 us |
| B=1, ctx 1M | 20.5 + KV 2.1 + comp 67.1 = 89.7 MB | 186.9 us |
| B=32, ctx 4096 | 20.5 + KV 67.2 + comp 8.4 = 96.1 MB | 200.2 us |
| B=32, ctx 32768 | 20.5 + KV 67.2 + comp 67.1 = 154.8 MB | 322.5 us |

## Measured

Traced time per program (trace of 8 programs, alternating all-reduce parity; positions not advanced; one cache
row written per user per step):

| case | traced | floor | ratio |
|---|---|---|---|
| B=1, 4K | 288 us | 47.6 us | 6.0x |
| B=1, 32K | 341 us | 51.5 us | 6.6x |
| B=2, 32K | 361 us | | |
| B=4, 32K | 439 us | | |
| B=32, 4K | 867 us | 200 us | 4.3x |
| B=32, 32K | 1665 us | 322 us | 5.2x |
| B=1, 1M | not run | 187 us | |

After the HC mix v2 + packed all-reduce port (r28-r29), the K/V update batching (r29) and the group multicast of
the radix / max results (r35):

| case | r27 | now | run |
|---|---|---|---|
| B=1, 4K | 288 us | 269 us | r35 |
| B=1, 32K | 341 us | 301 us | r35 |
| B=4, 32K | 439 us | 402 us | r28 |
| B=16, 4K | | 543 us | r34 |
| B=32, 4K | 867 us | 863 us | r29 |
| B=32, 32K | 1665 us | not rerun | |

In the whole model (tests/time_decoder.py, B=1 CTX=4096, PROG=1): QSA attention 278 -> 260 us per layer after the
mix port (td_r32); see td_r36 for the group multicast.

B=32 4K chunk phase (selected -> K chunks, chip 0), bound experiments (r31, r33, r34; switches in qsa_layer.py):

| variant | chunk phase |
|---|---|
| as is | 581 us |
| no K/V row reads (QSA_XNOREAD) | 284 us (TRISC flash-decode: about 18 us per 32-token chunk) |
| no attention math (QSA_XNOCOMP) | 577 us |
| neither | 110 us (chunk plan, bias, zero fill, CB handshakes) |
| no math, one 640 B read per tile instead of two 128 B row reads | 486 us |
| K/V row reads split over both NOCs (QSA_KV_SPLIT) | 1192 us total (+330 us: worse) |
| matmul fidelity HiFi2 for q.K, P.V, fold (QSA_ATTN_FID / QSA_FOLD_FID) | no change (B=1 fails the device-selection rule: kept HiFi4) |
| B=16 (G=2, half the rows per chip, a quarter per core), no math | 291 us |

So the chunk phase is bound by the chip-wide rate of small DRAM reads, not by the core or by compute: halving the
rows per chip halves it even with a quarter of the rows per core, and splitting the reads over 2 NOCs makes it worse.
A fit of the two read sizes gives about 3.0 ns per request plus 4.3 us per MB (231 GB/s) per chip: 128 B row reads
run at about 36 GB/s. More attention cores per user at B=32 would therefore not shorten the reads; fewer, larger
requests would (adjacent selected 4-token blocks in one read, whole tiles for tile rows with several selected blocks).

(run r27, mesh opened with `open_q4_mesh`: CBs start at 0x2d7c0 and end at 0x1540c0, 172 KB below the lowest L1
buffer; the hub / HC cores set the peak, the ATT cores use 808-1054 KB.)

Per part (chip 0 device stamps, 1.35 GHz ticks, from program start; us):

| part | B=1 4K | B=1 32K | B=32 4K | B=32 32K |
|---|---|---|---|---|
| HC mix (until bin sent) | 92 | 88 | 81 | 82 |
| x multicast + projection done (floor 11.4 MB: 24 us) | 15 | 15 | 15 | 15 |
| attention rows pulled | 17 | 17 | 21 | 20 |
| q/iq norm, tail cache RMW, comp-key scan | 18 | 21 | 47 | 204 |
| radix top-512 select (r27: compaction, two-level merge, local at G=1) | 41 | 84 | 58 | 403 |
| K/V chunks + flash-decode | 26 | 31 | 568 | 853 |
| max exchange, partials | 15 | 9 | 7 | 7 |
| fold + rows to hub | 27 | 27 | 23 | 23 |
| hub gather + out-proj + all-reduce + combine | 11 | 17 | 16 | 20 |
| total (hn written) | 261 | 322 | 875 | 1823 |

Accuracy (layer 3, real weights, synthetic context through the layer's own k/v/indexer weights; golden fp32 torch
with the decode-step weights in the device formats (GQ=1: bfp8 projection / o_proj, bf16 mixed x); cache contents
as stored):

| case | golden | attn-out PCC chip0 / chip1 | hyper delta PCC | selection (non-tie / near-tie diffs, both chips) |
|---|---|---|---|---|
| B=1 4K | fp32 weights | 0.99961 / 0.99779 | 0.99907 | 12 / 4 |
| B=1 4K | GQ | 0.99979 / 0.99842 | 0.99939 | 2-4 / 4-6 |
| B=1 4K | GQ + device mixed x (XDEV) | 0.99989 / 0.99894 | 0.99961 | 0 / 4 |
| B=1 32K | GQ | 0.99072 / 0.99574 | 0.99353 | 0 / 16 |
| B=1 32K | GQ + XDEV | 0.99981 / 0.98857 | 0.99330 | 0 / 4 |
| B=32 4K | GQ | 0.99936 / 0.99411 | 0.99755 | 92 / 130 |
| B=32 4K | GQ + XDEV | 0.99892 / 0.99878 (worst users 0.967, 0.981) | 0.99865 | 6 / 72 |
| B=32 32K | GQ + XDEV (r22, before the fixes below) | 0.99573 / 0.97591 (worst users 0.86-0.91) | 0.98463 | 0 / 190 |
| B=2 32K | GQ + XDEV (r27) | 0.99988 / 0.99528 | 0.99623 | 0 / 8 |
| B=4 32K | GQ + XDEV (r27) | 0.99892 / 0.99772 | 0.99727 | 0 / 18 |
| B=32 4K | GQ + XDEV (r27) | 0.99892 / 0.99878 (worst users 0.967, 0.981) | 0.99865 | 6 / 72 |
| B=32 32K | GQ + XDEV (r27) | 0.99939 / 0.99840 (worst users 0.987, 0.988) | 0.99861 | 0 / 190 |

**Attention over the device's own selection** (the test recomputes the golden with the device-selected blocks):
every user of every case above is at PCC >= 0.99987 (B=1 4K fp32 golden: 0.99983). All the remaining per-user
outliers (B=32 4K users 14 / 12, B=32 32K users 27 / 0, B=1 32K chip 1) come from selection near-ties: blocks whose
index score is within 0.05-0.5% of the 512th score are swapped, and for these users a swapped block carries
attention weight (ref selection vs device selection: PCC 0.987-0.996 in fp32 torch alone).

Near-tie: reference score within 0.5% of the 512th score. Device scores track the reference at PCC 0.99992; the
differing blocks have score gaps of 0.05-2% (bf16 comp keys and iq; bfp8 index weights in the non-GQ golden).
Both chips are bit-identical in every run (hyper out, selection, keys). Cache writes (K, V, raw-key slot,
compressed key) match the golden to bf16 rounding. Position advance on device verified.

**Status against the pass criteria**: B=1 4K passes the hyper-delta criterion (>= 0.999) and the chip-0
attention-out criterion. Chip 1 is at 0.9984-0.9989: its heads attend more sharply, and an S error of about 0.07
(from a q error of about 0.7%) moves the output. B=1 32K chip 1 and B=32 (some users) fail. Diagnostics:
`DBG=1` dumps the CBs of all 43 attention cores. Given the device's q and the device's selection, every core's
rescaled partial (O, l) matches the fp32 recomputation within bf16 precision (0/43 wrong at B=1 4K and 32K), so
the flash-decode, chunk plan, max exchange and partial transport are right.

The remaining error sources:
1. The tf32 truncation of fp32 operands in the FPU norm / RoPE / q.K (an exact SFPU path was tried, see limits).
2. **The read-before-write report (0.93 / 0.89 after a B=32 32K process)**: not reproduced in 6 attempts. These
   included the exact r20 sequence (B=32 32K with 10 traced reruns, then B=1 4K fp32) with and without poisoning,
   and fresh-process and in-process reruns. The test now poisons by default (`POISON=1`): a small program fills the
   whole CB region of L1 on all 110 cores with 0x7FC07FC0, NaN as bf16 and fp32 (tests/l1_poison.py,
   kernels/poison_l1.cpp). The output, hyper-state and rb buffers start as NaN, and cache rows / raw-key slots past
   each user's position are NaN. Every case gives bit-identical results to the unpoisoned runs, so no L1 byte is read
   before it is written. `DETREP=N` reruns the step N times from restored caches, re-poisoning each time, and
   compares outputs and (with `DBG=1`) all attention-core CB dumps bitwise. Two real defects were found and fixed
   on the way:
   - **Running-max race**: TRISC used `cb_mloc` as the per-chunk staging CB of the running max. BRISC waits on
     `cb_mloc` to send the final m to the leader, so it could pass on any staged (intermediate) m. That gives a
     wrong group max M, which the math tolerates up to rounding: one 1-ulp nondeterministic output was seen in
     3 reruns at B=1 32K. Staging now has its own CB (`mst`, the 64th CB id).
   - **Tail block**: the partial 4-token tail block was gathered whole from the cache. Rows past the decoded
     position hold whatever the page's previous owner left, which may be NaN / Inf, and a 0 softmax weight does not
     cancel those. Now only the valid rows are read and the rest are zeroed (`QSA_TAILZERO=0` restores the old
     behaviour, for comparison).
   The B=32 32K outliers of r22 (0.86-0.91) are gone in every run since (r23-r27, worst 0.987, explained by
   selection). Old-tail vs new-tail at B=32 32K is identical with finite stale rows, so the change between r22 and
   r23 is not attributable from the data. The candidates are the leftover-state dependence (no longer reproducible)
   and the running-max race.

### q precision (tools/qsa_quant_study.py, CPU, layer 3, 4K, 8 users x 2 chips, one substitution at a time)

| variant | q max err / max abs q | q rms rel | attn-out PCC min |
|---|---|---|---|
| mixed x in bf16 | 2.1e-3 | 1.6e-3 | 0.999996 |
| **q/gate weight bfp8** | **1.05e-2** | **7.8e-3** | **0.99993** |
| q/gate weight bf16 | 0 | 0 | 1.0 |
| (1 + q_norm.w) in bf16 | 3.0e-3 | 1.8e-3 | 0.999995 |
| norm with tf32 FPU operands | 1.5e-3 | 7e-4 | 0.999999 |
| RoPE matmul with tf32 operands | 1.1e-3 | 3.6e-4 | 1.0 |
| q.K with tf32 q / P in bf16 | 0 / 0 | | 0.9999998 / 0.9999993 |
| all device formats | 1.15e-2 | 8.2e-3 | 0.99991 |
| all, but q/gate weight bf16 | 4.2e-3 | 2.6e-3 | 0.99998 |

The bfp8 q/gate weight is the dominant term, about 90% of the q error variance. bf16 for that weight alone
removes it, but costs 8.4 MB more weight reads per chip per QSA layer: about +17.5 us at 480 GB/s, a 37% increase
over the 47.6 us B=1 floor. I would keep bfp8 unless the logits-level check says otherwise (attn-out PCC 0.99993 vs
0.99998). The device's own q error vs the GQ golden (about 0.7%) matched the mixed-x difference out of the HC mix.

## Defect: stale q rows in the running max (fixed f98b12d158a)

Found by the decode accuracy harness: B=32 users {2,4,7,8,11,12,16,20,22,24} wrong at layer 3 from the first step
(rel. 5e-2, same inputs in every slot), and B=1 decode wrong after any prefill in the same process.

Cause: the ATT core pulls one row per head (rows 0..7) into the q / k / gate gather tiles; rows 8..31 kept whatever
was in L1. The flash-decode running max reduces the whole row of the m tile (`reduce_tile(cb_m)`), and the m tile's
columns 8..31 hold the (transposed) score rows 8..31 left in DEST by the row reduce. So scores of the stale q rows
leaked into the stabilizer m of the real heads. With a benign leftover m only moves a little (rounding); with a large
one, exp(S - m) underflows and l, O are wrong. The leftover depends on what the previous programs left on each core,
hence the fixed core set at B=32 and the dependence on prefill at B=1. The L1 layout shift of 274f1750bda / 7974cb27f1a
moved these tiles onto other leftovers, which is likely why it showed up in that window; the read itself is older.

Why the poison test missed it: NaN, 0, -6e18, +inf and denormal poison all leave m unchanged (max ignores NaN; the
others never win or round away); 1.0 / 2.0 / -1.0 change it. DETREP reruns now re-poison with a different pattern each
(NaN, 0, 1.0, 0xDEADBEEF, inf, denormal; POISON_PATS); with QSA_GQZERO=0 (pre-fix) the 1.0 rerun differs at B=1 and
B=32 (r42), with the fix all 6 patterns give bit-identical outputs at B=1 4K / 32K, B=4 32K, B=32 4K / 32K (r42).

Fix: zero the q, iq, k (tail owner) and gate (leader) gather tiles before the row pulls (before the projection-ready
wait, off the critical path); QSA_GQZERO=2, the default. B=32 4K went from about 865 to 892 us with it (r43); QSA_GQZERO=1
(q tiles only: k / gate rows >= 8 never mix into rows 0..7) is the candidate to take that back, not yet measured.
203857e817e (bisected by the harness agent) grew the DM scratch (pos area 256 -> 512 B), which moved every later CB.

## Limits and next steps

- **Time is far above the floor.** The program is latency-bound, not DRAM-bound. B=1 4K: the HC mix chain (copied
  from the GDN layer, about 90 us to "bin sent") already uses twice the floor. The attention part adds about 165 us:
  row pulls + q/iq norm about 40 us, radix select about 36 us, chunks about 27 us, max exchange + partials + fold
  about 37 us. Next steps: start the compressed-key scan and the K/V page reads before the projection finishes
  (they depend only on pos / page table); fold the radix select into fewer rounds (an 11/11/10-bit or sampled
  first round) and let the leader pre-sum histograms with a NoC multicast instead of G unicasts; compute the gate
  and the fold on a core that is idle earlier.
- **B=32 chunk loop (measured above)**: the K/V row reads are DRAM-request-rate bound chip-wide (about 36 GB/s at
  128 B). Next: coalesce adjacent selected blocks of one tile into one read (the chunk slot layout has to keep the
  face rows contiguous), read whole tiles where a tile row has several selected blocks (11.8 ns per tile vs 7.1 ns
  per block), then 64-token chunks for the TRISC loop (284 us of math, hidden today behind the reads), and cut the
  110 us of DM overhead (chunk plan run three times, bias / zero fill per slot).
- **Radix at B=1 (r35)**: the leader returns each round's result (and the group max) by one multicast to the full
  grid rows of the group + unicast to its own row (B=1: 33 + 10 cores) instead of 43 unicasts: 4K 278 -> 269 us,
  32K 321 -> 301 us. What remains per round: about 10 us from result to the next list on the leader (member
  histogram + sub-leader merge) and the leader merge (round 1: 8.5 us at 4K, 22 us at 32K).
- **B=32 (G = 1 core per user), earlier note**: each user's whole selected KV (about 2051 tokens = 65 chunks) runs on one core.
  The per-chunk TRISC loop (8 S matmuls, reduce, exp, 8 x (mul + matmul) for O, all on 32-token chunks) is the
  limit: about 560 us at 4K. At 32K the scalar radix histogram over 8192 keys per core takes about 600 us.
  Next steps: 64-token chunks (2 S tiles per pass), the 11 idle ATT cores and the HC/PROJ cores after the
  projection as attention workers (G = 2-3 at B=32), and a vectorized histogram (TRISC count via matmul
  with one-hot bins, or a single 12-bit pass with a narrowed key range).
- **1M context**: not measured. The page-table row (64 KB) and keys (64 B per owned page) fit in the ATT core's DM
  scratch at B=1 (G=43). At B=32 one core per user would need 1 MB of keys and does not fit.
- **Radix select (r27)**: candidate compaction (each round scans only the keys that match the prefix so far),
  local at G = 1 (no messages), and a two-level merge for G > 8 (members to a sub-leader, then sub-leaders to the
  leader). B=32 32K went from 595 to 403 us and B=32 4K from 92 to 58 us. B=1 is unchanged (41 / 84 us): the
  leader's round-1 merge of about 1.5K list entries costs about 20 cycles per entry, and the extra level adds about
  5 us of latency. Next: fewer rounds via a key-range-adaptive first round (the keys share 1-3 exponents, so the
  8-bit exponent round 0 hardly splits them), and splitting the merge by bin range over 2-4 cores.
- **Selection ties**: exact fp32 ties at the 512th key select all tied blocks (more than 512).
- **Accuracy limit**: the remaining error is input-side. Device q differs from the golden q by up to about 0.75%
  per element even when the golden uses the device weight formats (bfp8 weights, bf16 mixed x). The mixed x out
  of the HC mix agrees with the fp32 golden only to PCC 0.99996. Given the device's q, the attention core
  reproduces every core's partials (checked from an L1 dump of all 43 cores). An exact-fp32 SFPU norm/RoPE was
  tried and reverted: q error unchanged, and the output broke in the fold (unresolved; an unpack-to-dest CB feeding
  the FPU breaks it, and at least one more interaction was not found in time).
- **Kernel text**: the ATT group is close to the 70 KB kernel-config limit (DM at -Os, compute at -O2). Further
  TRISC code needs a split into more role groups (e.g. leader / tail-owner variants).
- **Prefill**: see the note above. Prefill must fill `idx_rawbuf` and should drop the full `idx_raw` cache.

## Selection and K/V read updates (r46 to r48)

- **Gather select (QSA_GSEL, default 1).** It is used only where the radix needs a two-level merge (G > 8) and nb ≤ 1024. Every core sends its keys to the leader, which runs a quickselect and returns one result round.
  - Outputs are bit-identical to the radix.
  - Measured in r46: B=1 4K 269.0 → 262.4 µs, B=2 4K -6 µs, B=4 4K -10 µs.
  - At nb = 2048 it was 41 µs slower, and at B=8 (G=5) 10 µs slower, so those cases stay on the radix.
- **K/V block-run coalescing (QSA_COAL, default 1).** Consecutive selected 4-token blocks of one tile row that land in consecutive chunk slots are read as one run per face half (up to 4 blocks) instead of one 128 B read per block.
  - Outputs are bit-identical, deterministic across 3 reruns.
  - Measured in r48: B=32 4K 900.4 → 794.6 µs, B=1 4K 263.1 → 256.5 µs, B=32 32K 1699.5 → 1712.7 µs (flat).
  - At 32K the selection is scattered: 16390 partial blocks fall in 15619 runs on chip 0, so there is almost nothing to merge.
- **B=32 32K time split (chip 0, r48).** Indexer scan about 154 µs, radix select at G=1 (nb = 8192 per core) about 415 µs, K/V chunk loop about 880 µs.
  - At 32K the selection takes about as much time as the chunk loop, so it is the next lever.
  - The test prints a read-cost bound from the device selection: "K/V read bound". The model behind it (3 ns/request + 4.3 µs/MB) overestimates the measured loop by about 2x at B=32, so use it only to compare options.

## Local select, tie cap and zero caches (r49 to r54)

- **Local select (QSA_LSEL, default 1).** Used when one core serves a user and holds more than 2048 keys (G = 1, roughly B ≥ 22 at long contexts).
  - A threshold T0 comes from a strided sample of 1024 keys, set so that about 1.5 TOPK keys are expected above it.
  - One pass collects the keys ≥ T0 together with their indices, and a quickselect over those gives T.
  - If fewer than TOPK keys were collected, all valid keys are taken instead, so the result is always exact and bit-identical to the radix.
  - Measured with outputs bit-identical: B=32 32K 1704 → 1439 µs (selection 414 → 160 µs, including the test's debug score dump), B=24 16K 1228 → 1133 µs.
  - An 11-bit histogram pass was tried first and dropped: it took 209 µs for 8192 keys, because every key does a dependent L1 read-modify-write.
- **Tie cap (QSA_TIECAP, default 1).** Exactly TOPK blocks are kept even when several keys equal the threshold T. All keys > T are kept, then the keys == T in (core j, block) order up to the remaining count. The other tied keys are set to INVALID_KEY before the K/V plans read the keys.
  - G = 1: done locally, through the candidate index list.
  - G > 1: one extra round (tie counts go to the leader, quotas come back to the group), only when ties exist.
  - Ties do occur on real data: scores are bf16-precision. Examples: B=32 4K user 0 had 513 blocks selected without the cap, 512 with it.
  - Without ties, outputs are bit-identical to no cap (B=4 32K, B=1 32K).
  - Cost with ties: about +6 µs at B=1 4K (the extra round). At B=32 32K it measured +33 µs, part of which is the test's debug dump of the keys.
- **Zero caches.** With zero caches every indexer score ties, and without the cap every block is selected.
  - B=32 32K: 5227 µs without the cap, 1558 µs with it. The whole model at B=32 32K with zero caches measured 5.43 ms per QSA layer.
  - B=4 32K: 781 → 638 µs.
  - time_decoder now fills idx_comp with random values; ZEROCACHE=1 keeps zeros.
- **Device-selection rule at B=32.** Run B=32 with XDEV=1. Without it, the bf16 error of the HC mix lowers the score PCC, and the rule fails at 0.9996–0.9998 even though selection and attention are correct.
- **Real prefill-written caches (CTXPT / CTXREF).** Layer 3 at pos 20479 / 24575 / 32767 with K, idx_raw and idx_comp from a 32K prefill passes the device-selection rule (worst 0.99984).

### B=32 K/V read bound (from r48 to r54 measurements)

- Current cost:
  - Each selected 4-token block needs 16 reads of 128 B for K and 16 for V.
  - At B=32 32K: 16390 blocks × 32 requests per chip, and the measured chunk loop is about 880 µs. That is about 1.7 ns per request chip-wide, 67 MB in total.
  - Bytes alone take about 290 µs at 231 GB/s.
  - The compute floor of the loop is about 284 µs, from the "no reads" experiment at B=32 4K.
- **Token-contiguous K/V copy for decode: not done (decided against for now).** About -580 µs per layer at B=32 32K, but it costs about +10 GB per chip and about a day of work: the copy, the prefill writer and the decode gather. The KV pool limits concurrency: only about 12 users fit at 32K, so the real step gain would be about 2 ms. One 2 KB read per block for K and one for V:
  - 33k requests, about 55 µs of issue cost.
  - The loop becomes bound by bytes and compute, about 300 µs instead of 880 µs: about -580 µs per layer, -5.8 ms per step at B=32 32K.
  - Costs:
    - a second K/V cache: 32 MB per user per layer per chip, about 10 GB per chip at 32 users × 32K × 10 layers;
    - an extra fill in prefill;
    - a tilize of 16 tiles per 32-row chunk on the compute cores.
  - It changes the cache layout shared with prefill.
- **Bigger chunks (64 tokens).** No change in the request count. The loop is read-bound (the "no compute" experiment matched as-is), so the gain is about zero at B=32.
- **Whole tiles where cheaper.** Bound 1862 → 1677 µs in the read model, about -10%. Not built.

## B=1 work (r55 to r66)

The B=1 4K stage breakdown (r55, µs) was:

| stage | µs |
|---|---|
| HC mix | 65.3 |
| projections | 10.6 |
| attention rows | 16.6 |
| scan | 19.1 |
| select | 43.2 |
| K/V | 21.7 |
| M exchange | 12.3 |
| partials | 4.9 |
| fold | 28.6 |
| out-proj / all-reduce | 14.3 |
| launch | ~16 |

Kept, all bit-identical, with the program time at B1 4K / B1 32K / B32 4K:

- **QSA_LDM.** The selection arrays live in BRISC local memory (lbuf, 1024 words): B1 4K 272.0 to 252.9 µs, B1 32K 301.7 to 282.1 µs.
- **QSA_FOLD_BATCH.** The leader fold does 4 tiles per DEST batch: about -1.5 µs. QSA_FOLD_FID=0 gains only about 3 µs, so the fold is not FPU-bound.
- **QSA_TAILLATE.** The tail core scans before its cache rmw. The TRISC order is comp, scores, then the K norm-rope. Result: 242.0 µs / 268.9 µs / 775.2 µs.
- **Resident HC blob** (the gdn_layer RES protocol):
  - wd/wu sit at RES_OFF, with A_RES at common args 161..163.
  - The HC NCRISC checks and clears the tag; TRISC pops wd/wu after the mix.
  - The successor's blob is refilled at QSA_RES_AT=0, after the xf tiles arrive: about 150 µs of program remain and no HC read barrier follows.
  - This program uses all 64 CB ids. The pad CB therefore takes the buffer index of "o", an attention-only CB on disjoint cores (res_place_shared_id in qsa_layer.py).
  - r66, self-linked (RES_SELF=1), bit-identical to QWEN4_HC_RES=0: B1 4K 242.4 to 235.4 µs, B1 32K 268.9 to 262.4 µs, B32 4K 775.5 to 768.8 µs.
  - Refill point 1 (after the attention output) gains only 3.6 µs / 3.2 µs / 6.5 µs.
  - QSA joins the chain only once the decoder calls link_resident with the QSA layers.

Not kept:

- **QSA_GSEL_HIST** (ranged histogram in the gather-select leader): 11 µs slower than quickselect.
- **QSA_LDMSEL** (MSD radix select in local memory, 128 bins in lbuf): default off.
  - 1024 + 256 words overflowed the BRISC data region (0x12a0 B; r61 build error).
  - 1024 + 128 words linked, but left 80 B over the linker's 256 B minimum stack. The attention BRISC stack ran into lbuf, and r64/r65 hung: the group members never saw the gather-select result. This also hung time_decoder at HEAD for the GDN/MoE agent.
  - Without LDMSEL the margin is 592 B, as in r56 to r60.
  - To come back, the bins must fit inside the 1024 words, or the stack need must be measured first.
- **QSA_SGSEL** (sampled two-round gather select for G > 8 and nb > 1024, aimed at the B1 32K radix at about 56 µs): built (b8fef112e38) but never run on the device. It requires QSA_LDMSEL, so it is inactive.

## Token-contiguous K/V layout (design note, r76 / r80): not built, bound -325 µs per layer at B32 32K

**Verdict.** Not built for lack of time (about 16 to 20 h). The r80 bound is large at B=32, but it is before the cost of a decode tilize.

- **Bound (r80, frozen 3a773dd52f3, NOSELDBG).** QSA_XREAD2K replaces each block's 32 reads of 128 B with one 2 KB read, which is the read this layout would issue. The math is unchanged and the results are wrong (bound only).

| case | as-is | 2 KB reads | no reads |
|---|---|---|---|
| B32 32K | 1110.4 µs | 785.2 µs (-325) | 783.5 µs |
| B32 4K | 767.2 µs | 554.5 µs (-213) | 553.2 µs |
| B1 32K | 260.5 µs | 245.6 µs (-15) | 242.8 µs |
| B1 4K | 241.7 µs | 231.8 µs (-10) | 229.4 µs |

- **Per step (×10 layers):** B32 32K -3.3 ms, B32 4K -2.1 ms, B1 -0.10 to -0.15 ms.
- **The r76 bound (about 0) was wrong.** It changed only gather_blk, while most selected blocks go through the coalesced RunGather::flush path. The r77 conclusion that the loop was DM-bound rested on the same miss.
- **KVPROF (r79) confirms reads are the cost.** At B32 32K the K loop is 623 µs, of which 437 µs is block emit, which is the read issue. With no reads, emit is 48 µs.
- **With 2 KB reads the loop turns TRISC-bound.** Reserve waits grow: K 3 to 50 µs, V 15 to 116 µs. The decode tilize this layout needs (16 tiles per 32-token chunk) lands on that same TRISC, so part of the gain goes back. Not measured.
- **QSA_KVSTATE** (stateful NOC reads, r80, bit-identical) takes part of the same read cost without a layout change: B32 32K 1110 → 1024 µs, 4K 767 → 684 µs. It is default on at G == 1.

The design:

- **Layout.**
  - K and V become ROW_MAJOR [nbs, 1, 16, 1024] bf16. One 2 KB page row holds 4 tokens × 256 dims, so a 4-token block is one contiguous 2 KB row.
  - The pool keeps the same pages: still paged, the same 64-token block, the same vLLM block table and page ids. Only the bytes inside a 32 KB page are reordered (token-major instead of 16 tiles in faces).
  - idx_raw and idx_comp stay TILE.
- **Writers that change.**
  - `kernels/qsa_layer.cpp: att_ncrisc`. The tail K/V rmw_row calls (A_KC, A_VC) become a plain 512 B write of the new token's row at row (pos % 4) of page row (pos % 64) / 4. No read is needed.
  - `tt/prefill.py: Qwen4Prefill._qsa_aligned` and `Qwen4Prefill.qsa` → `fill_paged`. ttnn.experimental.paged_fill_cache needs TILE, so this needs a ROW_MAJOR paged fill: either a small DM-only op writing 2 KB rows by page table, or a check whether paged_fill_cache accepts ROW_MAJOR.
  - `tt/prefill.py: Qwen4State.__init__` allocates the RM tensors.
- **Readers that change.**
  - `kernels/qsa_layer.cpp: gather_blk / RunGather / gather_full`. These are called from `att_ncrisc` (K) and `att_brisc` (V); each becomes one 2 KB read per block into a row-major chunk buffer.
  - TRISC `attn` (kernels/qsa.hpp) needs a tilize of 8 K and 8 V tiles per 32-token chunk before the S and PV matmuls.
  - Prefill `chunked_scaled_dot_product_attention_ext` in `_qsa_aligned` and `qsa` requires TILE K/V. It needs a tilized gather of the context pages into a transient TILE tensor per layer: 32 MB per chip at 32K, 256 MB at 256K, freed after the layer.
  - `Qwen4Prefill.prefix_rows` gets simpler, because the data is already RM.
  - Tooling: tests/test_prefill.py:174, tests/debug_snapshot.py:72, tests/acc_decode.py:684, and the Kp/Vp builder in tests/test_fused_qsa_layer.py.
  - generator_vllm.py touches only GDN/indexer state, not K/V, so it does not change.
- **DRAM.** The persistent cost is 0: a [16, 1024] RM page is 32 KB, the same as the 16-tile page. The only addition is prefill's transient TILE gather.
- **Effect (r80 bound, before the tilize).** B1 4K -10 µs and B1 32K -15 µs per layer. B32 4K -213 µs and B32 32K -325 µs per layer, or -2.1 / -3.3 ms per step.
- **Hours.** About 16 to 20: decode reader, writer and TRISC tilize about 6; prefill RM fill and tilized gather on both paths about 6; tooling readers about 2; tests and whole-model checks about 4.
- **Test plan.**
  - Keep a QSA_KVRM switch during the work.
  - test_fused_qsa_layer: RM vs TILE layout on the same inputs, outputs bit-identical. The same bf16 values reach the same tiles, so the matmuls are identical.
  - test_prefill: K/V pages equal as bytes after a reorder, and prefill logits bit-identical RM vs TILE.
  - acc_decode / time_decoder: tokens and logits bit-identical over a short greedy run at B=1 and B=32.
  - Then served-check (batched equals solo, session reuse).

## Leaders off the HC-mix reducer cores (QSA_AOFF, r92 / r93; default off)

- **Cause of the served B=2 clash at 262144 (val13).** At B=2 the second group's leader is core 107, which is also an HC-mix reducer (cores 99..107). The fold buffer xo is one CB, so all leaders share its address: it sits above the reducer stack (rdp alone is 256 KB). Leader 86 then peaks at 1314.0 KB, CB end 0x175fc0 (r92). With STREAM at 262000, B=1, 4, 8 and 32 peak at 1285.9 KB, set by the HC cores; B=2 is the only exception.
- **Fix, QSA_AOFF=auto (qsa_layer.att_off).** Each group starts after the spare attention cores when that moves every leader off cores 99..107. This applies to B=2, 3 and 4, with shifts of 1, 1 and 3. With it on, B=2 at 262000 with STREAM peaks at 1285.9 KB (r93).
- **r93 (auto vs QSA_AOFF=0).**
  - Unit test (RES_SELF): bit-identical at B2 4K, 32K and 22000, B3 16K and B4 4K.
  - Whole model, B2 4K, HOST=300: h and tokens identical to r88.
  - Walk at B2 from 21400 for 1600 steps: clean.
  - Program time: B2 32K 320.9 → 278.9 µs; the other cases are unchanged.
- **Default off.** It has not been validated on the served path.
