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
| HUB | 109 | HC norm/mix hub (as GDN), projection-done fan-in, attention-ready multicast, attention-output gather + multicast, fabric all-reduce, optional position advance |

The ATT cores sit away from the HC/PROJ cores: their L1 (about 1 MB of CBs at B=1) does not collide with the HC
leaders' 288 KB reduction buffers.

## Data flow of one step

1. HC mix as in the GDN layer (x fp32 [32, 8192] per chip -> mixed x bf16 [32, 2048], inj). Hub multicasts x to the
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
    column j (bfp8, 64 tiles) -> partial y; 2-chip all-reduce over fabric (as GDN); combine
    hn = x + (y_own + y_remote) * inj in exact fp32 (x unpacked to DEST as fp32, SFPU add); hout fp32.
11. With advance=1 (last QSA layer of the step) the hub increments pos[u] for u < B after all leaders are done (all
    ATT cores of valid users have read pos by then).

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
only sem_fpt, sem_ftail, sem_fsel (local NCRISC <-> BRISC flags, ids 0..2). Global semaphores for the all-reduce (2
parities) as GDN.

## Integration API

```python
from tt.fused.qsa_layer import QsaAttnLayer
layer = QsaAttnLayer(shared, L, li, B, hin, hout, state, advance=(li == last_qsa_layer))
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
| B=1, 4K | 276 us | 47.6 us | 5.8x |
| B=1, 32K | 338 us | 51.5 us | 6.6x |
| B=32, 4K | 896 us | 200 us | 4.5x |
| B=32, 32K | 1845 us | 322 us | 5.7x |
| B=1, 1M | not run | 187 us | |

Per part (chip 0 device stamps, 1.35 GHz ticks, from program start; us):

| part | B=1 4K | B=1 32K | B=32 4K | B=32 32K |
|---|---|---|---|---|
| HC mix (until bin sent) | 92 | 88 | 81 | 82 |
| x multicast + projection done (floor 11.4 MB: 24 us) | 15 | 15 | 15 | 15 |
| attention rows pulled | 17 | 17 | 21 | 20 |
| q/iq norm, tail cache RMW, comp-key scan | 18 | 21 | 47 | 204 |
| radix top-512 select | 36 | 93 | 92 | 595 |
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
| B=32 32K | GQ + XDEV | 0.99573 / 0.97591 (worst users 0.86-0.91) | 0.98463 | 0 / 190 |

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
2. **An open bug**: the fp32-golden B=1 4K result dropped to 0.93 / 0.89 once, when it ran directly after a B=32
   32K process in the same job. Standalone it reproduces 0.99961 / 0.99779 exactly. Some buffer is read before it
   is fully written and depends on leftover L1/DRAM contents. This is the first suspect for the B=32 outlier users.
   Candidates: rows of partially filled K/V chunk tiles outside the gathered 4-token rows, the scan's comp-key
   tiles past the last owned page, and the radix mailboxes.

## Limits and next steps

- **Time is far above the floor.** The program is latency-bound, not DRAM-bound. B=1 4K: the HC mix chain (copied
  from the GDN layer, about 90 us to "bin sent") already uses twice the floor. The attention part adds about 165 us:
  row pulls + q/iq norm about 40 us, radix select about 36 us, chunks about 27 us, max exchange + partials + fold
  about 37 us. Next steps: start the compressed-key scan and the K/V page reads before the projection finishes
  (they depend only on pos / page table); fold the radix select into fewer rounds (an 11/11/10-bit or sampled
  first round) and let the leader pre-sum histograms with a NoC multicast instead of G unicasts; compute the gate
  and the fold on a core that is idle earlier.
- **B=32 (G = 1 core per user)**: each user's whole selected KV (about 2051 tokens = 65 chunks) runs on one core.
  The per-chunk TRISC loop (8 S matmuls, reduce, exp, 8 x (mul + matmul) for O, all on 32-token chunks) is the
  limit: about 560 us at 4K. At 32K the scalar radix histogram over 8192 keys per core takes about 600 us.
  Next steps: 64-token chunks (2 S tiles per pass), the 11 idle ATT cores and the HC/PROJ cores after the
  projection as attention workers (G = 2-3 at B=32), and a vectorized histogram (TRISC count via matmul
  with one-hot bins, or a single 12-bit pass with a narrowed key range).
- **1M context**: not measured. The page-table row (64 KB) and keys (64 B per owned page) fit in the ATT core's DM
  scratch at B=1 (G=43). At B=32 one core per user would need 1 MB of keys and does not fit.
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
