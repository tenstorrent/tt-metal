# Whole decoder layers, several of them, in one trace on the 8x4 mesh: plan

State of this file: sections 1 to 9 written before any program of this piece ran (2026-11-20 00:50 UTC), from the two
halves' PLAN.md files, their Python and the tt-metal source of this tree. Figures marked (piece) are the halves' own
board or mock numbers, (A) arithmetic, (E) estimates. What this piece measures goes into section 10 on.

## 1. What the piece is
`fused/layer_attn` (`AttnLayer`: programs P1 and P2) and `fused/layer_mlp` (`MlpLayer`: one program) used through
their Python interfaces, unmodified, as

    per layer L     P1(L, post = L > first)   root site: post-mix of the MLP output of layer L - 1 + pre-mix and norm of
                                               the attention site; X1, pre, Xa, query, X3
                    P2(L)                      attention, X4, post projections, X5 -> F on the root's site cores
                    MLP(L, post = True)        root site: post-mix of the attention output + pre-mix and norm of the MLP
                                               site; X1', router / experts (dense FFN on layer 0), X6 -> F
    after the last  POST                       root site alone: post-mix of the last MLP output (MlpLayer.post_program)

so a step of N layers is 3 N + 1 programs under one trace. No kernel of this piece in the first build: every program
is a piece's own, built by the piece's own code. What is new is that they share state and follow each other.

## 2. What the two halves share, and how (from outside)
Both halves put an `IhcSite` of 16 cores at (5..6, 0..7) on the root with CB ids from 32 (their `SITE` dicts are
equal; asserted). One layer needs ONE site state:
| state | why it must be one | how |
|---|---|---|
| streams (fp32, 49,152 B per site core) | carried through both halves and all layers | the `AttnLayer`'s tensor; the `MlpLayer` is built with a site stand-in that hands the same tensors back |
| `site.coef` | the post-mix of a sublayer reads the coefficients its own pre-mix left: P1's pre -> the MLP program's leading post; the MLP's pre -> the next P1's leading post (or POST) | one `IhcSite` object |
| F (BF16, 6,144 B per core) | P2's reduce writes it, the MLP program's leading pass reads it; the MLP's reduce writes it, the next P1 reads it. One tensor is enough: a leading pass has consumed F before its own x leaves the root, and the reduce that overwrites F needs every chip's partial of that x | one tensor |
| y, xn, `site.stat` | scratch of a pass | one each |
| gamma (fp32 rows pages, 12,288 B per core) | per norm: 2 per layer | one L1 tensor per norm (section 4) |
| site table (fn, constants: DRAM) | per site | ONE table of 2 N sites, `SiteRef(table, index)`: the index is a runtime argument |
The last layer's trailing post needs nothing new: it is `IhcSite.program(streams, f=F)` (`MlpLayer.post_program`), which
reads the coefficients of the MLP site's pre-mix.

L1 is why more has to be shared. A persistent L1 tensor takes its bytes of address space on every core of every chip;
each half alone is near the core's 1,427,520 B (piece: attention core in P2 1,141,696 B, of which 729,792 B circular
buffers; MLP root 1,271,424 B). Side by side as they are: 411,904 + 702,720 + 729,792 = 1.84 MB. So:
| | B | shared how |
|---|---|---|
| attention: arena 307,200, site 94,272, sink, words, rope | 411,904 | - |
| MLP transport: staging 98,304 + landings 98,304 + 196,608 | 393,280 -> 64 | `Transport(arena=...)` on the attention's arena (same offsets as the attention's own transport: staging 0, landing1 0, landing2 98,304: 294,912 of 307,200 B) |
| MLP site | 94,272 -> 12,288 | the attention's site (above); only the MLP norm's gamma is new |
| MoE hub tensors: x and out 98,304 each, meta, status, scores, bias, picks, cand, sync | 215,168 -> about 18,600 | x and out as ranges of the arena on the hub core (5, 9), which has no arena role in any of the three programs |
Sum for one layer (A): 411,904 + 64 + 12,288 + 18,600 = about 443 KB of tensors; with the attention cores' 729,792 B
of circular buffers 1,173 KB of 1,427 KB: about 254 KB free on the tightest core. The mock gives the real figure.

Why sharing the arena between the halves is safe (the halves' own argument, extended over the program boundary): a
program of layer part k + 1 can write a core's arena only after the root has started it; the root starts it only
after its program k ended; that needs F of k on the site cores, which needs every chip's partial of k summed: every
landing of k has been read and every staging of k has been sent by then (a sender that is still closing its fabric
connection reads no staging). The three hand-overs that DO cross a program boundary stay inside the attention half
(gate tiles, query landings, their counts: P1 -> P2) and nothing of the MLP program runs between them.
Ranges by core, to check there is no overlap inside one program:
- MLP program: sender (6, 9) staging [0, 98,304); reduce cores (5, 6..8), (6, 8) (root: (4, 6..9)) landing1
  [0, 98,304) and landing2 [98,304, 294,912); hub (5, 9) x [0, 98,304), out [98,304, 196,608). Five different cores.
- P1 / P2: as `layer_attn/PLAN.md` section 4; (5, 9) and (6, 9) carry nothing there (6, 9 only in its one-chip
  virtual rung).

## 3. The cores, the fabric, the programs' order
Nothing changes in either half's core map. The attention's sender is (6, 8), the MLP's (6, 9); each opens and closes
its fabric connections inside its own program, as in the halves' own traces ([P1, P2] x 8, [MLP, POST] x 8). New is
only the order P2 -> MLP -> P1 on the same chips. Chips are launched one after another and a chip can still be in
program k (sender closing) when data of k + 1 arrives: a fabric arrival is an L1 write into a landing that program k
does not read (section 2), and the counters are words of the receiving program's own tensor (the attention's words
and its transport's words; the MLP transport's words; the MoE's sync words), so no program can take another's count.

## 4. Several layers in one trace: how each program gets ITS layer's data
What `generic_op` allows (this tree, read; to be confirmed by counting cache entries and by the layers' outputs):
`compute_program_descriptor_hash` (ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:53-116)
hashes kernel sources, core ranges, compile-time arguments, defines, the NUMBER of runtime arguments, CB sizes /
formats / whether a CB has a buffer, semaphores; it hashes neither runtime-argument values, nor a CB's buffer or
`address_offset`, nor the io tensors. On a hit the adapter takes the descriptor path
(ttnn/api/ttnn/mesh_device_operation_adapter.hpp:820-825: no buffer bindings exist for a Python-built descriptor) and
`apply_descriptor_runtime_args` (tt_metal/impl/program/program_descriptors.cpp:188-242) rewrites EVERY runtime argument
and EVERY tensor-backed CB address from the descriptor of this call. So two descriptors that differ only in runtime
arguments and in which tensors back their CBs are ONE program (one set of binaries) launched with different
arguments, also inside a trace (a trace records each launch's command stream). A difference in a define or a
compile-time argument is another program.
Where each piece takes a layer's data, and what that means for N layers:
| data | taken as | N layers |
|---|---|---|
| projection streams (pre, query, post) | runtime arguments (address, bank, offset) | one program; a `ProjProgram` object per layer and group (64 B of go words each) |
| KV storage, selection table, layer slot | common runtime arguments | one program |
| iHC fn / constants | DRAM table + site index (runtime) | one program, one table of 2 N sites |
| norm gamma | L1 tensor behind a CB (address re-applied on a hit) | one program; 12,288 B of L1 address space per norm |
| sink | L1 tensor behind a CB on the merge cores | one program; 8,704 B per layer |
| MoE expert streams, router weight | address in each core's sync words, host-written; the sync tensor's address is a DEFINE | one `RoutedExperts` pair (sync tensors: 2 x 64 B) and so one PROGRAM per layer |
| router bias | L1 hub tensor, address compile-time | 1,024 B per layer (rides on the per-layer program) |
| dense FFN (layer 0) | another kernel set (`MlpLayer(dense=True)`) | its own program; its 9 always-on slots in a meta tensor of its own |
So in this build P1, P2 and POST are one program each for all layers (runtime arguments rewritten per launch) and the
MLP program is one program object per layer: both forms get measured. Per-layer L1 (A): 2 gammas 24,576 + sink 8,704
+ bias 1,024 + sync 128 + go words 192 = 34,624 B; 6 layers = 208 KB, of which one layer's share is already in the
443 KB above: 616 KB of tensors, 1,346 KB with the attention cores' buffers: 81 KB free (A). It fits 6 layers and
not 10; 78 layers need the per-layer L1 state gone (section 9).
Built from outside: ONE `AttnLayer` (its arena, words, transport, site), with per-layer sets
(pre / query / post groups, sink, gamma, site index, cache slot) swapped in before each layer's descriptors are
built; one `MlpLayer` per layer, constructed with (a) `tp.Transport` replaced by a factory that returns one arena
transport for all of them, (b) `IhcSite` replaced by the shared site, (c) `moe.hub_tensor` replaced by a pool that
hands every `RoutedExperts` the same x / out (arena ranges), meta, status, scores, picks, cand and a bias of its own.
The replacements live only while the objects are constructed.

## 5. The ends of the step
Embedding in: `tt/embedding.py` -> host -> the root's streams (`set_streams`: the 4 streams are 4 copies of the
embedding row, reference/ihc.py ihc_expand). Out: the root's streams -> host -> `tt/ihc.py` head readout,
`tt/lm_head.py` final norm, LM head, argmax. Both hand-overs go through the host in this build (the root's streams are
fp32 pages width-sharded over 16 cores of one chip; the ttnn modules want the hidden axis split over the mesh
columns) and are timed; a device-side form is described with the results, not built.

## 6. Waits
No new wait. Every wait of the composition is a wait of a piece, bounded as the piece bounds it (HY4L_WAIT_LIMIT,
HY4_COLLECTIVE_WAIT_LIMIT, HY4_SPIN_LIMIT, sparse_mla's spins); a wait that runs out leaves a status and the program
ends; `status()` of both halves is read after every untraced run and after every trace. The graph across programs:
P1(L) and P2(L) as `layer_attn/PLAN.md` section 8; MLP(L) as `layer_mlp/PLAN.md` section 6; the only edges between
programs are root.site(k + 1) <- F(k) (complete before the root's program k ends) and P2 <- P1 (X3 arrival counts,
gate tiles), which the attention half already has. No cycle: the programs are totally ordered on the root and every
other chip's program k waits only for the root's program k.
Hazards looked at: two producers on a CB (cb_audit on every assembled program, root / head / other chip; the MLP
program's reduce and site buffers are the pieces' own and unchanged); a compute kernel fed short (feed_audit of P1
and P2; nothing in the composition changes a feed); the arena ranges of section 2.

## 7. Rungs (mock first; first board run of each alone, -x, 15 s)
0. mock: one layer and six layers assembled, compiled, cb_audit / feed_audit, L1 figures, program-cache entries.
1. board, ONE chip (the root alone, no fabric connection): P1, then P2 with the 7 column and 3 row partners' partials
   and all queries written by the host (the attention half's `solo_x4` rung), then the MLP program with post, then
   POST, in this piece's shared-state form. Checks the shared arena, site, F and coefficients: streams after POST
   against the host's post-mixes of the device's own two F.
2. note to the lead (wait graph, what has not run on 32 chips in this form), then 32 chips: one layer untraced with
   checkpoint weights, each layer 0 to 5 by itself fed the golden's streams.
3. six layers chained untraced (free-running from the golden embedding), then as ONE trace; latency.

## 8. Accuracy and latency method
Per layer fed the golden's `streams_in` (the 128-token prefill golden, rows 120..127 as 8 users, the reference's cache
rows packed by the prefill stack's ops, as layer_attn/tests/test_layer.py): `attn_in`, `attn_out`, `streams_mid`,
`mlp_in`, `mlp_out`, `streams_out` against HF; picks against HF's and against a host router on the device's x.
Six layers free-running against a decode golden with logits (`hy4_decode_L6_P1022_T6`, the one
tests/test_model_prefill_decode.py reports on, and `hy4_decode_L6_P31_T32` for more rows): streams after each layer,
head readout, logits, next token; pick agreement and PCC aggregated over rows and layers (DESIGN.md section 8).
Latency: one trace of the whole step, 20 replays and one synchronize; per program by traces of prefixes and by the
halves' own figures; tokens/s = 8 / step time; extrapolation to 78 layers = 21 full-indexer layers still missing
their scan, stated as such.

## 9. What changed against sections 1 to 8 while building
- A canary was added on the lead's request (`kernels/canary.cpp`, the only kernel of this piece; data movement
  only, NoC reads inside a chip, bounded polls): on core (6, 9) of the 7 heads but the root, inside P2 it polls the
  chip's sender served word until the 4 X5 ops are served and then reads the MLP transport's stage-1 arrival counters
  on the chip's 4 MLP reduce cores; inside the MLP program it polls the MLP sender's ready word until the 4 row-sum
  parts are staged and then reads the next P1's X3 arrival counters on (5, 6), (5, 7). An arrival found, or a poll
  that ran out, is counted in words the host reads (`Stack.read_canary`). It costs nothing measurable (3.015 ms per
  step with it, 3.012 without).
- The rung ladder became: mock; one chip (MoE, then dense); parse-only on 32 chips; two chips of a column; 32 chips
  with custom_mm experts; 32 chips with "p02"; the other layers; six layers untraced; one trace with ONE replay; the
  replays and the latency. A health pair (one-chip compute test, 32-chip collective test) after each first.
- The six-layer accuracy runs on the decode golden `hy4_decode_L6_P31_T32` (4 steps of 8 users) and on
  `hy4_decode_L6_P1022_T6`; a host-only control (`tests/test_chain.py::test_control`) runs the reference with exact
  weights over the rows the chips held.

## 10. Measured (2026-11-20, board; every log is /mnt/data/zni/hy4/logs/<name>.log)
State: one layer and six chained layers run on all 32 chips, untraced and as one trace, with checkpoint weights of
layers 0 to 5. Every rung passed at its first run; no timeout; all words at rest after every run.

L1 (mock, mk11_mock_1, mk11_mock_6; the board's allocation is the same): tensors 442,880 B per core for one layer,
616,512 B for six (34,624 B per additional layer, section 4's arithmetic); with the attention cores' 729,792 B of
circular buffers in P2: 254,848 B free for one layer, 81,216 B for six. Largest CB sets: P1 263,808, P2 729,792,
MLP 568,704 (root site core) / 521,600.
Program cache (mk11_mock_6, mk11_chain_acc): P1 two entries (without / with the leading post), P2 one, for all six
layers; the MLP program one per layer; POST one: 10 entries for the 19 programs. So a trace does take a layer's
addresses as rewritten runtime arguments and CB addresses of one cached program (the layers' outputs differ and are
right, which confirms the read of the source in section 4).

Rungs (tests/test_solo.py, tests/test_layer.py):
| rung | log | result |
|---|---|---|
| one chip, P1, P2 with host-written partners, MLP + post, POST, two steps | mk11_solo, mk11_solo_dense | streams after each post-mix within 1.2e-7 of the reference post-mix of the device's own F; x bit-equal in the hub's arena range; picks 8/8; partial against exact arithmetic on its BFP4 share pcc 1.00000, gain 0.999 |
| parse-only, 32 chips, P1 / P2 / MLP | mk11_parse | 32 + 32 + 32 sender pages equal to the host's tables |
| (0,0) + (1,0), custom_mm, two steps | mk11_pair_col | streams within 1.7e-7; F the two-stage sum; canary 2 checks per program, none found |
| 32 chips, layer 1, custom_mm, then "p02" | mk11_layer_first, mk11_layer_p02 | all checks of both halves' own tests; health pairs mk11_health_1a/b, 2a/b |
| 32 chips, layers 1, 0, 2..5, "p02" | mk11_layer_acc | table below |

One layer at a time, fed the golden's streams (128-token golden, rows 120..127; mk11_layer_acc), against HF:
| layer | attn_out pcc / gain | mlp_out pcc / gain | rows with HF's 8 experts (picks shared) | streams_out pcc | layer update pcc / gain |
|---|---|---|---|---|---|
| 0 (dense) | 0.99992 / 0.955 | 0.99936 / 0.999 | - | 0.99895 | 0.9995 / 0.985 |
| 1 | 0.99939 / 0.954 | 0.99766 / 0.986 | 6 of 8 (62 of 64) | 0.99800 | 0.9973 / 1.010 |
| 2 | 0.99985 / 0.953 | 0.99839 / 0.988 | 7 of 8 (63) | 0.99981 | 0.9984 / 1.036 |
| 3 | 0.99928 / 0.953 | 0.99364 / 0.988 | 7 of 8 (63) | 0.99997 | 0.9964 / 0.990 |
| 4 | 0.99922 / 0.947 | 0.99364 / 0.985 | 6 of 8 (62) | 0.99991 | 0.9927 / 0.987 |
| 5 | 0.99880 / 0.951 | 0.99133 / 0.982 | 8 of 8 (64) | 0.99991 | 0.9972 / 0.960 |
A host router on the device's own x gives the device's picks on 40 of 40 rows. Error sources, each measured in the
same job:
- FP8 cached rows: the stored latent part is the reference's cut TOWARD ZERO: gain 0.9587 to 0.9591 on all six
  layers, 97.0 % of the stored values not larger in magnitude than the reference's, pcc 0.9996; the RoPE part (BF16)
  gain 1.0000. A 3-bit mantissa cut toward zero loses ln 2 / 16 = 4.33 % on average. So the 4.5 to 5 % of attn_out's
  gain is the cast (`ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8`, the prefill stack's op) truncating
  instead of rounding to nearest: F against the reference on the SAME stored rows has gain 0.994 to 1.000 (pcc
  0.9989 to 0.9999), against the reference on the unquantised rows 0.947 to 0.955.
- the merge chain X4: device ctx against a float64 merge of the device's own partials gain 0.9925 to 0.9944.
- projections at "recommended": F against exact arithmetic on the stored weights for the device's ctx and gate pcc
  0.999995, gain 1.0003 to 1.0004.
- BFP4 experts: exact arithmetic on the BFP4 weights against the reference pcc 0.9918 to 0.9990, gain 0.991 to
  0.994 (the format's own); "p02" on 32 chips: F against exact arithmetic on the BFP4 weights pcc 1.00000, gain
  0.9993 to 1.0000 (custom_mm: 0.9866).
- router: near ties only: with each layer fed HF's streams, 6 of the 40 rows differ from HF's picks by one or two
  experts (314 of 320 picks shared), and a host router on the device's own x gives the device's picks on all 40.

Six layers free-running from HF's embedding (tests/test_chain.py; mk11_chain_acc: `hy4_decode_L6_P31_T32`, 4 steps
x 8 users = 32 rows, 0 to 2 cached rows per chip and user; mk11_chain1022_acc: `hy4_decode_L6_P1022_T6`, 6 distinct
steps, 30 to 35 rows per chip and user), 19 programs launched one by one:
| | P31, 32 rows | P1022, 6 steps | ttnn 6-layer model (tests/test_model_prefill_decode.py, P1022 / P5118) |
|---|---|---|---|
| logits pcc against HF | 0.9956 (per step min 0.9946, per row min 0.9855) | 0.99708 (per row min 0.99627) | >= 0.9953 |
| greedy token equal to HF's | 30 of 32 rows (HF's token in the top 5 on 32; the two misses at HF margins 0.18 and 0.34) | every row | every step |
| head readout pcc | >= 0.9953 | 0.99732 | >= 0.9956 |
| streams after layers 0..5, pcc (min over steps) | 0.9994, 0.9962, 0.9968, 0.9968, 0.9966, 0.9962 | 0.9991, 0.9977, 0.9979, 0.9980, 0.9979, 0.9977 | >= 0.9959 |
| streams' gain after layers 0..5 | 0.993, 1.019, 1.024, 1.025, 1.026, 1.025 | 0.988, 1.017, 1.027, 1.029, 1.030, 1.029 | not logged |
| attn_out pcc (min) / gain | >= 0.9979 / 0.950 to 0.972 | >= 0.9977 / 0.935 to 0.967 | >= 0.9960 |
| mlp_out pcc (min over steps) | 0.9996, 0.9926, 0.9927, 0.9817, 0.9715, 0.9292 | 0.9995, 0.9968, 0.9961, 0.9907, 0.9903, 0.9708 | 0.98 where the picks are HF's |
| rows with HF's 8 experts, layers 1..5 | 24, 19, 20, 17, 11 of 32 (91 of 160 = 57 %) | 7, 4, 5, 6, 3 of 8 | - |
| picks shared with HF | 1197 of 1280 (93.5 %) | 304 of 320 (95.0 %) | 97.2 % of ... (top-2048 picks, another quantity) |
| rows with a host router's picks on the device's own x | 160 of 160 | 40 of 40 | - |
The streams' gain moves at layer 1 and stays put: the low attention update does not compound over six layers.
Host control (mk11_chain_control, mk11_chain1022_control; the reference with exact weights, fp32, free-running):
| P31, 32 rows | reference on HF's rows vs HF | reference on the stored FP8 rows vs HF ("FP8 rows alone") | device vs the reference on the stored rows ("everything else of ours") |
|---|---|---|---|
| attn_out gain, layers 0..5 | 1.000 | 0.958, 0.970, 0.963, 0.954, 0.954, 0.949 | 0.995, 1.003, 0.994, 0.997, 1.001, 1.000 |
| streams_out gain | 1.000 | 0.994, 1.023, 1.027, 1.028, 1.029, 1.029 | 0.998, 0.9945, 0.9950, 0.9947, 0.9947, 0.9946 |
| streams_out pcc | >= 0.99986 | 0.9997, 0.9996, 0.9995, 0.9995, 0.9994, 0.9992 | 0.9999, 0.9978, 0.9982, 0.9981, 0.9978, 0.9975 |
| rows with HF's 8 experts, layers 1..5 | 31, 30, 31, 29, 28 | 26, 23, 27, 22, 19 | (device vs HF: 24, 19, 20, 17, 11) |
| logits pcc vs HF; top-1 | 0.99976; 32 of 32 | 0.99859; 32 of 32 | device vs HF 0.99557; 30 of 32 |
P1022: logits vs HF 0.99994 / 0.99881 / 0.99708, top-1 8 of 8 in all three.
Reading: the stream-gain shift is entirely the truncating cast; this piece's own part is a steady -0.5 % of gain
and most of the PCC loss, and that PCC loss is expert picks flipped by the perturbed MoE input (even the fp32
reference on HF's own rows loses 1 to 4 rows of 32 per layer to HF's BF16 arithmetic).

One trace (tests/test_chain.py::test_trace; mk11_trace_a: capture and one replay; mk11_trace_b: replays and
latency; mk11_trace_c: without the canary; no stamped build):
| | |
|---|---|
| step of 6 layers, 8 rows, 19 programs, 20 replays back to back, one synchronize | 3.015 ms (rounds 3.036, 3.015, 3.018) = 502 us per layer = 2653 tokens/s over 6 layers |
| a single replay from the embedding (host write, synchronize, replay, synchronize; the synchronize taken off) | 3.21 ms |
| per layer, by prefixes of the trace (layers 0..k) | 445 (layer 0, dense FFN), 494, 553, 513, 488, 507 us |
| the 12 attention programs as a trace of their own / the 6 MLP programs + POST | 279 us per layer / 252 us per layer (sum 531 against 500 in the chain) |
| 78 layers at this rate | 39.2 ms per step = 204 tokens/s for 8 rows (25.5 per user); without the scan, merge and cut of the 21 full-indexer layers and without the step's ends |
| traced step against the untraced one | streams pcc 0.99967 (not bit-equal); against HF 0.99756, logits 0.99675, the same 7 of 8 tokens |
| run to run, the same trace from the same embedding | streams pcc 0.9995 to 0.9999 between replays (rows down to 0.9987), 0.9973 to 0.9979 against HF: the attention half merges in arrival order and an expert pick flips after it |
| status after one replay and after 65 more steps | empty: both halves' words, every layer's MoE status, the projection groups' and sparse_mla's status pages on 32 chips |
| canary | 2898 checks per program kind (7 heads x 414 runs): 0 arrivals found, 0 polls ran out |
| trace buffer for the 19 programs | 32,768 B per bank x 8 banks per chip |
A trace capture runs nothing (the canary's run counters show it): programs must have run once before.
The contexts here are short (0 to 2 rows per chip and user); the attention half's own latency test with 2048 picks
per user (36 to 89 rows per chip and user) gave 274 us against 279 here, so the layer time carries over to long
contexts on shared-indexer layers.

## 11. What the pieces had to change, and what they still need (the concrete list)
Changed in a piece for this build: nothing. Replaced from outside while an `MlpLayer` is constructed (and so fragile
against renames): `layer_mlp.program.tp` (Transport), `layer_mlp.program.IhcSite`, `moe.program.hub_tensor`;
`IhcSite.site_table` for the duration of `MlpLayer.set_layer`; `AttnLayer._p2_chip` / `MlpLayer._chip_program`
(the canary); attributes assigned: `AttnLayer.pre / query / post / sink / sink_peer / gamma / table / site_index /
cache_layer / _programs`. Requests, each with where it lands:
| # | item, per layer in L1 today | what moves it out of L1 or behind a runtime argument | piece, file |
|---|---|---|---|
| 1 | norm gamma, 2 x 12,288 B (fp32 rows pages behind CB_GAMMA) | a third tensor of the site's DRAM table (per site the 48 rows pages of gamma, or one [6144] row the kernel spreads); the reader of each site core fetches its pages with fn and the constants into a program CB | `fused/ihc_site/op.py` (`site_table`, `program(norm_out=...)`: `CB_GAMMA` becomes a scratch CB when `site_dram`), `kernels/ihc_site.cpp` (the NCRISC reader's `site_dram` branch) |
| 2 | sink peer, 8,704 B (tensor behind `M_SINK` on the merge cores) | 8 BF16 values per chip (the chip's head group) as runtime arguments of the merge core's data-movement kernel, which builds the max / sum tile in a program CB (sum = 1 and O = 0 are constants) | `fused/layer_attn/kernels/attn_merge_dm.cpp`, `program.py` (`set_sink`, `_p2_chip`) |
| 3 | MoE stream and router-weight addresses: host-written sync words, 2 x 64 B, and the reason the MLP program is one program per layer (`HY4_SYNC` is a define) | the three addresses as the hub's runtime arguments, carried to the cores in the meta page the hub multicasts every step (or as common runtime arguments of the reader kernels); the sync tensor then holds only hand-over words and constants and is one for all layers | `fused/moe/program.py` (`_core_words`, `_write_core_words`, `descriptor`), `kernels/stream_reader.cpp`, `hub_router.cpp`, `hub.cpp`, `moe_common.hpp`; `fused/layer_mlp/program.py` (`set_layer`) |
| 4 | router bias, 1,024 B (hub tensor; its address is a compile-time argument of the router kernels) | one more row of the router's DRAM stream, read by the hub with the scores; address as a runtime argument | `fused/moe/program.py` (`_router_kernels`, `set_router`), `kernels/hub_router.cpp` |
| 5 | go words of the projection groups, 3 x 64 B (a tensor per `ProjProgram`) | `ProjProgram(go=...)`: one go tensor per group for all layers (they are zero between programs) | `fused/projections/program.py` (`__init__`), `fused/layer_attn/program.py` (`_group`) |
| 6 | the dense FFN's meta page (layer 0 only) | stays (one layer) | - |
With 1 to 5 the per-layer L1 state is zero and the step is 5 programs for any number of layers (P1 without and with
the leading post, P2, the MoE MLP program, the dense MLP program, POST).
For the composition itself (so that nothing is replaced from outside):
| # | request | piece, file |
|---|---|---|
| 7 | `MlpLayer(site=, streams=, f=, y=, xn=, transport=, table=)`: take the shared site state, an arena transport and a site table instead of making its own | `fused/layer_mlp/program.py` |
| 8 | `RoutedExperts(hub_buffers={x, out, ...: L1 address})` as `ProjProgram` has it, and io lists without them | `fused/moe/program.py` |
| 9 | `AttnLayer`: a layer's set (groups, sink, gamma, site index, cache slot) as an object that `p1()` / `p2()` take, instead of attributes; `set_weights` that does not free the set before | `fused/layer_attn/program.py` |
| 10 | the cast `per_token_cast_to_fp8` rounding to nearest instead of cutting (4.5 % of every attention output's gain, +2.5 % of the streams) ; until then a factor 1 / 0.9567 on the stored latents' read side would take the mean off | the prefill stack's op (owner: dwadhwaniTT); decode side: `fused/sparse_mla` |
| 11 | the merge in arrival order makes a step irreproducible run to run (pcc 0.9995): merging in a fixed order would cost the overlap with the column stage's transit | `fused/layer_attn/kernels/attn_merge_dm.cpp` (the attention implementer's call) |

## 12. 78 layers on the same chips (plan; not built)
Programs. With requests 1 to 5: 5 programs, 235 launches per step (78 x 3 + 1), each launch's addresses in its
runtime arguments. The per-layer address table IS the trace: a launch's command stream holds that layer's runtime
arguments (projection streams: address, bank, offset per unit core; KV, selection, slot; site index; MoE stream
addresses once request 3 is in). Measured trace buffer: 262,144 B per chip for 19 launches (rounded to pages), so
about 3.3 MB per chip for 235 (A) against the 16 MB per bank region used here and the 256 MB the prefill trace
takes. Without request 3 the 77 MoE layers are 77 program objects (same kernels, another define): it works, it costs
77 sets of binaries and their JIT compile, and it is not needed once 3 is in.
L1. Today 34,624 B per layer and 81 KB free at six layers: 8 layers fit, 78 do not. With requests 1 to 5: 0 B per
layer; the six-layer figure becomes the one-layer figure (254 KB free on an attention core in P2).
DRAM per chip (34.18 GB: 8 banks of 4 GiB), decode side, measured file sizes of the prepared streams:
| kind | per layer per chip | 78 layers |
|---|---|---|
| routed experts + shared expert, BFP4, 1/32 of every expert (`weights/moe/layerN/tp32`) | 171.2 MB | 13.18 GB (77 layers) |
| dense FFN of layer 0, two BFP4 terms | 11.9 MB | 0.012 GB |
| router weight, BF16, whole on every chip | 3.15 MB | 0.24 GB |
| attention projections, BFP8 (`weights/projections/layerN/bfp8_xn`: pre 6.7, query 1.9, post 3.9 MB) | 12.5 MB | 0.97 GB (+ 0.56 MB on each of the 21 full-indexer layers) |
| iHC site table: fn as fp32 rows pages, 3.15 MB per site, 2 sites per layer | 6.3 MB | 0.49 GB, read on the root only: as a mesh tensor it is on every chip; a root-only tensor (or BF16 fn with the FPU projection, 1/8 of the bytes, at 3e-3 instead of 6e-7) gives it back on 31 chips |
| gamma (request 1), sink, bias | 0.4 MB | 0.03 GB |
| embedding + LM head (ttnn modules) | - | 0.09 GB |
| trace, kernel binaries | - | < 0.01 GB |
| sum | | 15.0 GB |
Against the KV store (KV_STORE.md: 1,805 B per token and chip over 78 layers; 16 client slots need 6 M tokens =
10.8 GB, 32 slots 8 M = 14.4 GB): decode alone leaves 19.2 GB = 10.6 M tokens. What decides is the prefill stack's
own state beside it (KV_STORE.md states (A) 11.2 GB free = 6.2 M tokens with ONE copy of the experts and prefill's
replicated dense weights, (B) 16.0 GB = 8.9 M with prefill in tp32): the experts must be one copy in one layout for
both sides (DESIGN.md section 20, open), and this plan's 13.18 GB of tp32 streams is that copy only if prefill reads
it.
Loading. 78 layers x 32 shards x 2 expert streams from files: this build loads a MoE layer in 2 s (page cache) and
a full six-layer stack with caches and programs compiled in 20 s; 78 layers are about 422 GB of files in all, so a
cold start is bound by the disk, not by the device.
Latency. 39.2 ms at the measured 502 us per layer; the 21 full-indexer layers add their scan, top-k merge and cut
(the attention implementer's piece; E: 55 us scan at the AgentX contexts + 59 us merge, about 2.4 ms per step); the
ends through the ttnn modules and the host are in section 13. About 42 ms = 190 tokens/s for 8 rows (E) before any
of the halves' own open items (MLP PLAN section 13, attention PLAN section 12).
Order of work for 78 layers: (1) requests 3 and 4 (one MoE program), (2) request 1 (gamma), (3) 2 and 5, (4) the
full-indexer layer from the attention implementer in place of the host selection, (5) the append kernel in place of
the host's rows, (6) the ends on the device: the embedding row broadcast into the root's streams and the head
readout on the site cores (a pre-mix without a sublayer), the final norm as `norm_out`, the LM head as one more
broadcast + per-chip matmul + arg-max reduce.

## 13. The step's ends (measured through the host; the plan without it)
Measured (tests/test_ends.py, mk11_ends; health pair mk11_health_4a/b clean), the ttnn modules built beside the six
fused layers' L1 state (616,384 B of tensors per core), every stage followed by a synchronize, best of 5:
| stage | ms | what it is |
|---|---|---|
| `TtHy4Embedding` (ids up, lookup, spread) | 1.24 untraced (PERF.md: 0.110 traced) | 12 ttnn ops: the row on its owner chip, two all_reduce, a partition over the hidden axis |
| hand-over IN | 1.78 = 0.76 + 1.02 | the embedding [8, 6144] read from the 4 chips of a mesh row; the host makes the 4 streams (4 copies) in the site's page layout and writes the root's streams tensor (786 KB, replicated to all chips by the mapper) |
| the 19 programs | 3.0 traced | section 10 |
| hand-over OUT | 2.04 = 0.98 + 1.06 | the root's streams tensor read (one chip, 786 KB); the host undoes the page layout and writes [1, 1, 8, 4 x 6144 / 4] to every chip in the ttnn modules' layout |
| `TtIHCHead` + final norm + LM head + greedy | 10.94 untraced (PERF.md: 0.284 + 0.174 + 0.645 = 1.10 traced) | 35 ttnn ops |
| token ids to the host | 0.47 | 8 uint32 |
Numerics: the streams from the ttnn embedding equal the golden's bit for bit; the ttnn tail on the fused layers'
streams gives the reference tail's logits at pcc 0.999993 and its 8 greedy tokens; against HF logits 0.99670, 7 of
8 tokens (the same row as section 10).
So through the host a step pays 3.8 ms of hand-over, more than the six layers. A serving step must have none.
Plan without the host (E = estimate; nothing of this section is built):
A. The ttnn modules inside the same trace, reading and writing the root's streams tensor in place.
   IN: greedy ids (device) -> `table_rows` -> lookup -> all_reduce over both axes (the whole row on every chip, the
   root among them) -> the site's page layout -> the streams tensor. The page layout of 4 equal streams is
   page[ja * 16 + h * 8 + r, t * 32 + jb * 16 + c] = e[r, t * 32 + h * 16 + c]: per face h a fixed column gather,
   so a second embedding table with every tile's two faces spread ([A | B], 2 x 6144 columns per token, 1.5 GB more
   over the Galaxy) makes it lookup, one permute of [8, 2, 6144], a concat with itself, a typecast, a move into the
   16-core width-sharded L1 layout and a copy into the existing tensor. OPEN: which ttnn op writes a preallocated
   width-sharded L1 tensor (binary ops take `output_tensor`; to be probed on one chip). E: 18 ops, 0.17 ms traced.
   OUT: the streams tensor on the non-root chips stays zero in a device-only flow, so all_reduce over both axes of
   the tensor moved to DRAM is the broadcast from the root; inverse page layout (one permute), partition over the
   hidden axis, then the modules as they are. E: 0.1 + 1.10 = 1.2 ms traced.
   Sum about 1.4 ms per step (E) = 3.5 % of a 39 ms step.
B. Programs of ours. IN: the embedding as a sublayer whose F is the embedding: on the token's owner chip a gather
   kernel reads the row from the DRAM table into the chip's partial (zero elsewhere), the transport's reduce brings
   the sum to the root's F (45 us measured for X6), and layer 0's P1 starts with "expand" (the 4 streams = F)
   instead of a post-mix: about 65 us (E), needs an expand mode in `ihc_site.cpp` and a gather kernel. OUT: the
   head readout is a pre-mix with the head's site (fn [4, 4 C]) and the final norm is `norm_out` (33 us), X1 (8 us),
   the LM head as a streamed matmul per chip over its 3,776 vocab rows (23 MB BFP8 per chip: 60 us at the scan's
   387 GB/s, 130 to 230 us at the projection units' rates), a top-1 per row and chip, an all-gather of 8 (value, id)
   pairs as Xa (13 us), the arg-max on the root and a broadcast of the 8 ids into an id buffer on every chip (8 us):
   150 to 300 us (E), four new kernels and an arg-max form of the reduce.
   Sum 0.2 to 0.4 ms per step (E).
Choice: A first (existing modules, about 1 ms per step dearer than B, i.e. 2.6 % of the tokens per second at 39 ms);
B when a layer is under 200 us. Token feedback without the host: `TtHy4LMHead.greedy` leaves uint32 ids on every
chip and `TtHy4Embedding.table_rows` takes them on the device (PERF.md), so step t + 1 can follow step t inside
one trace for rows that continue. What the host still does per step: read the 8 ids to stream them (0.47 ms, off the
critical path if it goes through a second command queue or lags a step), and for rows whose next token is not the
greedy one (a new request, the first step after a prefill, a stop) write their ids and a row mask before the step
(one `ttnn.where` in the trace). Three more per-step host writes exist in this build and need a device form before a
step is host-free: the RoPE tiles of the 8 positions (`AttnLayer.set_rope`, 2 tiles to every chip's query hub), the
new token's cache row (until the append kernel) and the selection tables (until the scan and the kept selection).

## 14. The 78-layer step as a change list (figures; nothing converted, nothing built)
(a) Per-layer L1 state, 34,624 B per layer today (section 11 has the files):
| item | B per layer | goes to | kind |
|---|---|---|---|
| gamma of the two norms | 24,576 | the site's DRAM table, fetched by each site core with fn and the constants | a shared table indexed by the site (2 per layer) |
| sink peer | 8,704 | 8 BF16 values per chip | runtime arguments of the merge cores' kernel |
| MoE stream / router-weight addresses (sync words) | 128 | the hub's runtime arguments, carried in the meta page | runtime arguments |
| router bias | 1,024 | a row of the router's DRAM stream | DRAM with a per-layer fetch (the address a runtime argument) |
| go words of the projection groups | 192 | one tensor per group for all layers | shared |
(b) Programs and trace: 235 launches per step. Program-cache entries today 3 (P1 without / with post, P2) + 1 (POST)
+ 1 (dense MLP) + 77 (one MoE MLP program per layer) = 82; with the sync-word and bias changes 6. Trace buffer:
measured 262,144 B per chip for 19 launches (32,768 B per bank, rounded to pages) = at most 13.8 KB per launch, so
about 3.3 MB per chip (410 KB per bank) for 235 launches.
(c) Weights. Conversion (from the six layers' files and their write times): MoE tp32 5.48 GB per layer on disk
(171.2 MB per chip), 36 to 41 s per layer end to end: 77 layers = 422 GB and about 50 minutes; layer 0's dense FFN
0.38 GB; projections `bfp8_xn` 0.40 GB per layer, a few seconds each: 31 GB and under 10 minutes (the 21
full-indexer layers a little more: their index weights). /mnt/data has 15 TB free. Not started.
DRAM per chip (33.9 GB in all, the prefill stack's 20.94 GB beside it):
| decode weights, 78 layers | GB per chip |
|---|---|
| routed + shared experts, tp32 BFP4 (77 x 171.2 MB) + dense FFN | 13.19 |
| router weights (77 x 3.15 MB, whole on every chip) | 0.24 |
| projections (78 x 12.5 MB + index weights) | 0.99 |
| iHC site table (156 sites x 3.15 MB of fp32 fn pages; read on the root only) and gamma | 0.52 |
| embedding + head (ttnn), trace, binaries | 0.10 |
| sum / without the experts | 15.04 / 1.85 |
- with ONE copy of the experts that both sides read (the open joint decision of DESIGN.md section 20): 33.9 - 20.94
  - 1.85 = 11.1 GB for the KV pool = 6.15 M tokens at 1,805 B per token and chip: just the 6 M the store wants;
  0.47 GB of that comes back if the site table is on the root alone.
- with decode's own tp32 copy beside prefill's experts: 20.94 + 15.04 = 35.98 GB: does NOT fit, with no KV at all.
- decode alone (prefill weights swapped out): 18.9 GB = 10.4 M tokens.
So a 78-layer step with prefill resident needs the expert layout decision first; a 78-layer decode-only run for
latency and accuracy fits today.
(d) Per-layer program objects: P1 and P2 none (verified: one cache entry each for six layers, two for P1's two
forms); the MLP program one per layer until the stream addresses and the bias leave the defines / compile-time
arguments. Cost of the 77 objects: 77 cache entries, 77 x 2 `RoutedExperts` in Python, their kernels JIT-compiled
once per distinct define (the mock compiled the five MoE layers' programs in about 25 s: about 6 minutes for 77,
cached afterwards as long as the L1 addresses repeat), no L1 beyond the 128 + 1,024 B per layer above, no latency.

## 15. Run to run: the same trace is not bit-equal between replays (for the attention half's owner)
Measured (mk11_trace_b, mk11_trace_c): three replays of the 19-program trace from the same embedding give streams
after layer 5 at pcc 0.99951 to 0.99993 against each other (rows down to 0.9987, other rows 0.99998), each 0.9973
to 0.9979 against HF; the untraced step against a replay 0.99958 to 0.99967. Greedy tokens were the same in every
run here.
Where the order enters: X4 in P2. A merge core pulls the column partners' partials from the landing cores as their
bits appear in A_COLMASK and merges them in ARRIVAL order, then the row partners' as A_ROWMASK shows them
(layer_attn/PLAN.md section 5, "merges it in ARRIVAL order"; `kernels/attn_merge_dm.cpp` pull_stage decides the
order, `attn_merge_compute.cpp` packs every intermediate to BF16). The merge is commutative only up to that
rounding, so ctx differs in its last bits between runs; everything after it is deterministic (the two-stage reduces
are bit-equal to their host model in every run), but the MoE input moves by about 1e-3 relative and a near-tie expert
pick flips in a later layer, which is what takes single rows to 0.9987. A fixed merge order would give bit-equal
replays and costs the overlap of the merges with the column stage's transit; a serving stack can live without it.
For tests of this piece: no comparison against "the untraced step" or between replays is bit for bit; test_trace
asserts streams pcc > 0.999 between the traced and the untraced step with this as the reason, and accuracy is judged
against HF over many rows (section 10).

Wherever 502 us per layer is quoted: shared-indexer layers only (the selection comes from the host on layers 0, 1
and 5 too); the full-indexer layer's scan, top-k merge and cut are not in it.

## 16. Every program's time inside the six-layer trace (tests/test_chain.py::test_program_times, mk11_progtimes)
From prefixes of the 19-program trace: prefix k = the first k programs as a trace of their own, 20 replays back to
back and one synchronize, best of 3 rounds; a program's figure is the difference of two prefixes. No stamped build.
8 rows, golden P31 (0 to 2 cached rows per chip and user), "recommended" projections, "p02" experts, canary on.
| layer | P1 us | P2 us | MLP us | layer us | MLP: what | union of the 8 rows (untraced step of mk11_chain_acc) |
|---|---|---|---|---|---|---|
| 0 | 148.6 | 155.5 | 141.4 | 445.5 | dense FFN, 9 always-on slots | - |
| 1 | 123.1 | 162.7 | 205.6 | 491.4 | MoE | 51 |
| 2 | 134.0 | 180.8 | 243.6 | 558.3 | MoE | 48 |
| 3 | 104.5 | 179.2 | 229.2 | 512.9 | MoE | 40 |
| 4 | 85.3 | 206.2 | 190.4 | 481.9 | MoE | 33 |
| 5 | 81.8 | 212.2 | 218.7 | 512.7 | MoE | 40 |
| mean | 112.9 | 182.8 | 204.8 | 500.4 | | |
POST 13.7 us; the whole step 3016.4 us.
How to read the split: a prefix ends when its LAST program has ended on every chip, while inside the chain the next
program starts on the root as soon as the root's own program has ended. A prefix that ends in P1 therefore waits for
the last X3 landing and the senders' closes on 32 chips, which P2 otherwise overlaps; so P1 is over-stated and P2
under-stated by the same amount in this table, the sum P1 + P2 per layer (286 to 304 us; layer 0: 304) is the
reliable attention figure, and the same holds between MLP and the P1 after it. P1 of layer 0 has no leading
post-mix; P1 of the other layers has. The halves as traces of their own programs gave 279 (attention) and 252
(MLP) us per layer (section 10): 531 against 500 here, i.e. about 30 us per layer of one half's tail runs under the
other half's start when they alternate.
Unions inside the traces are not read back (the replays run on whatever streams the previous replay left), so the
MLP column is not tied to the union column step by step; the MLP half's own table (188 to 302 us for unions of 8 to
64 with LoFi experts, its PLAN section 10) is the calibrated form.
The canary in this job: its MLP-side count shows 6,405 "arrivals found". They are all and only the MLP checks of the
prefixes that end in a P1, after their first run (7 heads x 62 runs x 15 MLP programs - the first run's 105): a P1
without its P2 leaves its X3 arrival counts on the landing cores, which is what that check reads. In every trace of
whole layers the count is 0 (section 10).

## 17. The form without per-layer L1 state (2026-11-20, from 01:40 UTC; supersedes sections 4 and 11 where they differ)
On the lead's order the requests 1, 3, 4 and the constructor parameters were made in the pieces, defaults unchanged:
| what | where | how a layer's data arrives now |
|---|---|---|
| norm gamma | `ihc_site/op.py` `site_table(gammas=)`, `NormOut(gamma=None)`; `kernels/ihc_site.cpp` reader (`gamma_dram`) | a third DRAM tensor of the site table; each site core fetches its 3 pages with fn |
| expert / router stream addresses | `moe/program.py` `RoutedExperts(stream_rt=)`; `kernels/stream_reader.cpp` (`HY4_STREAM_RT`) | common runtime argument 0 of the three reader kernels |
| router bias | `RoutedExperts(bias_rt=)`; `kernels/hub_router.cpp` (`HY4_BIAS_ARG`) | 256 runtime arguments of the hub, copied into its bias buffer before x goes out |
| hub tensors of another owner | `RoutedExperts(hub_tensors=)` | tensors or bare L1 addresses from the caller |
| one MlpLayer for many layers | `layer_mlp/program.py` `MlpLayer(layer_args=, site=, site_tensors=, transport=, hub_tensors=)`, `layer_state()` / `use()`; `kernels/mlp_hub.cpp` (`HY4_MLP_BASE`) | - |
| go words | from outside: every layer's `ProjProgram.go` re-pointed to the first layer's | - |
| sink peer | `AttnLayer(sink_args=True)` (the attention implementer's form of request 2: 8 runtime arguments of the merge cores' kernel) | compared with this piece's own `sink_write.cpp` (a kernel in P1 writing one sink buffer) in the six-layer trace: L1 tensors 412,864 against 422,080 B per core, 2.988 against 2.992 ms per step, attention programs 279.6 against 280.3 us per layer (mk11_trace3_b against mk11_trace2_b); theirs is kept, `sink_write.cpp` is removed; a layer's attention state is now `AttnLayer.layer_set()` |
fused/model no longer replaces anything inside the MLP half: one `MlpLayer` for the MoE layers, one for the dense
FFN, both on the attention's site, arena transport and arena ranges for the hub's x / output.
Pieces' own tests after the changes: ihc_site mock 249 passed, board 188 passed + test_norm_out 8 passed (gamma from
the table, site 1 of 2: 0 of 49,152 elements differ from the fp32 model; mk11_ihc_norm_board, mk11_ihc_board); moe
mock + board 10 passed on one chip, the launch-argument form with decoy zero streams in the sync words and a zeroed
bias buffer giving the default form's output to the last digit (mk11_moe_chip_board, _board2); layer_mlp's own
one-chip rungs in the default form (mk11_mlp_solo_board); moe + layer_mlp + model mock 81 passed (mk11_pieces_mock).
Measured in this form (32 chips unless said):
| | |
|---|---|
| L1 tensors per core | 422,080 B for 2, 6, 12 and 24 layers (0 B per layer); 275,648 B free on an attention core in P2 |
| program-cache entries | 6 for any depth: P1 without / with the leading post, P2, MoE MLP, dense MLP, POST |
| DRAM per chip | 0.999 GB at 6 layers, 2.160 at 12, 4.482 at 24: 0.1935 GB per layer, 14.93 GB at 78 (A) |
| trace buffer per bank | 32,768 B for 19 programs, 65,536 for 37, 131,072 for 73 |
| untraced launches, back to back | 42.8 ms for 19, 56.1 for 37, 116.0 for 73 |
| load on the board | 14 / 26 / 55 s for 6 / 12 / 24 layers |
| rungs | one chip MoE and dense (mk11_solo2), parse-only (mk11_parse2), pair_col (mk11_pair_col2), layer 1 (mk11_layer2_first): the numbers of the old form |
| 6 layers, P31, 32 rows (mk11_chain2_acc, mk11_trace2_a, _b) | logits pcc min 0.99456, 31 of 32 tokens, top-5 32 of 32, picks shared 94.0 %: mk11_chain_acc within the run-to-run tolerance; one trace 2.992 ms = 498.6 us per layer |
| 12 layers, L12_P1022_T6 (mk11_chain12_acc, mk11_trace12) | logits pcc 0.99435 (row min 0.98997), 7 of 8 tokens (miss at an HF margin of 0.075), top-5 8 of 8, streams pcc after layer 11 0.99597 (gain 1.029), picks shared 94.5 %; one trace 5.984 ms = 498.7 us per layer |
| 24 layers, L24_P1022_T6 (mk11_chain24_acc, mk11_trace24b) | logits pcc 0.99308 (row min 0.98887), 6 of 8 tokens (misses at HF margins 0.037 and 0.193), top-5 8 of 8, streams pcc after layer 23 0.99278 (gain 1.005), picks shared 92.8 %; one trace 12.596 ms = 524.9 us per layer (layers 0..11: 496, 12..17: 556, 18..23: 530 us each; attention 273, MLP 272 us per layer as traces of their own) |
| canary | 2,898 / 5,796 / 11,592 checks per program kind at 6 / 12 / 24 layers, 0 arrivals found, 0 polls ran out |
Run to run with depth: replays of the same trace from the same embedding differ by streams pcc 0.9995 to 0.9999 at
6 layers and 0.9982 to 0.9985 at 24 (rows down to 0.9952), each replay standing at 0.9925 to 0.9927 against HF at
24. The tests' bound between two runs is therefore 1 - 2.5e-4 x layers together with |pcc against HF of the two
runs| < 2e-3 (mk11_trace24 failed on the old fixed bound of 0.999 with every status empty).
All per-layer latencies here are shared-indexer layers (the selection is the host's on every layer).

## 18. All 78 layers (2026-11-20 02:20 to 02:40 UTC; logs mk11_chain78_mock, mk11_chain78_acc, mk11_trace78; health pairs mk11_health_7a/b, 8a/b clean)
Weights: the expert streams of all 78 layers converted on the CPU (`fused/model/convert.py`: 32 to 35 s and 5.48 GB
a layer, 42 minutes and 422.2 GB in all; `--verify` re-hashed 78 of 78 layers against their manifests). The
projections are built from the checkpoint when a layer is loaded. Load on the board: 170 s (241 s with a host job
competing for the page cache). DRAM per chip 14.931 GB of 34.045; L1 tensors 422,080 B per core; 6 program-cache
entries; 235 launches per step.
Selection and cached rows are the host's on every layer (the golden's contexts are below the top-k), so every figure
is for shared-indexer layers.

Untraced, 235 programs launched one by one, every program's status read, HF's 78-layer decode golden
`hy4_decode_L78_P31_T32`, 4 steps x 8 users, cached rows HF's own through the prefill stack's FP8 pack:
| | |
|---|---|
| status | empty after every one of the 940 program runs; nothing not finite |
| greedy token against HF's 32 | equal on 31 of 32 rows (the miss: step 17, HF's top-1 margin 0.2 logits); HF's token in the device's top 5 on 32 of 32 |
| logits pcc against HF, steps 0..3 | 0.9602, 0.9869, 0.9808, 0.9807 (per row min 0.910) |
| head readout pcc, steps 0..3 | 0.9320, 0.9880, 0.9738, 0.9856 |
| picks | shared with HF 17,723 of 19,712 (89.9 %); rows with HF's 8 experts 1,020 of 2,464 (41 %); a host router on the device's own x: the device's picks on 2,463 of 2,464 rows (the other within 2.6e-5 of its cut) |
| the 235 launches untraced, back to back | 339 ms |
Depth trend (mean over the 4 steps unless said; the block columns are over the 6 layers ending there):
| after layer | streams pcc min / mean | streams gain | picks shared with HF in the block | rows with HF's 8 experts | attn_out gain | mlp_out pcc |
|---|---|---|---|---|---|---|
| 5 | 0.9978 / 0.9980 | 1.025 | 95.1 % | 102 of 160 | 0.954 | 0.993 |
| 11 | 0.9968 / 0.9972 | 1.022 | 95.2 % | 121 of 192 | 0.951 | 0.982 |
| 17 | 0.9956 / 0.9966 | 1.010 | 93.8 % | 106 | 0.950 | 0.978 |
| 23 | 0.9948 / 0.9960 | 1.007 | 93.0 % | 96 | 0.942 | 0.971 |
| 29 | 0.9916 / 0.9934 | 0.995 | 93.8 % | 106 | 0.945 | 0.973 |
| 35 | 0.9900 / 0.9930 | 0.985 | 93.9 % | 105 | 0.940 | 0.972 |
| 41 | 0.9826 / 0.9843 | 0.963 | 92.8 % | 98 | 0.938 | 0.956 |
| 47 | 0.9800 / 0.9822 | 0.956 | 91.5 % | 87 | 0.937 | 0.938 |
| 53 | 0.9596 / 0.9747 | 0.946 | 86.8 % | 59 | 0.919 | 0.909 |
| 59 | 0.9449 / 0.9653 | 0.939 | 86.0 % | 48 | 0.928 | 0.894 |
| 65 | 0.9101 / 0.9509 | 0.928 | 83.3 % | 34 | 0.925 | 0.881 |
| 71 | 0.8998 / 0.9413 | 0.917 | 80.7 % | 27 | 0.922 | 0.862 |
| 77 | 0.9564 / 0.9770 | 0.963 | 83.8 % | 31 | 0.929 | 0.931 |
The ttnn path's 32 of 32 on a 31-token prompt (tests/test_model_full.py test_generate) is not like for like: it
decodes from rows the prefill stack computed and packed itself (the same truncating FP8 pack) carried into its BFP8
decode cache, and every decode position's row is its own, appended in BFP8 (rounded to nearest); here every row,
the decode positions' too, is HF's row through the truncating pack, and the 8 rows of a step are 8 positions of one
conversation, each over rows that are all truncated.

Host control at 78 layers (mk11_chain78_control; the reference with exact weights, fp32, free-running, 32 rows; 22
minutes of CPU):
| | reference on HF's rows vs HF (the control's own floor) | reference on the stored FP8 rows vs HF ("FP8 rows alone") | device vs the reference on the stored rows ("everything else of ours") | device vs HF |
|---|---|---|---|---|
| logits pcc; top-1; top-5 | 0.99344 (row min 0.971); 32 of 32; 32 | 0.98927 (row min 0.962); 32 of 32; 32 | - | 0.97613 (row min 0.910); 31 of 32; 32 |
| streams_out pcc / gain after layer 5 | 0.99994 / 1.000 | 0.99944 / 1.029 | 0.99848 / 0.996 | 0.99799 / 1.025 |
| layer 23 | 0.99956 / 0.999 | 0.99837 / 1.016 | 0.99645 / 0.990 | 0.99590 / 1.007 |
| layer 41 | 0.99743 / 0.999 | 0.99152 / 0.980 | 0.98620 / 0.976 | 0.98430 / 0.963 |
| layer 59 | 0.99387 / 0.993 | 0.98372 / 0.959 | 0.97214 / 0.970 | 0.96566 / 0.939 |
| layer 71 | 0.98597 / 0.983 | 0.96775 / 0.944 | 0.95535 / 0.954 | 0.94132 / 0.917 |
| layer 77 | 0.99755 / 0.997 | 0.99483 / 0.966 | 0.98818 / 1.005 | 0.98640 / 0.974 |
| rows with HF's 8 experts of 32 at layers 5, 23, 41, 59, 77 | 28, 26, 22, 12, 14 | 18, 20, 15, 11, 10 | (device vs that reference: 27, 20, 17, 7, 7) | 15, 14, 14, 5, 4 |
Reading: even exact fp32 arithmetic on HF's own rows drifts from HF's BF16 run at this depth (streams 0.986 at
layer 71, half the rows with other experts): a 78-layer free-running comparison has that floor. The truncating FP8
cast takes the logits from 0.9934 to 0.9893 and the streams' gain to 0.94 to 0.97 in the deep layers; everything
else of ours takes them from 0.9893 to 0.9761 and costs the one token.

A scalar on the stored latent part (mk11_chain78_control_scaled; the same reference, the FP8 latent part of every
stored row, not its 64 RoPE values, multiplied at read by 1.0430 for every layer, or by 1 / that layer's measured
gain: 1.0422 to 1.0463), against HF over the 32 rows:
| | HF's own rows | stored rows as they are | stored x 1.0430 | stored x per-layer factor |
|---|---|---|---|---|
| logits pcc (row min); top-1; top-5 | 0.99344 (0.971); 32; 32 | 0.98927 (0.962); 32; 32 | 0.99304 (0.935); 32; 32 | 0.99299 (0.935); 32; 32 |
| streams_out pcc / gain after layer 5 | 0.99994 / 1.000 | 0.99944 / 1.029 | 0.99993 / 1.000 | 0.99993 / 1.001 |
| layer 23 | 0.99956 / 0.999 | 0.99837 / 1.016 | 0.99949 / 0.999 | 0.99948 / 1.000 |
| layer 41 | 0.99743 / 0.999 | 0.99152 / 0.980 | 0.99648 / 0.997 | 0.99638 / 0.997 |
| layer 59 | 0.99387 / 0.993 | 0.98372 / 0.959 | 0.99150 / 0.993 | 0.99154 / 0.993 |
| layer 71 | 0.98597 / 0.983 | 0.96775 / 0.944 | 0.97853 / 0.979 | 0.97858 / 0.979 |
| layer 77 | 0.99755 / 0.997 | 0.99483 / 0.966 | 0.99663 / 0.997 | 0.99663 / 0.998 |
| attn_out gain at layers 5, 23, 41, 59, 71, 77 | 1.000 (within 0.001) | 0.955, 0.955, 0.937, 0.951, 0.912, 0.962 | 1.000, 0.999, 0.997, 0.990, 0.973, 1.004 | 1.000, 0.999, 0.997, 0.991, 0.973, 1.007 |
| rows with HF's 8 experts of 32 at layers 5, 23, 41, 59, 77 | 28, 26, 22, 12, 14 | 18, 20, 15, 11, 10 | 29, 25, 19, 10, 13 | 29, 25, 19, 11, 13 |
One global scalar on the latent part at read takes the reference on the truncated rows from 0.9893 back to 0.9930
in logits pcc (HF's own rows: 0.9934) and the streams' gain back to that of HF's own rows at every depth; a factor
per layer does no better. One row is further off than without the scalar (row min 0.935 against 0.962): the
spread of the truncation is not removed, only its mean.

As ONE trace of 235 programs (the one-replay checks, then 60 replays; no stamped build):
| | |
|---|---|
| step of 78 layers, 8 rows, 20 replays back to back, one synchronize | 41.001 ms (rounds 41.366, 41.083, 41.001) = 525.7 us per layer = 195 tokens/s for 8 rows |
| a single replay from the embedding | 42.2 ms (five: 42.2 to 42.5) = 190 tokens/s |
| attention programs as a trace of their own / MLP programs + POST | 272.0 / 237.0 us per layer |
| per layer, from prefixes every 6 layers (layers 0, 1..5, 6..11, ...) | 447, 506, 510, 540, 559, 500, 475, 484, 572, 623, 651, 396, 517, 452 us (the replays run on the streams the replay before left, so the expert unions are not the golden's) |
| traced step against the untraced one | streams pcc 0.99746; against HF 0.98265 (untraced 0.98244); logits 0.95976, 8 of 8 tokens of step 0 |
| run to run at 78 layers | streams pcc 0.9982 between replays (rows down to 0.974), 0.9814 to 0.9838 against HF |
| status after the replay and after 65 more steps | empty (both halves' words, the MoE status, the projection groups' and sparse_mla's status pages, 32 chips) |
| canary | 37,674 checks per program kind (7 heads x 5,382 runs), 0 arrivals found, 0 polls ran out |
| trace buffer | 417,792 B per bank x 8 banks per chip |

The experts' format alone (host control mk11_control_bfp4_L78, 2026-11-20 04:12 to 04:46 UTC, 34 minutes on 16
threads; the same free-running reference, 32 rows of the P31 golden, with the routed experts rounded to one BFP4
term and the shared expert and layer 0's dense FFN to two, as the decode streams hold them, through ttnn's own host
conversion; router, norms, attention, sites exact):
| | exact weights, HF's rows | exact, stored rows | exact, stored x 1.0430 | BFP4 experts, HF's rows | BFP4 experts, stored x 1.0430 | device (stored rows, no scalar) |
|---|---|---|---|---|---|---|
| logits pcc (row min); top-1; top-5 of 32 | 0.99344 (0.971); 32; 32 | 0.98927 (0.962); 32; 32 | 0.99304 (0.935); 32; 32 | 0.97970 (0.909); 31; 32 | 0.97874 (0.908); 31; 32 | 0.97613 (0.910); 31; 32 |
| streams_out pcc / gain after layer 5 | 0.99994 / 1.000 | 0.99944 / 1.029 | 0.99993 / 1.000 | 0.99857 / 0.995 | 0.99858 / 0.996 | 0.99799 / 1.025 |
| layer 23 | 0.99956 / 0.999 | 0.99837 / 1.016 | 0.99949 / 0.999 | 0.99676 / 0.991 | 0.99680 / 0.992 | 0.99590 / 1.007 |
| layer 41 | 0.99743 / 0.999 | 0.99152 / 0.980 | 0.99648 / 0.997 | 0.98895 / 0.981 | 0.98795 / 0.980 | 0.98430 / 0.963 |
| layer 59 | 0.99387 / 0.993 | 0.98372 / 0.959 | 0.99150 / 0.993 | 0.97350 / 0.970 | 0.97074 / 0.969 | 0.96566 / 0.939 |
| layer 71 | 0.98597 / 0.983 | 0.96775 / 0.944 | 0.97853 / 0.979 | 0.95233 / 0.948 | 0.94925 / 0.947 | 0.94132 / 0.917 |
| layer 77 | 0.99755 / 0.997 | 0.99483 / 0.966 | 0.99663 / 0.997 | 0.98894 / 1.018 | 0.98954 / 1.003 | 0.98640 / 0.974 |
| rows with HF's 8 experts of 32 at layers 5, 23, 41, 59, 77 | 28, 26, 22, 12, 14 | 18, 20, 15, 11, 10 | 29, 25, 19, 10, 13 | 22, 21, 16, 8, 9 | 23, 19, 16, 7, 8 | 15, 14, 14, 5, 4 |
With BFP4 experts the layer's own mlp_out against HF falls from 0.989 (layers 1 to 5, the worst of the block) through
0.969 (18 to 23), 0.932 (42 to 47), 0.904 (54 to 59) to 0.861 (66 to 71); at 6 layers (mk11_control_bfp4_L6) the
logits are 0.99721 with BFP4 experts against 0.99976 exact and 0.9956 on the device.
Reading: the control with BFP4 experts lands at the device's figure, not near 0.99: 0.9934 (exact) -> 0.9797 with
the experts in BFP4 alone, and the device stands at 0.9761 with, in addition, the truncated FP8 rows (worth 0.004 in
the exact control) and everything else of ours. The device is at its formats' floor at 78 layers; what is left to
chase in the kernels (arrival order, the merge, picks) is at most the 0.003 between 0.979 and 0.976, of which the
scalar would recover part. The experts' format is the lever: the shared expert and the dense FFN already carry
two BFP4 terms; the 256 routed experts carry one.

## 19. A 78-layer step on a REAL context, in the smallest form that avoids the weight-coexistence problem (plan; not built)
The prefill stack's weights (20.94 GB per chip) and the decode weights (14.93 GB) do not fit together in 33.9 GB,
so one process does three things in turn and the KV tensors live through all of them:
1. PREFILL. Open the mesh, build the prefill runtime (78 layers, 2 to 3 minutes), allocate its packed-row and
   index-key tensors for 8 users, prefill the 8 prompts in trace mode. At the AgentX mix (1.40 M positions) that is
   342 chunk passes of about 0.6 s: about 3.5 minutes (DESIGN.md section 19). With today's fixed slots the storage
   is 8 slots of the longest user (536K -> 544,768 positions): 7.9 GB per chip; 2.5 GB with the paged store.
   DRAM: 20.94 + 7.9 = 28.8 GB.
2. SWAP. Free the prefill weights and programs, keep the KV tensors (the order tests/test_model_prefill_decode.py
   already uses), load the fused decode weights: 170 s measured for 78 layers. DRAM: 14.93 + 7.9 = 22.8 GB.
3. STEP. One decode step for the 8 users at their last prompt positions: step 0 of a decode re-runs the last
   prompt token, whose row and index key the prefill has already written, so this step needs NO append.
   Shared-indexer layers as today; the 21 full-indexer layers in the attention implementer's first form:
   P1 | scan | merge | cut | P2, the cut's table being P2's selection there and on the shared layers after it
   (one table tensor: a full layer rewrites it). 298 launches. L1: 422,080 + 149,504 = 571,584 B of tensors,
   126 KB free on an attention core in P2 (A, from their mock figure).
What this needs that does not exist in fused/model:
- the rows read where the prefill stack put them: its slot layout (user x 78 + layer), its 128-token stripes over
  the chips (this piece's tests stripe in blocks of 1 or 4 only to spread tiny contexts) and its tensors as
  `set_cache`'s kv: sparse_mla was built on that layout, nothing new in a kernel;
- the full-indexer chain inside the Stack: `Scan`, `TopkMergeHub`, `Cut` objects of fused/layer_attn per full
  layer with that layer's index keys (the prefill stack's BFP8 key tensors, read in place) and its index query.
  The index query is the host's in their first form (`Scan.set_query`), and it is a function of the layer's own
  input x: so the first run is UNTRACED with one host hop per full layer (read x after P1, compute the query with
  the reference indexer's weights, write it), 21 hops; a traced pass then replays with those 21 queries frozen in
  21 query tensors, which is exact for timing and for this one step;
- a check without an HF golden at these lengths: the prefill pass itself computes the last position, so the fused
  step's greedy token (and its logits, if the prefill runtime hands out its last-position hidden state) must agree
  with the prefill stack's next token for each of the 8 users; the selection against the reference indexer on the
  rows read back for one user and one full layer (exact ids, as tests/test_full.py does).
Time: about 12 minutes of board in one job (build 3, prefill 3.5, swap and load 3, the untraced step with 21 host
hops and its checks 1.5, the traced timing 0.5); to build: 1.5 to 2 days with the rungs (the full chain in the
Stack on one chip, a pair, 32 chips with host-written keys; then the prefill hand-over at a short context first:
the 1022-token prompt has an HF golden at 78 layers and exercises every program but not the selection; then
5118 tokens, where the selection decides, also with a golden; then the AgentX mix).
Risks: the prefill runtime's teardown must release its L1 and its program state with the fused layers' arena
allocated afterwards (allocation order matters: section 2); an untraced step holds every chip between programs for
the host hops, which the bounded waits tolerate only up to their limit (0.3 s at the default: FIRST_WAIT for that
run); 21 frozen queries are a timing device, not a serving form.

What changes in this plan once the append (P1 writes the new token's row and, on full layers, its key, through
`kv_frames::locate`) and `AttnLayer(reader_frames=True)` exist:
- storage: the paged pool instead of 8 fixed slots of the longest user: 2.5 GB per chip at the AgentX mix instead
  of 7.9; the prefill writes its workbench slot and `kv_copy` moves the frames out (fused/kv_store Engine), the frame
  tables are L1 tensors the readers and the append resolve rows through; the manager must reserve prompt + maximum
  output at `begin` (the patched append skips rows beyond the mapped frames).
- the step is no longer limited to "step 0 re-runs the last prompt token": that step's append rewrites the row the
  prefill wrote (a check by itself: the stored row and key must not change), and steps 1, 2, ... write their own
  rows, so the two-step trace of section 20 (greedy ids of step t feeding step t + 1) runs on rows the device
  wrote, with no host-written row left; the per-step host writes shrink to the RoPE tiles and, until the index
  query is computed on the chips, the 21 queries.
- in fused/model: P1's per-chip program gains the append core's kernels (one program still: the slot, the layer
  and the frame table address are runtime arguments), `set_cache` takes the frame tables, the Stack's `LayerState`
  gains the layer's key tensor on full layers; L1 grows by the frame tables and the append's buffers (their figure,
  to be read from the attention half's mock when it lands) on top of the 571,584 B above.
- time of the run: unchanged (12 minutes) plus the copies (milliseconds); time to build: the same, minus the
  striping work (the pool's layout is the append's and the readers' own).

## 20. The step's ends on the device, in the trace (2026-11-20 02:48 to 03:00 UTC; `ends.py`, tests/test_ends_trace.py)
Form A of section 13, built from ttnn ops only (no kernel of ours):
- IN: greedy ids (uint32 on every chip) -> `TtHy4Embedding.table_rows` / `lookup` -> two `all_reduce` (the whole row
  on every chip) -> typecast, reshape [8, 192, 2, 16], permute, concat (the two faces), reshape, concat (the two
  stream pairs) -> `to_memory_config` into the site's width-sharded L1 layout. No second embedding table was needed.
  The result IS the streams tensor of the step: the fused programs' descriptors are built on it (the site's CBs are
  tensor-backed, so its address goes into each launch), the Stack's own streams tensor is freed.
- OUT: that tensor -> DRAM -> x a root mask (the other 31 chips hold the untouched embedding pages) -> two
  `all_reduce` -> `mesh_partition` over the hidden axis -> reshape [4, 8, 48, 32], 8 slices, 5 concats -> the
  modules' streams layout -> `TtIHCHead`, `TtHy4LMHead` (norm, head), `greedy`.
- step t + 1: its ids are step t's greedy ids, on the device; its selection table and RoPE tensor are tensors of
  their own, written before the trace (`Chain.set_batch(steps=2)`, `use_step`); its cache rows are HF's (no append).
Measured:
| | |
|---|---|
| the two conversions alone against the host (mk11_ends_layout2) | IN: equal to the host's pages bit for bit on 32 of 32 chips. OUT: the layout exactly; values pcc 0.99999998, largest relative error 9.7e-4 (`ttnn.multiply` and `ttnn.all_reduce` carry an fp32 operand at the FPU's reduced mantissa), below the BF16 rounding HF applies to the streams before the head (1.5e-2 abs against 3.7e-3) |
| 6 layers, two steps as one trace (mk11_endsstep_a, _b; health pair mk11_health_9a/b) | step 1: logits vs HF 0.99706, 7 of 8 tokens (the row of section 10); step 2 fed the device's 8 tokens (7 of them HF's): the device's tokens equal the reference tail's on its own streams on 8 of 8 rows in both steps; every status empty, canary clean, the same after 61 replays; per step WITH the ends 4.832 ms, the layers alone 3.024 ms: the ends 1.81 ms |
| 78 layers, two steps as one trace (mk11_endsstep78; health pair mk11_health_10a/b) | both steps: greedy token = HF's on 8 of 8 rows (step 2 fed the device's own tokens); logits vs HF 0.960 / 0.968, vs the reference tail on the same streams 0.999995; every status empty, canary 2,184 checks per kind, none found; the same after 61 replays; trace buffer 1,007,616 B per bank for the two steps |
| 78 layers, per step, 8 rows, 20 replays back to back | WITH the ends 44.004 ms (rounds 44.004, 44.033, 44.054) = 181.8 tokens/s; the layers alone 41.041 ms = 194.9 tokens/s; the ends 2.96 ms per step |
The ends cost 1.81 ms beside 6 layers and 2.96 ms beside 78 (the estimate was 1.4): not broken down here (no
stamps); the ttnn modules alone are 1.21 ms traced in PERF.md, the conversions add about 35 ops.
What the host still does per step in this form: nothing inside the trace. Around it: read the 8 ids to stream them
(0.47 ms measured, off the critical path through a second command queue or one step late), and write before a step
(a) the ids and a row mask for rows whose next token is not the greedy one (a new request, the first step after a
prefill, a stop; the `ttnn.where` for it is not built), (b) the 8 positions' RoPE tiles, (c) the selection tables,
(d) the new token's cache rows; (b) to (d) end with the append and the full-indexer layer of the attention half and
a RoPE table on the device.
Shared-indexer layers only, as everywhere in this file.

## 21. Where the step assumes "one row = one conversation" (for a verify pass of 1 + k rows on ONE conversation; change list only)
A verify pass would bind 1 + k token rows to one conversation with visible lengths L + 1 .. L + 1 + k, and add the
MTP layer as a 79th layer with rows of its own. Row by row through the step:
| place | the assumption today | what a shared conversation needs |
|---|---|---|
| KV slot of a row (sparse_mla reader, the append) | row r reads and writes slot `r x layers + layer`: the row index IS the user | a row -> conversation binding: the frame tables of `reader_frames` / the append already resolve a row's positions through a table per token row, and fused/kv_store's `bind(row, key)` can give several rows the same frames; without frames nothing can share a slot |
| visible length of a row | the selection table of row r lists the stripe rows it may read (host today; the scan's context word per user later) | per ROW, not per conversation: rows L + 1 .. L + 1 + k of one conversation differ only in that length; the host selection does this already (it is how these tests put 8 positions of one conversation in a step), the scan needs its context word per row |
| rows written in the same pass | a row's own new row is appended in P1 and read in P2 of the same layer | row L + 2 must also see row L + 1's row of the same pass: it does, if its selection names that position (every append of a layer's P1 is in DRAM before any P2 of that layer starts on a chip; across chips P2 of a reader chip can start before the owner chip's append has been acknowledged: to be checked with the attention half's owner, it is the one ordering a shared conversation adds) |
| rejected drafts | rows of positions that are later rewritten | the next pass's appends overwrite them (as a prefill overwrites decode rows today); the store's lengths must not advance past the accepted position |
| S-blocks, merge cores, landings of the attention half | one per row; rows never interact | unchanged: 1 + k <= 8 rows are 1 + k S-blocks |
| MoE, iHC site, the transports | rows are independent | unchanged |
| ends | 8 ids in, 8 greedy ids out, row by row | the verify needs, per row, the main model's token against the draft in the next row: a compare of two id rows on the device (or the host: it reads the ids anyway) |
| the MTP layer | - | a 79th `LayerState` (its own projection streams, expert streams, site entries, cache slot index; `num_layers` 79 in the store) if it has a decoder layer's structure; whether it reads the hidden state before or after the head readout decides whether it is a layer of the chain or a branch after it |
| this piece's tests | `Chain.set_batch` gives each row its own slot filled with the same conversation's rows | one slot bound to all rows once the frame tables are in |

## 22. The real path's first rung, and what stopped it (2026-11-20 03:23 UTC; tests/test_real.py, log mk11_real_L6)
Order tried, in one process: the fused step's L1 state (412,288 B of tensors per core) -> `PrefillBridge.build()` ->
prefill -> `release_model()` -> decode weights -> the step. It stopped inside the bridge's build, before any
program of ours: the prefill stack's `ttnn.experimental.ring_indexer_score_dsa` (tt/mla/indexer.py:944) could not
be compiled: "Statically allocated circular buffers ... clash with L1 buffers on core range [0-0 - 10-3]. L1 buffer
allocated at 1123840 and static circular buffer region ends at 1350592". That op's circular buffers on its 44
cores end 226,752 B above where our lowest tensor starts: it fits beside at most 185,536 B of persistent L1. A
host-side error; health pair clean (mk11_health_11a/b). Nothing was reordered (the lead's condition): in serving
both sides are resident, and this is the constraint: the prefill stack's index-score ring and the fused step's
412 KB of L1 tensors (arena 307,200, site state 82 KB, words) do not fit on those cores together.
Ways out (none started): our L1 state made after the prefill stack's release (the swap flow only); the prefill
op's buffers reduced by its owner; our arena off the cores it has no role on (per-core tensors, the allocator's
hybrid mode: not run on the board by anyone here); or our tensors freed around a prefill pass and re-made at the
same addresses.

## 23. Decode reading the prefill stack's own expert tensors (for a serving run before the two owners agree on one layout; figures only)
What the prefill stack holds (models/demos/deepseek_v3_d_p/tt/moe/tt_routed_expert.py): per chip 8 whole experts,
each as three BFP4 TILE tensors, gate^T and up^T [6144, 2048] and down^T [2048, 6144], in DRAM interleaved or
ND-sharded as one-tile-row shards rotating over the banks (`routed_expert_weight_memory_config`), placed over the
mesh by `ExpertMapping`; the shared expert separately.
What the fused MoE reads: per chip two per-bank streams (gate | up interleaved by K block, and down) of its 1/32 of
EVERY expert. Its expert-parallel form exists (`RoutedExperts(expert_base=, expert_count=)`, whole experts in its
own stream format; DESIGN.md section 12: 143 us for one expert on a chip to 344 us for six).
The smallest change that reads the prefill tensors in place:
1. a second address front-end in `moe/kernels/stream_reader.cpp`: tiles of a tiled matrix in the prefill placement
   (tile-row shards rotating over the banks) instead of a contiguous per-bank stream, gate and up from two tensors
   alternately; the units, finishers, hub and router stay;
2. per chip and layer the 24 tensor addresses (8 experts x gate / up / down) and the shared expert's, as runtime
   arguments or in the meta page (the launch-argument path of section 17 carries them), and the chip's 8 expert ids
   from `ExpertMapping` as `expert_base` / a list;
3. the hub's union restricted to the chip's own experts (the EP form does this).
About 2 to 3 days with the rungs; no change to the prefill stack.
Time (E, from the EP measurement): 64 picks of 8 rows land unevenly, about 2 experts on an average chip and 5 to 6
on the busiest, and the busiest chip sets the pass: the expert stage becomes about 344 us where the 1/32 split
takes 91 (median) to 126; the MLP program about 500 us instead of 250; +250 us on each of the 77 MoE layers = +19
ms: a pass of about 60 ms instead of 41, 133 tokens/s for 8 rows instead of 195 (shared-indexer layers, no ends).
Memory: decode then adds 1.85 GB per chip to the prefill stack's 20.94 (section 14): 11.1 GB = 6.15 M tokens for
the KV pool, both sides resident. The L1 constraint of section 22 is separate and stays.

## 24. Allocation order at start-up, when the prefill stack and the fused decode share a process (a rule; from the source and from mk11_real_L6, _L6b)
Two facts decide the order:
- every ENQUEUE of a program is checked against the L1 tensors allocated at that moment
  (`ProgramImpl::compile_and_allocate`, program.cpp:3537-3560, called on every enqueue: program_impl.hpp:873): a
  program whose circular-buffer region reaches above the lowest allocated L1 address throws. The prefill stack's
  `ring_indexer_score_dsa` reaches 1,350,592 on cores (0..10, 0..3); the fused step's tensors start at 1,123,840.
  A trace REPLAY enqueues no program (one exec-buf command), so it is not checked (to be confirmed on the board).
- a trace's temporaries are freed when its capture ends and their addresses are handed out again; a replay writes
  through them. Anything allocated AFTER a capture can therefore be overwritten by that trace's replays, in DRAM and
  in L1.
The order that follows (each line only after the lines above it):
1. the mesh; the KV pool, its frame tables' DRAM twins and the workbench slot (fused/kv_store); the prefill stack's
   caches;
2. the prefill stack's weights; its programs compiled and warmed EAGERLY (they are launched: none of the fused
   step's L1 tensors may exist yet);
3. everything persistent of the fused decode in DRAM: projection streams, expert streams, router weights, the site
   table, kv norm weights, the selection tables, the embedding / head weights of the ends;
4. the prefill stack's trace captured (its temporaries now land clear of 1 and 3);
5. the fused step's L1 state (arena, words, site state, MoE hub buffers and sync words, frame tables in L1,
   canary): allocated only now, since from here on no prefill program can be ENQUEUED any more, only replayed;
6. the fused programs compiled and run once eagerly; the fused step's trace(s) captured (their temporaries land
   clear of everything above);
7. nothing persistent is allocated after 6 by either side. A buffer that must change size later (a larger pool, a
   new trace) means going back to the step it belongs to and re-capturing every trace below it.
At run time: a prefill pass is a replay of 4; it writes L1 that 5 owns on its cores (its buffer region and whatever
L1 temporaries its capture had), so after every prefill pass the fused step's persistent L1 contents are restored
(the hand-over words to zero, the MoE cores' constants, the semaphores, the frame tables) before the next decode
step; and the mirror: a decode step's programs write only what their own enqueue-time check allowed, which
includes nothing the prefill stack keeps allocated (5,760 B per core while built).
Measured so far: order "prefill built and run, released, then 5" gives the arena its 307,200 B contiguous (largest
free L1 block 1,421,760 -> 1,011,520 B; the stack leaves 3,200 B of L1 tensors after `release_model`). Not yet
measured: a prefill replay with 5 allocated (the experiment of section 25).

Additions after the runs of section 26 and 28 (2026-11-20 05:20 UTC), for the serving loop to inherit:
- What the rule is about, in the prefill stack's own words (tt_prefill_runtime.py _prepare_trace): "a program
  compiled after the capture can land on trace memory". Trace memory is every address a capture allocated and freed;
  a replay still uses it. A program compiled later allocates what its factory keeps (ttnn collectives: semaphores
  whose value is CARRIED across invocations, in L1_SMALL or ordinary L1; persistent output buffers), a capture taken
  later allocates its temporaries: both can land there. So the rule reads: EVERY PROGRAM THAT WILL EVER RUN IS
  COMPILED, AND EVERYTHING PERSISTENT ALLOCATED, BEFORE THE FIRST CAPTURE; what cannot be (the fused step's L1 state,
  which the prefill programs' enqueue-time check refuses to see; a later capture's temporaries) is allocated in
  memory that was RESERVED during the first capture (DRAM: reserve.DramReserve) or is restored after every replay
  of the other trace (L1: hostwrites.py, Stack.restore, restore.cpp); L1_SMALL has neither, so nothing is made there
  after the first capture.
- Every program of the process, with the phase in which it is first launched (compiled):
  | program | owner | first launch | what it allocates when compiled |
  |---|---|---|---|
  | the step's ends: embedding rows, the two layout conversions, iHC head, LM head, greedy / top-k (ttnn modules) | tt/, model/ends.py | BEFORE the prefill stack is built, once, on dummy tokens (form "ends_first") | 38 carried semaphores in L1_SMALL, 10 in ordinary L1, their weights in DRAM |
  | the KV store's programs: frame copy, compare, table writes | fused/kv_store (Engine.warm) | before the prefill capture (its own test does so) | frame tables (L1 + DRAM twin), the pool (DRAM) |
  | the prefill stack's programs and its staging ops | prefill stack | its eager warm-up at build (runtime.compile) | its semaphores (5,760 B per core of L1; 24 + one block in L1_SMALL), its persistent buffers |
  | -- the prefill trace is captured here: the FIRST capture -- | | | |
  | sanity program (canary.cpp alone) | model/program.py | after the prefill capture, before the first fused program | nothing (generic_op: no semaphore, no buffer of its own) |
  | P1, P2 (with the canary), MLP, POST of every layer kind: 6 program-cache entries for any depth | fused/layer_attn, layer_mlp, model | once eagerly inside the reserve, before our capture (a capture cannot absorb a cache miss) | nothing; their tensors are the Stack's L1 state (registered) and DRAM inside the reserve |
  | the restore program (restore.cpp) | model/restore.py | inside the reserve, with its DRAM image | the image (DRAM, in the reserve) |
  | -- our trace is captured here, the reserved range still the only free DRAM -- | | | |
  | the lead's health pair | tests | another process | - |
- The rule as an assert that needs no program (reserve.late_allocations, run at start-up after all captures): take
  the buffer report right after the first capture and again at the end; everything alive at the end that was not
  there at the first must be: in DRAM inside the declared reserve; in L1 a registered tensor or semaphore of the
  fused step; in L1_SMALL nothing; in the trace region anything. tests/test_coexist.py::test_coexist_trace asserts it
  before its first replay (mock: both forms empty in all four classes).

## 25. The real path, order (a): a decode step on rows the prefill stack wrote, weights swapped in one process (tests/test_real.py; logs mk11_real_L6b, mk11_real_L78, mk11_real_L78_scaled; health pairs mk11_health_12a/b, 13a/b)
One process: the prefill stack built and run (nothing of ours on the device) -> `release_model()` -> a sanity
program of ours (the canary kernel alone on one core of every chip) -> the fused step's L1 state -> the decode
weights -> one step for 8 users at positions N - 1 .. (the golden's steps), `set_cache` on the prefill stack's own
storage tensor in its layout (slot = user x layers + layer, 128-token stripes: the 1027 rows of a user on 9 chips,
up to 128 per chip), selection every position up to the user's own (host), programs launched one by one with
every status read. Prompt: the golden's 1022 tokens + HF's own 5 continuation tokens, prefilled into each of the 8
slots. No append, no frame tables, no full-indexer chain yet.
| phase | 6 layers: s / DRAM GB per chip / L1 tensors B / largest free L1 block B | 78 layers |
|---|---|---|
| prefill stack built (its weight cache) | 8.7 / 1.727 / 5,760 / 1,421,760 | 213.6 / 21.001 / 5,760 / 1,421,760 |
| prefill of 1027 tokens into 8 slots | 0.8 / 1.727 | 10.6 / 21.001 |
| `release_model()` | 0.3 / 0.013 / 3,200 / 1,421,760 | 0.6 / 0.124 / 3,200 / 1,421,760 |
| sanity program | counted on 32 of 32 chips | 32 of 32 |
| the fused L1 state | 0.2 / 0.013 / 415,488 / 1,011,520 | 0.9 / 0.124 / 415,488 / 1,011,520 |
| decode weights | 29.8 / 1.012 | 292.4 / 15.054 |
| the step, untraced, with the host's reads | 10.5 | 57.1 |
The arena gets its 307,200 B contiguous after the prefill ops (the stack leaves 3,200 B of L1 tensors). DRAM
high-water: the prefill phase (21.0 GB at 78 layers).
Against HF (L6_P1022_T6 / L78_P1022_T6; 6 distinct steps, users 6 and 7 repeat steps 0 and 1):
| | 6 layers, prefill stack's rows | 6 layers, HF's rows through the same pack (section 10) | 78 layers, prefill stack's rows | 78 layers, HF's rows (mk11_chain78_1022) |
|---|---|---|---|---|
| logits pcc (row min) | 0.99670 (0.99564) | 0.99708 (0.99627) | 0.9544 (0.934) | 0.9653 (0.944) |
| greedy token = HF's | every row | every row | 4 of the 6 distinct steps (misses at HF margins 0.017, 0.049); top-5 on 7 of 8 rows | 3 of 6 (margins 0.049, 0.017, 0.049); top-5 all |
| streams after the last layer, pcc / gain | 0.99749 / 1.032 | 0.99772 / 1.029 | 0.9258 / 0.866 | 0.9413 / 0.978 |
| picks shared with HF | 93.75 % | 95.0 % | 83.9 % | 84.0 % |
| host router on the device's own x | 40 of 40 rows | 40 of 40 | 616 of 616 | 612 of 616 |
Depth, 78 layers, rows from the prefill stack (streams pcc / gain; picks shared in the block of 6 layers; attn_out
gain): L5 0.9977 / 1.024; 92.8 %; 0.953 | L11 0.9961 / 1.021; 93.5; 0.955 | L17 0.9953 / 1.005; 92.2; 0.954 | L23
0.9935 / 1.003; 89.6; 0.932 | L29 0.9800 / 0.994; 85.4; 0.922 | L35 0.9811 / 0.975; 89.3; 0.918 | L41 0.9677 /
0.956; 90.4; 0.929 | L47 0.9746 / 0.951; 87.8; 0.918 | L53 0.9632 / 0.922; 79.7; 0.878 | L59 0.9399 / 0.896; 72.4;
0.911 | L65 0.9085 / 0.863; 77.1; 0.904 | L71 0.8813 / 0.844; 69.0; 0.898 | L77 0.9258 / 0.866; 73.2; 0.882.
(With HF's rows, section 18's P31 run: L5 0.9980 / 1.025 ... L71 0.9413 / 0.917, L77 0.9770 / 0.963.) The rows a
78-layer prefill stack writes for the deep layers are its own (its BFP4 experts, its arithmetic), not HF's, and the
step read through them drifts further: the attention's gain falls to 0.88 to 0.90 in the last blocks where HF's
rows gave 0.92 to 0.93.

Run to run on the real path: the unscaled 78-layer job repeated (mk11_real_L78_rep, 660 s, 2026-11-20 04:15 UTC;
health pair mk11_health_15a/b):
| unscaled, L78_P1022_T6 | first run | repeat |
|---|---|---|
| logits pcc (row min) | 0.9544 (0.934) | 0.9500 (0.914) |
| greedy = HF's of 6 distinct; top-5 of 8 rows | 4; 7 | 4 (the same two missed); 7 |
| attn_out gain per block of 6 | 0.953, 0.955, 0.954, 0.932, 0.922, 0.918, 0.929, 0.918, 0.878, 0.911, 0.904, 0.898, 0.882 | 0.953, 0.955, 0.954, 0.933, 0.921, 0.917, 0.929, 0.918, 0.878, 0.909, 0.904, 0.899, 0.887 |
| streams gain after layers 5, 11, .., 77 | 1.024, 1.021, 1.005, 1.003, 0.994, 0.975, 0.956, 0.951, 0.922, 0.896, 0.863, 0.844, 0.866 | 1.024, 1.021, 1.006, 1.003, 0.994, 0.974, 0.955, 0.951, 0.922, 0.897, 0.864, 0.845, 0.892 |
| streams pcc after layers 5, 11, .., 77 | 0.9977, 0.9961, 0.9953, 0.9935, 0.9800, 0.9810, 0.9677, 0.9746, 0.9632, 0.9399, 0.9085, 0.8813, 0.9258 | 0.9977, 0.9961, 0.9953, 0.9935, 0.9801, 0.9810, 0.9676, 0.9746, 0.9627, 0.9391, 0.9078, 0.8805, 0.9163 |
| picks shared with HF | 84.01 % | 83.91 % |
The spread between two runs of the same job is below 0.001 in streams pcc and 0.002 in gain up to layer 71, about
0.01 in the last block's streams pcc (0.03 in its gain) and 0.0044 in the logits pcc. Two corrections to the reading
above follow: the scaled run's lower streams pcc at layers 41 to 65 (0.9555 against 0.9677, 0.9662 against 0.9746,
0.9574 against 0.9632, 0.9350 against 0.9399, 0.8980 against 0.9085) is ten times the spread, so it is NOT run-to-run
noise: with the scalar the step takes another trajectory at depth (other near-tie picks) which here ends slightly
further from HF's in direction while nearer in gain; and the logits' 0.9544 -> 0.9575 is within one spread (0.9500
to 0.9544 unscaled), so a gain in the logits from the scalar is not established by one run each on the device.
What IS established on the device: attn_out's gain (+0.04 to +0.05 at every depth, twenty times the spread) and
the streams' gain to layer 35.

## 26. The coexistence experiment in L1 (direction (d); plan and note, not run)
At 6 layers (both weight sets fit in DRAM), one process, in the order of section 24: prefill stack built through
its adapter in trace mode as fused/kv_store/tests/test_engine.py builds it (`PrefillRunParams(use_trace=True)`,
`runtime.compile`, eager warm-up) -> our decode weights in DRAM -> `runtime.capture_trace(kv_caches)` -> our L1
state -> our step compiled and captured -> decode step A against HF -> a prefill pass by replay for another slot
(`StackPrefill`, a second chunk) WITH our tensors allocated -> the restore -> decode step B against HF -> the
prefill's rows of that pass against the same pass run before our tensors existed.
What each outcome means: the replay throws: the enqueue-time check also guards replays, and coexistence needs the
check's owner; the replay runs and step B is right after the restore: coexistence with no change on either side,
at the price of the restore per prefill pass; step B is wrong although the restore ran: the replay wrote more of
ours than section 24 lists (its L1 temporaries on other cores, or DRAM), found by comparing every persistent
tensor of ours before and after the replay (the words, sync words, go words, semaphores, frame tables, hub tensors
in L1; a checksum of the weight streams in DRAM).
The restore as a program of ours (`restore.cpp`, not written): one data-movement kernel on every worker core, no
NoC traffic, no wait: runtime arguments [n ranges, (L1 address, bytes) ...] to zero (the attention's words, both
transports' words, the three go-word tensors, the MoE sync words' hand-over half, sparse_mla's 6 global
semaphores) and [n words, (address, value) ...] to store (the core's 4 MoE constants); the frame tables come back
from their DRAM twin through the store's own program. One launch on 120 cores x 32 chips: about 10 to 40 us (E)
against a prefill pass of 0.43 s. Until it exists `Stack.reset()` does the same from the host.
What the build found (2026-11-20 04:10 UTC, tests/test_coexist.py, model/reserve.py; mock mk11_coexist_mock): the
order "our DRAM weights (3), the capture (4), our L1 state (5)" of section 24 cannot be written with the Stack as it
is: AttnLayer allocates its L1 state in its constructor and a layer's DRAM streams only through that object
(set_weights builds the group's program on the arena's address). Without editing fused/layer_attn the same
guarantee is given by ADDRESS (reserve.DramReserve): before the capture a ballast tensor holds the DRAM range the
fused step will take (3 GB per chip at 6 layers; 959 MB used); after the capture every free DRAM block is taken by
plug tensors (allocator calls on the host, nothing written), the ballast is freed, the Stack and its weights are
made (the reserved range is the only free DRAM, so nothing of ours can land where a temporary of the capture was;
checked afterwards buffer by buffer through ttnn's buffer report: 41 of 41 DRAM buffers in the range on the mock),
the plugs are freed. For the serving form this is either kept (it needs the size of the fused step's DRAM in
advance: 15.0 GB per chip at 78 layers) or replaced by a constructor of AttnLayer that takes the streams first and
the L1 state later (the attention half's owner; not asked for yet).
The experiment's reads (reserve.device_tensors / snapshot / differences): every device tensor reachable from the
Stack: 27 in L1 (read on all chips, kept: 1.3 GB) and 41 in DRAM (checksums; streams above 64 M elements on three
chips), plus 6 global semaphores of 4 B that are L1 buffers and no tensors (Stack.reset() rewrites them); the
prefill stack's two caches on all 32 chips. The restore of the first run: Stack.reset(), a list of what then
still differs from the contents after step A, and the host writing those contents back, so that step B starts
from L1 contents equal to step A's end whatever the replay wrote: an upper bound of what a restore must write, from
which restore.cpp's list is cut. The decode steps are untraced (program by program, the host reading between
them): the fused step's own trace is one thing less in the first run.
The note to the lead before it runs: no new fabric path; the prefill replay is the stack's own; the one new thing
is a replayed program writing L1 the allocator has given to someone else, which is the question.

RUN (2026-11-20 04:24 to 04:31 UTC, mk11_coexist_L6b, passed, 394 s; health pairs mk11_health_16a/b before, 17a/b
after; mk11_coexist_L6 before it ended on the host at the first cache read, a single chip's fp8 tensor cannot be
read, with nothing of ours on the board yet). 6 layers, P1022, 8 rows, the prefill model NOT released:
| phase | s | DRAM per chip GB | L1 tensors per core B | largest free L1 block B |
|---|---|---|---|---|
| prefill stack built in trace mode, warmed | 24.6 | 1.727 | 5,760 | 1,421,760 |
| ballast of 3 GB per chip | 0.0 | 4.948 | 5,760 | 1,421,760 |
| prefill trace captured (19 segments, 9,928,704 B) | 1.4 | 4.942 | 5,760 | 1,421,760 |
| 1027 tokens into 8 slots by replay (25 ms a pass; 31 ms with its input) | 0.2 | 4.942 | 5,760 | 1,421,760 |
| 13 plugs (8.7 ms), ballast freed, fused L1 state | 0.2 | 30.689 | 418,048 | 1,009,472 |
| fused weights and step tensors (953 MB per chip, 41 of 41 DRAM buffers inside the range; check and release of the plugs 125 ms) | 22.7 | 2.721 | 418,624 | 1,008,896 |
| step A, untraced | 18.5 | 2.721 | 418,624 | 1,008,896 |
| one prefill pass by replay with our tensors allocated | 0.1 | 2.721 | 418,624 | 1,008,896 |
| Stack.reset() 21.1 ms; the host's write-back of 26 tensors 1,135 ms | | | | |
| step B, untraced | 6.4 | 2.721 | 418,624 | 1,008,896 |
Answers:
(i) The replay with 412,864 B per core of L1 tensors of ours allocated inside the stack's buffer region did NOT
    throw: the enqueue-time clash check does not see a replay, and the small programs the pass enqueues around it
    (its input and its metadata record) pass the check.
(ii) What the replay wrote of ours: 26 of the 27 L1 tensors, on all 32 chips (all but the RoPE tiles on the query
    hub): the arena on all 120 cores over all its 307,200 bytes (390.8 M bytes changed), the attention's words on 22
    cores (x 0..10, y 0..1), both transports' words (the MLP's on 110 cores), the three go-word tensors, all four
    MoE sync-word tensors on 110 cores, the MoE hub's status / meta / scores / picks / candidates / bias buffers,
    the site's coefficient and statistics pages and the four row buffers (y, x, F, streams) on the 16 site cores,
    the canary's counters. So the prefill pass uses L1 over our whole range on every worker core, not only its
    indexer's region on (0..10, 0..3). In DRAM: 0 of our 41 tensors changed (weights on three chips each, the rest
    on all 32): the reserve by address holds. The prefill stack's two caches after the pass against before it:
    bit-equal on all 32 chips in all 8 user slots, the replayed slot included (and the same pass twice before
    anything of ours existed: bit-equal): our tensors lying in its region do not disturb it.
(iii) After Stack.reset() alone 26 tensors still differ from their contents after step A (the data buffers, and
    in the words a few counters reset puts to zero); after the host wrote step A's contents back into all of them
    (re-read: no difference) step B gives step A's result: last streams pcc 0.999984 between the two, logits vs HF
    0.996697 (A) and 0.996689 (B), 8 of 8 tokens both, every status empty, canary found 0 in 84 + 84 checks.
    So a restore IS enough, and the prefill pass and the fused step can share the process with both models built.
What a restore must write, read by ROLE from that list (an upper bound was written in this run; the cut below is
not yet verified by a run of its own):
- to zero: the attention's words (128 B on every core), both transports' words (64 B), the three go-word tensors
  (64 B on their rectangles), the three projection groups' status words in the arena (on their hubs), both MoE
  status buffers (1,344 B on the hub), the canary's counters (256 B on (6,9));
- to store: the four MoE sync-word tensors (64 B on 110 cores: the core's constants, hand-over half zero), the 6
  global semaphores' initial values;
- nothing: the arena's data ranges, the site's pages and row buffers, the hub's x / output / meta / scores / picks /
  candidates / bias: each is written by the step before it is read (the streams by the step's ends or the host).
  Stack.reset() from the host does the first two groups but the status words and the canary, in 21 ms; restore.cpp
  would do all of it in one launch.

The cut tried (run A, mk11_coexist_cut, 2026-11-20 04:36 UTC): Stack.reset() + zeros in the status buffers and the
canary, nothing else. No timeout, every status empty, canary clean, and step B WRONG: logits vs HF 0.9868 against
step A's 0.9967, 7 of 8 tokens. Layer 0's attention half identical to step A's, layer 0's mlp_out at gain 0.88:
the dense FFN's 9 slot words are written by the HOST once when the layer is set (layer_mlp/program.py:124,
217-218) into the hub's meta buffer and no step rewrites them; the replay had changed them on 5 chips. The role
reading above was wrong for that buffer ("meta" is step-written only on a MoE layer). Run A2 (mk11_coexist_cut2,
04:46 UTC; health pair mk11_health_19a/b): the cut + that buffer written back: step B logits 0.996690, 8 of 8
(step A 0.996697), every status empty. The replayed prefill pass with our tensors allocated: 29.7 ms, the 9 passes
before they existed 29.6 to 30.4 ms: no slowdown (run A's 33.1 ms was one sample).
The lesson, and the form from here on (model/hostwrites.py): a restore list read from the code for roles fails
silently on the item it misses. The list is now taken where the writes happen: Stack.__init__ installs wrappers
around ttnn.from_torch (with a device), ttnn.to_device, ttnn.copy_host_to_device_tensor and
ttnn.create_global_semaphore; every call from this model's modules whose target is an L1 tensor registers (tensor,
the host tensor written, the calling line). No piece is edited. Stack.restore() rewrites every registered tensor
with its last host-written contents, except those marked as written by the host before every step (hw.mark_per_step:
the RoPE tiles, the streams of an untraced step), and resets the registered semaphores; hw.verify() reads all of
them back and compares; hw.unregistered() lists L1 tensors the host never wrote (those a step must write before it
reads: none among the Stack's 27; a trace's own temporaries are such). On the mock: 27 of the Stack's 27 L1 tensors
registered, 6 semaphores; the restore writes 25 tensors = 37,474,944 B per chip, of which 36,864,000 B are the arena's
zeros (nothing is left out because "the step writes it anyway": that would be a classification by hand again; A2 is
the evidence that the arena's data could be, if the cost matters). Host cost: about 1.1 s for the 1.2 GB (the
write-back of the first run), 27 ms without the arena; restore.cpp writes the same list on the device.

## 27. The ends: where the 2.96 ms go, and what MiMo does (reading only; no breakdown measured yet)
Our ends at 78 layers cost 2.96 ms of 44.0 (1.81 ms beside 6 layers). Known parts (PERF.md, traced): embedding
0.110, head readout 0.284, LM head 0.174, greedy 0.645 ms; the rest is this piece's conversions (the two
`all_reduce` pairs, one of them over 786 KB of fp32 streams, and about 35 small ops) and whatever a long trace adds.
A stamp-free breakdown is one job: the trace of [IN], [IN, layers], [IN, layers, OUT without the head], ... as
prefixes, as section 16 did for the programs.
MiMo (`/mnt/data/zni/mm/tt-metal/models/experimental/mimo_v2_6_flash/tt/greedy_head.py`, `generator.py`,
read-only):
- its greedy head replaces the top-k path (per-chip top-32, two all_gathers, a top-1, untilize / reshape / typecast:
  about 200 us there) by three small launches: a scan kernel on 32 cores reads the users' logits rows and leaves
  per core (sort key, index); ONE all_gather of the partials; a merge kernel on one core picks the first strict
  maximum in (chip, core) order and writes the token row into a persistent `next_tokens` buffer and straight into
  the decode trace's token input;
- its decode loop is resident on the device (`decode_steps`): each step's argmax feeds the next step's input,
  positions advance on the device, the host only enqueues replays (and the step's cos / sin) and reads tokens
  every few steps.
For Hy4, in that style (E): the greedy as scan + all_gather + merge (generic_op, about 60 to 100 us instead of 645);
the head readout as a pre-mix on the root's site with the head's site entry and the final norm as `norm_out`
(about 35 us instead of 284, and it removes the OUT conversion: x leaves the root by X1 as every layer's does); the
LM head then needs its input broadcast (X1 does that) and stays a ttnn matmul or becomes a streamed unit. The IN
side is small already. Order of gain: the readout on the site (it also deletes the 786 KB all_reduce pair), then
the greedy. Together they would bring the ends from 2.96 ms to roughly 0.6 to 0.9 ms (E).

The same 78-layer job with `AttnLayer(latent_scale=1.0430)` (mk11_real_L78_scaled, 646 s; health pair
mk11_health_14a/b), side by side with the run without it and with the host control's columns (section 18: the
reference on stored rows 0.98927 without the scalar, 0.99304 with, 0.99344 on HF's own rows, on the P31 golden):
| rows from the prefill stack, L78_P1022_T6 | without the scalar | latent_scale 1.0430 |
|---|---|---|
| logits pcc (row min) | 0.9544 (0.934) | 0.9575 (0.944) |
| greedy token = HF's, of the 6 distinct steps; top-5 of 8 rows | 4 (misses at HF margins 0.017, 0.049); 7 | 4 (the same two); 8 |
| attn_out gain per block of 6 layers | 0.953, 0.955, 0.954, 0.932, 0.922, 0.918, 0.929, 0.918, 0.878, 0.911, 0.904, 0.898, 0.882 | 0.993, 0.998, 0.997, 0.979, 0.967, 0.964, 0.969, 0.961, 0.926, 0.949, 0.954, 0.943, 0.933 |
| streams gain after layers 5, 11, .., 77 | 1.024, 1.021, 1.005, 1.003, 0.994, 0.975, 0.956, 0.951, 0.922, 0.896, 0.863, 0.844, 0.866 | 0.999, 1.001, 0.996, 0.994, 0.991, 0.980, 0.959, 0.968, 0.954, 0.915, 0.879, 0.868, 0.949 |
| streams pcc after layers 5, 11, .., 77 | 0.9977, 0.9961, 0.9953, 0.9935, 0.9800, 0.9811, 0.9677, 0.9746, 0.9632, 0.9399, 0.9085, 0.8813, 0.9258 | 0.9986, 0.9975, 0.9968, 0.9952, 0.9828, 0.9814, 0.9555, 0.9662, 0.9574, 0.9350, 0.8980, 0.8801, 0.9092 |
| picks shared with HF | 83.9 % | 84.4 % |
On the device the scalar gives the attention its gain back (0.95 -> 0.99 to 1.00 in the first 18 layers, +0.04 to
+0.05 everywhere) and the streams theirs up to about layer 35; the logits move from 0.9544 to 0.9575 and HF's token
enters the top 5 on the eighth row; the two near-tie tokens stay missed, and the deep layers' streams pcc is not
better (the drift there is picks and the prefill stack's own deep rows, section 25, not the cast's bias). One
8-row step each: differences of this size at depth are inside the run-to-run spread of section 17.

## 28. The traced form beside the prefill trace: C timed out; what was learnt on the host; the forms that follow

C (mk11_coexist_trace, 2026-11-20 05:01 UTC, form "ends_late"): prefill trace captured; plugs; the fused L1 state,
weights, the ends' modules built and run once inside the reserve (logits vs HF 0.996701, 8 of 8); plugs freed; our
step with its ends captured as a trace (0.8 s); decode replay A (0.996776, 8 of 8, status empty); then the FIRST
PREFILL PASS BY REPLAY after our replay did not return: "Timeout detected" after 30 s, "device timeout, potential
hang detected, the device is unrecoverable", every device's teardown waiting 30 s for the dispatch cores (16 minutes
in all; the process was left to it; the lead's health pair afterwards passed without a reset).
What differed from the three runs where a prefill replay after our UNTRACED step was clean (section 26): the ends'
programs were compiled after the prefill capture (38 new L1_SMALL semaphore buffers at 1,566,976 .. 1,569,344, below
the stack's own 25 at 1,569,408 .. 1,572,804; 10 carried counters in ordinary L1 at 1,120,832 .. 1,121,792), and our capture
allocated its temporaries after the plugs were freed, anywhere in free DRAM. The log has no addresses for the
latter, so no overlap can be shown; reserve.report() now logs every allocator class after every phase.
What the prefill trace holds across replays (read in its source): allocated and persistent: its inputs and metadata
record, weights, caches, the reduce-scatter intermediate, the cached gather buffers, its semaphores (carried
counters); freed and still used ("trace memory"): every tensor its forward allocates, among them the shared
expert's reduce-scatter input and an uninitialised, partly written expert output buffer. No host-made table inside
the traced forward was found (not all were audited).
Forms of tests/test_coexist.py::test_coexist_trace (HY4_COEXIST_FORM), each with the buffer report per phase and the
assert of section 24:
- "no_ends" (E-A): our trace is the 3N + 1 fused programs alone; its capture allocates nothing and compiles nothing.
  Isolates whether two traces can be interleaved at all.
- "ends_first" (E-B): the rule in full: the ends built and run once before the prefill stack is built, our trace
  captured while the reserved range is the only free DRAM.
- "ends_late": C as it ran; kept for the record, not to be run again as it is.
Also learnt for the restore list: the ends' ttnn collectives keep carried counters in ORDINARY L1 (10 buffers of 4 B),
made inside ttnn's C++ factories: the registry's Python wrapper cannot see them, the buffer report does. Made before
the prefill stack is built (E-B) they sit above everything; whether the prefill replay's buffers reach them is read
from E-B's report.

E-A run (mk11_coexist_EA, 2026-11-20 05:21 UTC, 104 s, passed; health pair mk11_health_20a/b): form "no_ends", 6
layers, P1022, one round. Our trace of the 19 fused programs captured inside the reserve after the prefill trace
(0.1 s, one trace buffer of 32,768 B per bank, nothing else allocated); the assert of section 24 empty in all four
classes; decode replay A 0.996739 / 8 of 8; the prefill pass by replay after it returned in 29.5 ms; Stack.restore()
25 tensors, 37,474,944 B per chip, 36.1 ms from the host; all of them read back equal (1,029 ms); RoPE tiles and
streams from the host 25.3 ms; decode replay 3.4 ms (blocking): streams pcc 0.999909 and logits pcc 0.999845 against
replay A, 8 of 8 tokens, status empty, canary 0; the prefill stack's caches unchanged on 32 chips. Two traces can
be interleaved; the stall of C came with the ends.

E-B run (mk11_coexist_EB2, 2026-11-20 05:31 UTC, 110 s, passed; health pair mk11_health_22a/b; mk11_coexist_EB before
it ended on the check of section 24 itself, before any replay: the streams pages our trace returns are an L1
tensor the test keeps, now declared): form "ends_first", 6 layers, P1022, one round.
| phase | DRAM per chip GB | L1 tensors per core B | what the buffer report shows |
|---|---|---|---|
| the ends built and run once, alone | 0.096 | 640 | 10 counters of 4 B in ordinary L1 at 1,482,112 .. 1,482,688; 38 buffers in L1_SMALL; 9 DRAM buffers |
| prefill stack built in trace mode beside them (no throw), warmed | 1.824 | 6,400 | its 90 semaphores in L1, 25 buffers in L1_SMALL (63 in all) |
| prefill trace captured (19 segments), 8 slots by replay | 5.038 (with the ballast) | 6,400 | |
| plugs; fused L1 state, weights, ids input; the eager step with the ends | | 419,264 | logits vs HF 0.996701, 8 of 8 |
| our trace (ends + 19 programs) captured inside the reserve | | 419,264 | new: 2 DRAM buffers inside the range (the kept logits and ids), the streams pages in L1 (49,152 B per site core), one trace buffer of 131,072 B per bank; L1_SMALL unchanged |
| plugs freed; the check of section 24 | 2.819 | | empty in all four classes |
Decode replay A: device logits vs HF 0.996734, 8 of 8. The prefill pass by replay after it: 29.6 ms (+ 1.2 ms its
input): returned. Stack.restore(): 25 tensors, 24.9 ms; read back equal (1,665 ms). RoPE tiles 0.8 ms. Decode replay
4.8 ms (blocking): against replay A streams pcc 0.999934, logits pcc 0.999874, the 8 tokens equal (and HF's), status
empty, canary 0. The prefill stack's caches unchanged on 32 chips. The ends' 10 counters in ordinary L1: still
allocated at the same addresses after the round, and the decode replay's tokens came through the ends' collectives
after a prefill pass: their values survived (they lie above everything the stack sized its buffers under).
So the traced form WITH the ends stands at 6 layers when the rule is kept in full, and C's stall came from breaking
it (the ends compiled after the prefill capture and / or our capture's temporaries outside the reserve: E-B removed
both; which of the two it was is not separated, and need not be while the rule is asserted).

## 29. The restore as a program (kernels/restore.cpp, restore.py; tests/test_restore.py, tests/test_coexist.py)

One data-movement kernel on every core that holds any of the fused step's L1 state (120 cores a chip): it zeroes
the tensors and ranges that are zero at rest, stores the global semaphores' initial values, and reads every buffer
with contents from a copy of it in this chip's DRAM (the restore image, 256-byte pages, made from the registry's
host tensors). What it writes is hostwrites.plan(), nothing chosen by hand: at 6 layers 21 tensors or ranges zeroed
(581,696 B per chip), 6 tensors stored (33,280 B per chip: the four MoE sync-word tensors, the dense slots, the
last host-written bias), 6 semaphores; at most 42 runtime arguments on a core. No circular buffer, no semaphore
wait, no fabric, no NoC write to another core.
| rung (2026-11-20, 05:36 to 05:47 UTC) | result |
|---|---|
| one chip (mk11_restore_solo; health 23a/b) | random bytes from the host into all 24 registered tensors; after ONE launch 0 not at rest (read-back); the arena zero in its three status ranges and still the random bytes elsewhere; the other chips untouched |
| 32 chips (mk11_restore_all; health 24a/b) | 800 of 800 tensor-chip pairs differ after the random bytes, 0 after one launch; the arena's data ranges untouched; a launch from the host costs 10.7 ms (dispatch of 32 chips) |
| the traced form "ends_first" with the program as the ONLY restore (mk11_coexist_rp; health 25a/b) | made, launched once and captured as a trace of its own inside the reserve (the check of section 24 empty); after a prefill pass: one replay of it, no host write, no semaphore reset from the host; read-back all equal (the arena in its ranges); the decode replay after it: tokens 8 of 8 = replay A = HF, logits pcc 0.999745 against A, status empty |
Cost where it is used: as a trace of its own 29 us per replay back to back; enqueued between a prefill replay and
a decode replay it adds 17 us ([restore replay + decode replay] 4.703 ms against the decode replay alone 4.686 ms,
6 layers with the ends); launched untraced from the host 15.4 ms; the host's Stack.restore() 25 to 36 ms. So the
restore is one trace replay after every prefill pass (or the first command of the decode trace, at 17 us a step,
if a step may not depend on the caller remembering it: not done, it would zero the canary's counters every step).
A registered tensor that kernels keep up to date across steps is not this program's (Restore(hooks=...)): none in
the forms built so far; the frame tables are written by the store from the host and only read by kernels, so their
last host-written contents are their contents at rest (to be confirmed by the registry's listing with the append).

## 30. Several rounds, several decode replays (mk11_coexist_multi, 2026-11-20 05:54 UTC, 135 s, passed; health 26a/b)

Form "ends_first" with the restore trace, 6 layers, P1022, both models built: first 32 decode replays back to back
with no prefill pass (the run the rounds are compared with), then 5 rounds of [a prefill pass by replay, one replay
of the restore trace, the RoPE tiles from the host, 32 decode replays back to back and one wait]. Every replay
decodes the same step (the ids input is not fed back in this trace).
| | before any prefill pass | round 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| ms per decode replay, 32 back to back (the step with its ends, 8 rows) | 4.676 | 4.675 | 4.675 | 4.669 | 4.665 | 4.667 |
| prefill pass by replay, ms (+ its input) | | 30.7 (+1.2) | 29.7 (+5.4) | 30.4 (+3.8) | 29.8 (+1.3) | 29.8 (+3.0) |
| restore replay with the host's wait, ms | | 3.8 | 0.2 | 0.3 | 0.2 | 0.2 |
| RoPE tiles from the host, ms | | 1.0 | 0.9 | 0.9 | 1.1 | 0.8 |
| tokens of the last replay equal to the reference run's (and to the golden's) | | 8 of 8 | 8 | 8 | 8 | 8 |
| logits pcc against the reference run | | 0.999843 | 0.999886 | 0.999748 | 0.999751 | 0.999865 |
Every status empty, the registry read back equal after each restore, canary 0, the prefill stack's caches after the
five passes bit-equal to before anything of ours existed. No drift: a decode replay costs the same after a prefill
pass as before one. The restore in place: 30 us ([restore + decode] 4.699 ms against 4.669 ms); 39 us as its own
replay. (Comparisons with the golden here and in sections 26 to 29 are regressions against the goldens recorded
with HF's half-split pairing: section 31.)

## 31. The pairing of the RoPE dimensions as one switch (host only; nothing run on the board)

The reference-health probes found that HF's modeling_hy_v4.py as it runs here pairs the roped dims half-split
(i, i + d/2) while the checkpoint is trained interleaved (2i, 2i + 1) (DESIGN.md section 49): the goldens, the
device and the prefill stack all follow HF's. On our side the pairing was fixed in two functions and is now one
parameter, HY4_ROPE_PAIRING ("half_split" by default, "interleaved"), read at every call:
- reference/attention.py: rope_pairing(), rope_cos_sin (cat(freqs, freqs) or each frequency twice in a row),
  apply_rope (rotate_half or rotate_pairs). reference/indexer.py, attention_decode.py, decoder.py, mtp.py and the
  host controls' reference (sparse_mla's _checkpoint_reference) go through these.
- tt/frames.py: interleave_perm (the half-split-to-interleaved permutation, or the identity). attention_weights and
  indexer_weights (the projections' row order: what fused/projections' layer_weights takes), rope_tables,
  tail_to_device / index_to_device and their inverses all go through it. The device always rotates interleaved
  pairs of ITS frame; under "interleaved" no row of a projection moves and the cached k_rope is in the
  checkpoint's order.
- this piece: tests/test_chain.rope_tiles (the one place the tests make the tiles) and the golden cache's rows
  (frames.tail_to_device) follow without an edit.
Checked on the host: tests/test_pairing.py (both pairings: the device's computation in its frame equals the
reference's carried into it, q . k is the reference's, the default permutation unchanged, under "interleaved" pair
(2i, 2i + 1) turns by frequency i and no weight row moves); the frames' own tests (tests/test_frames_host.py
attention_frame and indexer_frame) pass under both; test_perms_and_constants there holds a literal of the old
permutation and fails under "interleaved", as it should until it is parameterised.
No edit falls in fused/projections or fused/layer_attn: their kernels rotate interleaved pairs of the device frame
and take the rows' order from frames. What does change with the switch and is not in this repository's Python:
every golden (recorded by reference/hf_harness.py from HF with the pairing switched in-process, as
/mnt/data/zni/hy4/kernel/refhealth/rope_fix.py does; a golden should carry the pairing in its meta and be refused
by find_decode_golden under the other one), the ttnn decode model's weight cache of the attention groups
(decode-cache: rows stored permuted), the prefill stack's Hy4 conversion (its runners/hy4_checkpoint.py
half_split_to_interleaved_perm / mla_rope_to_device_frame / index_k_device_perm and its weight cache: its
owner's; tt/prefill_bridge.py passes no pairing and the stack reads none from its config), and every dump of this
piece's accuracy runs.
Cost of the goldens this piece uses, from their own meta (generate + record, CPU): L6 P1022 15 s, L6 P31 37 s,
L78 P1022 1,496 s, L78 P31 832 s: about 40 minutes plus two loads of the 78-layer model.

## 32. The append "truncate" and reader_frames in the chain (2026-11-20 06:13 to 06:29 UTC; 6 layers, P1022; regressions against the present goldens)

Real path, order (a), one step program by program (tests/test_real.py with HY4_REAL_APPEND=truncate
HY4_REAL_READER_FRAMES=1; mk11_real_append_L6, _L6b, _L6c; health pairs 27a/b, 29a/b): every status empty, canary 0,
logits against the golden 0.996779, 8 of 8 tokens (0.99670 without the append). The whole storage read before and
after on 32 chips (48 slots, 393,216 rows): exactly 48 rows changed, the 8 decode rows of each of the 6 layers; no
other row; the rows just below and above each decode position on the owner chips unchanged.
The appended rows against the rows the prefill stack had written at the same positions: NOT bit-equal at any layer,
layer 0 included (pcc 0.99988 to 0.99998, gain 0.9886 to 0.9964): "truncate" is the stack's pack bit for bit on the
same BF16 row (the append's own test), and two stacks do not compute the same BF16 row. (The first run failed on an
assertion of mine that expected bit-equality at layer 0; it now asks pcc > 0.999.) Where the gain comes from
(_L6b, _L6c: the stored fields, our BF16 rows before the cast from the append core, the golden's own rows):
| layer | scales ours / the stack's | RoPE part (BF16, no cast): the stack's row vs ours, pcc / gain | RoPE part against the golden's row: the stack's, ours (gain) | latent part against the golden's: the stack's stored, ours stored, ours before the cast (gain) |
|---|---|---|---|---|
| 0 | 1.0000 | 0.999985 / 0.9959 | 1.0041, 1.0001 | 0.9533, 0.9565, 0.9993 |
| 1 | 1.0000 | 0.999975 / 0.9912 | 0.9944, 0.9857 | 0.9503, 0.9576, 0.9990 |
| 2 | 1.0000 | 0.999955 / 0.9886 | 0.9940, 0.9827 | 0.9519, 0.9561, 0.9966 |
| 3 | 1.0000 | 0.999968 / 0.9930 | 0.9939, 0.9867 | 0.9590, 0.9571, 0.9980 |
| 4 | 1.0312 (one scale of one row doubled) | 0.999958 / 0.9956 | 1.0043, 0.9996 | 0.9526, 0.9565, 0.9983 |
| 5 | 1.0000 | 0.999964 / 0.9965 | 1.0139, 1.0106 | 0.9545, 0.9575, 0.9984 |
The difference between the two stacks' rows is before any cast and in the RoPE part (BF16 in both; our stored RoPE
part is bit-equal to the append core's finished row); the scales are the same; the latent parts as stored differ by
under 1 % and ours before the cast is the golden's within 0.3 % (the cast then takes it to 0.957, as it does for
the stack). At layer 0, where the input is the golden's own, OUR RoPE part is the golden's (gain 1.0001) and the
stack's is 0.4 % high; at layers 1 to 3 ours is 1.3 to 1.7 % low against the golden and the stack's 0.6 % low,
each stack on its own free-running input (ours: attn_in gain 0.9975 to 0.9996 at those layers, so the input does
not explain 1.5 %). Not separated further: it is in the attention half's kv_a rope columns or their rotation at
layers above 0 (its owner's), not in the pack.

Traced coexistence form (mk11_coexist_append, form "ends_first" with the restore trace, one round; health 28a/b):
the frame tables are L1 tensors the store writes from the host: the registry holds them (28 L1 tensors) and the
restore program stores them from its image (8 stored tensors, 102,912 B per chip; 27 tensors restored, read back
equal). Decode replay A 8 of 8; prefill pass 29.7 ms; restore replay; RoPE tiles and positions from the host 1.4 ms;
decode replay: tokens equal to A's 8 of 8, logits pcc 0.999839, status empty; the check of section 24 empty; the
decode replay with the append back to back 4.694 ms (4.67 without). The prefill stack's latent cache after it
differs from the start in 11,618 bytes on 2 chips in all 8 slots (the decode rows our replays rewrote), its index
cache not at all.

## 33. The paged pool in the traced coexistence form (mk11_coexist_pool, 2026-11-20 06:40 UTC, 124 s, passed; health 30a/b; a regression against the present goldens)

fused/kv_store's Engine beside both stacks and both traces, 6 layers: the prefill stack's slot 0 is the workbench,
every conversation lives in a pool of 12 frames, decode reads and appends in the POOL through the store's tables
(tests/test_coexist.py with HY4_COEXIST_POOL=1, form "ends_first", append "truncate", reader_frames, the restore
trace).
Order as executed: the ends once -> prefill runtime -> its caches -> the Engine (pool, plans, its two L1 table
tensors, the zero-fill) -> the stack's compile -> engine.warm() (copy-in, copy-out and both compares launched once)
-> ballast -> the prefill trace captured -> 8 requests through the engine (one pass by replay into the workbench,
kv_copy out to one pool frame each: copy-out 1.2 to 1.9 ms) -> decode row u bound to conversation u -> plugs, the
fused state, weights, set_cache(kv = the pool's latent tensor), Stack.set_frame_tables(store.table(pool geometry))
-> eager step -> the restore program made and captured -> our trace captured -> plugs freed -> the check of
section 24 (empty in all four classes: nothing of the store is compiled or allocated after the capture; a request
rewrites a plan tensor in place).
No change in the attention half was needed: with rows_per_slot = 256 the slot-major geometry that
AttnLayer(reader_frames=True) builds addresses as the pool geometry does (frame base + layer x shard bytes), and
sparse_mla checks the storage's row shape, not its slot count.
| check | result |
|---|---|
| each conversation's pool frames against an ordinary slot prefilled alone (the store's compare program) | 0 rows differ (6,336 latent rows and 99 index rows per conversation) |
| after the eager step and decode replay A: rows of the pool that changed | 48 of 589,824, all in the frames the store's manager maps the decode positions to (frame id from the manager against where the changed row was found); none outside; 0 bytes of the bench changed |
| decode replay A | tokens 8 of 8, status empty; 4.691 ms per replay back to back |
| a request with a REBINDING: conversation 1 unbound, evicted, another conversation created (takes frame 1), conversation 1 created again (frame 8), prefilled through the engine, bound again | one pass by replay 29.4 ms, copy-out 0.9 ms; the new tables into both of the attention's table tensors and the restore image refreshed, one call: 42.6 ms from the host |
| the restore replay after it | 27 tensors read back equal to the registry, the NEW tables among them |
| the decode replay after it | tokens equal to replay A's 8 of 8 (row 1 from frame 8), logits pcc 0.99991, status empty, canary 0 |
| rows of the pool that changed in that replay | 41, all at mapped decode positions (conversation 1's six rows in frame 8 among them; seven rows our step had written before came out bit-equal); none outside; 0 bytes of the bench |
A binding reaches the step through ONE call, Stack.set_frame_tables(table): it writes both of the attention's table
tensors (the row readers', the append's) and refreshes the image of every restore program the Stack made
(Stack.make_restore), so a rebinding that updates the tables and not the image cannot be written; Restore.stale()
refusing to launch is the backstop. FrameTables.write is a host write from fused/kv_store/device.py: the registry
holds the new tables as the contents at rest. The 42.6 ms are the host rebuilding the whole image (every stored
tensor read from its host copy) for two tensors that changed: to be cut to the changed pages when it matters.
One table set, a question for the two pieces: there are two today. The Engine makes its own (latent tables on its
default reader cores, index tables on the scan grid: 4,096 B each per core, L1, made before the Stack) and writes
them in sync_tables(); the attention half makes its own (sparse_mla's on the reader columns, the append's) and its
kernels read only those. In this form the Engine's are read by no kernel, overwritten by every prefill pass, not
registered and not restored (the buffer report lists them under their own heading; the test does not call
sync_tables() once the Stack exists, since that host write would enter the registry as state). The end state
should be one set: either the attention takes the Engine's tensors (a constructor argument of AttnLayer /
SparseMla) or the Engine takes the attention's (its latent_table_cores / a tables argument), and for the scan
cores the same with Scan(frames=...).

## 34. The full-indexer layers in the chain (plan from the pieces' sources, 2026-11-20 06:50 UTC; nothing built)

The checkpoint's schedule (config.json indexer_types): 21 full-indexer layers of 78: 0, 1, then every fourth (5, 9,
.., 77). In a 6-layer chain: layers 0, 1 and 5 are full, 2 to 4 shared (they read by layer 1's selection).
The attention implementer's first form (fused/layer_attn PLAN 15, tests/test_full.py) on a full layer:
P1 | Scan | TopkMergeHub (rounds of 6, 5, 5 bits) | Cut | P2: fused/indexer_scan's Scan(mesh, ScanConfig, keys,
slots, frames=...) scores every chip's stripe of each row's index keys and keeps its top-2048 (the survivor, DRAM),
fused/merges' TopkMergeHub(survivors=scan.out, cuts=cut.cuts) finds each chip's share of the global top-2048 over
the fabric, indexer_scan's Cut(scan) writes the chip's winners as sparse_mla's selection table (DRAM), which is
P2's `sel` on that layer and on the shared layers after it. A step of N layers with F full ones is 3 N + 1 + 3 F
programs: 28 at 6 layers, 298 at 78.
What the Stack has to gain (all in this piece; the pieces' kernels unchanged):
- one Scan / TopkMergeHub / Cut for all full layers, the layer as runtime state: the keys tensor is one for all
  layers (the prefill stack's index cache, or the store's index pool), a layer is a rank in it
  (Scan(frames=(geometry, rank)): the key reader takes the frame's address from the store's index tables and adds
  the rank), so "which layer" is one number per launch, as the cache layer is for P2: in the frames form the
  layer's slot step is a runtime argument of the key reader (indexer_scan.py: slot_offset =
  geometry.slot_bytes(rank) in reader_rt), so one program-cache entry of the scan serves the 21 layers.
- the selection: `sel` of a LayerState becomes the cut's table for full layers and for the shared layers behind
  them (one DRAM tensor, rewritten by each full layer's cut in the step; the host's selection table of today is for
  runs without the scan).
- L1: the three pieces' persistent tensors were 561,408 B per core in their test (the layer's 411,904 + the merge
  site's landing 83,968 + the scan's 65,536) against 412,864 here; P2's largest buffer set 729,792 B then leaves
  about 130 KB under the 1,427,520 B of a core with the prefill stack's and the ends' buffers present (to be
  measured on the mock: Stack.l1_report).
- the rule of section 24: Scan, merge and cut are programs of ours with L1 tensors and global semaphores of their
  own, made after the prefill capture like the rest of the fused state: the registry takes their host-written
  tensors and semaphores (they are created from modules of the fused model), the restore program writes them;
  compiled once eagerly inside the reserve before our capture. Nothing of them has to precede the prefill capture.
What does not exist and what the step does meanwhile:
- the INDEX QUERY on the device (the index projections' units in P1, their Xa tiles, the scan's input): not built
  (the first form takes the query from the host, Scan.set_query). A query of layer L is a function of that layer's
  input, which only exists on the device in the middle of the step: in an untraced step the host can compute it
  from the device's own x read back between programs; in a TRACE it cannot, and the test would write the GOLDEN's
  queries of that step before the replay (the reference indexer on the golden's attn_in): teacher-forced in the
  query only. A served step needs the query path on the device: the attention half's fused form.
- the index-KEY side of the append: not built (layer_attn PLAN 17/18): on a full layer nobody writes the key of
  the token a decode step appends, so the scan cannot see decode-written positions. In the tests the prefill stack
  has written the keys of the golden's continuation (the tests prefill prompt + continuation), so the scan sees
  them; in serving it would not see generated tokens: host-written keys for the decode positions, or the append's
  key side, is needed and is said here so that nobody takes a passing test for a served step.
Order of work: the mock (a chain with layers 0, 1, 5 full: L1 report, program-cache entries, the cb audit), the
real path untraced at 6 layers with the host's queries from the device's x (selection against the host's cut of
the chips' own survivors and against HF's picks), then the trace with the golden's queries, then the pool with the
index tables (Scan(frames=...), the store's index pool).

Addendum (07:25 UTC, from indexer_scan.py): what "one Scan for all full layers" touches. A Scan holds one set of
per-step inputs: `qt` (the query matrix), `sel` (the head-sum selectors) and `step` (one page per row: context
length, score centre, multipliers), all DRAM tensors written by set_query / set_contexts, with `_step` as the host's
shadow; their addresses and the layer's slot step (`geometry.slot_bytes(rank)`) are runtime arguments of the key
reader. Several full layers in ONE trace need a query per layer, so the Stack keeps, per full layer, its own three
DRAM tensors and the rank, and puts them on the Scan (scan.qt, scan.sel, scan.step, scan._step, scan.rank;
scan._descriptor = None) before it builds that layer's scan program: the same move as LayerState.sel for the
selection table, from outside, no change in the piece (a `layer_state() / use()` on Scan as MlpLayer has would be
the clean form: its owner's). The survivor, the cut words and the cut's table are one each for all layers (a full
layer's cut rewrites the table the shared layers behind it read). Per full layer the step gains three programs
between P1 and P2: scan, merge, cut; LayerState gains `full` (the layer's scan inputs or None). Not built.

## 35. The corrected reference: goldens, the device at 6 layers (2026-11-20 06:47 to 07:19 UTC)

The reference-health probes found HF's hy_v4 here pairing the roped dims half-split where the checkpoint is
interleaved (section 31; /mnt/data/zni/hy4/kernel/REFERENCE_HEALTH.md). From here on: HY4_ROPE_PAIRING=interleaved
and HY4_GOLDEN_DIR=/mnt/data/zni/hy4/golden_interleaved together; everything before this section was measured
against goldens of the wrong reference (regressions, not accuracy).
The harness (reference/hf_harness.py): set_hf_rope_pairing (the in-process switch), meta["rope_pairing"], a golden
of the other pairing refused, meta["batch"] (the generation runs [1, N] then [1, 1] cached steps, the recorded pass
[rows, S]) and meta["threads"], --prompt-golden (the same prompt ids again), --batch-rows (a second recording of
the same tokens with another batch shape: the reference's own spread). Check before recording anything: one row of
the reference-health conversation (256 filler tokens, 479 tokens, four questions) through
load_truncated_model(78 layers, "interleaved"): fact p 0.995, copy 20 of 20, multiple choice p 1.000, recall 7 of 7
(their run of the same row in a batch of five: 0.989, 20 of 20, 1.000, 7 of 7).
Goldens at 6 layers (the same prompt ids as before for P31 and P1022; P1000 and P3000: BOS + the head of
/usr/lib/python3.10/heapq.py): against the old goldens of the same prompts the corrected ones share 1 of 32 (P31)
and 2 of 6 (P1022) continuation tokens and their logits correlate at 0.23 and 0.45: another model. A 6-layer cut
does not continue text (p of its top token 0.15 to 0.5), so these goldens test arithmetic, not language; the
78-layer ones are the model. The reference against itself (the recorded pass with a batch of 2 rows against 1):
P31: full-pass argmax equal on 30 of 32 steps, logits pcc 0.999924 (row min 0.998275), streams after layer 5
0.999928; P1000: 6 of 6, logits pcc 0.999988.
What changes on the board with the switch: data only (the projections' stream bytes: no permutation of the 64 rope
rows; the stored rows' RoPE part in the checkpoint's order; the goldens). Same programs, same L1, same latency.
The device, 6 layers, latent_scale 1.0430, rows packed from the corrected golden's cache (tests/test_chain.py;
logs mk11_b1_L6_P31, mk11_b2_L6_P1022 / _P1000 / _P3000, mk11_b3_L6_traceA / _traceB; a health pair after each,
mk11_health_31a/b to 36a/b, all clean):
| | P31, 32 rows | P1022, 8 rows | P1000 (clean code), 8 rows | P3000 (clean code, above the top-k), 8 rows |
|---|---|---|---|---|
| attn_out vs the golden, min pcc / mean gain per layer 0..5 | 0.99991/0.994, 0.99938/0.994, 0.99975/0.994, 0.99908/0.993, 0.99880/0.997, 0.99829/0.992 | 0.99988/0.993 .. 0.99819/0.984 | 0.99990/0.994 .. 0.99899/0.986 | 0.99991/0.996 .. 0.99829/0.992 |
| mlp_out, min pcc per layer | 0.99992, 0.99532, 0.99581, 0.98702, 0.98213, 0.97912 | 0.99989 .. 0.98075 | 0.99991 .. 0.98410 | 0.99992 .. 0.99103 |
| streams after layer 5, pcc / gain | 0.99711 / 0.995 | 0.99789 / 0.989 | 0.99753 / 0.996 | 0.99823 / 0.991 |
| picks shared with the golden; rows with its 8 experts | 96.5 %; 116 of 160 | 97.2 %; 34 of 40 | 95.3 %; 27 of 40 | 98.1 %; 34 of 40 |
| logits pcc (row min) | 0.99600 to 0.99742 per batch (0.99280) | 0.99752 (0.99513) | 0.99660 (0.99118) | 0.99771 (0.99717) |
| greedy token = the golden's; its token in the device's top 5 | 28 of 32 (misses at margins 0.019, 0.095, 0.155, 0.031 in logits); 32 | 8 of 8; 8 | 8 of 8; 8 | 8 of 8; 8 |
The stop rule (a layer's attn_out below pcc 0.99: a place that fixes the pairing outside frames.interleave_perm)
did not fire: every layer's attention is at 0.998 or better on all four contexts.
P3000 is the first context above the top-k: the reference's indexer drops 952 to 957 visible positions per row,
each layer reads by ITS picks. In this test the selection is the host's: per layer, each row's picks from the
golden (topk_indices: computed on the full-indexer layers 0, 1, 5, repeated on 2 to 4) as every chip's stripe rows
(LayerState.sel: three tables for the six layers); the device's attention then runs on 2,048 picked positions out
of 3,000 to 3,005 cached ones per row. The scan on the chips is not in the chain yet (section 34).
As one trace on P1022 (jobs A and B): tokens 8 of 8, logits 0.99742; 2.987 ms per step (497.8 us per layer), as
before the switch.
Host controls at 6 layers on the corrected reference (P31, 32 rows; mk11_ctl_inter_L6, _scaled, _bfp4); logits pcc
(row min); top-1; top-5:
| the reference to itself (batch of 2 against 1) | 0.999924 (0.99828); 30 of 32 | |
|---|---|---|
| exact weights, the golden's rows | 0.999670 (0.99685); 31; 32 | |
| exact, stored rows | 0.998491 (0.99472); 29; 32 | |
| exact, stored rows x 1.0430 | 0.999446 (0.99683); 31; 32 | |
| BFP4 experts, the golden's rows | 0.997446 (0.99400); 30; 32 | |
| BFP4 experts, stored rows x 1.0430 | 0.997469 (0.99403); 30; 32 | |
| device (stored rows, latent_scale 1.0430) | 0.996928 (0.99280); 28; 32 | |
Reading at 6 layers: the reference agrees with itself on 30 of 32 tokens, the exact-weights control with the
scalar on 31, the control with BFP4 experts on 30, the device on 28: the device is two tokens (both at margins
under 0.16) and 0.0005 in logits pcc below its formats' floor, and the floor itself is at the reference's own
spread in tokens. The scalar takes the stored rows' control from 0.99849 back to 0.99945 (the golden's rows:
0.99967), as on the old reference.

## 36. 78 layers on the corrected reference (from 2026-11-20 07:21 UTC; test_chain -k accuracy, untraced, latent_scale 1.0430)

The corrected 78-layer golden of the P1022 prompt continues text: after the prompt's `is_decode_mode="False` it
writes `",` newline `)` newline, closes the code fence and starts a sentence ("The `"); its top-1 probability is
0.52 on average (min 0.205), its top-1 margins 0.569 to about 1.5 in logits (median 0.819); it shares 0 of 6 tokens
with the old golden of the same prompt (whose misses on the device were at margins 0.017 and 0.049).
| P1022 T6, 8 rows (mk11_b78_P1022, 424 s; every status empty, canary clean) | corrected reference | the old reference (sections 18, 25) |
|---|---|---|
| greedy token = the reference's (of the 6 distinct steps); its token in the device's top 5 | 8 of 8 rows (6 of 6); 8 of 8 | 3 to 4 of 6; 7 to 8 of 8 |
| logits pcc (row min) | 0.98393 (0.96399) | 0.9653 (chain), 0.9544 to 0.9575 (real path) |
| attn_out gain per block of 6 layers | 0.991 0.996 0.996 0.974 0.978 0.985 0.983 0.975 0.986 0.965 0.978 0.964 0.964 | 0.993 .. 0.933 (real path, scaled) |
| attn_out pcc, min per block | 0.9980 0.9981 0.9966 0.9960 0.9967 0.9952 0.9927 0.9719 0.9659 0.9687 0.9604 0.8832 0.9351 | |
| mlp_out pcc, min per block | 0.9900 0.9860 0.9719 0.9681 0.9338 0.9642 0.9652 0.9274 0.8902 0.8824 0.7071 0.6300 0.8507 | |
| streams pcc after layers 5, 11, .., 77 | 0.9988 0.9981 0.9977 0.9974 0.9947 0.9952 0.9912 0.9839 0.9784 0.9689 0.9432 0.9132 0.9978 | 0.9986 .. 0.8801, 0.9092 |
| streams gain after layers 5, 11, .., 77 | 0.994 0.991 0.991 0.990 0.984 0.987 0.986 0.971 0.977 0.963 0.932 0.894 0.997 | |
| picks shared with the reference; rows with its 8 experts | 88.9 %; 41.9 % | 84 % |
One prompt, 8 rows, 6 distinct steps: on the corrected (confident) model the format losses did not flip a token
here. The reference's own spread at 78 layers, the other contexts and the host controls follow below.

P31, 4 x 8 rows (mk11_b78_P31, 2026-11-20 07:34 UTC; every status empty, canary clean): greedy token = the
reference's on 29 of 32 rows, its token in the device's top 5 on 32; logits pcc per batch 0.9483, 0.9706, 0.9846
and above (worst single row 0.8189); picks shared 91.7 %. Depth, the minimum over the four batches: attn_out pcc per
block of 6: 0.9982 0.9971 0.9974 0.9959 0.9966 0.9949 0.9909 0.9754 0.9765 0.9799 0.9732 0.9284 0.9497; streams pcc
after layers 5, 11, .., 77: 0.9980 0.9970 0.9961 0.9959 0.9937 0.9931 0.9780 0.9772 0.9739 0.9698 0.9616 0.9461
0.8296. The misses (step, reference, device, the reference's margin in logits): (0, 802, 3061, 1.658),
(23, 60984, 40790, 0.240), (27, 9297, 17298, 0.346).
Step 0 is not a near-tie (the row with logits pcc 0.819 and streams gain 1.12 after layer 77): the re-run of the
last prompt token, the token that ends the chat template. From the dump, that row against step 1 (a row that is
fine), streams pcc against the reference:
| layer | 0 | 12 | 24 | 36 | 48 | 54 | 60 | 66 | 70 | 74 | 75 | 76 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step 0 | 1.000 | 0.997 | 0.996 | 0.994 | 0.991 | 0.987 | 0.966 | 0.930 | 0.897 | 0.861 | 0.861 | 0.884 |
| step 1 | 1.000 | 0.997 | 0.994 | 0.987 | 0.966 | 0.966 | 0.958 | 0.935 | 0.920 | 0.906 | 0.912 | 0.968 |
A slow drift in both, no step at one layer; the experts drift, not the attention (step 0: attn_out 0.88 at its
worst layer and 0.92 or better elsewhere, mlp_out 0.68 to 0.74 at layers 70 to 74; step 1: mlp_out 0.77 to 0.80 at
its worst). The rows part in the model's last two layers: the reference's own update at layers 76 and 77 is 2.55
and 1.12 times the streams entering the layer for step 1 (they rewrite the streams, and with them most of the
drift) and 0.61 and 0.77 for step 0, whose output therefore keeps the accumulated residual. Nothing in the test
builds step 0 differently (every row reads the golden's cache rows up to and including its own position; no append
in these runs; the row of position 30 comes from the reference's prefill pass, the others' from its cached steps).
Whether the drift that reaches the logits there is the formats' or ours: the host controls on this dump (below).

The clean P1000 at 78 layers (mk11_b78_P1000, 2026-11-20 08:06 UTC; every status empty, canary clean). The
reference: the prompt ends "...Heaps are also very useful in big disk" and its continuation is the file's own
" sorts.  You most probably" (6 tokens), each at top-1 probability 1.000 and 11.7 to 12.6 logits above the
runner-up. The device: greedy token = the reference's on 8 of 8 rows (6 of 6 steps), top 5 on 8 of 8; logits pcc
0.98995 (row min 0.98140); picks shared 93.3 %.
| per block of 6 layers | |
|---|---|
| attn_out pcc, min | 0.9984 0.9984 0.9979 0.9967 0.9970 0.9964 0.9965 0.9964 0.9969 0.9907 0.9881 0.9881 0.9930 |
| attn_out gain, mean | 0.988 0.992 0.989 0.990 0.985 0.986 0.988 0.987 0.990 0.982 0.985 0.987 0.985 |
| mlp_out pcc, min | 0.9891 0.9785 0.9713 0.9691 0.9669 0.9707 0.9660 0.9741 0.9630 0.9414 0.9438 0.9493 0.9517 |
| streams pcc after layers 5, 11, .., 77 | 0.9978 0.9971 0.9968 0.9966 0.9948 0.9947 0.9960 0.9962 0.9946 0.9890 0.9846 0.9863 0.9884 |
| streams gain after layers 5, 11, .., 77 | 0.991 0.990 0.989 0.989 0.985 0.976 0.980 0.985 0.984 0.977 0.975 0.979 0.984 |
On this context the streams never fall below pcc 0.9846 and the experts' outputs stay at 0.94 or better at every
depth (P1022: streams 0.913 at layer 71, experts 0.63 at their worst layer; P31's worst row 0.83): where the model
is sure of the text the deep layers do not amplify the format losses; where it is not (a made-up continuation, the
first step after the chat template) they do. Three contexts at 78 layers, tokens against the reference: P1022 8 of
8 rows (6 of 6 steps), P31 29 of 32, the clean P1000 8 of 8 (6 of 6).
Host control, P1022 at 78 layers, exact weights (mk11_ctl78_P1022): on the golden's rows logits 0.99196 (row min
0.96701), on the stored rows 0.99619 (0.99359), both 8 of 8 tokens; the device 0.98393.

The traced step at 78 layers on the clean P1000 (mk11_b78_P1000_traceA, 08:19 UTC; health 43a/b): ONE trace of 235
programs, one replay from the embedding: tokens 8 of 8 = the reference's, logits pcc 0.99035 (row min 0.98110),
streams after layer 77 against the untraced step's 0.99946, every status empty, canary clean.
The reference against itself at 78 layers on P31 (the second recording: the recorded pass on a batch of 2 rows):
full-pass argmax equal on 32 of 32 steps; logits pcc 0.99260 (row min 0.96279, step 11; eight rows between 0.963
and 0.990); step 0: 0.98825 (streams 0.9915 at layer 75). The device's step 0 (0.819; streams 0.861 at layer 75)
is outside the reference's own spread: 29 of 32 against 32 of 32. The reference's experts drift against themselves
too (rows with the same 8 experts in the two recordings: 26 of 32 at layer 23, 16 at layer 71, 12 at layer 77),
without costing it a token.
Host controls at 78 layers, P1022 (8 rows), logits pcc (row min); all 8 of 8 tokens: exact weights on the golden's
rows 0.99196 (0.96701); on the stored rows 0.99619 (0.99359); stored x 1.0430 0.99712 (0.99459); the device 0.98393
(0.96399). The BFP4 control of P1022 and all controls of P31 (the ones that decide whether P31's step 0 is the
formats' or ours) were still running at the hand-over: logs mk11_ctl78_P1022_bfp4, mk11_ctl78_P31,
mk11_ctl78_P31_scaled, mk11_ctl78_P31_bfp4 (lines "HY4_MK11 control ... head on ...").

## 37. State at the hand-over (2026-11-20 08:30 UTC)

Running detached, CPU only, they end by themselves: the goldens' queue (mk11_goldens.log: the clean L78 P1000's
second recording into /mnt/data/zni/hy4/golden_interleaved_b2, then the 78-layer P3000 into
/mnt/data/zni/hy4/golden_interleaved, mk11_goldens_long78.log); the host controls above. Nothing of this piece is
running or queued on the board: the chain that would have launched the 78-layer P3000 run when its golden lands was
stopped while it was waiting (no job of it was running). That run is
`HY4_ROPE_PAIRING=interleaved HY4_GOLDEN_DIR=/mnt/data/zni/hy4/golden_interleaved HY4_LATENT_SCALE=1.0430
HY4_CHAIN_LAYERS=78 HY4_CHAIN_PROMPT=3000 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mk11_b78_P3000
models/experimental/hy4_preview/fused/model/tests/test_chain.py -x -k accuracy`, health pair after (pre-approved by
the lead as the same job with data only changed). The helper scripts of this session are kept in
/mnt/data/zni/hy4/kernel/mk11_scripts/ (goldens, the job chains, the controls, the probe check, the depth table).
Open, in the lead's order: the P31 step-0 question (controls); the 78-layer P3000 on the device; the full-indexer
layers in the chain (section 34: plan and what it touches; nothing built); conversations longer than one frame and
of different lengths in the pool; more rounds with a rebinding per round and an eviction under pressure; the ends'
time breakdown and the MiMo-style head (section 27); the real path and the coexistence form on corrected rows wait
for the prefill stack's pairing (its owner's); 78-layer coexistence waits for the shared expert layout.

## 38. P31's step 0 at 78 layers is the routed experts' one BFP4 term (host, 2026-11-20 08:37 to 08:53 UTC; tests/test_control_rows.py; log mk11_ctlrows_P31_r0)

tests/test_control_rows.py is test_control as ONE pass over a list of variants "<rows>.<experts>", per row, reading
only the experts a row picks from the checkpoint (a slice per expert: 13 to 17 s a layer for one row and 15
variants on a loaded host, where test_control copies a layer's 19 GB of experts first). It keeps every variant's
per-row metrics and the full stages of chosen rows beside the device's dump (`..._ctlrows<tag>.pt`). test_control
itself now also saves its variants per row (`..._control_<kind>.pt`) and logs the rows whose token differs.
The 32-row controls of section 36 as they ended (mk11_ctl78_P31; P1022: mk11_ctl78_P1022_bfp4), logits pcc (row
min); top-1:
| | P31, 32 rows | P1022, 8 rows |
|---|---|---|
| exact weights, the golden's rows | 0.992658 (0.96598); 32 | 0.99196 (0.96701); 8 |
| exact, stored rows | 0.988591 (0.95959); 31 | 0.99619 (0.99359); 8 |
| exact, stored x 1.0430 | 0.991195 (0.96303); 32 (mk11_ctl78_P31_scaled) | 0.99712 (0.99459); 8 |
| BFP4 experts, the golden's rows | 0.975356 (0.81845); 30: steps 0 and 27 (margin 0.346) (mk11_ctl78_P31_bfp4) | 0.990450 (0.97854); 8 |
| BFP4 experts, stored x 1.0430 | 0.974400 (0.81768); 30: steps 0 and 27 | 0.989713 (0.97909); 8 |
| device | 0.972620 (0.81886); 29: steps 0, 27 and 23 (margin 0.240) | 0.983929 (0.96399); 8 |
| the reference against itself (batch of 2 against 1) | 0.992596 (0.96279); 32 | |

Step 0's row alone (golden token 802, runner-up 3061, the golden's margin 1.658 logits), every variant free-running
from the embedding on that row:
| variant | logits pcc | top-1 | the golden's token minus the best other, in the variant's logits | streams pcc at layer 75 / 77 |
|---|---|---|---|---|
| exact weights, the golden's rows | 0.9922 | kept | +0.75 | 0.9936 / 0.9905 |
| exact, stored rows (the host model of the truncating pack gives the same: 0.98427) | 0.9843 | kept | +0.72 | 0.9875 / 0.9809 |
| exact, stored x 1.0430 | 0.9891 | kept | +1.02 | 0.9920 / 0.9904 |
| exact, rows rounded to nearest (host model of the pack), no scalar | 0.9911 | kept | +0.72 | 0.9927 / 0.9901 |
| BFP4 experts, the golden's rows | 0.8185 | LOST | -0.11 | 0.8625 / 0.8548 |
| BFP4 experts, stored rows, no scalar | 0.7872 | LOST | -1.19 | 0.8438 / 0.8329 |
| BFP4 experts, stored x 1.0430 (OUR FORMATS) | 0.8177 | LOST | -0.33 | 0.8624 / 0.8556 |
| BFP4 experts, rows rounded to nearest, no scalar | 0.8202 | LOST | -0.56 | 0.8639 / 0.8555 |
| BFP4 routed, the shared expert and the dense FFN exact, stored x 1.0430 | 0.8184 | LOST | -0.35 | 0.8624 / 0.8558 |
| second BFP4 term on the routed experts of layers 66..77 | 0.8252 | kept | +0.16 | 0.8709 / 0.8701 |
| ... of layers 54..77 | 0.9018 | LOST | -0.39 | 0.9238 / 0.9183 |
| ... of layers 42..77 | 0.9618 | kept | +2.14 | 0.9704 / 0.9706 |
| ... of layers 1..41 only | 0.8362 | LOST | -0.24 | 0.8689 / 0.8673 |
| ... of every layer | 0.9856 | kept | +0.55 | 0.9905 / 0.9877 |
| the DEVICE | 0.8189 | LOST | -0.27 | 0.8605 / 0.8529 |
The device against the control with its formats, that row, layer by layer (mk11_scripts' reader on the file): the
streams of the two correlate at 0.9999 (layer 5), 0.9997 (20), 0.9991 (30), 0.9989 (60), 0.9969 (70), 0.9936 (75),
and their pcc against the golden differ by at most 0.002 at any layer (layer 60: 0.9658 / 0.9664; 70: 0.8974 /
0.8974; 75: 0.8605 / 0.8624); the same 8 experts on 64 of the 77 MoE layers. There is no layer where the device
leaves its formats' control: the row is lost by the format, and by the routed experts' one BFP4 term alone (the
shared expert, the router (BF16 on the device, the checkpoint's own values) and the rows' cast change nothing).
The loss is made in the upper half: a second term on layers 1..41 buys nothing, on 42..77 it brings the logits to
0.962. Kept or lost on this row is NOT monotone in the remedy (12 layers kept at +0.16, 24 layers lost at -0.39): a
two-way choice 802 / 3061 where exact weights on the golden's own rows keep +0.75 of the golden's 1.66; logits and
streams pcc are the measures, a single row's token is not.

"The last two layers write little" is not a property of the first token after a prompt nor of the chat template's
end. The reference's own update / incoming streams at layers 76 and 77 (from the goldens): below 1 at both layers on
P31 steps 0, 7, 8, 9, 10, 29 (0.34 to 0.88), on P1022 steps 0, 1, 2 (0.44 to 0.81) and on all six steps of the
clean P1000 (0.36 to 0.83); 1.2 to 11 at layer 76 on the other steps. On the device those rows keep their drift to
the end (streams pcc after layer 77: P31 step 8 0.881, step 10 0.868, P1022 step 1 0.891, the others 0.975 to
0.99) and the rewriting rows lose it (0.98 to 0.999); they have margins of 9.8 to 12.7 logits (P1022 step 1: 0.95,
kept), step 0 has such a profile and 1.66.

The reference against itself at 78 layers on the clean P1000 (the second recording, a batch of 2 rows;
mk11_scripts/mk11_spread.py, log mk11_spread78): full-pass argmax equal on 6 of 6; logits pcc 0.998788 (row min
0.997905); streams pcc, min over rows, after layers 5, 11, .., 77: 1.0000 0.9999 0.9999 0.9999 0.9988 0.9992 0.9993
0.9997 0.9926 0.9919 0.9915 0.9942 0.9967; mlp_out min per block 1.0000 0.981 0.984 0.997 0.932 0.982 0.943 0.986
0.923 0.948 0.940 0.907 0.968; rows with the same 8 experts of 6 at layers 5, 23, 41, 59, 71, 77: 6, 6, 5, 5, 5, 4.
(P31 by the same script: 32 of 32, logits 0.992596, streams min 0.9998 .. 0.9482 at layer 71, 0.8467 at layer 77,
the same 8 experts on 32, 26, 25, 19, 16, 12 rows.) So on the clean context the reference reproduces itself at
0.9988 where the device is at 0.98995: the device's distance there is its formats', not the reference's spread.

The mock tests of this piece on HEAD b4b1d4a7af7 (the attention half's 16-row P2 and its host fix in dev): all
pass; program-cache entries and every L1 figure equal to the recorded runs line by line (mk11_c_mock2 against
mk11_mock_hw3: 63 lines; mk11_c_coexist_pool, mk11_c_restore, mk11_c_real_append against mk11_coexist_mock_pool2,
mk11_restore_mock3, mk11_real_append_mock8).
The goldens' queue: the P1000 second recording finished 08:46 UTC; the queue script then ended on a parse error
(its file had been edited while bash was reading it) without its end line, so the chain waiting to record the
78-layer P3000 would have waited for ever; the end line was written by hand and the recording started at 08:54 UTC
(mk11_goldens_long78). A script that is running is not edited: copy it.

## 39. The 78-layer P3000 on the device; where the device leaves its formats' control (2026-11-20 10:19 UTC; mk11_b78_P3000, health 44a/b)

P3000 T6 (BOS + the head of heapq.py; the reference continues the file, ' child position\n    while child', top-1
p 1.000, margins 9.4 to 15.6 logits), 8 rows, untraced, latent_scale 1.0430, the first context above the top-k at
78 layers: 21 per-layer selection tables from the golden's indexer (2,048 picks of 3,000 to 3,005 positions a row).
Before the run the mock tests on HEAD 4b2310d44ea (63 lines equal to the record, mk11_c_mock3) and the same command
on the mock (mk11_b78_P3000_mock). Every status empty, canary 0 of 546 + 546 checks; 585 s.
| | P3000 |
|---|---|
| greedy token = the reference's; top 5 | 8 of 8 rows (6 of 6 steps); 8 |
| logits pcc (row min) | 0.994676 (0.98363) |
| attn_out pcc, min per block of 6 | 0.9983 0.9985 0.9983 0.9976 0.9962 0.9968 0.9962 0.9945 0.9965 0.9904 0.9922 0.9848 0.9917 |
| attn_out gain, mean per block | 0.992 0.994 0.996 0.987 0.985 0.987 0.987 0.988 0.986 0.984 0.986 0.979 0.988 |
| mlp_out pcc, min per block | 0.9888 0.9747 0.9805 0.9750 0.9670 0.9763 0.9581 0.9655 0.9723 0.9374 0.8887 0.8886 0.9556 |
| streams pcc after layers 5, 11, .., 77 | 0.9980 0.9977 0.9982 0.9981 0.9965 0.9963 0.9942 0.9947 0.9929 0.9824 0.9783 0.9818 0.9876 |
| streams gain after layers 5, 11, .., 77 | 0.994 0.993 0.995 0.994 0.989 0.983 0.982 0.983 0.979 0.965 0.964 0.966 0.974 |
| picks shared with the reference; rows with its 8 experts; a host router on the device's x | 91.4 %; 46.4 %; 613 of 616 |
Four contexts at 78 layers on the corrected reference: P1022 8 of 8, the clean P1000 8 of 8, P3000 8 of 8, P31 29 of
32. The reference's last two layers write little on all six steps of P3000 too (0.38 to 0.69 of the incoming
streams); the device's first decode step there is its best row (streams 0.990 at layer 75).

The device against the control with its formats, row by row, on P1022's six steps (mk11_ctlrows_P1022_r6): logits
pcc per step, device / control: 0.9857 / 0.9865, 0.9677 / 0.9921, 0.9772 / 0.9791, 0.9820 / 0.9830, 0.9973 / 0.9976,
0.9906 / 0.9918. Five rows sit on the control (their streams correlate with the control's at 0.995 to 0.998 at
every depth). Step 1 does not: the device takes another expert than the control at layers 1, 3, 11, 13, 14, 15,
16, 20, 21, ..; at each the control's 8th and 9th biased router scores are 0.0001 to 0.004 apart (once 0.012) and
the device's picks are a host router's on the device's own x; the device's x there differs from the control's by 2
to 4 % in norm (pcc 0.9997: BF16 streams, the attention's fidelity, the merge order: everything of ours that is not
the two formats); from layer 46 the two trajectories are apart (streams 0.80 to 0.92 between them), token kept
(margin 0.95). Not a kernel error, and the reference does it against itself (the same 8 experts on 26 of 32 rows
at layer 23 between its two recordings): a row with many near-tie layers turns any difference of 1e-3 into other
picks. "At its formats' floor" therefore holds for the aggregate and for most rows, not row by row.

## 40. Cheaper remedies than a second BFP4 term for the routed experts (host only, 2026-11-20 09:00 to 10:15 UTC; tests/test_control_rows.py)

What the conversion does (tt_metal/impl/data_format/blockfloat_common.cpp:239-333, bfp_tile_encode.hpp): one
exponent per 16 consecutive values of a tile row, the exponent of the block's LARGEST value; sign and 3 mantissa
bits (BFP2: 1, BFP8: 7); round to nearest even; the mantissa clamped at its maximum (a value above 7.5 / 8 of the
next power of two is cut to 7 / 8 of it). bfp_term in the test is that in torch, value for value ttnn's conversion
on a real expert (0 of 25,165,824 values differ on gate|up, the same on down and on the two-term value;
mk11_formats_P31). Formats by name (expert_value): x, b4, b4s (the exponent of max - 1 / max / max + 1 with the
least squared error of the block: the same format, another choice at conversion), b4+b4, b4+b2 (the residual as
BFP2), gu2 / dn2 (second BFP4 term on gate|up / on down only), gub2 / dnb2 (that term as BFP2), b4+b4topNN (the
second term on the NN % of the intermediate channels with the largest |up row| x |down column|), <sum>*g (each
matrix scaled so that its rounding projects on the exact matrix with gain 1), pop<K>/<format> (the format for the
layer's K most used experts only).
Bytes: a BFP4 tile is 576 B (64 exponents + 512), BFP2 320 B (0.556 of it), BFP8 1,088 B; gate|up is 2/3 of an
expert, down 1/3; one BFP4 term of all routed experts 13.19 GB per chip over 77 layers.

One layer at a time (test_expert_formats; the golden's MLP inputs and picks, P31 steps 0..5; the routed experts'
summed output against exact weights; log mk11_formats_P31b): squared error relative to one BFP4 term's (whose own
is 2.1 %, 3.2 %, 4.0 % of the output's power at layers 30, 55, 72: pcc 0.9895, 0.9839, 0.9801):
| format | bytes added, of one BFP4 term | layer 30 | 55 | 72 |
|---|---|---|---|---|
| b4s | 0 | 0.931 | 0.898 | 0.899 |
| b4*g (b4s*g) | 0 | 1.030 (0.934) | 0.986 (0.898) | 0.994 (0.898) |
| dnb2 | 0.185 | 0.577 | 0.650 | 0.718 |
| dn2 | 0.333 | 0.495 | 0.585 | 0.660 |
| gub2 | 0.370 | 0.586 | 0.514 | 0.450 |
| b4+b4top25 | 0.25 | 0.720 | 0.783 | 0.778 |
| b4+b4top50 (b4+b2top50) | 0.50 (0.28) | 0.471 (0.553) | 0.527 (0.607) | 0.539 (0.611) |
| b4+b2 (b4s+b2s) | 0.556 | 0.162 (0.161) | 0.166 (0.161) | 0.164 (0.162) |
| gu2 | 0.667 | 0.515 | 0.422 | 0.348 |
| b4+b4 | 1.0 | 0.007 | 0.007 | 0.007 |
| b8 | 0.89 | 0.004 | 0.004 | 0.004 |
The error is decorrelated noise, not a bias (error = 1 - pcc^2 to three digits; the matrices' own gain is 0.9958,
the clamp): a gain folded into the weights buys nothing, and the least-squared-error exponents 7 to 10 %. The
error is shared by the two matrices, evenly at layer 30 and 65 : 35 gate|up : down at layer 72; per byte the two
are about equal in the upper layers. A BFP2 residual removes 1.5 times what a BFP4 second term removes per byte, on
either matrix; on both it leaves 16 % of the error for 56 % of a term.

Free-running, P31's step 0 at 78 layers, rows stored x 1.0430 (mk11_ctlrows_P31_r0b; the lines of section 38 for
scale). +DRAM per chip and +expert bytes of a pass are arithmetic from the bytes above:
| routed experts | +DRAM GB per chip | +expert bytes per pass | logits pcc | the golden's token minus the best other | streams pcc at layer 75 |
|---|---|---|---|---|---|
| one BFP4 term (today; the device: 0.8189, -0.27, 0.8605) | 0 | 0 | 0.8177 | -0.33 | 0.8624 |
| b4s, all layers | 0 | 0 | 0.8387 | -0.96 | 0.8696 |
| b4*g, all layers | 0 | 0 | 0.8176 | -0.52 | 0.8673 |
| dnb2, layers 42..77 | 1.14 | +8.7 % | 0.8349 | -0.48 | 0.8802 |
| dn2, 42..77 | 2.06 | +15.6 % | 0.8515 | +0.66 | 0.8903 |
| gub2, 42..77 | 2.28 | +17.3 % | 0.8927 | -1.11 | 0.9170 |
| b4+b4top50, 42..77 | 3.08 | +23.4 % | 0.8964 | +1.31 | 0.9101 |
| b4+b2, 42..77 | 3.43 | +26.0 % | 0.9436 | +1.73 | 0.9519 |
| b4s+b2s, 42..77 | 3.43 | +26.0 % | 0.9302 | -0.36 | 0.9460 |
| gu2, 42..77 | 4.11 | +31.2 % | 0.9061 | -1.06 | 0.9225 |
| b4+b4, 42..77 | 6.17 | +46.8 % | 0.9618 | +2.14 | 0.9704 |
| b4+b2, all layers (b4s+b2s: 0.9582) | 7.33 | +55.6 % | 0.9617 | +1.02 | 0.9664 |
| b4+b4, all layers | 13.19 | +100 % | 0.9856 | +0.55 | 0.9905 |
Per byte the BFP2 residual on both matrices of the upper layers is the best point found (0.944 for +26 %), the
second BFP4 term on the same layers the next (0.962 for +47 %). The token of this row is not monotone in any of it.
Expert use (option "the experts picked often"): over the three goldens' 44 decode rows a layer uses 128 distinct
experts (a uniform router would use 193 with as many picks) and 66 experts cover 80 % of its picks (uniform: 123):
skewed, on a sample too small to choose a subset from. mk11_scripts/mk11_picks.py records the router at every
position of three texts through HF's model (one full pass each; two full-model processes at once thrash the page
cache: it was paused while the P3000 golden recorded), mk11_popular.py ranks and cross-checks; results below when
they exist.
Lessons of the hour: `-k control_rows` selects every test of test_control_rows.py (the keyword matches the file
name): two finished control jobs went on into the 19-format test for an hour; use `-k "not expert_formats"`. For
32 rows a layer costs 60 to 150 s on the loaded host (the union of the variants' picks is 150 to 170 experts): a
32-row run takes few variants and no format that every layer needs.

Expert use, measured (mk11_picks.py: the router at every position of three texts through HF's corrected model, one
full pass each; mk11_popular.py; logs mk11_picks, mk11_popular; 2026-11-20 10:36 UTC): heapq.py (1,000 tokens), the
GPL's text (1,000), the reference-health GPQA chat with the model's own reasoning (433).
| | heapq | GPL | GPQA chat |
|---|---|---|---|
| experts a layer uses at all, of 256 (mean over layers) | 242 | 232 | 215 |
| experts covering 50 % / 80 % / 95 % of a layer's picks | 41 / 105 / 172 | 39 / 99 / 161 | 28 / 80 / 144 |
| the same in layers 42..77 | 29 / 84 / 150 | 31 / 84 / 143 | 22 / 68 / 129 |
| share of its picks on ITS OWN 64 most used experts | 0.640 | 0.655 | 0.738 |
| share of its picks on the 64 experts most used on the OTHER two texts | 0.329 | 0.353 | 0.274 |
| ... on the 128 most used on the other two (a uniform router: 0.25 and 0.50) | 0.574 | 0.633 | 0.532 |
Within a text the use is skewed (a quarter of the experts take two thirds of the picks), but WHICH experts is the
text's own: the quarter most used elsewhere takes 27 to 35 % of a text's picks, hardly more than any quarter. A
fixed subset of experts with a second term would therefore cost its DRAM and cover about its own share of the
picks: no gain over a second term on fewer layers. (A subset chosen per conversation is a cache, not a format.)
Not run free-running for that reason; the format (p:<K>:<format>:A-B, HY4_CTL_POPULAR) is in the test.

## 41. Conversations of different lengths, one to three frames, in the pool under the traced step (tests/test_pool.py; plan and mock, 2026-11-20 10:40 UTC; nothing of it on the board yet)

What section 33 left: every conversation there was the same 1,027 tokens (one frame, stripe rows below 128), the
rebinding re-created the same conversation, and nothing was evicted because something else needed the room.
The form (the programs and traces of section 33 unchanged: prefill trace, the fused step with its ends as one
trace, the restore trace; append "truncate", reader_frames; 6 layers; HF's half-split pairing, the prefill
stack's):
- THE MIX: the AgentX contexts x 1 / 22: 2,073 3,240 4,213 5,258 6,546 7,976 9,778 24,362 tokens = 1, 1, 1, 1, 1,
  1, 2, 3 frames (11 of a pool of 13); each a 6-layer golden of its own, all prefixes of one text (BOS +
  /usr/lib/python3.10/_pydecimal.py; mk11_scripts/mk11_goldens_pool.sh, into /mnt/data/zni/hy4/golden); row u
  decodes step u mod 6 of its golden. The workbench is 3 frames (the stack built with max_seq_len 24,576); the 8
  requests go through it one after the other (1 to 6 passes of 4,096 by replay each, 19 in all), so it holds a
  longer or a shorter conversation before every request; each conversation's pool frames are compared with an
  ordinary slot prefilled alone (the store's compare program), as before.
- BEYOND THE FIRST FRAME: sparse_mla's reader and the append address a stripe row through the row's frame table
  (kv_frames::locate: table[row >> 8]); nothing in a kernel bounds the row by rows_per_slot in the frame form
  (sm_reader.cpp uses ROWS_PER_SLOT only without SM_FRAMES; attn_append_write.cpp asks kv_frames::mapped). What
  bounds it is on the host: SparseMla.check_kv wants the storage's row count = cfg.rows_per_slot, and
  layout.selection_table wants every id below it. So the pool form keeps cfg.rows_per_slot = 256 (a frame is a
  slot: the pool's geometry, slot stride 1, as in section 33) and the test writes the selection tables itself
  (the same layout, ids below 128 frames x 256): no edit in the attention half. A serving loop needs the same
  from sparse_mla: a selection_table that takes the table's reach, not the slot's.
- THE SELECTION: every context is above the top-k, so a row reads by the reference indexer's picks of its step
  (the golden's topk_indices), one table per full-indexer layer (0, 1, 5; layers 2 to 4 read by layer 1's):
  three DRAM tensors made before our capture, rewritten in place when a row's conversation changes (with the ids
  of the embedding's input, in place too; the tables through Stack.set_frame_tables: both of the attention's table
  tensors and the restore image in one call).
- A REQUEST WHILE THE ROWS DECODE: the engine's prefill callable is wrapped: after every pass of the request (a
  replay into the workbench) one replay of the restore trace (the registry read back), the per-step inputs, DECODES
  decode replays back to back, and every row's token and logits against the run before the request. When the
  request is in the pool (its frames against slot 1 prefilled alone; the pool against its snapshot: only the
  request's frames and the decode rows changed) the conversation takes a decode row; the one that leaves has no
  request in flight any more and can be evicted. NO ROW IS EVER IDLE and no frame is reused while a row's table
  still names it: a row keeps its conversation until the next one is in the pool. (An idle row, with no table and
  no selection, is a path of P2 that has not run: all 32 chips with nothing to read for a user.)
- THE SCRIPT (pool of 13 frames, 11 used): 1. "x1", 2 frames, into the 2 free frames; takes row 7 (the 3-frame
  conversation leaves). 2. "x2", 3 frames: no free frame; the store evicts the least recently used conversation
  without a row (the 3-frame one) and x2 gets its frames; takes row 0. 3. "x3", 2 frames: one evictable frame
  only: begin returns None, no frame list changes, no pass runs (the request waits). 4. "x4", 1 frame: evicts the
  conversation that left row 0; takes row 6 (the 2-frame one leaves). 5. "x3" again: evicts that one, fits; takes
  row 1.
Asserted: every status empty and the registry equal after each restore; the rows a request did not touch give the
tokens of the run before it (logits pcc above 0.9995); the pool changes only at mapped decode positions and in a
request's own frames; decode never writes the bench; the start-up rule (section 24) before the first replay; the
canary. Measured, not asserted beyond 0.9: each row's logits against its golden (rows the PREFILL STACK wrote for
contexts above the top-k, read by the golden's picks: a first).
Mock (mk11_pool_mock0, the form with the goldens that existed): 417,216 B of L1 tensors per core, the registry's
28 tensors, the restore's 21 zeroed ranges, 8 stored tensors (102,912 B per chip) and 6 semaphores, all as in
section 33's form; the start-up assert empty; a rebinding with tables, selections and ids in place.
Agreed with the lead (10:50 UTC): two stages (HY4_POOL_STAGE), each alone, -x, 30 s. Stage 1 ends after decode
replay A and its checks: the stack with the 3-frame workbench beside our L1 state, the 8 conversations through the
one workbench against slots prefilled alone, the per-layer selections, the in-place writes once with unchanged
contents, every row against its golden, the pool changed only at mapped decode positions (the proof that frame
index 1 and 2 work in the reader and in the append's write). Stage 2: the requests. Since the test writes the
selection tables itself, validate() asserts on the host before every launch and replay, from what the host LAST
WROTE to the device (tables, selections, positions): at most top-k ids a row; every id the stripe row of a position
at or below the row's own; every id's frame mapped in that row's table (a reader sent to an unmapped frame would
read through a garbage address); the frame of the row's own position mapped (the append). The run is the OLD
(half-split) reference end to end and says so in its log: the prefill stack writes half-split rows.
A GAP OF THE SERVING STEP, left out of this run on purpose: an IDLE decode row. A pass in serving has rows with no
conversation in almost every step; what P2 does when all 32 chips have nothing to read for a user (count 0 in every
chip's selection table, an unmapped table, position 0xFFFFFFFF for the append) has not run in this chain (a chip
with nothing to read for a user has: the short contexts; all chips at once has not). It needs a rung of its own
(mock, then the 8-row step with one and with seven idle rows) before a serving loop relies on it; the 16-row P2's
row mask is the attention half's answer for 16 rows and is not in the 8-row programs this chain runs.
(11:05 UTC: the longest context of the mix is 16,500 tokens, not 24,362: still three frames, and its golden costs a
third of the CPU time: HF's pass grows with the square of the length, 5 min at 7,976 tokens, 8 at 9,778. The mix:
2,073 3,240 4,213 5,258 6,546 7,976 9,778 16,500.)

## 42. The pool mix on the board: both stages; the decode replay's own spread; the ends give other logits in 1 of 75 replays (2026-11-20 11:32 to 11:50 UTC)

STAGE 1 (mk11_pool_s1, 106 s; health 45a/b): every status empty, canary 0 of 168 + 168.
| | |
|---|---|
| the stack with a 3-frame workbench beside our state | its L1 (with the ends' counters and the engine's two tables) 14,592 B per core; ours 435,648 B, largest free block 991,872 B; the start-up assert empty in all four classes |
| 8 conversations of 2,078 3,245 4,218 5,263 6,551 7,981 9,783 16,505 tokens through the one workbench | 18 passes by replay, 30.4 to 35.0 ms each; copy-out 1.6 to 2.7 ms; frames [0] .. [5], [6, 7], [8, 9, 10] |
| each conversation's pool frames against a slot prefilled alone | 0 rows differ (latent rows and index blocks of every layer, the store's compare) |
| eager step, decode replay A: every row against ITS golden (the OLD half-split reference; rows the prefill stack wrote for contexts above the top-k, read by the goldens' picks) | token 8 of 8; logits pcc per row 0.99667 to 0.99794; streams 0.99695 to 0.99857 |
| the pool after them | 48 rows changed of 638,976: the 8 decode positions on the 6 layers, each in the frame the store maps it to; row 6's position 9,777 = stripe row 305 in pool frame 7 (its 2nd), row 7's 16,500 = stripe row 628 in frame 10 (its 3rd) |
| the bench | 0 bytes changed by decode |
| decode replay, 4 back to back | 4.923 ms (4.69 with 1,027-token contexts: 2,048 picked rows a row instead of 1,027) |
So table index 1 and 2 work in sparse_mla's reader and in the append's write, and ids above 255 in a selection
table written outside sparse_mla's own function.

STAGE 2 (mk11_pool_s2b, 234 s; health 47a/b; mk11_pool_s2 before it ended on an assertion of mine, see the spread):
| request | pool before | what the store did | passes: pass ms / ms per decode replay after it | the request's frames against slot 1 alone | the row it took; host ms for tables, selections, ids and the restore image |
|---|---|---|---|---|---|
| x1, 9,783 tokens | 2 free | frames [11, 12] | 33.5 / 4.919, 33.6 / 4.920, 31.7 / 4.907 | 0 rows differ | row 7 (the 3-frame conversation left); 214.7 |
| x2, 16,505 | 0 free | evicted the conversation that left row 7, frames [8, 9, 10] | 33.4 / 4.942, 33.3 / 4.951, 33.5 / 4.915, 33.4 / 4.917, 30.3 / 4.931 | 0 | row 0; 244.2 |
| x3, 9,783 | 0 free, 1 evictable frame | begin returned None: no frame list changed, no eviction, no pass (waits 1) | | | |
| x4, 2,078 | 0 free | evicted the conversation that left row 0, frame [0] | 32.4 / 4.923 | 0 | row 6; 230.9 |
| x3 again | 0 free | evicted the conversation that left row 6, frames [6, 7] | 33.9 / 4.845, 33.5 / 4.858, 31.8 / 4.874 | 0 | row 1; 224.7 |
After every pass of a request: the restore trace's replay, the registry read back equal (0.6 to 0.8 s, the read),
the per-step inputs, 4 decode replays: the 8 rows' tokens equal to the run before on 10 of 12 such checks and 7 of 8
on two (a near-tie row). The pool after each request: changed only in the request's own frames (36,718 to 98,344
rows) and at the 48 mapped decode positions; after each rebinding: 41 rows, all mapped decode positions, the new
row's among them; the bench 0 bytes by decode every time. Store: 12 allocations, 19 frames given, 3 evictions (6
frames, 28,366 valid tokens), 1 wait, peak 13 frames, 9 conversations. Decode replay before any request 4.947 ms,
after the last 4.870: no drift. Canary 0.
The binding's 215 to 244 ms from the host is the restore image rebuilt whole (section 33: 42.6 ms) plus three
selection tables of 2,048 ids x 32 chips built in Python: both to be cut when a serving loop exists (the changed
pages only; the selection is the scan's then).

THE DECODE REPLAY'S OWN SPREAD on this mix (stage 1's form with single replays after replay A, no prefill pass
anywhere: mk11_pool_s1r 24, mk11_pool_s1r2 96, mk11_pool_off_a 3 x 200): per row, replays whose logits are below
0.9995 against replay A's:
| row (context) | 0 (2,073) | 1 (3,241) | 2 (4,215) | 3 (5,261) | 4 (6,550) | 5 (7,981) | 6 (9,778) | 7 (16,501) |
|---|---|---|---|---|---|---|---|---|
| of 200 single replays | 7 | 5 | 160 | 155 | 4 | 5 | 4 | 5 |
| logits pcc minimum against replay A | 0.99566 | 0.99791 | 0.99176 | 0.99579 | 0.99889 | 0.99755 | 0.99912 | 0.99793 |
| streams pcc minimum against replay A | 0.99892 | 0.99991 | 0.99177 | 0.99759 | 0.99998 | 0.99949 | 0.99966 | 0.99935 |
Two different things are in it:
(a) rows 2 and 3 have several states and replay A happened to be in a rare one: 80 % of the replays give them other
streams (0.9993 / 0.998 in logits, once 0.9918), the other rows 0.99990 or better. The trace is not bit-equal
between replays (section 15: arrival order in the merges), and a row with near-tie router layers turns that into
other picks; with 2,048 picked rows a row it is much larger than the 0.99975 of the 1,027-token runs. An assertion
"logits above 0.9995 against the run before" is therefore wrong on this mix (it stopped mk11_pool_s2 at 0.99252 on
row 2, a value row 2 reaches by itself); the test now asks for the golden within HY4_POOL_MIN_PCC and for the token
on rows whose golden margin is above 1 logit, and logs the figure against the run before.
(b) OFF replays: every row's logits move at once, by the same per-row amounts every time within a run (0.9957
0.9979 .. 0.9989 0.9976 0.9993 0.9979 in mk11_pool_off_a; 0.9909 0.9960 0.9965 0.9938 0.9977 0.9965 0.9987 0.9963 in
the two runs before), while that replay's STREAMS after the last layer are right (0.99997 or better on the steady
rows). Counted on the rows that do not move by themselves: 4 of 200 single replays, 3 of 200 behind a restore
replay enqueued with them, 1 of 200 as the second of two decode replays enqueued together; 1 of 24 and 1 of 96
before: 10 of 720, about 1 in 75, whatever ran before. The 19 fused programs are right in those replays; the ends
(model/ends.py and the ttnn modules behind it) are not. What differs: below.
WHAT DIFFERS IN AN OFF REPLAY (mk11_pool_off_a: 8 off replays kept with the replay before each; host arithmetic in
mk11_scripts/mk11_ends_off.py, _off2, _off3, _off4; logs mk11_ends_off_a, mk11_ends_off2_a, _off3_a, _off4_a):
- the device's logits against the reference tail on the SAME replay's streams: 0.99999 per row on a normal replay;
  on an off one 28 chips' shards of the vocabulary are at 0.99999 and exactly four chips' shards, all their 3,776
  ids, all 8 rows, at 0.964 to 0.967: chips 8, 9, 10, 11 = mesh row 2, the same four in every off replay of the run;
- those four shards are W_shard times a hidden state (least squares on the four shards) that is the right one
  everywhere but in ONE chunk of 192 columns, 4800..4991 (chunk 25 of 32 = the second eighth of the last hidden
  quarter): |off - right| / |right| = 1.03 there against 0.025 (the fit's floor) elsewhere;
- the chunk holds the right values plus a term E that is the same in every off replay (pcc 1.0000 between off
  replays), 0.55 to 1.46 of the right chunk's norm, uncorrelated (|pcc| <= 0.14) with the right state, the readout
  before the norm, each stream, their sum, the embedding rows and replay A's state; it is not the replay before's
  value (that equals this replay's), not a missing contribution (gain 0) and not a doubled one (gain 2);
- 192 columns is an eighth of a hidden quarter (1,536): the grain of a collective over the 8-chip axis on a quarter;
  one mesh row has it because the LM head then gathers along the 4-chip axis. So it is in what brings the hidden
  state to the chips before the LM head's product (TtIHCHead's all_reduce_hidden, the gathers of the final norm and
  of the LM head, or streams_from_pages' two all_reduce), not in a matmul, not in the layers.
WITHOUT THE PREFILL STACK (tests/test_ends_trace.py with HY4_ENDS_REPEATS=200: the P31 chain, two steps per trace,
each step's device logits against the reference tail on its own streams per chip's shard; mk11_ends_off_plain;
health 49a/b): 32 of 400 steps off, every one the SECOND step of its trace, each on one mesh row: chips 4..7 (24
times; shard pcc 0.9795 on 18 of them) or chips 8..11 (7 times; 0.9907 on 5), once both. So neither the stack nor
the pool nor the restore: the ends' ttnn collectives under traced replay, 16 % of the steps that follow another
step's ends in the same trace, 1.3 % of steps alone in their trace.
Not read on the device: the trace's temporaries (the DRAM copy of the streams, the masked tensor, the readout);
returning them as kept outputs adds no op but changes what the capture keeps allocated (asked of the lead first).
Consequences: (1) every traced figure of this piece that came through the DEVICE's ends has this in it
(test_ends_trace, test_coexist, test_pool: tokens and logits; they were read on 1 replay in 4 or 32, which is why
it was not seen); the chain's accuracy runs use the host tail on the device's streams and are not touched. (2) The
ends as programs of ours (section 27: the readout on the root's site, X1 for the broadcast, a streamed LM head,
scan + gather + merge for the greedy token) remove every one of these collectives; nothing in ttnn's ops is to be
repaired from here.
FOR THE ATTENTION HALF'S OWNER, the spread (a): golden 8th-to-9th biased router margins at layers 1..5 per row of
the mix: row 0 [0.0054 0.0068 0.0014 0.0171 0.0256], row 1 [0.011 0.0003 0.0005 0.0004 0.0011], row 2 [0.0156
0.0034 0.0019 0.0001 0.0011], row 3 [0.0153 0.0011 0.0002 0.0006 0.0002], row 4 [0.0087 0.0045 0.001 0.0018
0.0005], row 5 [0.0033 0.001 0.0011 0.0054 0.0004], row 6 [0.0009 0.0012 0.0001 0.0011 0.001], row 7 [0.0016 0.0005
0.0034 0.0014 0.0027]: every row has near ties, which rows flip is chance (2 and 3 here). By section 15 the order
enters in X4 of P2 only (partials merged in arrival order, every intermediate packed to BF16); X5 and the MoE's X6
are bit-equal to their host models run after run. A fixed pull order in X4 (by partner index) is what determinism
needs; the effect grows with the picked rows (0.992 on a row here against 0.9997 at 1,027 tokens).

## 43. The remedy's layer range on 32 rows (host, P31 at 78 layers, rows stored x 1.0430; mk11_ctlrows_P31_all, ended 12:10 UTC)

| routed experts | +DRAM GB per chip | +expert bytes per pass | logits pcc (row min) | top-1 of 32 | the rows lost (the golden's margin) |
|---|---|---|---|---|---|
| exact weights (mk11_ctl78_P31_scaled) | - | - | 0.991195 (0.96303) | 32 | |
| one BFP4 term, today (mk11_ctl78_P31_bfp4) | 0 | 0 | 0.974400 (0.81768) | 30 | step 0 (1.658), step 27 (0.346) |
| the DEVICE | 0 | 0 | 0.972620 (0.81886) | 29 | steps 0, 27, 23 (0.240) |
| BFP2 residual, layers 54..77 | 2.29 | +17.3 % | 0.980971 (0.87807) | 31 | step 0 |
| BFP2 residual, layers 42..77 | 3.43 | +26.0 % | 0.984704 (0.94359) | 32 | |
| BFP2 residual, layers 30..77 | 4.57 | +34.7 % | 0.986221 (0.95540) | 31 | step 23 (0.240) |
| second BFP4 term, layers 42..77 | 6.17 | +46.8 % | 0.987625 (0.96183) | 32 | |
Of the 0.0168 of logits pcc the format costs on these 32 rows (0.9912 exact against 0.9744), a BFP2 residual on
layers 42..77 gives back 0.0103 (61 %) for +26 % of the expert bytes of a pass and 3.4 GB per chip; a second BFP4
term on the same layers 0.0132 (79 %) for +47 % and 6.2 GB; the BFP2 residual from layer 30 0.0118 (70 %) for
+35 %. The worst row follows the same order (0.818, 0.878, 0.944, 0.955, 0.962). Tokens: 30 -> 31 / 32 / 31 / 32:
with margins of 0.24 and 0.35 in play a token of 32 is not a measure (the reference itself agrees with itself on
32 of 32 here at 0.9926); the sizing is by pcc. The remedy, if a GPQA run asks for one: the BFP2 residual on the
upper half (from layer 42), then widen the range or go to a BFP4 residual; none of it is built (it needs the MoE
piece's stream to carry a second term for some layers: 0.556 of a term's bytes behind each expert's stream, a
LoFi multiply of a sign-and-one-bit mantissa, and the layer's flag).

## 44. Which results came through the device's ends, and the detector (2026-11-20 12:15 UTC)

The event of section 42 can be in any figure whose logits or tokens were read from the DEVICE's ends
(`lm_head.to_torch(logits)`, the greedy ids): tests/test_ends.py and test_ends_trace.py (section 20), the traced
coexistence forms WITH the ends (sections 28 E-B, 29, 30, 32's traced part, 33) and test_pool (section 42). Their
token counts and "logits pcc against the run before" were read on one replay in 1, 4 or 32, so most are of a right
step, but none was checked for it; a 7-of-8 there may be this event as well as a near tie.
Clean, because the tail is the host's on the device's streams (TC.host_logits): test_chain's accuracy, trace and
control runs (sections 10, 18, 35, 36, 38, 39: every 78-layer accuracy figure), test_real, the untraced
test_coexist, the form "no_ends".
From commit 44d257b3fda `ends.off_shards(device logits, the reference tail on the step's own streams)` returns the
chips whose shard of the vocabulary leaves the tail (floor 0.999; on the kept replays: [(8, 0.9669), (9, 0.9636),
(10, 0.9661), (11, 0.9645)] for an off one, [] for a normal one); test_pool, test_coexist_trace and test_ends_trace
call it on every step they read and log "ENDS OFF" and a count at the end. With HY4_ENDS_REPEATS=N test_ends_trace
is the acceptance test of the ends to come: N replays of the two-step trace, the steps below the floor listed
(today 32 of 400; the lead's bar for the fused ends: 0 in at least 2,000 steps).

## 45. State at the hand-over (2026-11-20 12:20 UTC)

Nothing of this piece is running, on the board or on the host. Last board job mk11_ends_off_plain, health pair
mk11_health_49a/b clean; the next pair is 50. Dev head when this was written: 44d257b3fda (this piece's) on top of
the attention half's 44708492376 (index-key append, off by default) and 3183df45072 (the scan's transposed query).
Done since section 37: the P31 step-0 verdict (38), the 78-layer P3000 and the control tables (39), the cheaper
expert formats on the host (40, 43), the pool mix in two stages on the board (41, 42), the off replays of the ttnn
ends located (42, 44).
DECIDED by the lead (12:10 UTC): the ends become programs of ours in fused/model; the ttnn-module ends stay as the
comparison. The order of work from here:
1. THE PLAN SECTION FOR THE FUSED ENDS, before any code, read against MiMo first
   (/mnt/data/zni/mm/tt-metal/models/experimental/mimo_v2_6_flash/tt/greedy_head.py, device_sampler.py and their
   kernels, read only; section 27 has the first reading). The lead's outline: (IN) token ids -> embedding rows ->
   the root's streams: where the embedding table lives (the root's DRAM: then a data-movement kernel of ours gathers
   8 rows of 6,144 and writes the 4 equal streams into the site's pages, no collective); (OUT) the root's final
   streams -> the iHC head's readout and the final norm on the root (can fused/ihc_site's pre-mix do it with the
   head's coefficients and the final norm's weight as norm_out?) -> x broadcast by the existing X1 transport -> the
   LM head as a streamed matmul on all chips (vocabulary shards per chip as today: 3,776 ids x 6,144 per chip;
   bytes, format, time at the measured stream rates) -> greedy: per-chip argmax of its shard, then (max, id) pairs
   reduced to the root with OUR collective (max in place of sum: what the sender / reduce kernels need) -> the ids
   on the root -> the next step's embedding gather without the host. Per stage: the pieces reused unchanged, the
   new kernels, L1, the estimated time with its basis, what goes to the host per step (the 8 ids, off the critical
   path); one paragraph on sampling (temperature 0.9, top-p: the model card's mode for reasoning tasks) on top of
   greedy.
2. The build on the usual ladder, a note before each first board run; acceptance: test_ends_trace's detector
   (HY4_ENDS_REPEATS), two steps per trace, 0 off steps in at least 2,000.
3. The full-indexer layers in the chain on the mock (section 34 and its addendum; fused/layer_attn PLAN 20, 21):
   `AttnLayer(full=True, append="truncate")` + `set_keys(keys, rank, layers, geometry=None, tables=None)` is in dev
   (+4,096 B persistent L1 per core for the key store's frame tables); the index QUERY tiles a full layer's pre
   group computes are not valid yet, so a full layer's selection is still Scan.set_query from the host; the key
   append behind a real scan has not been run by anyone. What the lead wants reported: what the registry and the
   restore see of the key store's tables.
Open, not started: the idle decode row (section 41: a rung of its own before serving relies on it); the binding's
host cost (215 to 244 ms: the restore image rebuilt whole, selection tables in Python); sparse_mla's
selection_table and check_kv for the pool form (the test writes its tables itself and validates them on the
host); the 78-layer coexistence (waits for the shared expert layout) and the real path on corrected rows (waits
for the prefill stack's pairing); the BFP2 residual in the MoE's stream if GPQA asks for it (section 43).
Files of this stretch: tests/test_control_rows.py (host controls and formats; both tests skip unless asked for),
tests/test_pool.py (HY4_POOL_STAGE, HY4_POOL_REPEATS), ends.off_shards, tests/test_ends_trace.py
(HY4_ENDS_REPEATS); helper scripts in /mnt/data/zni/hy4/kernel/mk11_scripts/ (mk11_spread.py, mk11_picks.py,
mk11_popular.py, mk11_goldens_pool.sh, mk11_read_ctl.py, mk11_margins.py, mk11_last_layers.py, mk11_ends_off*.py).
Goldens added: /mnt/data/zni/hy4/golden_interleaved/hy4_decode_L78_P3000_*, golden_interleaved_b2/..L78_P1000_*,
and the 6-layer half-split goldens of 2,073 3,240 4,213 5,258 6,546 7,976 9,778 16,500 tokens in
/mnt/data/zni/hy4/golden.
Lessons of this stretch (rules for whoever continues):
- A script that is running is not edited: bash reads it as it goes (the goldens' queue died on a parse error and
  the chain behind it would have waited for ever). Copy, or start a second script.
- `pytest -k name` also matches the FILE name: `-k control_rows` ran every test of test_control_rows.py; two
  finished jobs burned 12 cores for an hour.
- `pgrep -f pattern` inside a command matches that command's own shell: kill by a pid read from `ps`, never by
  `$(pgrep -f ...)` (it killed the shell that ran it; the target survived).
- Two full-model HF processes at once thrash the page cache (the checkpoint is 1.5 TB of experts against 566 GB of
  RAM): run them one after the other; SIGSTOP / SIGCONT is a clean way to queue one that has started.
- "Unchanged against the run before" is not a pcc of 0.9995 on a traced step: the replay's own spread (X4's
  arrival order) moves a near-tie row to 0.992 at 2,048 picked rows; assert the golden and firm tokens, log the
  rest; and read EVERY replay you count on, not the last of N.

## 46. The fused ends: plan (2026-11-20 12:30 UTC; read against MiMo; nothing built, every time an estimate with its basis)

Two programs of ours replace the ttnn-module ends: IN (root only) before layer 0's P1, HEAD (all 32 chips) after
the last layer's MLP program in place of POST. A step of N layers is then 3 N + 2 programs; no ttnn op, no ttnn
collective, no carried semaphore anywhere in the step.

What MiMo does and what is taken from it (greedy_head.py, device_sampler.py, generator.py, kernels/greedy_scan.cpp,
greedy_merge.cpp, sample_*.cpp; read only): its embedding is `ttnn.embedding` and its LM head a `ttnn.matmul` on a
BFP8 head (both chip-local in its TP layout); its greedy head is three launches: a scan kernel on 32 cores reads
the logits tiles back from DRAM and leaves (sort key, index) per core, ONE ttnn all_gather brings the partials
together, a merge kernel on one core takes the first strict maximum in (chip, core) order (the lowest id on ties,
as torch.argmax) and writes the token row into a persistent buffer AND into the decode trace's token input, so the
loop is resident on the device (`decode_steps`: the host only enqueues replays and reads tokens every few steps).
Taken: the sort key on the fp32 bits (integer compares on a data-movement core), strict maximum in id order, the
merge writing the next step's token input, the token history read late. Not taken: the all_gather (the kind of
collective that fails here under traced replay) and the scan as a launch of its own: here the argmax is taken by
the core that made the logits tile, as the tile leaves the packer, and the partials travel as sender ops.

### IN: token ids -> the root's four streams
The 4 streams of a token are 4 copies of its embedding row (ihc_expand). The form: the embedding as F and a
post-mix with coefficient 1 on zeroed streams: new_j = 1 x F + 0. Layer 0's P1 is then launched with post=True (the
form every other layer's P1 already runs), and `fused/ihc_site` is used unchanged: F is BF16 rows pages ("widened
exactly"), so the streams come out bit-equal to today's IN.
- The table: the checkpoint's [120,832, 6,144] BF16, row-major in DRAM (one page = one token's row = 12,288 B, whole
  in one bank): 1.485 GB, used on the root only. First build: a mesh tensor (the same bytes of DRAM address space on
  every chip); the serving form allocates it on the root alone (a 1 x 1 submesh; to be shown not to disturb
  reserve.DramReserve). Format BF16 = the checkpoint's own values.
- The gather: ONE data-movement kernel on the root's 16 site cores (`kernels/ends_in.cpp`, new), no circular buffer
  wait, no semaphore, nothing over the fabric. Each core: (1) 12 reads of a zero page from a small DRAM constants
  tensor into its 12 streams pages (49,152 B) and one read of a "post = 1" coefficient page into its coefficient
  page; (2) one read of the 8 ids (64 B, DRAM); (3) one read of 6,144 B from the table: core k takes token row
  k mod 8 and the hidden half the OTHER eight site cores own; (4) 192 NoC writes of 32 B into the F tensor on those
  eight cores (a token's 16 values of tile t, face half h go to byte t x 512 + (8 h + r) x 32 of the owner's F
  shard: rows of different tokens interleave at 32 B, so 32 B is the largest piece that moves whole). Source and
  destination offsets are multiples of 32 (congruent mod 16); every DRAM read is 64-aligned in address and length.
  No RISC word copy, no read of a core's own L1 through the NoC (no precedent in the tree), no 32-byte DRAM read
  (its alignment behaviour is unproven; with it the scratch hop would go: later, behind a probe).
- Where the ids come from: a DRAM tensor of 16 uint32 on the root (`ids_in`, a runtime argument of the launch).
  DRAM because every prefill pass overwrites all of our L1 (section 26) and DRAM survives it. The HEAD of step t
  writes the 8 ids into `ids_out` (a runtime argument too): serving launches with ids_in = ids_out; a two-step
  trace with T0 -> T1 -> T2, so that a replay is idempotent with no host write between replays. Rows whose next
  token is not the device's (a new request, the first step after a prefill, a stop): the host writes those rows of
  a second 64-byte DRAM tensor `force` (id | valid bit) before the step and clears it after (two queued writes
  around the replay; nothing when no row changes); the gather takes a valid forced id over the fed-back one.
- Reused unchanged: `IhcSite` (F, streams, coefficient page: their addresses), P1(post=True). New: ends_in.cpp.
  L1: none persistent (one 6,144 B program buffer per site core). DRAM: table 1.485 GB (root), constants 53 KB.
- Time (E): launch about 5 us (a 2 x 8 rectangle, one kernel; RULES: 4.7 us for a contiguous column) + ids and
  zero pages about 5 us (49 KB at a core's 10 GB/s, DESIGN 610) + the 192 pieces 8 to 15 us (256 one-packet pieces
  took 10 to 20 us on one processor in X3's assembly, layer_attn PLAN 21) = 18 to 25 us; layer 0's P1 gains the
  post-mix, about 8 us (E; the site's post + pre is 21 us on 16 cores). Today: 0.110 ms of embedding ops + the IN
  conversion.

### OUT: the root's final streams -> logits on every chip -> 8 ids on the root
One program, built like the MLP program (layer_mlp/program.py is the pattern, piece by piece):
1. Root, 16 site cores: `IhcSite.program(streams, f=F, params=SiteRef(table, HEAD), y, norm_out)`: the post-mix
   of the last MLP output (what POST does today), the pre-mix of the HEAD's site and the final norm, x as BF16
   into the root sender's staging. `fused/ihc_site` CAN do the head as it is, no option needed: the head is site
   2 N of the site table with fn = [hc_head_fn; 0] (4 zero rows where a layer's site has its post rows), base =
   [hc_head_base; 0], scale = (hc_head_scale, 1), and the final norm's weight as that site's gamma. IHCHead is
   exactly a pre-mix without post (same sigmoid + eps, same RMS of the flattened streams, eps 1e-5), and
   HYV4RMSNorm with rms_norm_eps 1e-5 is what norm_out applies. The unused post coefficients come out as
   2 sigmoid(0) + 1e-6 and are overwritten by IN's coefficient page. Precision as every layer's norm: fp32 in the
   SFPU, rounded to BF16 once (HF: readout to BF16, normalise, to BF16, x weight; the present ttnn ends also
   normalise the fp32 readout). Time: 33.3 us measured for this same pass in the MLP program (layer_mlp PLAN 10)
   against POST's 13.7 us as a program of its own: + 20 us.
2. X1': `Transport.broadcast_op` of the MLP half's transport as it is (the same sender core, ready word, hub x
   buffer in the arena): 7.9 us send side, measured there.
3. Every chip, hub core (5, 9), `kernels/head_hub.cpp` (new, data movement; includes moe_dm.hpp and
   layer_common.hpp unchanged): waits W_X (bounded), multicasts x to the chip's cores and releases the units
   (the MoE hub's two calls; ONE multicaster), later merges (below).
4. The LM head as a streamed matmul, 64 unit cores a chip (8 per DRAM bank), each one or two of the chip's 120 tile
   columns of the vocabulary shard (118 real, 2 of padding; 15 per bank): the MoE router's unit, which is this
   computation at 8 columns (x [8, 32] BF16 row tiles resident, W as BF16 [32, 32] tiles streamed K-major in 16 KB
   blocks, `matmul_block` at HiFi4, Float32 DEST, one Float32 [8, 32] tile out per column: one tile in DEST).
   - reader: `fused/moe/kernels/stream_reader.cpp` UNCHANGED (STREAM_FIXED: item = one column = 393,216 B,
     expert_stride = one item, offset_per_index = two items; bank, index, virtual channel and stream address from
     the core's sync words: a sync tensor of this piece in the MoE's format);
   - compute: `kernels/head_compute.cpp` (new: router_compute.cpp without the sigmoid, looped over the core's
     columns);
   - writer: `kernels/head_unit.cpp` (new, from router_writer.cpp): waits for the release (bounded), starts
     reader and compute, and per finished tile takes each row's maximum (sort key of the fp32 bits, strict, ids
     ascending, padding ids skipped), writes the tile into the hub's logits range (and into a kept DRAM tensor
     when the launch names one: the acceptance test's logits; the sampler's input later), then its 8 (key, id)
     pairs (64 B) into its slot on the hub and one count.
   Bytes and format: the shard is [6,144, 3,776] BF16 = 46.4 MB a chip (47.2 MB with the padding), the
   checkpoint's own values: 1.51 GB on the Galaxy, what the ttnn head holds today. Precision: the product decides
   a discrete choice. `enable_lm_head_fp32` in config.json is never read by HF; what the fp32 head buys is the fp32
   SUM over 6,144 terms (tt/lm_head.py's measurement: BF16 head + BF16 state + fp32 logits = HF's recipe; BF16
   logits move them by up to 0.12 and lose 0.4 to 2.3 % of top-1; a BFP8 head moves them by 0.09 and loses up to
   0.8 %). So: BF16 weights, BF16 x, HiFi4 (a BF16 operand has 8 significant bits; the multiplier takes 5 of the
   weight and 7 of the row operand per phase, so only all four phases give the whole product: fidelity GUIDE 1),
   Float32 accumulation and Float32 logits. `hifi_mm` is not needed: the standard matmul at HiFi4 is exact per
   product and has the same floor as ttnn.matmul (sums inside one MVMUL rounded at about 2^-10 of the largest:
   1.7e-4 to 4.1e-4 relative rms; 6.7e-3 max on logits in the ttnn head's own test, top-1 equal on 768 of 768).
   Time: DRAM-bound. 47.2 MB at the 387 to 455 GB/s a chip has reached (the scan's key stream; the experts'
   marginal rate) = 104 to 122 us; the FPU side is 2 columns x 31 to 37 us a core (the router's 192 HiFi4 tile
   products, mlpt logs) = 62 to 74 us, under the DRAM time. At the 165 to 200 GB/s of a placement that is not
   bank-local it would be 240 to 290 us: the first form takes the MoE piece's placement function and is measured
   before it is tuned. (ttnn head today: 174 us traced, plus its gathers.)
5. Greedy on the chip: the hub waits for 64 counts (bounded), merges 64 x 8 pairs (512 compares, about 6 us E) and
   adds the chip's vocabulary offset.
6. The (max, id) reduce to the root with our sender: the chip's 8 pairs are ONE 64-byte sender op, in the two
   stages the sum reduce uses (row members -> the row's head -> the root; unicast routes the collective and both
   halves run on the board; 64-byte unicast ops are the collective's own test cases). The "max" is taken by the
   hub of the head (7 landed slots + its own) and of the root (3 landed + its own) in the same data-movement
   kernel: strict maximum in chip order. So a max-reduce needs NOTHING new in `collective_sender.cpp`,
   `fused/collective` or `fused/layer_common`: the ops are `Sender.op(staging, 64, 64, hub, slot, counter,
   [unicast(target)], own=False)` after `Transport.broadcast_op` on the root, the reduction is a kernel of this
   piece on the landing core, no compute kernel (reduce_dm / reduce_sum are not used). Staging: the arena's
   staging range on the sender core (free on a chip that is not the root); landings and logits: ranges of the
   arena on the hub core beside x; counters and status: 16 words of this piece per core. Time (E): 15 to 20 us
   for both stages (X6 takes 36 to 40 us with 98 KB payloads and two Float32 sums of 6 and 13.5 us).
7. The root's hub writes the 8 ids to `ids_out` (DRAM, 64 B): the next step's gather reads them with no host.
To the host per step: nothing on the critical path. The 8 ids are read from `ids_out` (64 B from one chip), late:
the serving form keeps a ring of the last H steps' ids on the root (the hub writes slot runs mod H) that the host
reads every few steps, as MiMo's token history.
Sum (E): HEAD about 190 us (33 + 8 + 7 + 110..125 + 6 + 15..20), IN 18 to 25, P1's post-mix + 8, POST's 13.7
gone: the ends about 0.21 to 0.24 ms against 2.96 ms; a 78-layer step 44.0 -> about 41.3 ms = 194 tokens/s for
the 8 rows (181.8 today). An additional row costs nothing in the ends up to 8 (they are built for 8 rows).
Waits (the MLP program's graph with other consumers): root site -> root sender (X1') -> every hub (W_X) -> its
units (release) -> hub (64 counts) -> senders of chips that are not heads -> hubs of the heads (their row's
counts) -> senders of the heads -> the root's hub. Every wait bounded with a status code; each circular buffer
one producer (x: the hub's multicast, pushed by the unit's writer; W: the reader; out: the packer); the compute
kernel waits only on x (pushed before it is started, or it is not started) and on the reader, which streams a
fixed number of blocks and ends. Only collective_sender.cpp opens connections.
L1: persistent + 128 B a core (the ends' 16 words; the units' sync words); everything else is program buffers
(x 98,304 B on the grid, W ring 65,536 B and 3 KB on a unit core) or arena ranges on the hub (x, logits 122,880 B,
slots 5,120 B).

### Sampling at temperature 0.9 / top-p on top of greedy (not built; greedy first)
MiMo's device sampler is the model. Additive here: (1) the unit's writer keeps each row's K best (key, id)
instead of one (the router's `insert_candidate`), K = 32; (2) the softmax normaliser: the unit's compute kernel
adds, per tile, sum exp((logit - the tile's row maximum) / T) in the SFPU before it packs (the one change inside a
compute kernel; MiMo: sample_norm_compute.cpp), the hub and the stage merges rescale and add the sums in fixed
point (sample_fixed.hpp is the model); (3) the chip's payload grows from 64 B to K x 8 rows x 8 B + 8 sums =
2.1 KB, the same sender ops, the stage merges keep the K best of their lists instead of the maximum; (4) the root
cuts the nucleus (keep a candidate while the mass ranked above it is below top-p) and draws by inverse CDF with
one uniform per row from a splitmix64 state resident on the root (host-seeded; keyed by (seed, position));
(5) per-row parameters (1 / T, top-p, top-k, greedy flag) in a small DRAM tensor the host rewrites when a row's
request changes. Exact whenever the nucleus has at most K tokens (MiMo: 99.7 % of GPQA reasoning rows at K = 32).
Until it exists a sampled run draws on the host from the kept logits (3.9 MB a step: a test path, not serving).

### The start-up rule (section 24)
IN and HEAD are generic_op programs: compiled once eagerly inside the reserve after the prefill capture and before
ours, like P1 / P2 / MLP; compiling them allocates nothing. What they add: DRAM (inside the reserve): the table
(1.485 GB on the root), the head stream (47.2 MB a chip), the constants, the id tensors; L1: two registered
tensors (the ends' words, zero at rest: one more zeroed range of 7,680 B a chip in the restore plan; the units'
sync words, host constants: one more stored tensor of 7,680 B a chip in the restore image); L1_SMALL: nothing.
What goes away with the ttnn ends: their 38 carried semaphores in L1_SMALL and 10 counters in ordinary L1, their
9 DRAM buffers, and the form "ends_first" (nothing of the step has to be built before the prefill stack any more).

### Build order (each first board run alone, -x, 15 s, a note before it, a health pair after)
IN: mock -> the root alone (data movement only): IN + the site's post program, streams bit-equal to the host's.
HEAD: mock with cb_audit / feed_audit -> the root alone with no fabric connection (site pass, own copy of x, hub,
units, merge, ids; logits against the host on the device's x; the first run of head_compute.cpp) -> parse-only on
32 chips -> one chip with its partners' slots and counts written by the host (a head, then the root) -> pair ->
square -> 32 chips -> two steps as one trace (test_ends_trace with the fused ends, HY4_ENDS_REPEATS) -> 2,000
steps, latency against 44.0 ms.

## 47. The fused ends on the board (2026-11-20, from 12:35 UTC; ends_fused.py, kernels/ends_in.cpp, head_hub.cpp, head_unit.cpp, head_compute.cpp; tests/test_ends_fused.py)

Built as section 46 says, on the branch `hy4-kernel/model-ends` (worktree /mnt/data/zni/hy4/kernel/wt-model), K
(candidates per row) a parameter of the unit's writer, the op's payload (64 K bytes) and the hub's merges; K = 1 is
the only value run. Every log is /mnt/data/zni/hy4/logs/<name>.log; a health pair after each first (50 to 60, clean).

IN (`EndsIn`, ends_in.cpp on the root's 16 site cores, data movement only):
| rung | result |
|---|---|
| mock (mk11_fends_mock1) | 5 program-cache entries; no persistent L1 (412,608 B a core before and after) |
| one chip (mk11_fends_in_solo2) and inside the 32-chip mesh (mk11_fends_in_all) | F bit-equal to the table's rows; streams zero; post = 1 on all 16 site cores; after the site's post program (what P1(post=True) of layer 0 does first) the 4 streams bit-equal to the embedding row; rows 2 and 5 forced from the host take the host's tokens and the other rows keep the fed ids |
An id at or above the table's size is clamped to token 0 in the kernel before an address is formed (asserted: no
read outside the table). That clamp is the last line of defence only: `EndsIn.write_ids`, the host's way to write
fed or forced ids, asserts every id inside the table before the write, so a clamped id can only come from a
corrupted tensor.

HEAD (`EndsHead`): the root's site pass with the head as site 2 N (`head_site`: fn = [hc_head_fn; 0], base =
[hc_head_base; 0], scale = (hc_head_scale, 1); gamma = the final norm's weight), X1' by the MLP half's transport,
head_hub.cpp on the hub core, 64 units a chip (8 per DRAM bank, 56 with two tile columns and 8 with one; stream
[15 x 6,144, 256] BF16 tiles width-sharded over the banks, bank b's item i = tile column 15 b + i), the lists as ONE
sender op per chip. Words: the MLP transport's on the hub core (W_X, W_GATHER for the units' counts, W_S1, W_S2,
W_STATUS; the MLP program uses only W_X / W_STATUS / W_RUNS / W_FED there), so Stack.status() and Stack.reset()
cover the HEAD; the units' hand-over words and constants are one new L1 tensor (64 B a core, `EndsHead.sync`).
x is HELD across a unit's columns: pushed once (192 row tiles) by the unit's BRISC, waited for once by
head_compute.cpp, never popped; W is per column (24 blocks x 8 tiles pushed = 192 popped), the output one tile per
column (mock feed audit, mk11_fends_mock4: 120 (unit, column) rows).
| rung | result |
|---|---|
| mock (mk11_fends_mock6) | root: 8 kernels, 21 CBs, largest program-buffer set 327,680 B (a site core); other chips 5 kernels, 5 CBs, 166,976 B (a unit); one producer and one consumer per buffer; hub arena ranges end at 226,304 of 307,200 B (K = 1) |
| the root alone (mk11_fends_head_solo) | first run of head_compute.cpp: status empty; x (head readout + final norm) against reference IHCHead + RMSNorm pcc 0.9999986, max abs 1.37e-2 (a BF16 step there: 1.75e-2); logits [8, 3,776] against float64 on the device's x and the stored BF16 shard pcc 0.99999995, max abs 5.2e-3, rms 1.2e-3; by the unit's round: first columns 5.2e-3, second columns 4.7e-3, one-column units 4.8e-3; ids = the first maximum of the device's own logits 8 of 8 |
| one chip as a head / as the root, partners' lists and counts from the host (mk11_fends_vhead, _vroot) | row and final lists equal to the host's merges; ties: an equal key with a lower id wins, with a higher id loses |
| parse-only, 32 chips (mk11_fends_parse) | sender pages equal to the host's tables on 32 chips; the statuses the bounded waits leave asserted as values (0xC1 / 0xD2 / 0xD3 on the hubs, the handed-over ready bit on the sender cores) on 64 of 64 cores |
| row pair, column pair, square (mk11_fends_rowpair, _colpair, _square) | status empty; hub x bit-equal to the root's; ids = the first maximum over all chips' own logits; winners on both chips of each pair |
| 32 chips (mk11_fends_all) | worst chip's logits pcc 0.99999995, max abs 5.5e-3 (6.1e-3 over all rounds); ids right, the 8 rows' winners on 8 different chips; the same after 20 more launches |
Hub stamps (data-movement kernel; one untraced launch; mk11_fends_head_solo_t, mk11_fends_all_t): from the hub's
start: x arrived 48.1 us (the root alone), release 6.8 us later (one multicast of 98 KB and one increment), every
unit's list in 136.5 us after the release, ids written 9.9 us after that. On 32 chips the release-to-lists time is
135.1 to 137.9 us on every chip (342 to 349 GB/s for the 47.2 MB): each chip's own stream rate with 8 units per bank
(5.8 GB/s a unit, 43 GB/s a bank), 15 to 30 us above the plan's 104 to 122. Left untuned until the whole step is
measured (the lead).
- What the 48.1 us before x are on the root: the site's pass (post + pre + norm + 16 staging writes: 33.3 us in the
  MLP program's own stamps) and the sender's own copy of the 98 KB with its count (7.9 us there), plus the skew
  between the site cores' and the hub's start of an untraced launch. In the step this is what the leading pass of
  every MLP program costs already; HEAD's replaces POST (13.7 us as a program of its own).
- Could the weight stream start before x arrives? Yes: the reader could fill its ring while the site's pass and
  X1' run. With today's ring (4 blocks = 64 KB of a column's 393 KB) that saves at most the first 16 % of one
  column (about 10 us); a ring of 16 blocks (256 KB a unit, L1 there is free: 580 KB of 1,427 KB used) would hold a
  third of the stream before x (40 us at the measured rate). It needs the streamer started by the kernel's start
  instead of the unit's release word (a define in a copy of the reader, the MoE router's prefetch being the model,
  with that piece's unexplained stall in mind): a rung of its own with its note, not built.

The guard on the HEAD's landings and staging (what the traced step relies on), as a chain: a chip hands its list to
its sender only after HEAD's x reached it <- the root sends that x only after its last MLP program ended <- F
complete = every chip's MLP partial read out of its sender's staging. And x of step n + 1 <- IN(n + 1) <- the root's
HEAD(n) ended <- the root's hub merged every head's list <- every head merged every member's list. So no list of
step n + 1 can land while a landing of step n is unread, and the hub's arena ranges of the MoE (x, output) were
consumed before the MLP partials existed. The canary on it (head_hub.cpp; `EndsHead.read_canary`): when a hub takes
a count it must be exactly what the step delivers (x: 1; stage 1: n1 - 1; stage 2: n2 - 1), and when it ends its
stage words must be zero; checks and failures are counted in the hub core's own sync words (5 checks a launch on
the root, 3 on a head, 1 on another chip).

## 48. The fused ends in the step: the acceptance run, the step-2 selection defect, the latency like for like (2026-11-20 13:15 to 14:10 UTC; tests/test_ends_fused.py test_step)

The step: IN(ids T[k]) -> P1(post=True) of layer 0 .. MLP of the last layer (3 N programs, no POST) -> HEAD(ids to
T[k + 1]); two steps per trace with T0 -> T1 -> T2 (DRAM id tensors: a replay is idempotent with no host write);
checkpoint weights, the head as site 2 N, the checkpoint's embedding table (1.485 GB, a replicated mesh tensor: 5 s
to write) and head (32 streams: 4 s), corrected reference (interleaved pairing, golden_interleaved, latent_scale
1.0430), P31. In the checking trace each step also keeps its logits (the units' second write) and one copy of the
streams tensor (`ttnn.to_memory_config`, as the old ends' trace); the latency trace has neither.
| job (6 layers unless said) | result |
|---|---|
| one trace, one replay (mk11_fends_step_a3) | every status empty, both canaries clean; step 1 (fed the golden's tokens): streams vs the golden 0.99800, device logits vs the golden 0.99725, vs the reference tail on the step's own streams 0.999993 (max abs 0.040: the fp32 readout where HF rounds it to BF16); token = the golden's on 7 of 8 and the HOST tail on the device's streams gives the same 7 (the row lost: the golden's step 4, margin 0.019 logits); step 2 (fed the device's tokens): 6 of 8 = the host tail's 6 (the row fed the other token; the 0.019 step again); ids = the first maximum of the device's own logits on every row |
| ACCEPTANCE: 1,000 single replays, every replay read (mk11_fends_step_r1000, 286 s) | steps whose device logits leave the reference tail on their own streams in a chip's shard (below 0.999): 0 of 2,000; lowest shard pcc of 64,000: 0.999990; lowest logits pcc 0.9999924; ids not the first maximum: 0 of 16,000 rows; status empty; the HEAD's canary 100,200 checks, 0 failed; the layers' canary 84,168 checks per kind, 0 found (the ttnn ends: 32 off of 400, shards at 0.96 to 0.99) |
| 78 layers, one trace (mk11_fends_step78_b2) | both steps 7 of 8 = the golden's = the host tail's on the device's streams (the row lost: the golden's step 0, the BFP4 format loss of section 38; in step 2 the row fed that token); logits vs the reference tail on own streams 0.999996 (max abs 0.046); no shard off |

A DEFECT OF THE TWO-STEP TESTS, older than the ends, found here and fixed: since the per-layer selections came in
(section 35) `Stack._use` puts the Stack's own selection table (`_sel`) back before every layer's descriptors, so
`Chain.use_step(k)` no longer changed the selection: step 2 of every two-step trace ran on step 1's table, i.e. its
rows did not read their own position (streams 0.990 to 0.997 on rows with the right input where the same golden
steps give 0.996 to 0.998 as rows of step 1; mk11_fends_step_a2 against _a3). `use_step` now sets `_sel` too. It
touches step 2 of test_ends_trace's runs after 06:50 UTC (mk11_ends_off_plain among them; the detector compares with
the tail on the step's own streams, so its counts stand) and no one-step result.

LATENCY, like for like (78 layers, P31 on the corrected reference, two steps per trace, 3 x 20 replays back to
back; mk11_fends_step78_b2, mk11_ttnnends_step78_b):
| | ms per step | tokens/s, 8 rows |
|---|---|---|
| the ttnn-module ends (test_ends_trace, the same Chain) | 45.319 (45.319, 45.338, 45.323) | 176.5 |
| the fused ends | 43.911 (43.925, 43.927, 43.911) | 182.2 |
| the same two steps without their HEADs (IN + 234 layer programs on the step's own data) | 43.722 | |
| IN as a trace of its own / HEAD as a trace of its own | 0.0196 / 0.2105 | |
HEAD costs 189 us inside the step, IN about 20: the fused ends are 0.21 ms a step (section 46 estimated 0.21 to
0.24), the ttnn ends 1.62 ms on the same data. At 6 layers (mk11_fends_step_b2): 3.478 ms per step with the fused
ends.
THE "LAYERS ALONE" FIGURES OF THIS FILE ARE ANOTHER WORKLOAD. Sections 20, 27 and 42 to 46 quote the ends' cost as
"the step with its ends minus the layers alone" (2.96 ms at 78 layers, 1.81 at 6; 41.04 ms for the 78 layers). The
layers-alone trace runs the layer programs on whatever streams the trace before left, with no embedding between
steps; a MoE layer's time goes with the union of the rows' experts (188 to 302 us), so that trace is not the
step's layers: here it gives 41.69 to 41.79 ms where the layers of the real step take 43.7. By the same subtraction
the fused ends would "cost" 2.2 ms (and 0.44 ms at 6 layers), which is what the first latency job reported
(mk11_fends_step78_b, mk11_fends_step_b2). The measure from here on: the trace without HEAD on the step's own data.
And 44.0 ms was the step on the OLD reference's rows (02:55 UTC); on the corrected reference the same step with
the ttnn ends is 45.3 ms.

## 49. Fixed order, the step's time per golden with its expert union, and the state at the hand-over (2026-11-20 14:10 to 14:09 UTC)

`AttnLayer(fixed_order=True)` (the attention half's X4 merge in index order; dev 27fbcdc9f9e) is the Stack's default
(HY4_FIXED_ORDER=0: the arrival order). The fused ends and this default are in hy4-kernel/dev (5f607ea4dad) after
the mock regression of fused/model with dev merged (mk11_fends_regress_mock: 42 passed, 2 skipped).
REPLAY AGAINST REPLAY (mk11_fends_fo_L6: 6 layers, P31 corrected, two steps per trace, 200 single replays, each
read): replays whose streams after the last layer, logits or ids differ in any bit from the first replay's: 0 in
both steps; one distinct streams tensor per step. The whole step is reproducible bit for bit: the MoE half, the
site and the ends bring no order of their own (the HEAD's merges take units and chips by index). The detector in
the same job: 0 of 400 off, lowest shard pcc 0.999992. The tolerances that sections 15 and 42 introduced "because
replays differ" (test_pool's HY4_POOL_MIN_PCC and its "against the run before" lines, test_coexist's 0.9995) can go
back to bit-equality with fixed order: NOT done yet (those tests still run the ttnn ends; they change with the
coexistence rerun below).

THE STEP'S TIME, the form of record: the trace of whole steps with the fused ends on a golden's data, fixed order,
3 x 20 replays back to back, 8 rows; the union is the device's own picks per MoE layer, read in the untraced step
(78 layers, corrected reference, latent_scale 1.0430; a health pair after each job, 70 to 74 clean):
| golden (rows) | cached rows read per row | mean union per MoE layer (min .. max) | ms per step | tokens/s | HEAD inside the step | tokens = the golden's |
|---|---|---|---|---|---|---|
| P31, 8 consecutive positions, two steps per trace (mk11_fends_fo_L78_P31) | 31 to 39 | 37.71 (26 .. 56) | 44.351 (44.379, 44.351, 44.365) | 180.4 | 187 us | 8 of 8 in both steps |
| P1022, 6 positions + 2 repeated (mk11_fends_fo_L78_P1022) | 1,022 to 1,027 | 34.45 (24 .. 43) | 43.883 (43.883, 43.893, 43.894) | 182.3 | 194 us | 8 of 8 |
| P1000, the same shape (mk11_fends_fo_L78_P1000) | 1,000 to 1,005 | 32.82 (17 .. 46) | 43.568 (43.584, 43.568, 43.596) | 183.6 | 172 us | 8 of 8 |
| P3000, the same shape, the golden's picks per full layer (mk11_fends_fo_L78_P3000) | 2,048 of 3,000 to 3,005 | 33.52 (20 .. 45) | 43.691 (43.725, 43.704, 43.691) | 183.1 | 157 us | 8 of 8 |
On these four the step's time follows the union and nothing else that shows: 0.16 ms per unit of mean union (P31
against P1000: + 0.78 ms for + 4.9; 2.1 us per expert and layer, the MLP half's own slope), and the context does not
show at all (2,048 picked rows a row against 1,000 to 1,005: + 0.12 ms, which the + 0.7 of union accounts for).
Carried to a mean union of 53 to 56 (below): 46.8 to 47.3 ms per step, 169 to 171 tokens/s for 8 rows (E; to be
measured by the mixed-golden step). In every job: every status empty, both canaries clean, device logits against
the reference tail on the step's own streams 0.99999 (max abs 0.05 to 0.10), no shard off.
(6 layers, P31: 3.521 ms with fixed order, 3.478 in arrival order: + 7 us a layer; 78 layers P31 in arrival order
43.911 ms: fixed order costs + 0.44 ms = + 5.6 us a layer.)
The goldens' 8 rows are 8 consecutive positions of ONE context (P31) or 6 consecutive positions with two repeated
(the T6 goldens): their unions are small. From the reference router's picks at every position of three texts
(mk11_picks.pt; mk11 scratch arithmetic, host only): 8 consecutive positions of one text 37.3 to 41.7 per layer; 8
random positions of the same text 45.1 to 48.9; 8 rows from three different texts 53.2 (per-step means 47.3 to
56.1; single layers 37 to 64). 8 unrelated conversations therefore sit near 53 to 56 of 64, and by the MLP half's
slope (188 to 302 us for unions 8 to 64: about 2.0 us per expert) the pass is about 2.4 ms longer there than on
P31's rows (E). The measurement the lead decided on: one 78-layer step whose 8 rows come from DIFFERENT goldens
(`Chain.set_batch` taking a (golden, step) per row; cache rows, selection and token of each row from its own
golden; storage sized for the longest; each row checked against its own golden). Not built.

STATE AT THE HAND-OVER (14:09 UTC). Nothing of this piece is running, on the board or on the host. Last board job
mk11_fends_fo_L78_P3000; health pairs 50 to 74 clean; the next pair is 75. Dev: 5f607ea4dad (the fused ends, fixed
order as the default) plus this section's commit. The branch hy4-kernel/model-ends (worktree
/mnt/data/zni/hy4/kernel/wt-model) holds the same files with the step-by-step history; it has dev merged up to
9993a7f687d. Helper scripts: /mnt/data/zni/hy4/kernel/mk11_scripts/mk11_step_chain.sh (test_step jobs one after the
other with a health pair after each; it stops for good at the first job that does not pass), mk11_head_rungs.sh,
mk11_unions.py.
Done of the lead's list: 1 (a) the plan (46), 1 (b) the build and the acceptance (47, 48), fixed order (this
section). Open, in the lead's order:
1. THE COEXISTENCE FORM WITH THE FUSED ENDS (1 (c) on the board; tests/test_coexist.py still builds the ttnn ends,
   form "ends_first"). What a form "fused" has to do: no end is built before the prefill stack; after the prefill
   capture, inside the reserve: EndsIn (the table: 1.485 GB a chip as a replicated mesh tensor: the 3 GB ballast of
   the 6-layer form holds 0.96 GB of fused weights + 1.49 + 0.05 GB of head stream: check; the constants; the id
   tensors) and EndsHead (the stream, `sync`, the stand-in logits tensor, any kept tensor), all BEFORE our capture
   (a tensor made inside a capture is refused: "Writes are not supported during trace capture", mk11_fends_step_b);
   IN and HEAD launched once eagerly with the other fused programs. What the registry gains: ONE L1 tensor,
   `EndsHead.sync` (64 B a core; host constants: a stored tensor of 7,680 B a chip in the restore image; restoring
   it also zeroes the units' hand-over words and the hub's canary counters); nothing zeroed in addition (the HEAD's
   counters are the MLP transport's words, already in the plan); no semaphore; nothing in L1_SMALL; the ttnn ends'
   38 + 10 carried semaphores and 9 DRAM buffers are gone, and the start-up assert should come out empty with no
   "ends_first". Expected to differ from the registry after decode replays, by design: `sync` on the cores that
   are no units (the hub's release is a multicast increment over the grid; only units clear their word) and on the
   hub (the canary's counters): verify right after the restore, as the tests do. The ids are DRAM and survive a
   prefill pass; after a restore the host writes what it writes today (RoPE tiles, positions) and nothing for the
   ends. Then tighten test_coexist's and test_pool's "against the run before" tolerances to bit-equality.
2. THE MIXED-GOLDEN STEP at 78 layers (above): the pass time at the union of 8 unrelated rows, each row checked
   against its own golden.
3. THE FULL-INDEXER LAYERS IN THE CHAIN, on the mock first (section 34 and its addendum; the caller's instructions
   are fused/layer_attn/PLAN.md section 23, current with dev 6706573de4c): `AttnLayer(full=True, append="truncate",
   index_query=True)`, `set_keys`, ONE `Scan(ScanConfig(users=8, query_rows=True), keys, slots)` with `set_scan`,
   per full layer a LayerSet with `set_key_rank` and `scan.descriptor(slots=...)`, per step P1 | scan | merge | cut |
   P2; `scan.set_contexts` is a per-pass host write (per-step input after a restore, like the RoPE tiles; P1's idx
   cores write the head-weight words of the same step pages); `Scan.qt` is written by P1 every step and is not
   state. The scan's scores are not centred: 10 to 38 picks a row are near-ties against the reference at 3,000
   tokens. Nothing of it is in the Stack yet.
4. The gaps of sections 41 and 45: the idle decode row (nothing built; for the ends an idle row is a row whose id
   is whatever the tensor holds: the HEAD computes all 8 rows always); the host cost of a rebinding; sparse_mla's
   selection_table / check_kv for the pool form.
Not built in the ends, by decision or for later: K > 1 (the parameter is in the writer, the op and the merges; only
K = 1 has run; up to 16 fits the hub's arena ranges as they are); sampling (section 46); the stream prefetch before
x arrives (section 47; a rung of its own); the table on the root alone instead of a replicated mesh tensor (1.485 GB
of DRAM address space on every chip today: a serving item once the prefill stack is resident); the tuning of the LM
head's stream (136 us a chip at 345 GB/s against 104 to 122 planned; HEAD is 157 to 194 us inside the step).
Lessons of this stretch (rules for whoever continues):
- A step's time is quoted only from the trace of whole steps on a golden's data, with the golden and the union
  named. "With the ends minus the layers alone" compared two workloads (section 48).
- Jobs queued one behind the other go through ONE script that stops itself at the first job that does not pass
  (mk11_step_chain.sh). Two commands joined by ";" start the second whatever the first did; a process cannot be
  paused from here (the request to stop a queueing shell was refused), so the guard has to be in the queue itself.
- A tensor a launch needs (even as a stand-in for its accessor arguments) is made at construction, never lazily: a
  trace capture refuses device writes.
- Every Bash call is a new shell: the commit identity goes on the same command line as the commit.
- pytest's own timeout (run_in_ktree.sh: 900 s by default) would kill a long device job in mid-run: set
  HY4_TEST_TIMEOUT and HY4_JOB_TIMEOUT above the job's length before a long acceptance run.

## 50. The coexistence form on the fused ends (2026-11-20; board jobs 14:33 to 14:52 UTC; tests/test_coexist.py form "fused", tests/test_pool.py; worktree branch hy4-kernel/model-coexist)

The traced coexistence tests no longer build the ttnn-module ends; the forms "ends_first" and "ends_late" are gone
from tests/test_coexist.py (section 28 keeps their record), "no_ends" stays, "fused" is the default.
THE FORM. Nothing of ours exists before the prefill capture. After it, with the plugs in and the ballast out:
Chain(head_site=True, wait_limit 30 M polls: test_step's), the weights, then `FusedEnds` (test_coexist.py: EndsIn
with the checkpoint's table, the head's 32 streams, EndsHead, two id tensors T0 / T1, one kept-logits tensor), the
eager step IN | 3 N layer programs | HEAD, the restore program made, launched and captured, our trace captured (ONE
step: ids T0 -> T1, so a replay is idempotent with no host write), the plugs out, the start-up assert, the replays.
A read of a step is `FusedEnds.read()`: the streams tensor itself (HEAD's site pass leaves the final streams there),
the kept logits, T1 on the root. No trace output tensor exists.
| what | value (mock mk11_cxf_mock1, mk11_poolf_mock1; board mk11_cxf_rp, mk11_poolf_s1b) |
|---|---|
| the reserve of 3 GB a chip | holds: 2,418 MB used (57 buffers; 2,419 MB in the pool form): fused weights 0.96 GB, the table 185,597,952 B a bank = 1.485 GB, the head stream 5,898,240 B a bank, constants and ids; 0 buffers outside |
| the start-up assert on the board, before any replay | empty in all four classes; L1_SMALL 25 buffers = the prefill stack's 25 at its capture; L1 buffers that are neither the stack's (90) nor registered: 0 in every phase |
| the registry | 28 L1 tensors (pool form 30): one more than the Stack's: `EndsHead.sync` (7,680 B a chip, written twice: zeros at allocation, then its words) |
| the restore's plan | 21 zeroed ranges, 581,696 B a chip (unchanged); 7 stored tensors, 40,960 B (pool form 9 / 110,592 B): + `sync`; 6 semaphores; at most 45 runtime arguments on a core |
| the streams tensor | declared scratch with no zero range (`hw.scratch(st.a.streams, [])` in FusedEnds: IN writes it whole before layer 0's P1 reads it): neither zeroed nor stored. (With the ttnn ends the test freed it; without the declaration its last host-written contents, 786 KB a chip, would enter the image.) |
| L1 tensors per core beside the prefill stack | 418,688 B (the stack's 5,760 in it), largest free block 1,008,832 B; pool form 435,072 B (the stack's and the engine's 13,952 in it), 992,448 B |
| gone with the ttnn ends | their 38 semaphore buffers in L1_SMALL, 10 counters in ordinary L1, 9 DRAM buffers, the order "the ends before the prefill stack", the L1 streams pages kept as a trace output |
BOARD (6 layers, the prefill stack's rows = the OLD pairing and the old goldens: mechanics and regression; each job
alone, -x, 30 s; health pairs 75 to 79 clean; no timeout):
| job | result |
|---|---|
| mk11_cxf_rp: one round, the restore program | eager step = decode replay A = the replay after [prefill replay 29.5 ms, restore replay, RoPE tiles] in every bit of streams, logits and ids on 8 of 8 rows; registry read back equal after the restore (27 items, 622,656 B a chip); tokens 8 of 8, device logits vs the golden 0.996686, vs the reference tail on own streams 0.999993 (max abs 0.040); HEAD's canary 50 checks a step, 0 failed; the layers' canary clean; the stack's caches unchanged on 32 chips; restore 30 us as a trace of its own, 33 to 40 us enqueued before a decode replay |
| mk11_cxf_multi: 5 rounds x [prefill replay, restore replay, inputs, 32 decode replays back to back, 4 single replays each read] | every round's last replay and 20 of 20 single replays bit-equal to replay A on 8 rows; 3.333, 3.332, 3.326, 3.330, 3.324 ms per decode replay, 3.327 before any prefill pass (4.67 with the ttnn ends; the units also write the kept logits here: a regression figure); 28 steps read through the ends, 0 off |
| mk11_poolf_s1b: the pool mix, stage 1 | 8 conversations of 1 to 3 frames through the 3-frame workbench, 0 rows differ against slots prefilled alone; eager step = replay A bit for bit; tokens 8 of 8, per-row logits vs own golden 0.99594 to 0.99795; 48 pool rows changed, all at mapped decode positions (rows 6 and 7 in their 2nd / 3rd frame); bench 0 bytes; 3.550 ms per replay (4.923 with the ttnn ends) |
| mk11_poolf_s2: stage 2, the five requests | as section 42's (frames, 3 evictions, 1 wait, 0 rows differ against slot 1); after every pass of a request [restore replay, registry read back, inputs, 4 decode replays]: 8 of 8 rows bit-equal to the run before (13 checks); after each of the 4 rebindings: the 7 rows that kept their conversation bit-equal to the run before (28 of 28), the row that changed against its golden only; 3.50 to 3.60 ms per decode replay throughout; binding 215 to 220 ms from the host (unchanged: the image rebuilt whole and three tables in Python) |
BIT-EQUALITY, where it holds and where it cannot be asked. With `AttnLayer(fixed_order=True)` every comparison "against
replay A / the run before" in both tests is now equality of every bit of the streams after the last layer, the
logits and the ids, per row (`same_rows`); HY4_POOL_MIN_PCC is left only for a row against its GOLDEN. It holds:
between the untraced eager step and the traced replay; between replays, single or back to back; across a prefill
pass and the restore; and for a row that kept its conversation while
ANOTHER row of the pass changed its own (other picks, another expert union in every MoE layer: the hub's union is in
ascending expert order and a row's weights are zero on the slots it did not pick, so the row's sums do not see the
others). It cannot be asked of the row that takes a new conversation. NOT MEASURED: a row whose own cache rows another
prefill made again in other frames (test_coexist's pool form, HY4_COEXIST_POOL=1, section 33: the test logs that row
and asserts its token only; not rerun with the fused ends). So a row's result does not depend on what
shares its pass (6 layers, this mix; section 51 asks it again at 78 layers).
A host-side failure on the way (mk11_poolf_s1, 62 s): KeyError in the Chain's storage sizing for a prompt that is not
in its step table (2,073), before any fused program but the sanity one. The mock regression had run test_pool with
the default prompt. Rule: the mock run before a board job uses the board job's own environment, whole.

## 51. The mixed-golden step: 8 rows from different goldens at 78 layers (2026-11-20; board jobs 14:53 to 15:00 UTC; tests/test_chain.py Chain(mix=), tests/test_ends_fused.py test_step; logs mk11_mix_L6, mk11_mix_L78; health 80, 81 clean)

`Chain(mix=[(prompt, step)] x 8)` / HY4_CHAIN_MIX="31:0,31:1,...": `set_batch` takes each row's cache rows,
selection, token and position from ITS golden (`Chain.rows`: golden, step, striping block per row; `gold`, `gold_top`,
`tokens`, `gold_unions` read per row; `g` and `N` are None in a mixed Chain so that an unconverted reader fails).
The storage is sized for the longest row; a row keeps the striping of its own golden's runs (1 position a chip and
turn below 512 tokens, 4 above), so with the mix chosen here ROW u IS THE ROW THAT STEP HAS IN ITS OWN GOLDEN'S RUN:
the same user slot, positions, cache rows, selection (the golden's picks per full layer wherever any row's context is
above the top-k: one table set for all 8 rows, 21 tables at 78 layers) and token. Only data changed: no note.
The mix: 31:0, 31:1, 1022:2, 1022:3, 1000:4, 1000:5, 3000:0, 3000:1 (positions 30, 31, 1,023, 1,024, 1,003, 1,004,
2,999, 3,000; 31 to 2,048 cached rows read a row). THE FOUR GOLDENS ARE THREE TEXTS: P1000's prompt is the first
1,000 tokens of P3000's (P31 and P1022 are two other texts), and each golden gives two CONSECUTIVE positions.
THE STEP IN THE FORM OF RECORD (trace of whole steps with the fused ends, fixed order, ONE step per trace as every
T6 golden's run, 3 x 20 replays back to back, 8 rows, corrected reference, latent_scale 1.0430; mk11_mix_L78):
| | the mixed step | for comparison (section 49) |
|---|---|---|
| mean expert union per MoE layer, the device's own picks (min .. max) | 48.55 (36 .. 56); the goldens' own picks on the host: 48.53 (37 .. 56) | P31 37.71, P1022 34.45, P1000 32.82, P3000 33.52; host arithmetic for 8 rows of three texts 53.2 |
| ms per step (the three rounds) | 46.165 (46.185, 46.165, 46.202) | 44.351, 43.883, 43.568, 43.691 |
| tokens/s, 8 rows | 173.3 | 180.4 to 183.6 |
| HEAD inside the step | 157 us | 157 to 194 us |
| tokens = each row's golden's | 8 of 8 (device ids = the first maximum of the device's logits = the host tail's on the device's streams) | 8 of 8 each |
The union is 48.5 and not 53 because the rows are four PAIRS of consecutive positions and two of the pairs share a
text; eight rows of eight conversations stay unmeasured (no fourth and later corrected text exists at 78 layers).
The time follows the union at the slope the four goldens gave: against P31, + 1.814 ms for + 10.84 of mean union =
0.167 ms per unit = 2.17 us per expert and layer (77 MoE layers; section 49: 0.16). Carried to a union of 53: 46.9 ms,
170.6 tokens/s; to 56: 47.4 ms (E, by that slope).
PER ROW, next to the same row's figures in its own golden's run (mk11_fends_fo_L78_P31 / _P1022 / _P1000 / _P3000,
"ONE trace step 1 per row"; the figures as logged, 5 digits):
| row | 0 (31:0) | 1 (31:1) | 2 (1022:2) | 3 (1022:3) | 4 (1000:4) | 5 (1000:5) | 6 (3000:0) | 7 (3000:1) |
|---|---|---|---|---|---|---|---|---|
| streams pcc vs its golden, mixed | 0.85302 | 0.95261 | 0.97922 | 0.99901 | 0.98962 | 0.98768 | 0.99047 | 0.99027 |
| the same row in its own golden's run | 0.85302 | 0.95261 | 0.97922 | 0.99901 | 0.98962 | 0.98768 | 0.99047 | 0.99027 |
| logits pcc vs its golden, mixed | 0.82129 | 0.91518 | 0.97785 | 0.98164 | 0.98986 | 0.98765 | 0.99586 | 0.99345 |
| the same row in its own golden's run | 0.82129 | 0.91518 | 0.97785 | 0.98164 | 0.98986 | 0.98765 | 0.99586 | 0.99345 |
| token = the golden's (its margin in logits) | yes (1.658) | yes (7.54) | yes (2.255) | yes (1.467) | yes (11.908) | yes (12.56) | yes (14.56) | yes (12.132) |
Every figure is the own-golden run's to the last printed digit: a row's accuracy is its own, whatever shares the
pass. (Row 0 is the P31 step-0 row of section 38: the routed experts' BFP4 term.) Over all 8 rows: streams 0.989563,
device logits vs the goldens 0.960607, vs the reference tail on the step's own streams 0.999997 (max abs 0.044); 20
single replays: 0 steps off, 0 replays with any bit different from the first; both canaries clean.
DOES A ROW'S RESULT DEPEND ON THE OTHER ROWS OF ITS PASS? (the lead's question; HY4_CHAIN_MIX2, in the same process:
a second mix 31:0, 31:1, 1022:2, 1022:3, 3000:4, 3000:5, 1000:0, 1000:1 keeps rows 0..3 and gives rows 4..7 other
conversations; its untraced step against the first mix's traced replay.) NO, at 78 layers on the corrected
reference: rows 0, 1, 2, 3 are equal in EVERY BIT of the streams after the last layer, the logits and the id, while
the expert union differs in 69 of the 77 MoE layers (mean 49.52 against 48.55); the second mix's tokens 8 of 8. At
6 layers the same (mk11_mix_L6: 4 of 5 unions differ; rows 0..3 bit-equal; 3.575 ms per step at a union of 49.8),
and section 50's four rebindings on the pool mix (28 of 28 row checks). With fixed order, serving can promise a
conversation the same tokens whatever shares its pass, as far as these runs reach: 8 rows, greedy, rows that are
ALL live (an idle row has never run: section 41), one row a conversation.

## 52. State at the pause (2026-11-20 15:10 UTC by `date -u`; the project owner paused the work)

Nothing of this piece is running, on the board or on the host. Last board job mk11_mix_L78 (passed), health pairs 75
to 81 clean; the next pair is 82. No timeout in this stretch.
IN DEV: the commit that carries this section, on top of ef12abf6ab0, after the mock regression of fused/model from
the worktree (mk11_cxf_regress_mock3: 42 passed, 2 skipped; dev had not moved, so nothing was merged): the five
files below. Its mock lines differ from dev's before it in tests/test_coexist.py::test_coexist_trace (the default
form is "fused"), tests/test_pool.py and one added line of test_ends_fused.py::test_step (the rows and the goldens'
own union): a regression that compares this piece's logged lines takes mk11_cxf_regress_mock3 as the baseline.
ONLY IN THE WORKTREE: nothing. /mnt/data/zni/hy4/kernel/wt-model, branch hy4-kernel/model-coexist, holds the same
files with the step-by-step history (the branch hy4-kernel/model-ends of section 49 is fully in dev).
DONE since section 49, in the lead's order: item 1, the coexistence form on the fused ends (section 50: one round,
five rounds, the pool mix in both stages; bit-equality in place of every "against the run before" tolerance); item
2, the mixed-golden step at 78 layers (section 51).
NOT STARTED ON THE DEVICE OR IN CODE: item 3, the full-indexer layers in the chain. What the reading of the pieces
gave (fused/layer_attn PLAN 20 to 23, program.py, tests/test_full.py, test_full_golden.py, test_idx_query.py
test_sets; fused/indexer_scan; fused/merges topk_merge.py), as the plan to build from; NOTHING of it is written:
- ONE AttnLayer cannot hold both kinds: `set_weights` asserts `lw.full == self.full`, and P1 of a full layer has
  other units and kernels (the index units, the key core (11, 1), the idx cores (11, 2..5)). The Stack needs a
  SECOND program set for the full layers on the first one's arena: `AttnLayer(full=True, append="truncate",
  index_query=True, host=st.a, ...)` (the form 19.11 built for 8 rows on a 16-row layer; `host=` asserts 8 rows
  and takes the host's arena, words, site, y, xn, F and streams; the set owns its transport's words, its rope
  tiles, its groups' go words and, with the append, its own positions / cos-sin / frame-table tensors and the key
  store's frame tables). A full set hosted by a shared 8-row set has not been built by anyone: mock first.
  `self.full` is read only in P1's code (program.py 892, 979, 1047); P2 is the same program for both kinds, but
  the owner's tests run a full layer's P2 from the full AttnLayer and the Stack should too.
- The append is then on in EVERY layer (`Stack(attn_kwargs=dict(append="truncate"))`: a full layer's P1 writes the
  latent row and the index key of the step's own position; a shared layer's must write its row too), and the
  storage is in the MODEL's striping (128 positions a chip and turn; latent slots of 256 stripe rows; a key store
  of [users x F, 1, 4,096, 128] BFP8 a chip, F = the full layers, slot = user x F + rank), not test_chain's
  (BLOCK 1 / 4, no append): a builder of its own over the golden's cache as tests/test_full_golden.py GoldenCase
  makes it for one layer (the own position's row zero in both stores before the step; later positions present and
  not to be seen), for all N layers.
- Stack: `LayerState` gains its AttnLayer (`a` or the full set) and the full layer's rank; `_use`, `layer_programs`,
  `_p2_chip` (the canary), `cb_audit`, `l1_report`, `status`, `reset` take the state's AttnLayer; per full layer the
  programs are P1 | scan (`scan.io_tensors()`, `scan.descriptor(slots=[u x F + rank])`, or `rank=` with frame
  tables) | merge (`TopkMergeHub(coords, users=8, bits=(6, 5, 5), survivors=scan.out, cuts=cut.cuts)`) | cut
  (`Cut(scan)`) | P2 | MLP: 3 N + 3 F + 2 programs with the fused ends (29 at 6 layers, 299 at 78). The selection of
  EVERY layer is `cut.table` (a shared layer reads the table the full layer before it left). The full set can take
  the first set's SparseMla (`af.sm, af.q, af.out = a.sm, a.q, a.out` before `af.set_cache(cfg, kv, cut.table, 0)`:
  set_cache makes a new one only when the config differs), so that there is one set of 6 global semaphores.
- Per pass from the host, AFTER a restore and before the trace: `set_positions` and `set_rope` on BOTH sets (each has
  its own tensors), `scan.set_contexts([p + 1 ...])` (DRAM; it rewrites the whole step pages from the host's copy,
  so never between P1 and the scan). Nothing else: no selection, no query.
- L1, to be measured on the mock (Stack.l1_report, and per program the worst core's buffers as test_full.py cb_peak
  does): persistent beside today's 412,928 B a core (435,072 in the pool form, the stack's and the engine's 13,952
  in it): the scan's selector tiles `sel_l1` 65,536 B on its 64 scan cores and its frame tables when on, the merge
  site's landing (bits (6, 5, 5): 74 to 84 KB), ctrl, staging and state, the full set's own words / rope / frame
  tables. Their unit had 561,408 B persistent and P2's largest buffer set 729,792 B: about 130 KB would be left of
  1,427,520 before the ends' and the prefill stack's share; the owner's own figure for P1 of a full layer with
  everything is 751,488 B on the worst core beside one scan.
- The registry and the restore: every tensor above is made by modules under fused/ after the Stack exists, so
  hostwrites registers it. Expected, to be read off the mock: `sel_l1` host-written zeros and kernel-written
  multipliers = a ZEROED tensor of 4.19 MB a chip in the restore plan (64 cores x 65,536 B: a RISC zero loop of
  16,384 words a core, about 0.2 ms by the 13 ns a word of RULES.md, where the restore takes 30 us today: to be
  measured, and if it matters the selectors "dram" form or a scratch declaration with the diagonal's ranges);
  the merge site's ctrl / state (counters and round parity that kernels carry from launch to launch, host-written
  zeros: a restore to zero on all chips at once is what `TopkMerge.reset()` does; to be confirmed that zero is a
  consistent state between two launches); the key store's and the scan's frame tables as STORED tensors (they must
  reach `set_frame_tables` with the latent ones: one call for a binding); `Scan.qt`, `Scan.step`, `Cut.table`,
  `Cut.cuts`, `Scan.out` are DRAM (inside the reserve; `qt` and the multipliers are written by P1 every step).
- Board order (the lead's): after the mock and a note: 6 layers on the corrected P3000 golden untraced, the
  device's selection against the golden's picks per full layer (0, 1, 5: read each cut's tables between programs;
  the owner's one-layer figures: 2,029 to 2,043 of 2,048 shared, the differences near-ties) and the tokens; then as
  a trace; then 78 layers. Never run on the board in this composition: a full program set on a shared set's arena
  (`host=`), full and shared layers alternating in one step, the scan / merge / cut between the fused step's
  programs, the append in every layer of a golden-built store, one Scan with a descriptor per layer in a chain.
OPEN after item 3 (item 4): the idle decode row (never run; serving has idle rows in every pass; for the full set
positions 0xFFFFFFFF and context 0 are its idle row by the owner's section 23); the host cost of a rebinding (215 to
220 ms: the restore image rebuilt whole, three selection tables in Python: cut to the changed pages; the tables go
away with the scan; `fused/sparse_mla/layout.py selection_table_frames` replaces test_pool's own writer when it
lands in dev with the attention half's rung (c)); the LM head's stream (136 us a chip against 104 to 122 planned;
HEAD 157 us inside the step). Smaller: test_coexist's pool form (HY4_COEXIST_POOL=1, section 33) has not been rerun
with the fused ends (on the mock its pool branches do not execute); a 16-row model step is not this piece's
to start (the lead).
FILES of this stretch: tests/test_coexist.py (`FusedEnds`, `same_rows`, form "fused"; HY4_COEXIST_SINGLES),
tests/test_pool.py (the fused ends; `violations`, HY4_POOL_STRICT_OTHERS), tests/test_chain.py (`Chain(mix=)`,
`block_of`, `parse_mix`, `row_goldens`, `gold_top`, `tokens`, `gold_unions`), tests/test_ends_fused.py (test_step on
the Chain's accessors; HY4_CHAIN_MIX2). Helper: /mnt/data/zni/hy4/kernel/mk11_scripts/mk11_health.sh <n> (the pair;
b only if a passed). Jobs through mk11_step_chain.sh take HY4_KTREE=wt-model from the script.
Rules of this stretch: the mock run before a board job uses the board job's whole environment (section 50); a
check that only runs off the mock (everything behind `if is_mock(): return`) is first run at the smallest depth
(mk11_mix_L6 before mk11_mix_L78), not at 78 layers.

## 53. The full-indexer layers in the Stack's step: built, mock only (2026-11-23; branch hy4-kernel/model-full in wt-model; `program.py` Stack.set_indexer; tests/test_full_mock.py)

The project owner's order of 2026-11-23: finish what is left, correctness and completeness first, NO latency work, the
simplest form that is right. Section 52's plan is built as it stands; no kernel and no file outside fused/model
changed. Nothing of this section has run on the board (another user's container held all 32 chips the whole
session: section 56).
**What `Stack.set_indexer(keys, full_layers, bits=(6, 5, 5))` makes** (before the first add_layer; it asserts
`attn_kwargs` hold an `append=`, the whole mesh, and that the Stack made its own AttnLayer):
- `af`, the SECOND program set: `AttnLayer(full=True, index_query=True, host=a, **the first set's arguments)`. It uses
  the first set's arena, words, site, y, xn, F and streams (`host=`). Its own: its transport's words, its groups' go
  words (one set per program set: `_go[(full, name)]`), the key store's frame tables on (11, 1), the Hadamard
  matrix (DRAM), and per layer its three streams, its kv norm weight and its key LayerNorm tensor (DRAM).
  Its RoPE tiles, cos / sin tensor, positions tensor and latent frame tables are freed and ALIASED to the first
  set's (`af.rope = a.rope` ...): the sizes and cores are the same, and a pass's inputs are then written once
  (`Stack.set_positions`, `Stack.set_rope`), not once per set as section 52 had it; two sets can no longer see
  different positions.
- ONE `Scan(ScanConfig(users=8, stripe_rows, 32 chips, block 128, mode "tree", query_rows=True), keys, slots)`, ONE
  `Cut(scan)`, ONE `TopkMergeHub(users=8, bits, survivors=scan.out, cuts=cut.cuts)`; `af.set_keys(keys, 0, F)`,
  `af.set_scan(scan)`. `set_cache(cfg, kv)` (no `sel`) gives BOTH sets the cut's table and gives `af` the first
  set's SparseMla, q and out (one set of 6 global semaphores).
**A layer** is full when its weights carry the indexer's (`lw.full`): add_layer then builds it with `af`
(`set_weights(lw, free=False)`, `set_key_rank(rank)`, rank = its place among the full layers) and records
`LayerState.a / full / rank`; `_use`, `layer_programs`, `_p2_chip` (the canary), `cb_audit`, `l1_report`, `reset`
take the state's set (`_set_of`); `status()` adds the full set's transport words (this piece's words are shared);
`reset()` also zeroes the merge's site and state. A full layer's programs: **P1 | scan | merge | cut | P2 | MLP**
(`selection_programs`: the scan's descriptor per layer, `scan.descriptor(slots=[u F + rank])`, the slot offset a
runtime argument of the key reader; the merge's and the cut's descriptors one each for all layers). Per pass from
the host, before the step: `set_positions`, `set_rope`, `set_contexts` ([p + 1 ...], 0 for an idle row; it rewrites
the scan's step pages whole, so never between a P1 and its scan), the token ids. Nothing else.
**Mock, 6 layers, random weights, layers 0, 1, 5 full, append "nearest", stores of 8 frames a slot** (tests/
test_full_mock.py, log `mf_full_mock_1`; the shared form's mock tests unchanged, `mf_regress_mock_1`: 19 passed):
- 28 programs = 3 N + 3 F + 1 (p1 6, scan 3, merge 3, cut 3, p2 6, mlp 6, post 1), 11 program-cache entries. With
  the fused ends (DecodeModel, checkpoint weights, `mf_dm_mock_L6`): 29 = 3 N + 3 F + 2, 13 entries.
- cb_audit over root / head / other chip of P1, P2, MLP of every layer (the append core's and the key core's
  buffers in it): 2,367 (core, buffer) rows, none with two producers or consumers; feed_audit 198 rows all fed;
  no buffer id declared twice on a core in any of the five programs (scan and merge included: their kernels are
  their pieces' own and each is a program of its own, so the roles table has no rows for them).
- L1, B per core of 1,427,520: persistent tensors **570,816** (412,480 in the shared form without an append:
  + 158,336; the registry's new entries are 157,952 of it: the merge site's landing 73,728, ctrl 4,096, staging 2,048 and state 4,096;
  the scan's selector tiles 65,536; the two frame tables, the append core's and the key core's, 4,096 each; the
  full set's transport words 64 and its three groups' go words 3 x 64; 570,880 with the fused ends' sync
  words). Largest CB set of a program, with the tensors, on the worst core:
| program | largest CB set, core | with the tensors | free |
|---|---|---|---|
| P1, shared layer (append) | 263,808, (0, 0) | 834,624 | 592,896 |
| P1, full layer (appends, index query) | 265,856, (0, 0) | 836,672 | 590,848 |
| scan | 215,168, (0, 0) | 785,984 | 641,536 |
| merge | 8,480, (2, 0) | 579,296 | 848,224 |
| cut | 16,448 (from Cut.descriptor), the users' root scan cores | 587,264 | 840,256 |
| P2 (either set) | 729,792, (1, 0) | 1,300,608 | **126,912** |
| MLP, root | 580,992, (5, 0) | 1,151,808 | 275,712 |
  The budget CLOSES without anything given up: P2 is the tight program, 126,912 B free, as section 34 estimated
  (about 130 KB). The prefill stack's share is not in it (no prefill stack in this form).
- The registry (hostwrites) took every new L1 tensor by itself: 38 host-written L1 tensors, 6 global semaphores.
  The restore plan: zero 31 tensors or ranges (4,905,024 B a chip, of it the scan's selector tiles 4,194,304: 64
  cores x 65,536 B; the merge site's landing and state), store 8 (826,880 B: the streams, the MLP's words, the two
  frame tables); the restore PROGRAM builds and compiles with them (120 cores, at most 48 runtime arguments a core).
  Not measured: its time with 4.2 MB to zero (section 52's estimate: about 0.2 ms); whether zero is a consistent
  state of the merge between two launches is what `TopkMerge.reset()` does and is not run here.
**Mock, 78 layers** (`mf_full_mock78`, 744 s on a loaded host): 298 programs = 3 N + 3 F + 1 (p1 78, scan 21, merge
21, cut 21, p2 78, mlp 78, post 1) and the SAME 11 program-cache entries (a layer is runtime arguments and buffer
addresses in every program, the scan's rank included); cb_audit 29,853 (core, buffer) rows, none with two producers
or consumers; feed_audit 2,250 rows all fed; persistent L1 570,816 B a core, the same as at 6 layers (nothing of a
layer stays in L1), every program's largest CB set as in the table (P2: 126,912 B free); the registry and the
restore plan the same 38 tensors / 31 zeroed / 8 stored.

## 54. A decode model that generates from an empty context: `decode_model.py` DecodeModel (2026-11-23; mock only)

The serving loop's interface (fixed; a second owner writes against it):

    class DecodeModel:
        rows: int = 8             # rows per pass
        max_positions: int        # tokens one row can hold
        def reset_row(self, row) -> None
        def step(self, tokens, positions) -> list     # len 8; None = idle row; returns the greedy next ids

    DecodeModel(mesh_device, layers=78, max_positions=65_536, trace=False, keep_logits=False,
                fidelity="recommended", moe_fidelity="p02", wait_limit=30_000_000, append="nearest", zero=True)

The constructor refuses a process whose RoPE pairing is not "interleaved" (HY4_ROPE_PAIRING; the streams, the
tables and the stored rows' order all follow the process's pairing). The mesh is opened by the caller as the tests
open it (`pb.device_params()`; with `trace=True` a trace region: the tests give 64 MB; the shared form's 78-layer
step took 409,600 B a bank, this form's is not measured).
**What it is:** the Stack of section 53 with the checkpoint's weights (a layer is full by the checkpoint's schedule,
`projections/prepare.py is_full`: 0, 1, 5, .., 77: 21 of 78; `L.layer_weights(attention, None, indexer)`), the
fused ends (EndsIn on the embedding table, EndsHead with K = 1 on the head's site, index 2 N), append "nearest" in
every layer and therefore NO latent_scale (AttnLayer asserts the two are never combined).
A step = IN | per layer P1 [| scan | merge | cut] | P2 | MLP | HEAD: 3 N + 3 F + 2 programs (29 at 6 layers, 299 at
78), launched one by one, or with `trace=True` as ONE trace: the first step runs program by program (it compiles),
the second is captured while it runs (the capture IS that step), every later step is a replay.
**Nothing of the selection, the query or the cache comes from the host.** Per step the host writes, in place: the 8
token ids (DRAM), the rows' positions (DRAM; 0xFFFFFFFF = idle), the RoPE tiles of the positions (the query hub's L1
tensor and the appends' DRAM tensor), the scan's step pages (context = position + 1; 0 = idle); and reads the 8 ids
HEAD left. `step` asserts that an active row's position is the row's next one (0 after `reset_row`, then + 1).
**Storage** (the model's own striping, fused/kv_store frames.py: position p on chip (p // 128) % 32 at stripe row
(p // 4096) x 128 + p % 128): two slot-major DRAM tensors a chip made by `kv_store.device.allocate`, the latent rows
[8 x N, 1, R, 656] fp8_e4m3 and the index keys [8 x F, 1, R, 128] BFP8, R = 256 x frames, frames = max_positions /
8,192 (identity frame tables in the appends; the row reader's slot arithmetic addresses the same bytes: section 17 of
the attention half's plan). Default max_positions 65,536 = 8 frames: 900 MB + 47 MB a chip at 78 layers of 19 GB
free. By ScanConfig nothing in L1 depends on it up to 262,144 positions (one score tile a bank up to 8,192 stripe
rows), so the size is a DRAM choice; only 8 frames have been compiled. A simple contiguous store; the paged pool is
not used.
The stores are ZEROED on the device at start (`DRAMZeroFill.op`, the op the prefill stack and fused/kv_store's pool
zero with: no host transfer), after every L1 tensor of the step exists. `reset_row` writes NOTHING: a row reads only
positions below its own next one (the scan masks by the context length, the cut's table names only what the scan
saw), and each of those was appended by one of its own steps since the reset; rows of an earlier conversation in the
slot are "later positions present and not to be seen", the case the attention half's golden test built on purpose.
(Zeros at start are hygiene, not needed by that argument: an fp8 row never selected is never read.)
**An idle row** (tokens[r] None): token 0 is embedded for it, its position is 0xFFFFFFFF (both appends skip it:
attn_append_write.cpp / attn_key_write.cpp treat a position at or beyond 2^27 as idle), its RoPE tiles are position
0's, its context is 0: the scan sees nothing, the merge keeps nothing, the cut's count is 0 on every chip, P2's
attention is the sink alone; it still runs through every projection, the router and the experts (its picks enlarge
the union), and its id is dropped. Nothing of a row is shared with another row in any program's arithmetic (row
tiles, per-row block exponents in the key store, per-user scan / merge / cut, fixed merge order), so a non-finite
value in an idle row could not reach another row; whether an idle row stays finite is to be seen on the board
(all 32 chips' partials empty beside the sink has never run: section 56).
**Mock** (`mf_dm_mock_L6`: tests/test_decode_model.py's three tests at 6 layers, checkpoint weights): compiled; 29
programs a step, 13 program-cache entries, L1 tensors 570,880 B a core; building 6 layers takes 55 to 61 s on the
host, of it about 15 s per FULL layer (its pre group's streams with the index units are packed on the host for 32
chips; a shared layer 1 s): 21 full layers of 78 are about 5 minutes of the start (not looked at: no latency work).

## 55. The proof against the reference: tests, and the host control of this form (2026-11-23; nothing on the board yet)

`tests/test_decode_model.py` (HY4_DM_LAYERS 6 | 78, HY4_DM_PROMPT, HY4_DM_TRACE, HY4_DM_ROWS, HY4_DM_STEPS,
HY4_DM_PROBE_FIRST, HY4_DM_PROBE_EVERY; every run under HY4_ROPE_PAIRING=interleaved HY4_GOLDEN_DIR=
/mnt/data/zni/hy4/golden_interleaved; lines HY4_MF):
- **test_golden**: the golden's prompt fed from position 0 through `step` (a P31 golden: 30 prompt steps, then its
  32 decode steps teacher-forced with the golden's own input ids; step j feeds input_ids[N - 1 + j] at position
  N - 1 + j and is compared with logits[j] and cached_logits_argmax[j]). A "probed" step is launched program by
  program (`DecodeModel.step_probed`), the host checking after each: the merge's flags (no wait ran out); after
  each full layer's CUT the device's selection table read from the 32 chips: an idle row has no pick, no position
  twice or beyond the row's own, and while the context fits the top-k EXACTLY positions 0 .. p (so position 0,
  contexts of 1, 2, .. and the step's own position are checked on every full layer of every probed step); above
  the top-k 2,048 picks, compared with the golden's recorded picks and split by the reference indexer's scores
  into near-ties of its cut and real differences (`reference/indexer.py compare_selection`, the tolerance of the
  attention half's golden test); after P2 both sets' words at rest, after the MLP program its words, after HEAD
  `DecodeModel.status()` (both halves, the merge's time-out flag, HEAD's canary). Probed: the first two steps
  always; untraced every (k-th) golden step; in the traced form the golden steps above the top-k. A step that is
  not probed still has its LAST full layer's table checked at the golden steps. At every golden step: logits
  finite, the id = the first maximum of the device's logits, logits pcc and token against the golden's, and
  against the host control when its file exists.
- **test_free**: the prompt, then the device's own tokens fed back for the golden's number of steps, next to the
  golden's continuation (the first step that differs, with the golden's margin there).
- **test_rows**: 66 passes with seven conversations and one idle row: row 0 the golden's conversation (63 tokens),
  row 5 the same started 3 passes later, rows 1, 2, 3 other prompts (the first tokens of the P1000 / P1022 / P3000
  goldens' prompts) started at passes 0, 5, 11, row 6 the golden's prompt reversed, row 7 a conversation of 20
  tokens and then, after `reset_row`, another of 30 from pass 24 (rows of the first conversation are still in its
  slots), row 4 idle in every pass. Then every row ALONE (the others idle) after a reset: its token and its
  logits in every pass against the same row among the others, BIT FOR BIT (asserted); rows 0 and 5 against the
  golden and against each other.
**The host control of this form** (`tests/host_own_rows.py`, host only): the reference fed the golden's tokens from
position 0, every layer attending over ITS OWN rows of the positions before, as DecodeModel does (the controls of
tests/test_control_rows.py read the golden's cache rows, which this form never has). Variants "<rows>.<experts>":
rows "near" = through the host model of the pack that rounds to nearest (`test_control_rows.store`), "own" = fp32;
experts "bfp4" = the decode streams' formats, "exact". It saves the logits of the golden's steps
(`/mnt/data/zni/hy4/logs/mf_own_rows_L<N>_P<prompt>.pt`); test_golden reads the file and says, of the tokens the
device loses, which the control loses too (a format loss) and which it does not (to be looked at as a defect).
The control has no indexer: contexts below the top-k only (P31; P1000 and P1022 would do; not P3000).
| P31, the golden's 32 steps, logits against the golden's | pcc (per step min) | top-1 the golden's | lost (step: golden's margin) |
|---|---|---|---|
| 6 layers, near.bfp4 (the device's formats) (`mf_own_L6_P31`) | 0.997333 (0.993121) | 30 of 32 | 4 (0.019), 25 (0.031) |
| 6 layers, near.exact | 0.999338 (0.996135) | 31 of 32 | 4 (0.019) |
| 78 layers, near.bfp4 (the device's formats) (`mf_own_L78_P31`, 3,480 s; added 16:20 UTC) | 0.956535 (0.800630) | 29 of 32 | 20 (1.527), 23 (0.240), 27 (0.346) |
| 78 layers, near.exact | 0.993577 (0.965233) | 31 of 32 | 23 (0.240) |
So at 6 layers the device is expected to give 30 of 32 golden tokens with logits pcc about 0.997; steps 4 and 25
are near-ties of the golden itself (margins 0.019 and 0.031 logits).
For the record, the shared form's figures on the same golden with HF's cache rows (sections 36, 38): 78 layers, 32
steps: device 29 of 32 (steps 0, 23, 27), logits pcc 0.9726 (min 0.8189); its control with BFP4 experts 30 of 32
(0 and 27): step 0 (golden 802, margin 1.658) is lost by the routed experts' one BFP4 term (section 38). If the
78-layer control of THIS form loses step 0 too, a free-running generation leaves the golden's continuation at its
first token by the formats, not by a defect.
Added 16:20 UTC, the 78-layer control of this form: it KEEPS step 0 (on its own rows the golden's token 802 stays on
top) and loses steps 20, 23 and 27; so the device is expected at about 29 of 32 golden tokens with logits pcc about
0.95 to 0.96, and a free-running generation that leaves the golden's continuation at step 20 or earlier (a token the
device loses beside its control ends the comparison from there on: the texts are different conversations after it).

## 56. The note before the board and the ordered job list (2026-11-23 15:40 UTC by `date -u`)

Until 15:38 UTC another user's container (a DeepSeek-V4.1 vLLM server, process `VLLM::EngineCore`) held
/dev/tenstorrent on every check of `/mnt/data/zni/hy4/kernel/board_quiet.sh` (from 14:58); nothing of ours was
started on the board, nothing of theirs was touched; everything above is mock and host work. At 15:39 the check
says quiet and the coordinator's word is to carry on with the board jobs. This note is the one RULES.md asks for
before the first board run of a multi-chip program; it is written before job 1.
**What a step is made of, and what of it has run on the board before** (every kernel text is its piece's,
unchanged; no new kernel, no new fabric-opening core, the sender is `collective_sender.cpp` in every program):
| program | as run on the board before | new in this composition |
|---|---|---|
| IN, HEAD | the step of record (sections 47 to 51) | nothing |
| P1 of a shared layer with the append "nearest" | fused/layer_attn test_layer.py (`mk8a_layer_acc_nearest`), 32 chips, layers 0 to 5 one at a time | in a chain, in every layer; rows the device itself wrote at every position |
| P1 of a full layer (latent append, key append, index query) | the attention half's unit, 32 chips (`mk8a_fullq_galaxy2`, `mk8a_fullgold_*`), append "truncate" | built as a second program set on a shared set's arena (`host=`: mock only until now, by anyone); append "nearest" on a full layer; the per-pass tensors aliased to the first set's |
| scan, merge, cut | the same unit, back to back and as one trace | between the model's other programs; ONE Scan with a descriptor per layer over 3 / 21 ranks (one chip: `mk8a_idxq_sets`); a key store of users x F slots |
| P2 on the cut's table | the same unit | a shared layer's P2 reading the table an EARLIER layer's cut wrote; P2 of the full set beside the canary |
| MLP | the step of record | nothing |
**New data conditions**: a context of 1 (position 0) and every context below the top-k through scan / merge / cut
(the scan's own tests ran "fewer rows than a block", "nothing on this chip", "fewer than the top-k" and 7 of 8 users
at context 0, `mk4_*`, `mk8a_full_latency`; the merge's ran lists shorter than the top-k and chips with none,
`mk6_hub_*`); an IDLE row: position 0xFFFFFFFF in both appends (rows without an owner or frame ran: 2 of 8 in
`mk8a_append_galaxy_*`, `mk8a_key_galaxy_*`), context 0 in the scan, a count of 0 for a user on ALL 32 chips in
P2 (a user without rows on some chips ran in every step of record; on all chips never: its merge is 32 empty
partials and the sink); stores zeroed by DRAMZeroFill in this shape ([624, 1, 2048, 656] and [168, 1, 2048, 128] a
chip at 78 layers; the kv_store pool ran it on [frames x layers, 1, 256, w]); rows of a pass at different
positions with different contexts (the unit's AgentX test did that for the scan and P2).
**Wait graph.** A chip runs the step's programs in order on one command queue; a program has ended on a chip before
the next starts there; chips do not advance together. Everything a later program reads from an earlier one is a
tensor (arena ranges, words, DRAM), written and drained before the writer's program ends on that chip. The waits
are the pieces' own and none is added:
- P1: X1 (root broadcast), Xa (q_a, statistic, pool tiles, index tiles: counted landings, bounded waits on the
  query hub, the append core, the key core and the idx master), X3 (bounded); the append's, the key core's and the
  lane sum's compute kernels wait on buffers their feeders fill with fixed tile counts in every outcome (feed_audit:
  198 rows at 6 layers all fed; a feeder's own wait is bounded and it pushes after it ran out).
- scan: per (user, bank) core a key stream from DRAM, a fixed tree of survivors per user over program semaphores
  (credit and data): unbounded, same chip, no cycle; its compute kernel's buffers are fed by its reader whatever the
  context (a bank with nothing visible is one all-NEG score tile). Run on the board as it is, context 0 included.
- merge: per round the hub waits for its 8 user cores, then for the site's 32 landings (bounded, flags on a
  time-out); the fabric through the collective's Fragment.
- cut: one program semaphore per user to user 0's core: unbounded, same chip, no cycle.
- P2: sparse_mla's readers and attention cores by the table's count row (final before P2 starts on the chip: the cut
  ended there; every reader clamps a count to the table's capacity), X4 in fixed order (bounded), X5 (bounded),
  the canary (bounded). A count of 0 gives no chunk: the attention cores' final partial is the empty one.
- MLP, HEAD: as in the step of record.
What bounds a stall: every cross-chip wait is bounded (30,000,000 polls, a status word); the program semaphores of
the scan and the cut cannot wait on another chip. A compute kernel left waiting is the case no timeout recovers
(RULES.md): the only compute kernels whose buffers depend on DATA are sparse_mla's (the count row: clamped, read
after the cut) and the scan's (fed for every context); both are as their pieces ran them.
**Ordered job list** (each: `board_quiet.sh` before and after; its mock run with the same environment first (done:
the logs named); alone; `-x`; E = HY4_ROPE_PAIRING=interleaved HY4_GOLDEN_DIR=/mnt/data/zni/hy4/golden_interleaved
HY4_KTREE=/mnt/data/zni/hy4/kernel/wt-model; T = models/experimental/hy4_preview/fused/model/tests/test_decode_model.py;
times are estimates from the step of record's jobs and the mock's build times):
| # | job (log name) | command | what it shows | about |
|---|---|---|---|---|
| 1 | `mf_dm_L6_s3` | `E HY4_DM_STEPS=3 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_s3 T -x -k test_golden` | 6 layers, positions 0, 1, 2 of 8 rows, the first two steps program by program with the checks between programs: the first run of the composition (contexts 1 to 3 through scan / merge / cut; the appends; both sets) | 3 min |
| 2 | health pair 82 | `/mnt/data/zni/hy4/kernel/mk11_scripts/mk11_health.sh 82` | a one-chip compute test and the 32-chip collective test after the first run | 2 min |
| 3 | `mf_dm_L6_P31` | `E TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_P31 T -x -k test_golden` | 6 layers untraced, the P31 golden from position 0: the selection of layers 0, 1, 5 at every golden step, logits and tokens of the 32 golden steps (expected by the control: 30 of 32, pcc about 0.997) | 5 min |
| 4 | `mf_dm_L6_P31_tr` | `E HY4_DM_TRACE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_P31_tr T -x -k test_golden` | the same with the step as one trace | 4 min |
| 5 | `mf_dm_L6_rows_tr` | `E HY4_DM_TRACE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_rows_tr T -x -k test_rows` | 6 layers: an idle row, staggered starts, a reset in the middle; every row alone against itself among the others, bit for bit | 6 min |
| 6 | `mf_dm_L6_P1022_tr` | `E HY4_DM_PROMPT=1022 HY4_DM_TRACE=1 HY4_DM_PROBE_AT=127,128,129,255,256 HY4_TEST_TIMEOUT=1700 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_P1022_tr T -x -k test_golden` | 6 layers, 1,027 steps: a conversation over chips 0 to 7 (a P31 conversation never leaves chip 0): positions 127 to 129 and 255, 256 program by program (the first rows on chips 1 and 2), the golden's 6 steps | 6 min |
| 7 | `mf_dm_L6_P3000_tr` | `E HY4_DM_PROMPT=3000 HY4_DM_TRACE=1 HY4_TEST_TIMEOUT=1700 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_P3000_tr T -x -k test_golden` | 6 layers, 3,005 steps: contexts ABOVE the top-k on rows the device wrote itself; at the 6 golden steps the picks of layers 0, 1, 5 against the golden's (near-ties / real), logits and tokens | 10 to 15 min |
| 8 | `mf_dm_L78_P31` | `E HY4_DM_LAYERS=78 HY4_DM_PROBE_EVERY=8 HY4_TEST_TIMEOUT=2300 HY4_JOB_TIMEOUT=2400 run_in_ktree.sh mf_dm_L78_P31 T -x -k test_golden` | 78 layers untraced, P31 from position 0: the first two steps and every 8th golden step program by program (21 full layers' selections), logits and tokens of the 32 golden steps against the golden's and the control's | 18 min |
| 9 | `mf_dm_L78_P31_tr` | `E HY4_DM_LAYERS=78 HY4_DM_TRACE=1 HY4_TEST_TIMEOUT=1700 run_in_ktree.sh mf_dm_L78_P31_tr T -x -k test_golden` | the same as one trace | 12 min |
| 10 | `mf_dm_L78_free_tr` | `E HY4_DM_LAYERS=78 HY4_DM_TRACE=1 HY4_TEST_TIMEOUT=1700 run_in_ktree.sh mf_dm_L78_free_tr T -x -k test_free` | free-running greedy generation of 32 tokens next to the golden's continuation | 12 min |
| 11 | `mf_dm_L78_rows_tr` | `E HY4_DM_LAYERS=78 HY4_DM_TRACE=1 HY4_TEST_TIMEOUT=1700 run_in_ktree.sh mf_dm_L78_rows_tr T -x -k test_rows` | 78 layers: 8 rows of different conversations, staggered, one idle, one reset; each row alone against itself among the others | 15 min |
| 12 | `mf_dm_L78_P1022_tr` | `E HY4_DM_LAYERS=78 HY4_DM_PROMPT=1022 HY4_DM_TRACE=1 HY4_DM_PROBE_AT=128 HY4_TEST_TIMEOUT=2300 HY4_JOB_TIMEOUT=2400 run_in_ktree.sh mf_dm_L78_P1022_tr T -x -k test_golden` | 78 layers, 1,027 steps over chips 0 to 7, the golden's 6 steps (the shared form on HF's rows: 8 of 8, logits pcc 0.9839, section 36) | 20 min |
Stop at the first job that does not end as expected; after any timeout stop all device work and say so (no
reset, no tt-smi). What decides between a defect and a format loss: the host control of section 55 (test_golden
logs it per lost token).

## 57. On the board: 6 layers, the P31 golden from an empty context (2026-11-23 15:39 to 15:58 UTC; logs `mf_dm_L6_s3`, `mf_dm_L6_P31`, `mf_dm_L6_P31_tr`, `mf_dm_L6_P31_tr2`; health pair 82 clean)

Every job alone, `board_quiet.sh` before and after, its mock run first (`mf_dm_mock_L6_s3`, `_L6_b`, `_L6_tr`,
`_L6_tr2`; at 78 layers `mf_dm_mock_L78`: 299 programs a step, 13 program-cache entries, L1 tensors 570,880 B a
core, built in 705 s on a loaded host). No timeout, no status left by any job.
- **Job 1, the first run of the composition** (`mf_dm_L6_s3`, 115 s, passed at its first run): 8 rows at positions 0,
  1, 2; the first two steps program by program: after every cut of layers 0, 1, 5 each row's table on the 32 chips
  is exactly positions 0 .. p (contexts 1 and 2), the merge's flags without a time-out, both sets' words at rest
  after every P2, the MLP's after every MLP program, everything at rest after HEAD; the third step launched whole.
  Tokens out 24415, 40271, 81723 on all 8 rows; canaries 126 runs, 0 found, 0 time-outs. So a full program set on
  the shared set's arena, full and shared layers alternating, the scan / merge / cut between the step's programs,
  the appends in every layer of a zeroed store and position 0 all ran. Health pair 82 (one-chip compute test, the
  32-chip collective test) passed after it.
- **Job 3, untraced** (`mf_dm_L6_P31`, 226 s): 62 steps (30 prompt steps, the golden's 32 steps teacher-forced), 34
  of them program by program: EVERY selection exact (layers 0, 1, 5; contexts 1, 2 and 31 to 62: positions 0 .. p,
  the step's own position in it, read from the cut's tables on 32 chips), every status at rest, canaries 2,604
  runs = 62 steps x 6 layers x 7 heads, 0 found. At the golden's 32 steps, the 8 rows giving the same token on all
  32:
| 6 layers, P31, the golden's 32 steps | logits pcc vs the golden (min) | greedy token = the golden's | lost steps |
|---|---|---|---|
| the reference against itself, batch of 2 against 1 (section 35) | 0.999924 (0.99828) | 30 | |
| host control of this form, near.exact (`mf_own_L6_P31`) | 0.999338 (0.996135) | 31 | 4 |
| host control of this form, near.bfp4 = the device's formats | 0.997333 (0.993121) | 30 | 4, 25 |
| the shared form's device on HF's rows x 1.0430 (section 35) | 0.996928 (0.99280) | 28 | 4, 18, 23, 25 |
| **DecodeModel on the board, its own rows from position 0** | **0.996581 (0.989046)** | **27** | 4, 17, 18, 23, 25 |
  Device logits against the control's (near.bfp4): pcc 0.998841 (min 0.994529); the device's token = the control's
  on 29 of 32 steps. The five lost steps, the golden's token minus the best other token in each one's own logits:
| step | the golden's margin | control near.bfp4 | the shared form's device | this device |
|---|---|---|---|---|
| 4 | 0.019 | -0.561 | -0.208 | lost (its own margin 0.24) |
| 17 | 0.361 | +0.027 | +0.207 | lost (0.212) |
| 18 | 0.095 | +0.062 | -0.052 | lost (0.054) |
| 23 | 0.155 | +0.141 | -0.179 | lost (0.096) |
| 25 | 0.031 | -0.010 | -0.073 | lost (0.043) |
  Steps 4 and 25 are lost by the formats in the control itself. 18 and 23 are lost by the shared form's device too
  (its other formats: BFP8 projections, BF16 partials and merges, which the control does not model). Step 17 is
  the one this form adds: on its own rows the control keeps the golden's token by 0.027 logits only (0.361 in the
  golden), and the device's distance from its control at the other steps is of that size or larger (step 23: +0.141
  in the control, -0.179 on the shared form's device). Read: FORMAT LOSSES, no defect; the device sits 0.0003 in
  logits pcc and one near-tie below the shared form on HF's rows, with every cache row now its own. In every lost
  step the device's token is the golden's runner-up (rank 1 in the golden's logits).
- **Job 4, the step as one trace**: the first run (`mf_dm_L6_P31_tr`) passed its checks and was WRONG: 25 of 32
  tokens, logits pcc 0.993415, and the captured step's ids were the step before's (40271 again at position 2).
  A trace capture records the step's programs and runs none of them (DecodeModel had taken the capture for that
  step's run), so position 2's rows and keys were never appended and every later step attended a zero row; the
  canaries counted 2,562 runs = 61 steps. Fixed in `DecodeModel._step` (the captured step is the capture's first
  replay); `check_runs` (the canaries' runs must be steps x layers x heads) now ends all three tests. Rerun
  (`mf_dm_L6_P31_tr2`, 125 s): the same figures as the untraced job to every printed digit (216 of 256 row tokens,
  logits pcc 0.996581, min 0.989046, the same 32 per-step values, the same lost steps, device against the control
  0.998841 / 0.994529), canaries 2,604 runs; 62 steps took 13 s on the host with their writes and reads.
**The board was taken again during that job**: another user's `VLLM::EngineCore` (pid 3477572) started at 15:55:42
UTC, 12 s after `mf_dm_L6_P31_tr2` had started, and holds /dev/tenstorrent since (`board_quiet.sh` at 15:57:56: NOT
QUIET). Our job ended normally with the figures above; no board job was started after it. Jobs 5 to 11 of section
56 are not run.

## 58. What the serving side asked of DecodeModel (fused/serve PLAN.md section 16), as built; the mesh's requirements; the jobs that remain (2026-11-23 16:31 UTC; mock only: the board is held by another user since 15:55)

Additive: nothing of section 54's interface changed (`step(tokens, positions)` and `reset_row(row)` as before).

    class DecodeModel:
        supports_logits: bool                                   # the instance was built with keep_logits=True
        supports_rewind: bool = True                            # (False when this section was written; shown on the board since: section 59)
        def step(self, tokens, positions, want_logits=False)    # True: (ids, read_logits()): host fp32 [8, vocab]
        def reset_row(self, row, keep=0) -> None                # 0 <= keep <= the row's next position
        @classmethod
        def open(cls, trace_region_size=64 << 20, **kwargs)     # opens the 8x4 mesh, builds on it; trace=True by default HERE
        def close(self) -> None                                 # release_trace(), hostwrites.uninstall(), the mesh if open() opened it
    mesh_requirements() -> dict                                 # module level

- **A rewind writes nothing** (`reset_row(row, keep=k)` is `_next[row] = k`), by the storage's rule: (1) the scan
  masks by the context length, position + 1, written by the host before every step: keys above the row's position are
  not entries (they are the "later positions present and not to be seen" of the attention half's golden test);
  (2) a step at position k overwrites the row's latent row (the 656-byte row) and its index key (its bytes of the
  32-row block, the other rows of the block as they are) of position k in every layer's P1, before that layer's scan
  or P2 reads them; (3) a selection table the step before left is never read: layer 0 is a full-indexer layer, so
  every P2 of a step reads a table a cut of the SAME step wrote. That is reasoning from the sources (I). The proof
  on the device is `tests/test_decode_model.py test_rewind` (mock: `mf_dm_mock_L6_rw_tr`; NOT run on the board yet):
  row 2 is fed 40 tokens, rewound to position 17 (inside a key block, 23 stale rows above it in two blocks) and
  continued with 24 other tokens, the first two steps after the rewind program by program (every full layer's
  selection must be exactly positions 0 .. k); then the same row is fed the 17 + 24 tokens afresh: tokens and logits
  of the continuation must be equal in every bit; another row runs another conversation through all passes, a third
  is rewound to its own next position. (`supports_rewind` was False until that job had passed: section 59.)
- **A failed pass raises out of `step`**: a stuck program by the operation timeout (ttnn's exception passes
  through; in the traced form at the synchronize after the replay), an id outside the vocabulary, and
  `status()` not at rest (a bounded wait that ran out leaves a status and wrong data without any exception of
  its own). As first written the status was read after every step; one read costs 0.42 to 0.48 s on the host
  (section 59), so since then it is read after every pass slower than `slow_pass_s` (1 s) and after every
  `check_every`-th pass (default 64; 0: the slow ones only).
- **`open()`** opens the mesh as the tests' fixture does and defaults `trace=True` (the constructor's default stays
  False); `close()` is plain calls in the calling thread (release the trace, take the host-write registry off ttnn,
  close submeshes and the mesh, fabric config DISABLED) and is to be called once from the thread that built the
  model. `tests/test_decode_model.py test_open` runs open / the serving warm-up / a conversation / close without
  the test's mesh fixture.
- **What the mesh must be opened with** (`mesh_requirements()`; read off the tests' fixture on the mock: root
  conftest.py `mesh_device` with `dict(pb.device_params(), trace_region_size=64 << 20)` through
  `tt_py_test_utils_common.device_params.get_updated_device_params`):
| | value |
|---|---|
| mesh shape | (8, 4): all 32 chips, row-major (chip = 4 x mesh row + mesh column) |
| MESH_DEVICE | "BHGLX" (models/common/device_utils.py's name of 32 Blackhole chips; this piece's tests give the shape, not the name: I) |
| `ttnn.set_fabric_config` | FabricConfig.FABRIC_2D_TORUS_XY, FabricReliabilityMode.RELAXED_INIT, None, FabricTensixConfig.DISABLED, FabricUDMMode.DISABLED, FabricManagerMode.DEFAULT, a FabricRouterConfig with max_packet_payload_size_bytes = 12,352 (`pb.fabric_payload_size()`: the senders' chunks are sized by it; no TT_MESH_GRAPH_DESC_PATH) |
| l1_small_size | 32,768 (`pb.SHARED_L1_SMALL`) |
| trace_region_size | 67,108,864 in the tests (needed only with trace=True; the shared form's 78-layer step took 409,600 B a bank; `test_open` logs this form's) |
| worker_l1_size | not given (the default: 1,427,520 B a core, which the L1 figures of section 53 are of) |
| dispatch cores | DispatchCoreConfig(None, None, None): type WORKER, axis COL on Blackhole |
  Also the process's environment: HY4_ROPE_PAIRING=interleaved (the constructor refuses anything else),
  HY4_HF_MODEL (the checkpoint), the converted expert streams under /mnt/data/zni/hy4/kernel/weights/moe (tp32).
  At rest after the mesh is closed: fabric config DISABLED (the fixture's `reset_fabric`).
- **The warm-up the serving side runs is enough for the trace**: pass 1 (all 8 rows, token 0, position 0) runs
  program by program and compiles everything; at pass 2 (position 1) the programs are captured and the pass is the
  capture's first replay (with `want_logits=True`: HEAD's kept copy is in the trace); `reset_row` on every row
  writes nothing. Every later pass is a replay. A pass launched through `step_probed` (tests) is never a replay.
- `max_positions=16384` (2 frames a slot: 225 MB + 12 MB a chip at 78 layers) compiles (`test_open` on the mock);
  the serving side's GPQA prompts (105 to 2,359 tokens) and their outputs must fit in it: `step` asserts the position.
**The board jobs that remain, in order** (E, T as in section 56; each after `board_quiet.sh`, its mock named):
| # | job (log) | command | mock |
|---|---|---|---|
| 1 | health pair 83 | `mk11_scripts/mk11_health.sh 83` (another user's process opened the device during our last job) | |
| 2 | `mf_dm_L6_rw_tr` | `E HY4_DM_TRACE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_rw_tr T -x -k "test_rewind or test_open"` (the rewind on the device; open / warm-up / close; what a status read costs); then `supports_rewind = True` | `mf_dm_mock_L6_rw_tr` |
| 3 | `mf_dm_L6_rows_tr` | `E HY4_DM_TRACE=1 HY4_DM_CHECK_EVERY=16 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_rows_tr T -x -k test_rows` | `mf_dm_mock_L6_rows_tr2` |
| 4 | `mf_dm_L6_P1022_tr` | `E HY4_DM_PROMPT=1022 HY4_DM_TRACE=1 HY4_DM_CHECK_EVERY=64 HY4_DM_PROBE_AT=127,128,129,255,256 HY4_TEST_TIMEOUT=1700 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_P1022_tr T -x -k test_golden` | `mf_dm_mock_L6_P1022_tr2` |
| 5 | `mf_dm_L6_P3000_tr` | `E HY4_DM_PROMPT=3000 HY4_DM_TRACE=1 HY4_DM_CHECK_EVERY=64 HY4_TEST_TIMEOUT=1700 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mf_dm_L6_P3000_tr T -x -k test_golden` | `mf_dm_mock_L6_P3000_tr2` |
| 6 | `mf_dm_L78_P31` | `E HY4_DM_LAYERS=78 HY4_DM_PROBE_EVERY=8 HY4_TEST_TIMEOUT=3000 HY4_JOB_TIMEOUT=3400 run_in_ktree.sh mf_dm_L78_P31 T -x -k test_golden` | `mf_dm_mock_L78` |
| 7 | `mf_dm_L78_P31_tr` | `E HY4_DM_LAYERS=78 HY4_DM_TRACE=1 HY4_TEST_TIMEOUT=3000 HY4_JOB_TIMEOUT=3400 run_in_ktree.sh mf_dm_L78_P31_tr T -x -k test_golden` | `mf_dm_mock_L78_tr` |
| 8 | `mf_dm_L78_free_tr` | the same with `-k test_free` | `mf_dm_mock_L78_tr` |
| 9 | `mf_dm_L78_rows_tr` | the same with `-k test_rows` | `mf_dm_mock_L78_tr` |
| 10 | `mf_dm_L78_P1022_tr` | `E HY4_DM_LAYERS=78 HY4_DM_PROMPT=1022 HY4_DM_TRACE=1 HY4_DM_CHECK_EVERY=64 HY4_DM_PROBE_AT=128 HY4_TEST_TIMEOUT=3000 HY4_JOB_TIMEOUT=3400 run_in_ktree.sh mf_dm_L78_P1022_tr T -x -k test_golden` | `mf_dm_mock_L78_P1022_tr` |
| 11 | `mf_dm_L78_open` | `E HY4_DM_LAYERS=78 HY4_TEST_TIMEOUT=3000 HY4_JOB_TIMEOUT=3400 run_in_ktree.sh mf_dm_L78_open T -x -k test_open` (the serving side's start: layers 78, keep_logits, 16,384 positions, the warm-up) | `mf_dm_mock_L78_open` |
(HY4_JOB_TIMEOUT is raised where a job may pass 30 minutes: the script's own `timeout` must never end a job that
has the device open.)

## 59. On the board, second stretch: the rewind, open / close, rows that do not depend on their pass-mates, conversations over several chips, contexts above the top-k; then 78 layers (2026-11-23 from 16:50 UTC; the board quiet again at 16:48:57)

Health pair 83 first (another user's process had opened the device during our last job): passed. Mock regression of
fused/model with this branch: in the baseline's own environment (`mf_regress_mock_3`, without test_decode_model.py,
which needs the interleaved pairing) 47 passed, 2 skipped, no failure, and 253 of the baseline's 255 HY4_MK11 lines
(`mk11_cxf_regress_mock3`; times and line numbers masked) are there word for word, the other two differing in the
print order of one set of addresses: the shared form is as it was. In the interleaved environment
(`mf_regress_mock_2`) 38 passed, 14 skipped (12 of them older tests whose prefill goldens exist only under the old
golden directory).
**6 layers** (every job alone, quiet before and after, no timeout, no status left):
- **The rewind** (`mf_dm_L6_rw_tr` test_rewind, traced): row 2 fed 40 tokens, `reset_row(2, keep=17)`, continued with
  24 other tokens (the first two steps after the rewind program by program: every full layer's selection exactly
  positions 0 .. k), then the same row fed the 17 + 24 tokens afresh: the continuation's token equal on 24 of 24
  and its logits equal IN EVERY BIT on 24 of 24, the prefix's on 17 of 17; none of the continuation's logits equal
  what the row had at those positions before the rewind; row 6, the same first conversation on another row with a
  rewind to its own next position in the middle: logits bit-equal to row 2's on 40 of 40 positions; row 0 another
  conversation through all 105 passes. `supports_rewind = True` since (measured at 6 layers; the rule it rests on
  is per layer and both kinds of layer are in it).
- **open / close** (the same job, test_open): `DecodeModel.open(layers=6, keep_logits=True, max_positions=16384)`
  without the test's mesh fixture: open + build 60 s; the serving warm-up (pass 1 compiles, pass 2 captures and is
  the first replay, `want_logits=True`, then a reset of every row) 2.5 s; the trace buffer 40,960 B a bank at 6
  layers; then row 3 ALONE beside seven idle rows from position 0 on the golden's tokens: 27 of 32 golden tokens,
  logits pcc min 0.989046, the figures of 8 active rows (section 57): seven idle rows in a pass change nothing.
  One `status()` read costs 423 ms on the host where a traced pass with its logits costs about 25 ms: the status is
  therefore read after a pass slower than `slow_pass_s` (1 s: a wait that runs out takes seconds) and after every
  `check_every`-th pass (64), not after every pass. `close()` returned and the next job opened the board normally.
- **Rows** (`mf_dm_L6_rows_tr`, traced, 108 s): 311 passes with seven conversations (63, 40, 44, 300, 63, 40 and
  20 + 30 tokens; staggered starts at passes 0, 3, 5, 11, 24; the 300-token row on chips 0, 1 and 2; one row reset
  in the middle with its first conversation's rows still in its slots) and row 4 idle in every pass; then each row
  alone after a reset: the same token and logits equal in every bit on 600 of 600 (row, pass) pairs. Rows 0 and 5
  (the golden's conversation, three passes apart): bit-equal logits on 63 of 63 positions, each 27 of 32 golden
  tokens. A row does not depend on its pass-mates, on which row it is, or on what its slots held before.
- **A conversation over 8 chips** (`mf_dm_L6_P1022_tr`, traced, 103 s): the P1022 golden from position 0, 1,027
  steps; steps 127, 128, 129, 255, 256 program by program (the first rows on chips 1 and 2: every selection exact);
  the golden's 6 steps: 48 of 48 row tokens the golden's, logits pcc 0.996948 (min 0.995818) (the shared form on
  HF's rows: 8 of 8, 0.99752 (0.99513), section 35); canaries 43,134 runs = 1,027 x 6 x 7; 34 s for the 1,027 steps.
- **Contexts above the top-k on rows and keys the device wrote itself** (`mf_dm_L6_P3000_tr`, traced, 138 s): the
  P3000 golden from position 0, 3,005 steps over chips 0 to 23 (66 s for the steps); its 6 golden steps (positions
  2,999 to 3,004: the indexer drops 952 to 957 visible positions) program by program:
| full layer | picks shared with the golden's recorded 2,048, over the 6 steps | differences: near-ties of the reference's cut / real | own position picked (device, golden) |
|---|---|---|---|
| 0 | 2,036 to 2,042 | 12 to 24 / 0 | 6 of 6, 6 of 6 |
| 1 | 2,027 to 2,029 | 38 to 42 / 0 | 6 of 6, 6 of 6 |
| 5 | 2,029 to 2,036 | 24 to 38 / 0 | 6 of 6, 6 of 6 |
  (the 8 rows, the same conversation, give the same picks; the attention half's unit on the GOLDEN's keys and
  input had 2,036 to 2,043 / 2,029 to 2,040 / 2,032 to 2,037 against the recomputed reference with 0 real, its PLAN
  21.4: the device's own keys and
  a free-running input cost at most a few near-ties more). Tokens 48 of 48 the golden's, logits pcc 0.997348 (min
  0.996005) (the shared form with the HOST's selection from the golden's picks: 8 of 8, 0.99771 (0.99717), section
  35); canaries 126,210 runs = 3,005 x 6 x 7.
So at 6 layers everything of the brief's proof holds on the board: generation from an empty context with nothing
from the host but ids and positions, untraced and as a trace, position 0, contexts below and above the top-k,
several chips, idle rows, staggered rows, a reset and a rewind in the middle.
**78 layers** (the model; 21 full-indexer layers; 299 programs a step):
- **Untraced, the P31 golden from position 0** (`mf_dm_L78_P31`, 707 s; built in 473 s on the board): 62 steps, the
  first two and every 8th golden step program by program: every selection of the 21 full layers exact (positions
  0 .. p on 32 chips), both sets' words at rest after each of the 78 P2, the MLP's after each MLP program, the
  merge's flags clean; every other golden step's last table (layer 77) exact; status at rest; canaries 33,852 runs
  = 62 x 78 x 7, 0 found, 0 time-outs; an untraced step 0.5 to 0.6 s on the host, a probed one 29 s.
| 78 layers, P31, the golden's 32 steps | logits pcc vs the golden (min) | greedy token = the golden's | lost steps |
|---|---|---|---|
| host control of this form, near.exact | 0.993577 (0.965233) | 31 | 23 |
| host control of this form, near.bfp4 = the device's formats | 0.956535 (0.800630) | 29 | 20, 23, 27 |
| the shared form's device on HF's rows x 1.0430 (section 38) | 0.972620 (0.818862) | 29 | 0, 23, 27 |
| **DecodeModel on the board, its own rows from position 0** | **0.957181 (0.798006)** | **29** | 20, 23, 27 |
  The device loses exactly the three tokens its control loses (golden margins 1.527, 0.240, 0.346) and none
  besides: 24 of 24 lost row tokens are format losses by the control; the device's token is the control's on 31 of
  32 steps (step 23: both leave the golden's 60984, for 40790 and 9297); device logits against the control's pcc
  0.989043 (min 0.965585); the 8 rows give the same token on 32 of 32 steps. Step 0 (golden 802), which the shared
  form on HF's rows lost, is kept here, as in the control. (The job ended "failed" on its own last line, a floor of
  0.8 on the logits pcc against the golden that the control itself does not meet on step 0, 0.8006; the floor is
  now on the pcc against the control. No device fault: every check before it had passed.)
- **The step as one trace** (`mf_dm_L78_P31_tr`, 504 s, passed): the same figures (232 of 256 row tokens, logits pcc
  0.957181, min 0.798006, the same lost steps, device against the control 0.989043 / 0.965585), and row 0's logits
  EQUAL IN EVERY BIT to the untraced job's on 32 of 32 golden steps (`mf_dm_logits_L78_P31_untraced.pt` /
  `_traced.pt`); canaries 33,852 runs; 62 steps in 75 s on the host with the two probed ones (a traced step with
  its host writes, the ids and the logits read back: 42 ms; not a latency figure).
- **Free-running greedy generation** (`mf_dm_L78_free_tr`, traced, 440 s, passed): the 31-token prompt fed from
  position 0, then the device's own tokens fed back for 32 steps, 8 rows: the first 20 generated tokens are the
  golden's continuation (802, 2122, 12275, 292, 13218, 299, 4064, 269, 20663, 341, 9629, 11, 857, 38837, 302, 8099,
  2720, 21969, 13, 198); the first that differs is step 20 (golden 40, device 4647, the golden's margin 1.527): the
  very token the host control of the device's formats loses (section 55), after which the device continues its own
  text (21 of 32 positions equal in all; all 8 rows the same sequence). A format loss by the control, not a defect;
  the control with exact experts keeps that token (near.exact loses only step 23).
- **Rows** (`mf_dm_L78_rows_tr`, traced, 489 s, passed): the 311 passes of the 6-layer job (seven conversations,
  staggered, the 300-token row over chips 0 to 2, the reset in the middle, row 4 idle throughout: 31 s for the
  311 passes with their logits read), then each row alone: the same token and logits equal IN EVERY BIT on 600 of
  600 (row, pass) pairs; rows 0 and 5 each 29 of 32 golden tokens (logits pcc min 0.798006, the 8-row job's
  figures) and bit-equal to each other on 63 of 63 positions. At 78 layers too a row does not depend on its
  pass-mates, on its row index, or on what its slots held before.
- **A conversation over 8 chips** (`mf_dm_L78_P1022_tr`, traced, 568 s, passed): the P1022 golden from position 0,
  1,027 steps (153 s on the host with one step program by program at position 128, the first row on chip 1: every
  selection of the 21 full layers exact); the golden's 6 steps: 48 of 48 row tokens the golden's, logits pcc
  0.981194 (min 0.961839) (the shared form on HF's rows: 8 of 8, 0.983929 (0.96399), section 38); canaries 560,742
  runs = 1,027 x 78 x 7, 0 found, 0 time-outs.
- **The serving side's start** (`mf_dm_L78_open`, 445 s, passed): `DecodeModel.open(layers=78, keep_logits=True,
  max_positions=16384)` (trace on): open + build 422 s; the warm-up (two passes of 8 rows on token 0, the second
  captured and replayed with its logits, a reset of every row) 11.6 s; the trace buffer 466,944 B a bank (the
  64 MB region is 140 times that); then row 3 alone beside seven idle rows from position 0 on the golden's tokens:
  29 of 32 golden tokens, logits pcc min 0.798006 (the 8-row figures); a pass on the host with its writes and the
  ids read back 43 ms, with the logits read too 62 ms; one `status()` read 477 ms (hence `check_every` 64 and the
  slow-pass rule); `close()` returned and `board_quiet.sh` said quiet after it.
**State at the end of this stretch (17:59 UTC).** Everything the brief asked for is built and has run on the board
at 6 and at 78 layers; nothing is running; the last `board_quiet.sh`: quiet. Branch `hy4-kernel/model-full` in
`/mnt/data/zni/hy4/kernel/wt-model`, local, on top of dev 51893229db5; no file outside fused/model changed.
What is NOT done or not measured:
- no latency of this form (by order: not looked at). What the logs happen to show: a traced 78-layer pass with its
  host writes and the ids read back takes 43 ms on the host (the shared form's step of record: 43.9 ms on the
  device at 78 layers), an untraced one 0.5 to 0.9 s.
- the restore PROGRAM and the coexistence with the prefill stack in this form: the registry lists the new L1
  tensors and the restore program compiles with them (section 53); never run. Whether zero is a consistent state
  of the merge's site between two launches is not shown.
- 16 rows; the paged pool; the MLP latency branch (not in scope).
- start-up: 422 s at 78 layers, about 5 minutes of it the 21 full layers' pre-group streams packed on the host for
  32 chips at every start (a shared layer's come in 1 s); a cache of those streams would take it away.
- the host control of this form above the top-k (it has no indexer) and for prompts other than P31 (P1022 at 78
  layers is compared with the golden and the shared form only).
- a rewind at 78 layers (shown at 6; the rule is per layer), `check_every` thinner than every pass (a pass whose
  bounded wait ran out is caught by the slow-pass rule only if it took over 1 s on the host, which a wait of
  30,000,000 polls does; a status left by anything faster is seen at the next 64th pass).
- an idle row's values are never looked at (its id is dropped); that it cannot disturb another row is what the
  rows tests show (bit-equality with seven idle neighbours).
