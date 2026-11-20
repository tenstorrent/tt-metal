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

## 9. 78 layers (plan only; filled in with the measured numbers in section 12)
Per-layer L1 state must go to DRAM, and the MLP program must become one program: both are changes inside the
pieces (requests, section 11).
