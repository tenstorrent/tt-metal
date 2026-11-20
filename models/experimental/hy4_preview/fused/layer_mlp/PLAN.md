# The MLP half of a decoder layer as one program on the 8x4 mesh: plan

State of this file: sections 1 to 9 written before the first board run (2026-11-19 21:40); section 10 on has what was
measured since. Figures marked (mock) come from the mock
Galaxy, (piece) from the pieces' own board logs (DESIGN.md section 8), (E) are estimates. Nothing here is measured
on this program yet; the measured results go into the tests' docstrings and the report.

## 1. What the program is
For the 8 token rows of a step (DESIGN.md section 2, steps 9 to 11):

    root chip, site cores    iHC pass: post(sublayer before) + pre(MLP)  ->  y [8, 6144] fp32, 1 / RMS per row
                             norm on the same cores: x2 = y * inv_rms[row] * gamma[col], fp32 in the SFPU, packed BF16
                             x2 -> the root's sender core (staging), 4096 B (K = 24) or 6144 B (K = 16) per site core
    X1'                      root sender -> the hub core's x buffer of all 32 chips (the root's own by a NoC copy)
    every chip               MoE piece unchanged: hub multicasts x, router (8 cores), union, routed experts + shared
                             expert streamed from DRAM at 1/32 of each expert, partial [8, 6144] BF16 in the hub's L1
    X6 stage 1               the 4 chips of a mesh row -> the row's chip in the root's column (its "head"), summed
    X6 stage 2               the 8 heads -> the root, summed; the sum F goes into the site cores' F tensor
    (next program)           its leading iHC pass does post(MLP) with that F, then its own pre

One iHC pass per program, at its start (lead's decision, 21:30): the post of this program's F is the leading phase
of the NEXT program on the root (the attention program of the next layer, or a post-only program after the last
layer and in this piece's tests). Per layer that is the same iHC work as pre at the start and post at the end, with
the same critical path, and it needs no second phase in the iHC kernel. The F tensor is complete before the next
program can start on the root, because the root's program does not end before its reduce cores have written F.

## 2. Cores (worker grid 12 x 10 = 120 logical cores per chip (mock); L1 1,427,520 B per core (mock))
MoE piece, `RoutedExperts(mode="rect", down_per_bank=4)` (its current best: launch floor 12.4 us (piece)): every role
is a few rectangles; gate|up = 3 columns x 10 rows per side, down = 2 columns x 10 rows per side (2 of the 10 rows
of a side are idle fillers), hub (5, 9), 6 finishers (5, 0..5), 8 router cores (6, 0..7). It leaves 5 cores free:
(5, 6), (5, 7), (5, 8), (6, 8), (6, 9).

| chip | cores | what |
|---|---|---|
| 24 chips outside the root's column | 115 MoE + 1 | sender (6, 9) |
| 7 heads (root's column, not the root) | 115 MoE + 1 + 4 | sender (6, 9); reduce cores (5, 6), (5, 7), (5, 8), (6, 8) |
| root (0, 0) | 95 MoE + 16 + 1 + 4 | MoE with `gate_up_per_bank=4`: gate|up 2 columns and down 2 columns per side, hub (5, 9) as everywhere, finishers (4, 0..5), router (11, 0..7); iHC site 16 cores (5..6, 0..7); sender (6, 9); reduce (4, 6..9) |

Root: the rectangular MoE placement fills the chip, so the site only fits if the root's MoE gives up columns. With 4
gate|up cores per bank instead of 6 the columns 4, 5, 6 and 11 are free (40 cores): site of 16 (2 columns x 8
rows; the site's cost at 16 cores is 21.1 us against 17.6 us at 24 (piece)), hub, 6 finishers, 8 router cores,
sender, 4 reduce cores, 4 left over. A site of 24 does not fit next to them. The root has its x one broadcast
earlier than every other chip, which pays for part of its slower gate|up stage; which chip is slowest is measured
(stamps per chip) and the split G / K is a parameter.

The hub core is the same logical core on every chip (the broadcast writes one core / address everywhere). The reduce
cores may differ between the root and the other heads (a sender op names its landing core).

## 3. How the 32 programs differ
`ttnn.MeshProgramDescriptor`, one `ProgramDescriptor` per coordinate, built by `layer_mlp/program.py`:
- all chips: the MoE piece's descriptor (kernels, CBs; no program semaphores) with its hub kernel replaced by
  `layer_mlp/kernels/mlp_hub.cpp`, which includes the piece's `hub_router.cpp` unmodified, waits for x before it
  and feeds the reduce after it. Runtime arguments differ by role (to the sender / to the own reduce cores).
- all chips: the collective's sender kernel (`fused/collective/kernels/collective_sender.cpp`), one op table per
  chip: the root 1 op (the broadcast: 4 multicast branches, own copy), a chip that is not a head 4 ops (its
  partial, one per reduce core of its head, one unicast route), a head 4 ops (its row sum to the root's reduce
  cores, one unicast route).
- heads: `layer_common/kernels/reduce_dm.cpp` + `reduce_sum.cpp` on the reduce cores (stage 1; the root also stage 2).
- root: the iHC site's kernels (`IhcSite.program`, `norm_out`), its MoE descriptor from a second `RoutedExperts`
  (4 gate|up cores per bank) that shares the first one's hub tensors.
The weight streams are one mesh tensor per layer with one shard per chip (`weights/moe/layer{L}/tp32/chipNN.*`).

## 4. Hand-overs (no program semaphores of ours)
| hand-over | mechanism |
|---|---|
| site cores -> root sender (x2 shards) | NoC writes into the sender's staging; each site core counts W_GATHER on site core 0, which adds the op's ready bit once all K are in |
| sender ready word | persistent L1 word W_READY on the sender core (collective sender, new form); served bits come off it at the sender's end |
| X1' arrival | W_X on the hub core: fused write + atomic increment of the last fabric packet (the root: NoC copy, then the increment); the hub takes it off by an atomic on itself |
| MoE internal | the piece's own persistent words and meta-page counters, unchanged |
| partial complete | the piece's SEM_OUT word on the hub = `len(op.all_d)` down cores |
| hub -> sender / own reduce cores | `hy4l::feed_reduce`: NoC writes, then ready bits (one add) or W_S1 counts |
| X6 arrivals | W_S1 / W_S2 on the reduce cores, fused with the last packet of each part |
| F -> site cores | NoC writes by the root's reduce cores before their kernels end; no word (see section 1) |
Program semaphores that remain, from pieces as they are: the iHC site's 3 on the root's 16 site cores, and 2 per
fabric direction on each sender core (allocated by `ttnn.setup_routing_plane_connection`).

## 5. Order of starts
1. Root site cores start at launch (their F and streams are in L1). Everything else on every chip starts too, but:
2. every hub waits for W_X; MoE cores wait for the hub's release words; the router cores for SEM_X.
3. On a chip, after x: router -> union -> meta page multicast -> release -> gate|up, finishers, down. The MoE piece
   releases the shared expert together with the routed ones (it is one more slot of the union), so it does not
   start before the router's picks; changing that is the MoE piece's (noted, not done here).
4. Partial complete -> stage 1 (row) -> stage 2 (column) -> F on the site cores -> the root's program ends.

## 6. Wait graph across chips, and why it has no cycle
Nodes are (chip, role); A <- B means A waits for something only B produces.

    root.site            <- nothing (local exchanges of the iHC site: its own graph, board-proven)
    root.sender(X1')     <- root.site (ready bit), its own routers (open / close)
    c.hub                <- root.sender (W_X)                      for every chip c
    c.MoE cores          <- c.hub (and each other, inside the chip: the MoE piece's graph, board-proven, bounded)
    c.hub (feed)         <- c.MoE down cores (SEM_OUT)
    c.sender(stage 1)    <- c.hub (ready bits), own routers        c not a head
    h.reduce(stage 1)    <- h.hub (own slot), c.sender for the other chips c of h's row
    h.sender(stage 2)    <- h.reduce(stage 1) (ready bits)         h a head, not the root
    root.reduce(stage 2) <- root.reduce(stage 1), h.sender for the 7 other heads

Rank the nodes: site 0, root.sender 1, hubs 2, MoE cores 3, hub feed 4, stage-1 senders 5, stage-1 reduce 6,
stage-2 senders 7, stage-2 reduce 8. Every edge goes from a higher rank to a lower one, so there is no cycle.
Arrival of a fabric packet is a plain L1 write by the receiving chip's router and needs no program on that chip:
a chip whose program has not started yet (chips are launched one after another) finds its x and its count waiting.
Between steps: the root sends x of step n + 1 only in its next program, which starts after its program of step n
ended, i.e. after stage 2 of step n, which needs every partial of step n. So when x of step n + 1 lands on a chip,
that chip's hub has handed its partial on and nothing of step n reads the x buffer, a landing or a staging any
more; one landing per stage is enough (the collective's two parities are for rings whose members run free).

## 7. Bounds
Every wait on a word is bounded: ours by HY4L_WAIT_LIMIT polls (default 30 M, about 0.3 s), the sender's ready wait
by HY4_COLLECTIVE_WAIT_LIMIT, the MoE piece's by HY4_SPIN_LIMIT. A wait that runs out writes a code into the core's
status word and the kernel carries on, so the program ends; `MlpLayer.status()` reads all of them and the tests
stop at the first one (`Transport.reset()` before anything else runs). Not bounded: the fabric's open / close
handshakes with the chip's own routers, and CB waits between the RISCs of one core.
Operation timeout: 15 s for first runs.

## 8. L1
Address space taken on every core by persistent tensors, and the largest CB set of a core:
- transport with 4 reduce cores: 393,280 B (words 64, staging 98,304, landings 4 x 24,576 and 8 x 24,576) (A)
  (with 8 reduce cores: 245,824 B (mock, log mk8b_xfer_mock))
- MoE piece: 215,168 B (mock, log mk8b_probe_mock); the root's second instance shares its hub tensors
- iHC site at 16 cores: about 93 KB (E)
- CBs: MoE gate|up core about 524 KB, root site core about 570 KB (E)
Sum about 1.27 MB of 1.43 MB (E). The real figure of the whole program is taken from its mock compile and written
in section 10.

## 9. Rungs (each on the mock first; first board run of each alone, -x, 15 s)
1. transport alone (`tests/test_transport.py`): solo (one chip, no fabric connection), pair_row, pair_col, row,
   col, galaxy: x bit-equal on every chip, F the exact sum, words at rest; then traced latency.
2. iHC site with `norm_out` on one chip: x2 in a staging buffer against the reference norm.
3. the MLP program: solo chip with a zero-route sender is not possible (the MoE needs all 32 shares for a
   meaningful sum), so: 8x4 with random weights first (compares each chip's partial and the sum), then checkpoint
   layers 1 to 5.
Before the first board run of every multi-chip rung the lead gets the wait graph and the list of code paths that
have never run on the board (RULES.md standing restriction).

## 10. Measured (2026-11-19, board; every log is /mnt/data/zni/hy4/logs/<name>.log)
State: the program runs on all 32 chips with checkpoint weights of layers 1 to 5. Sections 1 to 9 are the plan as
written before the first run; what changed since: the MoE piece is built with `router_candidates=True` (25 us of hub
software instead of 82), and the site hands x over with two optional stamps.

Transport alone (tests/test_transport.py; x bit-equal on every chip, F the exact sum, all words at rest, 3 rounds):
| rung | chips | us per call, 8 calls per trace / own trace | X1' send side | X6 (root has x -> F on the site cores) |
|---|---|---|---|---|
| pair_row | 2 | 20.7 / 27.7 | 5.9 | 10.1 |
| row | 4 | 31.4 / 37.8 | 10.2 | 16.6 |
| col | 8 | 55.5 / 61.7 | 19.7 | 32.4 |
| 8x4 | 32 | 62.1 / 68.9 | 11.9 | 45.1 (stage 1 landed 20.6, stage 2 landed 43.5, F written 57.0 us after the root's start) |
Logs mk8b_xfer_{solo,pair_row,pair_col,row,col,galaxy_small,galaxy} (exact) and mk8b_xfer_lat_{pair,row,col,galaxy}.

iHC norm stage on one chip (ihc_site/tests/test_norm_out.py, log mk8b_norm_board): x in the sender's staging is
bit-equal to the fp32 model ((y * 1/RMS) * gamma rounded to BF16) on all 49152 elements, both site layouts, pre and
post + pre, random and checkpoint parameters.

The MLP program (tests/test_mlp_layer.py): rungs solo (root alone), pair_row, pair_col, 32 chips, each passing at
its first run (logs mk8b_mlp_solo, _pair_row, _pair_col, _first, _first_cand). Checkpoint layers 1 to 5, four steps
of 8 golden rows each (log mk8b_mlp_layers), and 8 steps of layer 2 replayed from ONE trace of [program, post
program] with the root's streams rewritten in place between replays (log mk8b_mlp_trace):
| | layers 1 to 5: 20 direct steps and 8 traced ones (28 steps, 224 rows) |
|---|---|
| y (pre-mix) against the reference on the same streams | max abs 1.8e-7 |
| x against the reference norm | its BF16 rounding, nothing more |
| x in the hub buffers; picks | bit-equal on 32 of 32 chips; identical on 32 of 32 |
| picks against a host router on the device's x | 223 of 224 rows the host's 8 experts in the host's order; the one other row has an 8th-to-9th margin of 1.5e-5 and its worst pick is 2e-5 below the host's cut (device scores are within 9.2e-5 of the host's); 25 of 28 steps have HF's own picks on all 8 rows; unions of 33 to 54 experts |
| each chip's partial against exact arithmetic on its BFP4 share | PCC 0.99997 or more, gain 0.982 to 0.993 |
| F against the host model of the two-stage sum of the 32 device partials | bit-equal, every step |
| F against the reference on the device's picks (checkpoint weights) | PCC 0.9917 to 0.9991, gain 0.973 to 0.984 |
| F against the golden mlp_out (HF's own picks) | PCC 0.9917 to 0.9990 |
| F against exact arithmetic on the BFP4 weights (two terms for the shared expert) | PCC 0.99998 to 0.99999, gain 0.986 to 0.988 |
| what BFP4 alone costs (host: exact arithmetic on BFP4 against the reference) | PCC 0.9917 to 0.9991, gain 0.986 to 0.996: step by step the same PCC as the device's F against the reference |
| streams after the post against the golden streams_out; the layer update | PCC 0.9972 to 0.99998; update PCC 0.9905 to 0.9995, gain 0.971 to 0.986; the streams are the reference post-mix of the device's own F within 1.6e-6 |
The gain of 0.986 to 0.988 against exact arithmetic on the stored weights is the LoFi `custom_mm` loss (the MoE
piece measured the same on one chip); the PCC against the reference is the BFP4 format's (the program adds nothing
measurable to it).
The ttnn layer on the same golden (tests/test_decoder_layer.py, BFP4 experts, recorded lowest values over layers 0 to
5): mlp_out 0.9917, streams 0.9977, update 0.9925, |gain - 1| up to 0.019.

Latency of the program, 8 rows, traced, 20 replays and one synchronize (tests/test_mlp_latency.py, log
mk8b_mlp_latency2; zero expert weights, crafted router so the union is known; the form with the leading post is the
same within 1 us):
| union (+ the shared expert) | us per call, 8 calls per trace | as a trace of its own | rows per second of this half |
|---|---|---|---|
| 8 | 188 | 207 | 42.6 k |
| 16 | 204 | 222 | 39.2 k |
| 32 | 244 | 263 | 32.8 k |
| 48 (what 8 real rows produce: 33 to 54 seen on layers 1 to 5) | 276 | 293 | 29.0 k |
| 64 | 302 | 320 | 26.5 k |
| 16 on 4 rows, 4 idle rows (union 24) | 221 | 239 | 18.1 k (4 rows) |
| 32 on 4 rows, 4 idle rows (union 40) | 257 | 275 | 15.6 k (4 rows) |
ttnn form of the same stages: 1752 us (PERF.md 3.2: pre-mix 302 + norm 96 + MoE input gather 20 + router 170 +
dispatch 51 + experts 848 + combine 83 + shared expert 97 + post-mix 85): 5.8x to 9.3x. As tokens per second if all
78 layers were this half alone: 8 / (78 x 276 us) = 372 tokens/s at a union of 48.
An additional active row costs its new experts: 2.04 us per union slot ((302.8 - 188.3) / 56), 8 slots for a row
that shares nothing, about 5 on average at real overlaps. An idle row (zero streams) costs nothing by itself, but
the router always picks 8 experts per row, so idle rows together add one group of 8 slots (the 8 highest biases):
12 to 16 us measured. Making them free needs a row mask in the MoE hub.

Stages at a union of 48 (stamps of the last replay, us; the root's stages on the root's clock):
| stage | us |
|---|---|
| root site: iHC pass + norm + 16 staging writes | 33.3 |
| X1' send side (all packets handed to the routers, own copy counted) | 7.9 (x on the root's hub at 41.2) |
| per chip: x multicast, router scores, top-8 merge, union, meta page, release | 69 to 71 (scores back at 41, the rest software on the hub) |
| per chip: experts + shared expert (release to partial complete) | root 73 (4 gate|up cores per bank), others 77 to 126, median 91 |
| per chip: partial handed on | 2 |
| slowest chip, x to partial | 195 (a different chip every run; 143 to 195 over the 32 chips) |
| root reduce: stage 1 landed / stage 2 landed / F written | 208 / 263 / 277 |
| X6 from the last partial ready to F on the site cores (includes the broadcast's transit to that chip) | 36 to 40 |
The root with 4 gate|up cores per bank is not the slowest chip. The spread between chips (the slowest is 20 to 30 %
over the median, and not the same chip from run to run) sets the pass time: X6 starts when the last partial is in.
DRAM bank endpoints differ between chips on this board (probe, log mk8b_mlp_latency2: the right-hand banks' nearest
worker column is 7 on 15 chips and 6 on 17), and the MoE placement is computed from chip (0, 0); the slow chips are
not only those 17.

Layer 0's dense FFN (`MlpLayer(dense=True)`: the MoE piece's given-routing form, 9 always-on plain slots of two BFP4
terms, no router; tests/test_mlp_layer.py test_dense): the root alone passes (log mk8b_dense_solo, the dense path's
first board run: partial against exact arithmetic on its two-term BFP4 share PCC 0.99998, gain 0.9867).
Two chips of a row, two of a column and all 32 pass too, one step of golden rows 0..7 each (logs mk8b_dense_pair_row,
_pair_col, _first). On 32 chips: x bit-equal on every chip, F bit-equal to the two-stage sum, partials against exact
arithmetic on each chip's share PCC 0.99998, gain 0.9855 to 0.9906; F against the reference (Hy4FFN, checkpoint
weights) PCC 0.99997, gain 0.9878; against exact arithmetic on the two-term weights PCC 0.99999, gain 0.9879;
streams against the golden streams_out PCC 0.99990, update PCC 0.99996, gain 0.9877. Its latency is not measured.

The pieces' own tests after the additive changes: ihc_site on the board 188 passed, 1 skipped (log mk8b_ihc_board),
on the mock 241 passed; collective on the mock 12 passed (its board ladder was run by the lead with the changed
sender in the tree); merges on the mock 66 passed.

L1 (mock, log mk8b_mlp_mock): persistent tensors 702,720 B of address space per core; largest CB set 568,704 B (a
root site core): 1,271,424 of 1,427,520 B on the root, 1,224,320 B on the other chips.

## 11. What was adapted in each piece, and what the attention half reuses
Adapted, without editing the piece unless said:
- fused/moe (not edited): two `RoutedExperts` instances sharing the hub tensors (the root's with 4 gate|up cores per
  bank and its hub / finishers / router cores moved by assigning `hub`, `fin`, `r_cores` before `descriptor()`); the
  hub kernel swapped for `kernels/mlp_hub.cpp`, which renames `kernel_main` of `hub_router.cpp` and includes it; the
  cores' constants (`_core_words`) and the router bias written with a replicating mesh mapper and `_core_words_key`
  set, because the piece's own host writes are for one device; the weight streams as one mesh tensor from
  `ttnn.from_host_shards`. It relies on these attribute names staying.
- fused/ihc_site (edited, additive; its 241 mock cases pass): `norm_out` (the norm in the SFPU on the site cores,
  the hand-over to the sender, `NormOut`), `per_row` (site shape), `cb_base` / `sem_base` (ids next to another
  piece's buffers), `gamma_to_device`. Its three program semaphores are still there.
- fused/collective (edited, additive; its 12 mock cases and its board ladder pass): `collective_sender.cpp` takes a
  persistent ready word (first argument, bit 31), ops without an own slot (bit 8 of the route count), and a table
  without routes. `Site` and `Fragment` are untouched.
For `fused/layer_attn`, from `fused/layer_common/`:
- `transport.Topology` / `Transport`: the persistent words, the staging and landings, `x_source_args()` (what the
  root's x source needs to feed the broadcast), `feed_args(coord)` + `hy4l::feed_reduce` (a hub hands its chip's
  partial on), `add_sender(desc, coord)`, `add_reduce(desc, coord, f_targets, f_address)`, `status()` / `reset()` /
  `stamps()`. X1 and X5 of the attention program are this broadcast and this reduce (X5 is a sum to the root).
- `sender.Sender`: any further op of the chip's one sender core (Xa, X3, X4 as explicit ops: landing core, address,
  counter word, routes), 16 ops per chip.
- `kernels/layer_common.hpp`: the words, bounded waits, `take_word`, stamps; `kernels/xfer_hub.cpp` as the
  smallest hub.
- `IhcSite.program(norm_out=NormOut(...))` on the root for the leading iHC pass of either program.
- the per-chip assembly pattern of `layer_mlp/program.py` `_chip_program`: take a piece's ProgramDescriptor, swap or
  wrap its hub, append reduce cores, the root's site and the sender (the sender last, after every other semaphore).
- the launch / hand-over scheme of section 4 and the rung ladder of `tests/test_transport.py`.

## 12. What limits a pass to 8 rows, and what 16 rows would need (analysis only, nothing built)
| link of the chain | what holds 8 | 16 rows is |
|---|---|---|
| transport (X1', X6) | nothing: payload bytes | a parameter (196,608 B). Time about x 2: X1' send 8 -> 14 us, X6 38 -> about 60 us with 4 reduce cores. L1: staging + landings 393 KB -> 786 KB, which does not fit; with 8 reduce cores 491 KB |
| iHC site | the page layout: a face is one [8 rows, 32 columns] row tile; coefficients, statistic and exchange partials are per 8 rows (two groups of 4 in the SFPU) | two row blocks through the same sweeps: a loop over blocks around each stage, a second coefficient / statistic page, partials of 1 KB. fn is fetched once. Streams, y, F, x double in L1 (about +75 KB per site core at 16 cores). Kernel work, not a rewrite |
| MoE x and activations | `[8, 32]` row tiles as custom_mm's left operand (row counts 1 / 2 / 4 / 8) | a kernel swap, now that it exists: fused/fidelity's `hifi_mm16` takes [16, 32] tiles (two faces of 16 rows) in one pass over the weights (board, log mk9_board_rows16: a 48 K tile x 2 BFP4 unit, one gate|up piece here, 0.78 us at LoFi, 1.63 us at {0, 2}). Row tiles become 1024 B; the finisher's SFPU step works on 16 rows instead of 8 |
| MoE down | one DST acquire holds a core's output tiles for the whole union: 6 columns a core today | fits: `hifi_mm16`'s dense layout holds 16 output tiles of 16 rows in DEST (fidelity GUIDE.md section 6) |
| MoE router | 8 rows of scores per tile; the hub's top-8 software is per row (about 3.4 us a row) | two score tiles; the hub's software doubles (28 -> 55 us) unless the rows are spread over the router cores |
| MoE union tables and buffers | MAX_SLOTS 80, MAX_UNITS 640; the activation and partial buffers hold every slot of the run and scale with slots x rows | a rewrite of those hand-overs: for about 130 slots and 16 rows the partial buffer alone would be 721 KB. They have to become rings |
| L1 | 1.27 MB of 1.43 MB on the root | does not fit as it is: x 196 KB as hub tensor AND as a CB on every core, the output buffer 196 KB, transport 491 KB. Needs the down cores writing straight into the sender's staging / the reduce cores' slots (drops the output buffer and 2 us) and the broadcast landing in the hub's x CB |
Estimate of a 16-row pass of this half from the measured stages (E; union of 16 rows about 80 experts, from the 8-row
unions' 81 % of a uniform draw): site 33 -> 43, X1' 8 -> 14, router phase 69 -> 100 (75 with the top-8 spread over
cores), experts 91 median / 126 max at 49 slots -> 150 / 190 at 81 slots if the stream stays the bound (1.8 us a
slot; fused/fidelity measured the 16-row matmul at +0.15 to +0.85 us per K 6144 unit at LoFi, a doubling only from
two passes on), X6 38 -> 60 (35 with 8 reduce cores and the sum on arrival),
launch and close 8: about 410 us, 360 with the two cheaper variants. Rows per second of this half: 29.0 k at 8
rows, 39 k to 44 k at 16: 1.35x to 1.5x.

## 13. Open, in order of what it would take off the 276 us
1. The slowest chip: 195 us x-to-partial against a median of 160. Per-chip placement (the bank endpoints differ
   between chips) and whatever makes single chips late in single passes.
2. The router phase, 69 us on every chip. Moving the router to one chip and broadcasting its result does NOT shorten
   the path: the root's router takes the same 69 us and its result then needs a broadcast (about 8 us) where today
   every chip starts its own router when x arrives; it would free 8 cores and 3 MB of DRAM reads per chip (room for 8
   reduce cores). What shortens it is the router itself (scores back at 41 us, 28 us of software).
3. X6, 36 to 40 us after the last partial (the part that cannot overlap with compute). Each chip already starts
   its stage-1 send the moment its own partial is complete. Where the time is (transport alone): stage 1 lands on the
   root 8.7 us after x is out, the heads' row sums land 23 us later (their sum of 4 slots x 12 tiles about 6 us,
   the hand-over, 7 x 98 KB converging on the root's two column links), the root's sum of 8 slots x 12 tiles takes
   13.5 us, the F write 1 us. Options, none built:
   - 8 reduce cores instead of 4 halve both sums and the per-core landing (about 10 us); the cores are not there next
     to the rectangular MoE placement unless the 8 router cores go (item 2) or idle filler cores are given up.
   - summing each slot as it lands (a counter word per slot, an fp32 running sum in L1) costs more work in total
     (two unpacks, an add and a pack per tile and slot: about 3.6 us a slot against 1.7 us in one sweep) and only
     wins when arrivals are spread; the heads' sums arrive bunched, so the expected gain is a few us at best.
   - one SFPU sweep over 8 DEST slots per tile instead of 7 two-operand adds: about 3 us.
   - a head cannot forward its row sum before its last member has landed.
4. The root's site, 33 us, of which the fn pages from DRAM are a large part (the site alone is 21 us at 16 cores
   with resident parameters).
5. Idle rows: a row mask in the hub (12 to 16 us when some rows are idle).

## 15. A second expert layout: 8 chips per group (`MlpLayer(split="tp8g4")`; note written 2026-11-20 17:30 UTC, before any board run)
(Section 14 is on the unmerged branch hy4-kernel/mlp-time; the number is kept free for it.)
Why: prefill and decode hold the routed experts twice and the two sets do not fit at 78 layers; the direction is one
copy with every routed expert split over 8 chips. This section is the decode side of that layout, next to tp32, off
by default. No kernel text changes: the build is Python (fused/moe/prepare.py, layer_mlp/program.py,
model/program.py, model/convert.py) and compile-time arguments the kernels already have.

### 15.1 The map and the files
Mesh 8 rows x 4 columns, chips row-major (chip c = 4 row + column). Group g = mesh COLUMN g = chips {4 k + g}; it
owns the routed experts [64 g, 64 g + 64) and nobody else holds them. Chip (row k, column g) holds slice k of each
of its group's experts: intermediate channels [256 k, 256 k + 256), `layout.tp_share(8)` = P 8, S 1 (one gate|up
pair of 221,184 B per bank and expert; expert 2,654,208 B a chip against 663,552 B at tp32).
`prepare.chip_group("tp8g4", c)` = (c % 4, c // 4); `MlpLayer.group(coord)` = (column, row).
Files `<out>/layer<L>/tp8g4/chipNN.{gate_up,down}.tensorbin`, per chip 66 entries: local ids 0..63 = experts
64 g .. 64 g + 63, then two entries for the shared expert's two BFP4 terms (15.2), ZERO on the groups that do not
hold it (never read; a mesh tensor needs one shape for all its shards): 175 MB a chip and layer, 5.6 GB a layer on
disk and in DRAM, against 171 MB / 5.48 GB at tp32 (the padding is 3 % of it).
The layout is a parameter: `MlpLayer(split=)`, `Stack(mlp_split=)`, `convert.py --split`; tp32 is the default
everywhere and its descriptors are built by the same lines as before.
Each chip's hub runs the whole router and builds the union of ITS group only: `hub_router.cpp`'s compile-time
arguments 12 (expert_base = 64 g), 13 (expert_count = 64), 14 (n_plain), 15 (plain_id0 = 64), set chip by chip in
`MlpLayer._group_args`; `prepare.chip_union` is the host mirror (`layout.union_of(base, count)` plus the plain slot).

### 15.2 The shared expert: option (a), built
It lives on ONE group at P 8 (`prepare.GROUP_SHARED` = 3, not the root's column): n_plain = 1 on those 8 chips,
0 on the other 24; entries 64, 65 of their streams. No kernel change, and the shared expert is stored once.
Cost from the recorded picks (mk11_picks.pt, 8 rows from the three texts, 77 layers, 154,000 (step, layer) samples):
mean union 53.2; the busiest group holds 16.7 routed experts on average (median 17, p99 22, max 29 of 64); with the
shared expert's 2 entries on a fixed group the busiest chip streams 17.4 entries (17.37 to 17.41 whichever group):
46.1 MB a layer against 36.7 MB at tp32 (53.2 + 2 entries x 0.66 MB): x 1.26.
Not built: (b) two shares in one program (kernel work); (c) zero-padded to P 8 everywhere (the 4 x bytes on every
chip: +5.3 MB on the busiest chip where (a) adds 1.8). Rotating the group by layer is not proposed: the expected
busiest chip is the same for every fixed group, and choosing per layer the group the recorded picks load least
gives 17.1 entries instead of 17.4 (-0.8 MB, 1.7 %) at the price of one MoE program per choice (n_plain is a
compile-time argument: 4 programs instead of 1) or of a kernel change.

### 15.3 Layer 0's dense FFN stays tp32
`Stack._mlp(dense=True)` is a second `MlpLayer` with its own program already (no router, given routing, 9 plain
entries of two terms): it keeps split tp32 and its files. Cost: nothing new. L1: its buffers are the tp32 sizes
(below) and its tensors are the shared ones; compile variants: the dense program never shared a binary with the MoE
program (other defines, its own sync words). Dealing the 9 slices over the groups (3 / 2 / 2 / 2 at P 8) would
make group 0's chips stream 15.9 MB where every chip streams 11.9 MB today, for one layer of 78: not proposed.

### 15.4 Program variants
Kernel binaries of the half over the 32 chips (mock, log tp8_mlp_mock_2): 32 at tp32, 35 at tp8g4. The three more
are `mlp_hub.cpp`: one per group for the 31 chips (expert_base, n_plain) and the root's (group 0, its own instance),
5 instead of 2. Every other source keeps its count; all of them are new binaries once (P 8, S 1). Kernels per chip
are unchanged (13 / 15 / 18), so nothing is added to a launch. Compile: the mock session that first built the
tp8g4 half took 30 s for the two layouts against 5 s with the cache warm (tp8_mlp_mock_1 against _2): about 25 s,
once. Program-cache entries of the model are the same in both layouts (one MoE MLP program for all layers).
base / count / n_plain as runtime arguments would save 3 hub binaries and nothing at run time; they would only be
needed for a shared group chosen per layer (15.2). Kept compile-time.

### 15.5 L1 at P 8, S 1 (mock; logs tp8_mlp_mock_2, tp8_model_mock_1)
The gate|up weight ring does NOT grow: a 221 KB pair is streamed as 4 blocks of 55,296 B into the same ring of 3
blocks. What grows is the activation buffer, on EVERY core (it is at one address for the finishers' multicast):
NF x SL x P tiles = 67,584 B at P 2, 270,336 B at P 8 (+202,752); the down ring 69,120 -> 82,944 B and the
finisher's output ring 8,192 -> 32,768 B. Circular buffers per core role, B (tp32 -> tp8g4):
| role | tp32 | tp8g4 |
|---|---|---|
| hub, sender, cores without a role | 351,616 | 554,368 |
| gate\|up | 521,600 | 724,352 |
| down | 423,808 | 640,384 |
| finisher | 361,856 | 589,184 |
| router | 418,176 | 620,928 |
| reduce (heads) | 376,192 | 578,944 |
| root site core, half alone / in the model | 568,704 / 580,992 | 771,456 / 783,744 |
With the persistent tensors:
| form | tensors | worst core tp32 | worst core tp8g4 |
|---|---|---|---|
| the half alone, its own tensors (702,720 B) | 702,720 | root site 1,271,424 (156,096 free) | root site 1,474,176: 46,656 B OVER; other chips' gate\|up 1,427,072 (448 free) |
| the half alone, `MlpLayer(arena=True)` | 407,808 | 976,512 | root site 1,179,264 (248,256 free) |
| the model (6 layers, mock) | 412,864 | P2 1,142,656 (284,864 free); MLP root 993,856 | MLP root site 1,196,608 (230,912 free); other chips 1,137,216 |
So in the form that serves (fused/model: transport and hub x / output on the arena) it fits, and the MLP program on
the root becomes the tightest program of the step (230,912 B free against P2's 284,864). The half ALONE with its own
tensors does not fit the root: what gives is where the stand-alone half keeps its transport and hub buffers, not S
or the cores per bank: `MlpLayer(arena=True)` puts them on one L1 tensor of 294,912 B with the model's ranges
(staging, landings, hub x / out; five different cores: model/PLAN.md section 2), and is the default for a grouped
split. tests/test_split.py runs BOTH layouts in that form, so the comparison is like for like.
Units: 65 slots x 8 = 520 of MAX_UNITS 640; max_slots 65 of MAX_SLOTS 80.

### 15.6 Uneven work and the wait graph
A chip's list is its group's part of the union: 0 slots (nobody picked the group, and it is not the shared
expert's) up to 65 (8 rows x 8 picks all in the shared expert's group). In the recorded picks no group was ever
empty; both ends are tests (crafted picks: tests/test_split.py test_crafted; one chip: moe/tests/test_group_chip.py).
With U = 0 a chip does what the piece does for an empty union (down_writer.cpp: zero tiles to the output buffer and
its count on SEM_OUT; gate|up and finishers have no items; the router ran as always): its partial is zero and it
hands it on as any other, about a router phase after x.
Section 6's graph holds unchanged, because no wait in it is on a LIST: every wait is on a count of cores or parts
(SEM_OUT = the chip's down cores, W_S1 = the row's 4 chips x parts, W_S2 = 8 heads x parts, ready bits), and every
edge still goes to a lower rank. What changes is only the times: an idle chip is ready about 70 us after x, the
busiest later than today. An early partial is a plain L1 write into the head's stage-1 landing (reduce cores, which
the MoE does not use) and its count; the head sums when all four are in, as today when chips finish 143 to 195 us
apart. Launch order is as today (a head is launched before its row's members, the root first), so a count cannot
be zeroed after it landed. Bounds: a full group is about 4 x today's largest stream on that chip (172 MB): well
under a ms against bounded waits of 0.1 s and more (HY4_SPIN_LIMIT, HY4L_WAIT_LIMIT, the model's canary limit).

### 15.7 What assumed "every chip carries the same list"
In the kernels, the transport and the reduce: nothing (partials are [8, 6144] BF16 whatever made them; the picks
buffer on every hub still holds all 8 picks of every row). On the host: the per-chip golden of
tests/test_mlp_layer.py (`Weights.moe(per_chip=True)`: now by split) and its PCC of a partial, which does not exist
for a zero partial (now: such a chip's partial must be zero bit for bit). The latency test's "bytes per chip".

### 15.8 Paths that have never run on the board, and the order
New on the board (compile-time variants of code that has run; no new kernel text): the router hub with
expert_base / expert_count at P 8 (expert parallel ran base / count at P 64; tp8 ran with the host's routing);
P 8, S 1 with the rectangular placement, 4 down cores per bank (6 output columns a core, DenseSplitAcc) and the
plain slot of two terms (PLAIN_TERMS at pb 1: 8 blocks an item); U = 0 behind the router; 65 slots x 8 units; the
hifi_mm kernels (the model's "p02") at P 8; chips of one program running different lists; the stand-alone half on
its own arena. Order: one chip (test_group_chip.py: empty first, alone), the half's rungs solo / pair_row /
pair_col / 32 chips, crafted ends, layers 1 to 5 in both layouts, latency, then the 6-layer step.

### 15.10 L1 at 78 layers (mock, log tp8_model_mock_78; the lead's question)
No L1 tensor grows with the number of layers in the form fused/model builds since its section 17 (one MlpLayer for
all MoE layers, stream addresses and bias as launch arguments, gammas in the DRAM site table): the mock's Stack has
412,480 B of tensors after layer 1 and after layer 77, 412,864 B with the programs built, in both layouts, and
9 program-cache entries at 78 layers as at 6. So the 6-layer figures are the 78-layer figures:
| 78 layers, mock | tp32 | tp8g4 |
|---|---|---|
| root site core in the MLP program | 993,856 (433,664 free) | 1,196,608 (230,912 free) |
| tightest core that is not the root's: an attention core in P2 | 1,142,656 (284,864 free) | the same: P2 does not change |
| a gate\|up core in the MLP program (any chip) | 934,464 (493,056 free) | 1,137,216 (290,304 free) |
With what a serving process has beside the Stack (model/PLAN.md section 50: 435,072 B of tensors in the pool form,
the prefill stack's and the ends' in it) the root site core has 208,704 B free and the P2 core 262,656 B (E: the
mock's buffer sets on that section's tensor figure). What would take more is not depth but the full-indexer program
set (model/PLAN.md section 52: about 561 KB of tensors expected, not built): the root site core would then have
about 82 KB free in the MLP program at tp8g4 against 285 KB at tp32 (E).

### 15.11 Why the activation buffer is on every core, and what restricting it takes (not built)
The piece declares four buffers on the WHOLE worker grid, first, so that each has one L1 address on every core
(moe/program.py `descriptor`: x, the meta page, the activation buffer, the finishers' partial buffer). For the
activation buffer the reason is the hand-over: a finisher MULTICASTS a slot's tiles over the grid's NoC rectangle
(finish_writer.cpp, `grid_mcast_write` with the rectangle of all 120 cores), and a multicast writes the same address
on every core of its rectangle, reader or not. Only the down cores read it (32 working ones of 120); on the hub,
router, sender, reduce, site and idle cores the range is address space that must merely not hold anything else.
Restricting it: the multicast over the down cores' two rectangles (one per side of the chip) instead of the grid,
the buffer declared on the down cores only, and its address handed to the finishers as an argument (today each
takes `get_write_ptr` of its own copy): finish_writer.cpp and program.py, data movement only, no compute kernel.
It would give 270,336 B back on every core that is not a down core (the root site core: 230,912 -> 501,248 B
free), and fewer destinations per multicast. The partial buffer (180,224 B, both layouts) is on the grid for the
address alone: it is written by unicast and read by the finishers only; declared on the finishers with its address
as an argument of gate_up_writer.cpp it gives 180,224 B back on every other core, in tp32 too.

### 15.12 16 rows with this layout (accounting; nothing built)
A [16, 32] row tile is 1,024 B (2,048 B in Float32). A group has 64 experts, so a chip's list stays at most 65
slots whatever the rows: the union tables (MAX_SLOTS 80, MAX_UNITS 640) hold as they are, where tp32 at 16 rows
needs about 130 slots and section 12's rewrite of those hand-overs. But the buffers double with the tile: on every
core x 196,608 B, the activation buffer 540,672 B, the partial buffer 360,448 B, meta and control 6,784 B:
1,104,512 B before a role's own buffers (gate|up + 174,080) and the tensors (412,864 B at 8 rows, more at 16):
about 1.69 MB of 1.43 MB. So as it is the MLP half at 16 rows has NO place in L1 with this layout (nor with tp32:
section 12). With 15.11's two restrictions it has: gate|up cores 0.38 MB of buffers, finishers 0.63 MB, down cores
0.83 MB (0.64 MB if x is not multicast to them either), the root's site cores about 0.5 MB, beside tensors of 0.45
to 0.55 MB (E). The matmul and the finisher at 16 rows are section 12's (hifi_mm16, a kernel swap).

### 15.13 DRAM a chip at 78 layers, and the shared expert's zeros (accounting)
Routed experts: 64 x 2,654,208 B = 256 x 663,552 B = 169.87 MB a chip and layer in both layouts. The shared
expert's two terms: 1.33 MB on every chip at tp32; 5.31 MB at tp8g4, real on the 8 chips of group 3 and zeros on
the other 24. Over the 77 MoE layers: 13.182 GB a chip at tp32, 13.489 GB at tp8g4 (+0.307 GB, + 2.3 %), of
which 0.409 GB are zeros on each of 24 chips; with the rest of the model's DRAM (model/PLAN.md section 18: 14.931 GB
a chip at 78 layers) 15.24 of 34.05 GB. Layer 0 is unchanged (11.9 MB a chip).
The two BFP4 terms on two different groups (n_plain = 1, plain_terms = 1 on each): the plain-slot code would build
and run it, and the result would be WRONG: the two terms are one weight. gate_up_compute accumulates both terms'
products into the same gate / up sums before the finisher's activation, and the down matmul multiplies the one
activation by both terms; two groups each running one term compute swiglu(x q1) d1 + swiglu(x q2) d2, not
swiglu(x (q1 + q2)) (d1 + d2). Only the down side is linear in its terms, and it needs the full activation, i.e.
both gate|up terms (2/3 of the bytes) on both groups. What would remove the zeros is a second, small stream tensor
for the plain entries on the chips that hold them (the stream readers take one address a kernel today: a
data-movement change), or the one-copy layout's own answer for the shared expert.

### 15.9 Measured (2026-11-20 17:40 to 18:26 UTC; logs /mnt/data/zni/hy4/logs/tp8_*.log)
A foreign user's device jobs (gpt_oss prefill on chips 0, 1, 4, 5, outside the Hy4 lock) ran on this Galaxy from
about 17:48 to 18:09 and again from 18:11:39 and 18:25:56. Every board job of this section before 18:09 falls in
that window (none failed); the figures of record below are from jobs with a quiet board checked before and after.
Host (tp8_host_2): the 32 chips' partial goldens with `chip_union` sum to reference routed + shared (random
router, all picks in one group, one group avoided; shared on group 0 or 3); layer 1's files of chips 0, 6, 7, 31
are bit-equal to the streams built from the checkpoint. Conversion: 28 to 31 s and 5.606 GB a layer (layers 1 to 5).
One chip, in the window (tp8_chip_custom64b, _custom192, _p02; 24 cases, each passing at its first run): U = 0
behind the router leaves a zero partial over a stale output buffer; 1, 15 / 16, 64 and 65 slots against the
BFP4-rounded golden PCC 0.99853 to 0.99864, gain 0.985 to 0.990 (custom_mm), PCC 0.999997, gain 0.9991 to 0.9994 (p02).
The half on 1 / 2 / 2 / 32 chips, in the window, each at its first run (tp8_mlp_solo, _pair_row, _pair_col,
_first): words at rest, F = the two-stage sum bit for bit, partials PCC 0.99998 or more against each chip's own
BFP4 share. Crafted ends, in the window (tp8_mlp_crafted): 64 slots on the root's group with 16 idle chips, 65
slots on the shared expert's group with 24 idle chips, one idle group: idle partials zero after a step that left
every buffer dirty, F against exact arithmetic on the BFP4 weights PCC 0.99998 in both layouts, F tp8g4 against
F tp32 PCC 0.999985. Layers 1 to 5, four steps each, in the window (tp8_mlp_layers): x and picks identical in the
two layouts on 20 of 20 steps; F tp8g4 against F tp32 PCC 0.999982 to 0.999992, gain 0.9965 to 1.0015; against
exact arithmetic on the BFP4 weights tp32 PCC 0.999984 to 0.999994, tp8g4 0.999983 to 0.999994; against the
reference PCC 0.9917 to 0.9990 in both. (The 32-chip correctness jobs repeated on a quiet board: 15.14.)
Latency of the half, quiet board (tp8_mlp_latency3; traced, 20 replays, one synchronize; recorded picks, zero
expert weights, custom_mm, arena form for both; us per call with 8 calls per trace / as a trace of its own):
| union (routed experts per group) | tp32 | tp8g4 | busiest chip MB tp32 -> tp8g4 |
|---|---|---|---|
| 33 (11, 9, 6, 7) | 242.2 / 261.4 | 220.1 / 237.6 | 23.2 -> 29.2 |
| 48 (14, 11, 15, 8) | 275.6 / 294.1 | 244.9 / 263.8 | 33.2 -> 39.8 |
| 53 (16, 10, 11, 16) | 281.6 / 300.6 | 256.8 / 276.4 | 36.5 -> 47.8 |
| 64 (14, 12, 20, 18) | 302.5 / 320.7 | 271.4 / 290.0 | 43.8 -> 53.1 |
tp8g4 is 22 to 31 us FASTER, although its busiest chip streams 1.2 to 1.3 x the bytes; two passes inside the
window gave the same within 1 us (tp8_mlp_latency2, _latency_stamps). Stamps (x to partial, us, min / median / max
over a group's 8 chips): tp8g4 at union 53: 152 / 154 / 155 (16 slots), 122 / 123 / 126 (10), 126 / 132 / 139 (11),
163 / 166 / 171 (16 and the shared expert); tp32, 55 entries on every chip: 154 to 198 over the 32 chips. A tp8g4
chip costs about 82 us + 4.6 us a slot of 2.65 MB (the shared expert about 12), a tp32 chip about 70 us + 1.8 us a
slot of 0.66 MB with a tail of 20 to 30 %: the stream is not the bound at tp32, the work per slot is (hand-overs,
the finishers' multicasts), and tp8g4 has a third of the slots on its busiest chip and no tail to speak of.
The worst case (all 64 picks in one group: about 82 + 65 x 4.6 = 380 us x to partial by that slope, against 216
for tp32 at a union of 64) is timed in 15.14: 496 and 519 us for the half.
The 6-layer step of fused/model, quiet board (tests/test_ends_fused.py test_step; real weights, "p02" kernels, the
mixed goldens 31:0,31:1,1022:2,1022:3,1000:4,1000:5,3000:0,3000:1, one step a trace, fused ends, corrected
reference; logs tp8_step_mix_L6_tp32_b, tp8_step_mix_L6_tp8g4_b):
| | tp32 | tp8g4 |
|---|---|---|
| ms per step (three rounds) | 3.575 (3.575, 3.580, 3.584) | 3.440 (3.442, 3.440, 3.442) |
| without the HEAD | 3.406 | 3.271 |
| tokens = the goldens' | 8 of 8 | 8 of 8 |
| streams / logits PCC against the goldens | 0.998097 / 0.997100 | 0.998039 / 0.996931 |
| expert union per MoE layer (device picks) | 54, 52, 50, 46, 47 | the same |
| 20 single replays | 0 bits differ, statuses empty | 0 bits differ, statuses empty |
- 0.135 ms over 5 MoE layers = 27 us a MoE layer, the half's own figure. Carried to 77 MoE layers: about - 2.1 ms on
the 46.2 ms pass of model/PLAN.md section 51 (E; not measured: the 77 layers are not converted).
Mock regression (tp8_regress_mock: model/tests/test_mock.py, layer_mlp/tests, moe/tests, ihc_site/tests in one
process): 383 passed, 89 skipped, 0 failed.

### 15.14 78 layers, both layouts (2026-11-20 19:58 to 21:06 UTC; every job on a quiet board, checked before and after)
All 77 MoE layers converted to tp8g4 (model/convert.py --split tp8g4: 431,639,814,144 B, 27.9 to 41.0 s a layer;
`--verify` re-hashed 77 of 77; host only, no device opened; logs tp8_convert_1, tp8_convert_78, tp8_convert_verify).
Health pair before the jobs clean (tp8_health_1a / 1b). No timeout, no device error, every status empty in every job.
The step in fused/model's form of record (tests/test_ends_fused.py test_step: one trace with the fused ends, fixed
order, corrected goldens, latent scale 1.0430, three rounds of 20 replays; tp32 re-measured in the same session):
| golden (steps a trace) | union mean | tp32 ms (three rounds) | tp8g4 ms (three rounds) | difference | a MoE layer | tokens tp32 / tp8g4 |
|---|---|---|---|---|---|---|
| mixed 31:0,31:1,1022:2,1022:3,1000:4,1000:5,3000:0,3000:1 (1) | 48.55 / 48.49 | 46.158 (46.158, 46.182, 46.208) | 43.888 (43.892, 43.888, 43.896) | - 2.270 ms: 173.3 -> 182.3 tokens/s | - 29.5 us | 8 of 8 / 7 of 8 |
| P3000 (1) | 33.52 | 43.697 (43.711, 43.705, 43.697) | 42.176 (42.207, 42.183, 42.176) | - 1.521 ms: 183.1 -> 189.7 | - 19.8 us | 8 of 8 / 8 of 8 |
| P31 (2) | 37.71 / 37.58 | 44.364 (44.364, 44.367, 44.378) | 42.555 (42.555, 42.558, 42.573) | - 1.809 ms: 180.3 -> 188.0 | - 23.5 us | 8, 8 of 8 / 7, 7 of 8 |
Logs tp8_L78_{mix,P3000,P31}_{tp32,tp8g4}(_b). tp32 today equals model/PLAN.md's figures (46.165, 43.691, 44.351).
6 layers again on the quiet board: 3.572 against 3.442 ms (tp8_L6_mix_*_c). The gain grows with the union.
Streams after layer 77 / device logits against the goldens (PCC), tp32 then tp8g4: mixed 0.989563 / 0.960607 and
0.989486 / 0.960192; P3000 0.987511 / 0.994715 and 0.987853 / 0.994743; P31 step 1 0.978819 / 0.948130 and
0.978107 / 0.947022. 20 single replays bit-equal in all six jobs; the ends' logits against the reference tail on
the step's own streams 0.999996 or more.
The token (test_step's ROW FACTS): ONE row, the same in the mixed step and in P31: P31's step-0 row (streams PCC
0.853 against its golden; model/PLAN.md section 38). Golden token 802, the golden's own margin 1.658 logits. tp32:
802 at 22.743, 3061 at 22.726: kept by 0.017. tp8g4: 3061 at 22.770, 802 at 22.638: lost by 0.132. The row's picks
differ between the layouts in 2 of 77 MoE layers (first at layer 6); the other rows' in 4 to 42 layers, all with
their goldens' tokens (margins 1.5 to 15). Deterministic in both layouts (a run of tp8g4 overlapped by a foreign job
gave the same bits). In P31's second step that user's row is fed the wrong token and stays off. The row is 1.6
logits away from the reference's margin in both layouts; which side of zero it falls on is the order of the sums.
32 rows untraced (tests/test_chain.py accuracy, P31, host tail on the device's streams; tp8_L78_acc_P31_*):
tp32 31 of 32 (the miss at a golden margin of 0.346), tp8g4 29 of 32 (that row, the step-0 row of the paragraph
above, and one at a margin of 0.24); HF's token in the device's top 5 on 32 of 32 in both; picks shared with HF 91.96 % against 91.81 %; logits
PCC min 0.948149 against 0.947022. (tp32's own earlier run of this test, mk11_b78_P31, had 29 of 32 with the three
rows tp8g4 has today.)
The board as loaded for the 78-layer step: L1 tensors 412,864 of 1,427,520 B per core in both layouts; the
programs' largest buffer sets as compiled on the board (Stack.l1_report in tp8_stamps_L6_tp8g4): MLP root site core
(5, 0) 783,744 B: 230,912 B free; MLP on the other chips 724,352 B on a gate|up core: 290,304 free; P2 729,792:
284,864 free: the mock's figures. DRAM 15.24 GB a chip against 14.934 GB with tp32; load 132 to 176 s.
Which group a layer waits for (tests/test_group_stamps.py: ONE untraced step of the mixed goldens, the MLP half's
hub stamps of all 32 chips after every MoE layer; MLP stamp build, not a latency figure; tp8_stamps_L78_*):
| x arrived -> partial complete, us, over the 77 MoE layers | tp32 | tp8g4 |
|---|---|---|
| the slowest chip of a layer, mean (max) | 219.3 (239) | 184.4 (215) |
| the median chip of a layer, mean | 185.3 | 165.6 |
| a group's median chip, mean over the layers, groups 0 to 3 | 186.3, 187.3, 187.1, 186.6 | 159.4, 160.7, 159.7, 171.7 |
| layers on which the slowest chip is in group 0 / 1 / 2 / 3 | 16 / 26 / 17 / 18 | 14 / 18 / 13 / 32 |
| busiest group, routed experts, mean (max) | 15.36 (20) | 15.35 (20) |
The slowest chip is 35 us earlier with tp8g4, which is the step's 29.5 us a layer. The shared expert's group is the
slowest on 32 of 77 layers and 12 us behind the others on average: its two entries are where the next few us are
(a per-layer choice of that group, 15.2; not built).
The owed repeats on the quiet board: the half's latency (tp8_mlp_latency5: tp32 243.3 / 274.7 / 280.6 / 303.1,
tp8g4 220.5 / 245.1 / 256.7 / 270.8 us at unions 33 / 48 / 53 / 64: section 15.9's table within 1 us), the crafted
ends (tp8_mlp_crafted2) and layers 1 to 5 in both layouts (tp8_mlp_layers2: 20 of 20 steps with identical x and
picks, F tp8g4 against F tp32 PCC 0.999982 to 0.999992): the figures of 15.9 to the last digit.
THE WORST CASE, timed (tp8_mlp_latency5; crafted, zero weights): all 64 picks in one group: tp8g4 496.1 us (the
root's group) and 519.0 us (the shared expert's group, 65 slots) against tp32 301.6 / 300.6: + 195 to + 218 us for
that layer; the busy group's chips 408 to 433 us from x to partial, the idle groups' 68 to 70 (87 with the shared
expert alone). The recorded picks' busiest group never held more than 29 (about 215 us from x to partial by the
slope, tp32's time at a union of 64); the steps above had at most 20.
Not covered: a quiet-board repeat of the one-chip cases and the four rungs (they ran inside the foreign-job window;
the 32-chip jobs that contain them were repeated); 8 rows of 8 different texts at 78 layers (no such goldens);
idle rows; the full-indexer layers; 16 rows; a serving run (vLLM, AgentX) with this layout; prefill reading the same
copy (the layout's purpose) is the other owner's side and nothing of it was run here.
