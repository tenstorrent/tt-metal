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

## 14. Rows per pass: what R = 16 and R = 32 take in this half (plan; nothing built, 2026-11-20)
Why: block verification of drafted tokens needs 16 to 32 rows a pass, of which 4 to 32 are live; the figure of merit
is the half's time against LIVE rows and union, with the row mask as the normal case. (M) measured in this piece
today, (X) measured elsewhere, (E) estimate from the stamps' scaling.

### 14.1 What is built for 8 rows, and what R rows change
| item | today (8 rows) | R = 16 | R = 32 | kind of change |
|---|---|---|---|---|
| row tile | [8, 32] BF16, 512 B; `ROWS` is a define in every MoE kernel and `layout.ROWS` in Python | [16, 32], 1024 B | [32, 32], 2048 B (an ordinary tile) | the kernels take ROWS already; the matmul call and the SFPU row loops do not |
| expert matmuls (gate\|up, down) | custom_mm / hifi_mm: 8 rows per MVMUL | `hifi_mm16` (fused/fidelity, board-proven in its lab kernel: [16, 32] tiles, 8 MVMULs per K tile and pass, Dense / Default layout, no split accumulators, no merge) | not built: four SrcB faces, 16 MVMULs per K tile and pass, 64 DEST rows per output tile (fidelity GUIDE 6) | a kernel variant per R (gate_up_compute, down_compute); p02 stays exact for BFP4 |
| their cost per weight tile (X, GUIDE 6) | max(unpack 7.5 ns, 4.2 ns x passes) = 8.3 ns at p02 | 16.6 ns | 33 ns (E) | a gate\|up piece (96 tiles): 0.8 / 1.6 / 3.2 us against 6.9 us of stream per piece (M: 61 us for 49 slots on 48 cores): still stream-bound at 32 rows |
| down DEST | 4 output tiles of a core in 4 FP32 DEST slots, 6 with DenseSplitAcc | 16 tiles of 16 rows fit (Dense) | 8 tiles of 32 rows fit; a core has 6 | fits |
| finisher | per unit: 8 partial tiles unpacked, clamp / silu / 2 mul over 8 rows, pack; 6 cores keep up (their loop waits 44 to 51 of 62 us for partial sums, 1 to 2 us for compute, M) | SFPU work x 2, tiles x 2 | x 4 | a finisher has about 3 us per unit before it becomes the bound; x 2 is on the edge, x 4 is not: 12 finisher cores at R = 32 (the relay makes more finishers free of the multicast problem) |
| x on the chip | hub tensor 98 KB + the same as a CB on EVERY core | 196 KB | 393 KB | does not fit as it is (a gate\|up core: 521 KB of CBs + 702 KB of tensors of 1,427 KB): x must stop being a whole-grid CB at full size. Only the gate\|up and router cores need it; the down cores and finishers do not (allocate it per role: -98 KB x R / 8 on 46 cores is not the issue, the 48 gate\|up cores are): at R = 32 a gate\|up core holds 393 KB of x + 166 KB weight ring + buffers: about 660 KB of CBs if the partial and activation buffers below shrink |
| partial buffer (FP32, every slot of the run, whole grid) | 180 KB | 360 KB | 721 KB | must become a ring on the finisher cores only (a finisher's slots in flight, not all 11): 8 slots x P x S x 2 tiles = 64 tiles: 64 / 128 / 256 KB on 6 to 12 cores |
| activation buffer (whole grid) | 68 KB | 135 KB | 270 KB | needed on the down cores (and on the hub with the relay) only |
| meta page | w[8][80] BF16 + counters, 4.4 KB | w[16][160]: 8.3 KB | w[32][160]: 13.4 KB | MAX_SLOTS 80 -> 160 (union of 32 unrelated rows about 139 + 2, X), MAX_UNITS 640 unchanged at P = 2; one more multicast packet |
| router scores | one FP32 [8, 32] tile per column | 2 (or one [16, 32]) | 4 (or one [32, 32]) | the router matmul through hifi_mm16 / the 32-row form; its 13 us from x to the tile (M) is not the matmul's own time, see 14.3 |
| top-8 per row | router_rows: 8 router cores, row r on core r; a core's cut of 256 candidates 19 us (M) | 2 rows a core: cut 38 us | 4 rows a core: 76 us | the cut scales with R on 8 cores: it must leave the router cores' BRISCs (14.3) |
| hub union | 8 rows read from the picks buffer, 5.7 us with the meta multicast and the release (M) | about 8 us (E) | about 12 us (E) | a loop bound |
| row mask | one word, 8 bits | 16 bits | 32 bits | none |
| output buffer on the hub | 98 KB | 196 KB | 393 KB | the down cores should write straight into the sender's staging / the head's landing (PLAN 12): the buffer and its 2 us go |
| X1' (x from the root to 32 chips) | 98 KB: 7.9 us send side, 3.8 us multicast on the chip (M) | 196 KB: 11 + 7.6 (E: 33 KB / us on the sender, 26 GB/s on the chip) | 393 KB: 17 + 15 | payload parameter; staging on the sender core x R / 8 |
| X6 (32 partials to the root) | 98 KB a chip: 40 us after the last partial with 4 reduce cores (M) | about 60 (35 with 8 reduce cores and the sum on arrival, E) | about 100 (60, E) | landings: 12 x 24.6 KB per reduce core today: x 2 does not fit with 4 reduce cores, 8 reduce cores at R = 32 need 491 KB x 2 |
| root site (iHC post + pre + norm) | 33 us for 8 rows, of which about 15 is per-row work on 16 cores (M: 21 with resident fn, launch 5) | about 48 (E) | about 78 (E) | row blocks through the same sweeps (PLAN 12); streams, y, F, x per site core x R / 8 |

### 14.2 The time against live rows and union (E from today's stamps; "all" = row mask, relay, router options)
Today's half with everything on (32 chips, 8 rows built) is F + e x (U + 2) with e = 1.25 us per slot at the stream's
rate (M: 61 us for 49 slots on a chip; 2.04 in the first 32-chip table, which had the finisher tail in it) and
F = site + X1' + router phase + finisher / down tail + X6. A masked row costs nothing in U; it still costs its share of
everything that moves [R, 32] tiles (site, X1', the x multicast, X6), because those are sized by R, not by live rows.
So with R = 32 built and 4 live rows the fixed part is the 32-row one. Two ways to make it follow the live rows:
* (a) row blocks: R = 8 B, the pass's geometry chosen per pass as B_live = ceil(live / 8) blocks with the live rows
  packed into the lowest blocks by the scheduler; transports and the site move B_live x 98 KB; the matmul form is the
  one for 8 B_live rows. Needs the three matmul forms (8, 16, 32 rows) in one kernel binary (size) or one program
  per B (program cache entries x 3: the launch-argument form keeps that at 3 x 3 programs for all layers).
* (b) one geometry R with a masked tail: simplest, but 4 live rows pay the 32-row site and transports.
Estimates (E), union from the measured sharing (X, AGGRESSIVE.md: 4 consecutive tokens of one conversation 21, 8: 34,
16: 53, 32: 66 to 71; unrelated rows 48 / 87 / 139 for 8 / 16 / 32), one program per B as in (a), 8 reduce cores, the
router cut moved off the BRISCs (14.3), us per call:
| live rows | geometry | union | site | X1' + x multicast | router phase | experts (1.25 x (U + 2) + 4) | X6 | half |
|---|---|---|---|---|---|---|---|---|
| 4, one conversation | 8 | 21 | 33 | 12 | 30 | 33 | 28 | about 136 |
| 8, one conversation | 8 | 34 | 33 | 12 | 30 | 49 | 28 | about 152 |
| 8 unrelated | 8 | 48 | 33 | 12 | 30 | 67 | 28 | about 170 |
| 16, 4 conversations x 4 | 16 | about 60 | 48 | 19 | 36 | 82 | 35 | about 220 |
| 16 unrelated | 16 | 87 | 48 | 19 | 36 | 115 | 35 | about 253 |
| 32, 8 conversations x 4 | 32 | about 100 | 78 | 32 | 48 | 132 | 60 | about 350 |
| 32, one conversation | 32 | 68 | 78 | 32 | 48 | 92 | 60 | about 310 |
| 32 unrelated | 32 | 139 | 78 | 32 | 48 | 180 | 60 | about 398 |
Per live row: 34 us at 4 rows, 19 to 21 at 8, 14 to 16 at 16, 10 to 12 at 32: the half's rows per second rise 3 x
from 4 to 32 rows. The experts are the part that scales with the union alone; everything else is the price of the
geometry. (The union for mixed blocks, "4 conversations x 4", is my interpolation between the two measured cases.)

Basis of 14.2's figures, as of 2026-11-20 04:35 UTC. Measured (M): site 33, X1' 7.9 + 3.8, X6 40 with 4 reduce cores
(32 chips, mk8b_mlp_latency2); the stream's 1.25 us per slot and the experts' tail of 9 us with the relay (one chip:
61.3 us for 49 slots, last down core at 70.2 us; mlpt_rt_relay); the router phase 38.5 us with the router set and cut2
(one chip, mlpt_b2a). Estimates (E): the router phase of 30 us in the table (it assumes the cut moved off the BRISCs;
38.5 is what is measured), X6 at 28 us (8 reduce cores: not built, not this piece's), every 16- and 32-row line, the
unions of mixed blocks, and ALL of it as a 32-chip figure: relay and the router options have not run in the layer
program on the board (the ladder stopped at its first rung, a stall whose cause is not found: fused/moe/README.md).
With the measured pieces only, 8 unrelated rows at a union of 48 would be 33 + 12 + 38.5 + 70 + 40 = about 194 us
if the one-chip figures carry over to 32 chips, against 299 measured today with real weights (276 in the first
table with zero weights).

### 14.3 The form that was decided (lead, 2026-11-20): sub-passes of 8 rows, the experts streamed once
R = 16 is TWO sub-passes of 8 rows through the same buffers inside one program (one launch, one set of fabric
connections and weight streams), R = 32 four; a row mask per pass; a sub-pass with no live row costs its launch
share only. For this half that splits the work in two kinds:
* 8 rows at a time, as built: the root's site and X1' (x of sub-pass s), the finisher's arithmetic (a unit is now
  slot x pair x sub-pass: the 8-row kernel as it is), every tile ([8, 32]) and every transport payload (per
  sub-pass).
* once for all sub-passes: the router's weight stream, the union, the experts' streams. That is where the gain is: a
  block of 4 consecutive rows of one conversation has a union of 21, 8 rows 34 (X), so 16 rows as four such blocks
  are nearer 60 to 70 experts than the 87 of 16 unrelated rows, and they are read once.
What "once" needs, and the smallest change that gives it (section 14.1's 16-row matmul and tile layouts are NOT
needed; `hifi_mm16` stays unused):
| core | change | why it is enough |
|---|---|---|
| gate\|up | x of every sub-pass resident before the first expert block (S x 192 row tiles in its x buffer); per weight block ONE `hifi_mm_block` call per live sub-pass on the same block before it is popped (in0 index offset s x 192, DEST tiles 2 s and 2 s + 1), one FP32 merge over the 2 S tiles, 2 S partial tiles to the finisher | the weights are streamed once and unpacked S times from L1: 0.8 us per piece and sub-pass (X: 48 K x 2 tiles at p02) against 6.9 us of stream per piece (M), so the stream still bounds at S = 4. DEST: 4 FP32 tiles at S = 2 is what DefaultSplitAcc holds; S = 4 needs DenseSplitAcc (8) |
| finisher | S x the units, each as today; the scale tile per (slot, sub-pass) from w[s x 8 + r][slot]; partial buffer entries per (unit, sub-pass) | 6 finishers spend about 14 of 62 us working for 16 to 18 units today (M: 44 to 51 us waiting for partial sums): 2 x the units fits, 4 x wants 8 to 12 finishers (free with the relay: they no longer multicast) |
| down | per slot one `hifi_mm_block` call per live sub-pass on the same weight block (activation tiles of that sub-pass), outputs in DEST tiles s x cols ..: cols x S = 12 tiles at S = 2: the plain Dense layout holds 16 tiles of 8 rows (no split accumulators, so no merge; 2 ns per MVMUL instead of 1: 0.2 us per slot and sub-pass); output buffer and pack x S | S = 4 is 24 tiles: 6 down cores a bank (4 columns each: 16 tiles) or two DEST rounds; to decide with the placement, not needed for the rung |
| router cores | one stream pass, two matmul calls per block (x of sub-pass 0 and 1), two score tiles; the rows' cut and merge for 16 rows | with the weights buffered the second call adds its matmul only; the cut is the cost that doubles (19 us per 8 rows on one RISC, M): see 14.5 |
| hub | waits for the x of every live sub-pass (the transport's counter per sub-pass), ONE union over the live rows of all sub-passes, w[S x 8][slots] in the meta page (MAX_SLOTS 160 from S = 2 with unrelated rows), the row mask S x 8 bits wide; relays activation tiles per (slot, sub-pass) | the union code is a loop bound; the meta page grows from 4.4 to 8.3 KB at S = 2 |
A sub-pass whose rows are all masked: the hub knows it from the mask and says so in the meta page (a bitmap of live
sub-passes); the gate|up and down cores skip its matmul call, the finisher its units: nothing of it is computed.

### 14.4 L1 at S = 2 (E; the mock gives the real figures)
x: 196 KB on the hub (tensor) and as a buffer on the 48 gate|up and 8 router cores (not on the others: today it is a
whole-grid buffer, which only works because 98 KB fit everywhere). Partial buffer: today every slot of the run on
every core, 180 KB; per (unit, sub-pass) that is 360 KB: it must become what the finishers alone hold. Activation
buffer 68 -> 135 KB on the down cores and the hub. Output buffer 98 -> 196 KB on the hub. A gate|up core: x 196 +
weight ring 166 + 4 partial tiles 8 + meta 9 = about 380 KB of buffers against 521 KB today once the two whole-grid
buffers are per role: it fits with the layer's 702 KB of tensors; a router core with the weights buffered (295 KB) +
x 196 KB = about 500 KB: fits (it has 647 KB of buffers in today's "all" build because of the whole-grid buffers).

### 14.5 What has to be solved first (in this order)
1. The buffers per role (x, partials, activations): without it S = 2 does not fit on a gate|up core.
2. The router cores' cut: 19 us per 8 rows on one BRISC (M), 38 us at S = 2. router_cut2 (the core's NCRISC takes
   half) brings 8 rows to about 10 us (E until run); for S = 2 and more the rows have to go to more RISCs: the
   finisher cores and the idle rows of the expert rectangles do nothing before the release (R cores for R rows from
   raw score rows: 256 candidates each, about 13 us whatever R, E).
3. Finisher count against S with the relay.
4. MAX_SLOTS 160, the meta page, the mask's width.
5. The transports' and the site's side of a sub-pass (layer_common, ihc_site: not this piece's): x of sub-pass s as its
   own broadcast with its own arrival count; X6's payload S x 98 KB or one reduce per sub-pass.

### 14.6 The smallest rung that shows 16 rows in one stream pass on one chip
`RoutedExperts(sub_passes=2)` (default 1: nothing changes), given routing (hub.cpp), TP 32 share, max_slots 33, the
host writes x for both sub-passes and one union with w[16][slots]:
* Python: buffer shapes x S (x, activation, partial, output, meta weights), `SUBS` as a define next to `ROWS`, the
  host side of x / meta / output for [S x 8, ...].
* kernels: gate_up_compute_hifi.cpp and down_compute_hifi.cpp: the loop over sub-passes around the existing
  `hifi_mm_block` call (index and DEST offsets as in 14.3), merge and pack over S x the tiles, down's layout Dense;
  gate_up_writer.cpp, finish_writer.cpp / finish_compute.cpp, down_writer.cpp: counts and buffer indices x S (a unit's
  index gains the sub-pass); hub.cpp: the meta page for S x 8 rows. No new matmul form, no new hand-over, no new wait:
  every counter keeps its single writer, and the audits (cb_audit, feed_audit with S) say whether a compute kernel
  is fed what it waits for at every union size before the board does.
* checks: rows 0..7 and 8..15 each bit-equal to the 8-row program run on that sub-pass's x with the same union
  (each call accumulates its own DEST tiles; the union is the same list); then a masked second sub-pass equal to
  the 8-row program in output AND in time; the traced latency for unions of 16 / 32 / 48 against the 8-row program:
  the per-slot cost should stay the stream's (1.25 us) and the second sub-pass should cost its finisher units.
* ladder: mock with the audits; one chip (compute kernels changed: a note first, the health test after); then the
  router with two sub-passes as its own rung; 32 chips only with the transports' side of a sub-pass.
