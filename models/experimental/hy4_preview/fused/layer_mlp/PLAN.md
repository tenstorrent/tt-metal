# The MLP half of a decoder layer as one program on the 8x4 mesh: plan

State of this file: written before the first board run (2026-11-19 21:40). Figures marked (mock) come from the mock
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

## 10. Measured (filled in as the rungs pass)
