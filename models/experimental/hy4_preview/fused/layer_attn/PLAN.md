# The attention half of a decoder layer on the 8x4 mesh: plan

State of this file: written before any kernel of this piece exists (2026-11-19). Figures marked (mock) come from the
mock Galaxy (log mk8a_probe_mock), (piece) from the pieces' own board logs (DESIGN.md sections 8 to 17), (A) are
arithmetic, (E) estimates. Nothing here is measured on these programs yet; what is measured goes into section 12.

## 1. What is computed, and the two decisions that differ from DESIGN.md section 2
For the 8 token rows of a step (8 users, one row each), shared-indexer layer first:

    root, site cores       iHC pass (post of the sublayer before + pre) and the input RMSNorm on the same cores
                           (IhcSite.program(norm_out=...), as the MLP half): x [8, 6144] BF16, NORMALISED
    X1                     root sender -> the pre hub's x buffer on all 32 chips (layer_common broadcast)
    every chip, pre        fused/projections pre units: q_a's 2 tiles + the lane sums of their squares, the chip's
                           pool tile (kv_a column), the gate of its 2 heads (stays on the chip for the post stage)
    Xa                     three small sender ops per chip, all-gather: q_a tiles -> the query hub's x buffer, the
                           statistic tile -> the query hub's lane landing, the pool tile -> the append core
    owner chips            finish the latent row (kv norm, RoPE, FP8 pack) and write it at the user's position
    every chip, query      lane sums of the 32 chips added (FP32, SFPU) -> parameter page; query units: q_b, RoPE,
                           absorption of its 2 heads -> [2 heads, 8 users, 576] BF16
    X3                     one sender op per chip, all-to-all: the 18.4 KB land on the landing core of its head group
                           (4 chips per group) on every chip
    every chip, attention  fused/sparse_mla: each attention core assembles its query page from the landing (users <->
                           heads), rows by id from DRAM, 64 heads x 8 users -> partial (O, max, sum) per (user, group)
    X4                     column stage: the partials of head group g go to the chip of mesh row g in the same column
                           (7 unicast ops), merged there as they arrive; row stage: the 4 chips of a row exchange the
                           column results (1 multicast op); sink + division; ctx of heads 2c, 2c + 1 stays on chip c
    every chip, post       fused/projections post units: kv_b value side, gate, o_proj partial of all 6144 outputs
    X5                     layer_common reduce (two stages) -> F on the root's site cores

Decisions:
1. **The norm is applied on the root, x travels normalised, no scalars travel.** DESIGN.md section 2 defers the norm
   (gamma folded into the weights, 1 / RMS as 8 scalars beside x). The MLP half already built and proved the other
   form on the board (`norm_out`: bit-equal to the fp32 model, log mk8b_norm_board), it costs one BF16 rounding of x
   either way, and it removes the scalar hand-over into three parameter pages. The projections take it without a
   change: `layout.layer_weights(attention, gamma_in=None)` and scale = 1. Deferred form later: one 64-byte op.
2. **Two programs under one trace**, P1 = [site, X1, pre, Xa, append, query, X3 send] and P2 = [query assembly,
   attention, X4, post, X5] (section 3 says why not one and why not three).

## 2. Why two programs
Core demand per chip if nothing is shared: attention 80 (72 working, as 4 rectangles), pre 10 (13 on a full layer),
query 14, post 20 (4 value units and 16 o_proj units at 12 tile columns each; 52 at 4 columns), 3 hubs, 8 merge
cores, sender, 4 reduce cores on the heads: 140, and 16 to 24 more on the root. 120 exist.
- **One program** needs the projection units of the three groups (and on the root the site) to run one after the
  other on the same cores. The kernel-config limit does not forbid it: binaries are small (mock build, text + data:
  a projection unit core 5.5 KB for its three kernels, an attention core 21.4 KB for five, the sender 8.7 KB; the
  limit is 69 KiB per core). What forbids it today is that a core runs one kernel source per processor per program
  and the unit kernels take their shape from compile-time arguments: a unit chain is a rewrite of
  fused/projections' three kernels (not ours), and on the root also of the site's.
- **Three programs** (pre | query | attention + post) would need no change at all in fused/projections (two
  ProjPrograms in one program collide on circular buffer ids 0, 1, 2, 5, 6, 16, 17), at one more launch.
- **Two programs**: P1 has room for pre and query side by side (50 cores used), P2 for attention and post (116).
  The price is one launch and one hand-over through persistent L1. The launch of P2 is not all on the critical path:
  it runs while X3 is in transit (E: X3 8 to 12 us; launch floors measured: 4.4 to 5.9 us for the site alone, 8.8 us
  for the attention program, 12.4 us for the MoE's 115 cores as rectangles, 14 to 22 us for the projection programs
  with their units scattered next to the DRAM banks). Units are placed in rectangles here, which is what took the
  MoE from 53.8 to 12.4 us.
Expected cost of the split against one program: 0 to 6 us (E). The MLP half follows as a third program.
What P1 needs from outside fused/projections to hold two ProjPrograms: its circular-buffer ids moved for one of
them, its multicast rectangle and whole-grid buffers restricted to the group's own cores, its hub buffers at given
addresses. Done here by rewriting the descriptor it returns (section 10 lists it as a request).

## 3. Cores (logical; worker grid 12 x 10 (mock))
P1, every chip (the root adds the site):
| cores | role |
|---|---|
| (0..3, 0..3) | pre rectangle: 10 units (13 on a full layer) and the pre hub (3, 3) |
| (7..10, 0..3) | query rectangle: 14 units and the query hub (10, 3); the hub core's compute processors add the lane sums |
| (11, 0) | append core: the pool landing, the latent row's finishing, the DRAM write |
| (6, 8) | sender (the collective's sender kernel): X1 (root), Xa x 3, X3 |
| root: (5..6, 0..7) | iHC site, 16 cores, as in the MLP half |

P2, every chip (the root is like the other heads; its site cores only receive F):
| cores | role |
|---|---|
| (0, 0..7), (7, 0..7) | sparse_mla reader / converter columns (8 working) |
| (1..4, 0..7), (8..11, 0..7) | sparse_mla attention cores: (S-block b, head group g) |
| (5, 0..7) | merge core of user u = row; also the landing core of query group g = row, of the column stage's source row = row and of the row stage's source column = row (0..3); its second data-movement processor relays arrivals |
| (0..11, 8..9) | post rectangle: (0..4, 8..9) and (7..11, 8..9) the 20 units, (5, 8) the post hub |
| (6, 8) | sender; its second data-movement processor is the X4 coordinator |
| (6, 4..7) | reduce cores on the heads |
| (5, 9), (6, 0..3), (6, 9) | free (4 + 2) |

## 4. L1 (1,427,520 B per core (mock)). What has to give
A circular buffer costs L1 on its own cores only; a persistent L1 tensor costs its bytes of address space on EVERY core
of every chip (the allocator runs all cores in step). Added up as the pieces are today:
| | B |
|---|---|
| sparse_mla attention core, circular buffers (mock) | 1,145,216 |
| transport as the MLP half has it (staging, two landings; without the hub's x) | 393,280 |
| projections' hub buffers, three programs (mock: pre 113,024) | about 280,000 |
| iHC site, 16 cores (MLP half: 702,720 - 393,280 - 215,168) | 94,272 |
| X3 landing 589,824; X4 column staging 487,424 and landing 487,424, row 69,632 + 208,896 | 1,843,200 |
which is 2.6 times the core. Three things give, none of them an attention buffer's size:
1. **The declaration order of sparse_mla's buffers.** The K buffer is declared over readers and attention cores
   after the readers' own 406,720 B, so it starts above them on the attention cores too: a hole. K first:
   1,145,216 -> 738,496 B on an attention core (A), 701,632 unchanged on a reader. No kernel changes.
2. **One arena.** Every persistent buffer of this half that is not a piece's fixed state is a range of ONE L1 tensor
   over the whole grid; each core uses its copy for its own role (staging on the sender, landings on the landing
   cores, hub buffers on the hubs), and circular buffers that must sit at a known address are laid over it. The
   address space taken is the largest role, not the sum.
3. **X4's column stage is pulled, and landings are spread.** An attention core packs its final partial at a fixed
   arena address of its own (8,704 B); the coordinator pulls the 8 partials of one destination group into one of two
   staging slots (2 x 69,632 B instead of 7), makes the op ready, and reuses a slot only after the sender has said
   that op is served. That needs ONE addition to the collective's sender: a "served" word (section 6). Each source
   lands on its own landing core (one slot of 69,632 B there) instead of 7 slots on one core.
Arena by role (A): sender (6, 8) 139,264 + 69,632 (row) + 98,304 (X5 or a head's row sum) = 307,200; reduce core
294,912; merge core 69,632 (column slot) + 73,728 (query group) + 69,632 (row slot, 4 of them) + 8,704 + 10,240 =
231,936; pre hub 112,128; root sender in P1 119,296; attention core 8,704. Arena 307,200 B.
Budget on the tightest core (attention): 738,496 + 307,200 + 94,272 (site) + about 8,000 (words, global semaphores,
parameter and status pages) = 1,147,968 of 1,427,520 B: 279 KB free (A; the real figure comes from the mock compile
of P2 and goes into section 12).
Fallback if the served word is refused: 7 static column slots (arena 655,360) do not fit by 68,608 B; a 24-core
site (-28 KB) with a second sender core for the east / west links (-70 KB) would, or sparse_mla's 24 receive slots
compacted to the 7 that can ever be due on a core (-148 KB).
Not used: the allocator's HYBRID mode (per-core L1 tensors, `TT_METAL_ALLOCATOR_MODE_HYBRID`,
tt_metal/impl/program/program.cpp:2601): it would do the same without an arena, but it is a device-open mode nobody
here has run on the board.

CONSTRAINT of the arena: a core has one role in P1 and another in P2, and two of P1's hub buffers start at the same
arena offset as P2's final partial on that core (A_ATT_FINAL = 0, 17 tiles = 8,704 B):
- the pre hub core (3, 3): A_PRE_X = 0. After P2 the first 17 tiles of x hold the core's partial. Correct because
  X1 rewrites all of x on every chip before the pre group reads it.
- the query hub core (10, 3): A_Q_X = 0, the q_a row of all chips (64 tiles, 2 per chip). After P2 the tiles of
  chips 0 to 7 and the first tile of chip 8 hold the core's partial. Correct ONLY because Xa rewrites all 64 tiles
  (every chip's two) before the query group reads them. With absent chips (bring-up rungs) or a step that skipped
  Xa, the q_a statistic and the query projection run over the stale partial and the queries of the chips that DO
  take part come out wrong (measured on the pair, log mk8a_full_overlap: after P1 of step 1 the absent chips' tiles
  are zero; after P1 of step 2 tiles 4..16 are step 1's partial byte for byte, tiles 17..63 zero, the present
  chips' tiles 0..3 unchanged; the landed queries then reach 5e3 against 3.6 in step 1). P1's own one- and
  two-chip rungs do not show it (the host writes the absent chips' Xa, and no P2 runs before a second P1).
  `tests/test_full.py` asserts on 32 chips that every head's landed query keeps the first step's magnitude.
Any new form (a P1 without Xa, a chip subset, a buffer moved) has to keep both statements true or move the partial.

## 5. Cross-chip steps as `Sender` ops (16 ops and 12 routes per chip; fabric payload 12,352 B (mock, the prefill
stack's setting))
| step | program | ops per chip | payload | routes | lands on | counter |
|---|---|---|---|---|---|---|
| X1 | P1 | root: 1 (transport's op 0) | 98,304 | 4 multicast branches | pre hub x buffer | W_X on the pre hub |
| Xa q_a | P1 | 1 | 1,024 | the same 4 | query hub x buffer, tiles 2c, 2c + 1 | A_QA on the query hub (32) |
| Xa stat | P1 | 1 | 1,024 (FP32 tile) | the same 4 | query hub lane landing, slot c | A_LANES (32) |
| Xa pool | P1 | 1 on chips 0..17 (0..22 full) | 512 | the same 4 | append core, tile c | A_POOL (18) |
| X3 | P1 | 1 | 18,432 | the same 4 | merge core (5, c // 4), slot c % 4 | A_QARR there (4) |
| X4 column | P2 | 7 | 69,632 each | 7 unicasts in the column | merge core (5, source row), one slot | A_COLARR there (1) |
| X4 row | P2 | 1 | 69,632 | east and west branches | merge core (5, source column), one slot | A_ROWARR there (1) |
| X5 | P2 | 4 (transport's ops 0..3) | 24,576 each | 1 unicast (to the head, or to the root) | reduce cores | W_S1 / W_S2 |
P1: at most 5 ops (root 6) on 4 routes. P2: 12 ops on at most 10 routes (7 column unicasts, 2 row branches, 1 to
the head; a head's route to the root is one of its column unicasts). Every route is of a kind already run on the
board: the four mesh branches (transport broadcast, top-k merge), a unicast to any chip, the east and west row
branches alone (the first two of the four). Link 0 only.

X3 in bytes (A): a chip injects 4 x 18,432 B (2.2 us at the 33 KB/us the transport's broadcast measured from one
sender core); a row link carries 16 chips' payloads, 295 KB per direction (7.4 us at 40 KB/us). Estimate 8 to 12 us.
X4 column in bytes: 487 KB out and in per chip, on its column ring only; a ring link carries about 557 KB per
direction (14 us), the sender core is the other bound (487 KB at 33 KB/us = 15 us). Row stage 139 KB injected (4 us).

**X4 whose L1 fits** (the merges piece asked for 310 KB on every core next to 1.26 MB):
- attention core (u, g): its final partial is packed into `cb_final_ms | cb_final_o` laid over the arena: [max, sum
  tile | 16 O tiles] = 8,704 B at one address on all 64 cores. Then one count: group g == own mesh row: A_LOCAL on
  merge core u; else C_GROUP[g] on the sender core.
- coordinator (sender core, second processor, NOC1): for the 7 destination groups in order: wait C_GROUP[g] == 8,
  wait for the slot's previous op in the served word, pull the 8 partials (8 NoC reads) into staging slot k % 2, add
  the op's ready bit. Later it does the same for the row op (C_ROW == 8, written by the merge cores).
- merge core u (NCRISC: new kernel on layer_common's words; TRISCs: the merges piece's chain of `sdpa_tail`, proven
  on one chip, with the wait for a whole landing replaced by a wait per partial): pulls the local partial; pulls the
  partial of user u from landing core (5, r) whenever bit r of A_COLMASK appears and merges it in ARRIVAL order (the
  merge is a commutative sum up to rounding; nothing has to be bit-equal across chips here), so the chain of 7
  merges runs under the column stage's transit instead of after it; hands the result to the sender's row staging
  and counts C_ROW; pulls the 3 row partials as A_ROWMASK shows them; sink and division; writes the rows of the
  chip's 2 heads into the post hub's x buffer (64 writes of 32 B) and counts A_CTX there.
- relay (merge core, BRISC): turns an arrival counter of its own core (which only the landing core can poll) into
  a go for the consumers: A_QARR == 4 -> A_QGO on the 8 attention cores of its group; A_COLARR -> bit in A_COLMASK
  of the 8 merge cores; A_ROWARR -> bit in A_ROWMASK.
- nothing of the merges piece's own sender (`lse_sender.cpp`), sites or parities is used.

X3's users <-> heads transposition: a query unit packs [8 users, 32] tiles per head; an attention core needs
[8 heads, 32] tiles per user. The landing keeps the senders' layout ([head][tile][face][user] in 32-byte pieces);
attention core (b, g) reads the 288 pieces of each page it needs straight into its query buffer (stateful
one-packet NoC reads from the group's landing core; E: 10 to 20 us per page on one processor, half with the K
receiver's processor taking 9 of the 18 tiles while it waits for rows). A page is one user; a core needs one page
unless a user has more than 128 selected rows on the chip. This is the stage most worth a better idea (an untilize
on the query side and a tilize on the attention side would make it 4 reads per page).

## 6. The one addition to the collective's sender
`collective_sender.cpp`, off unless asked for: first argument bit 30 set -> one more head argument, the address of
a persistent word on the sender core; after an op is served (all its packets handed to the routers and its NoC
writes acknowledged) the sender adds bit `1 << op` to it by an atomic on itself. Nothing else changes; a table
without the bit runs the code it runs today. To be proven with the transport's own 2-chip rungs before P2 uses it.

## 7. Hand-overs inside a chip (persistent words; no program semaphores of ours)
Transport words as in the MLP half (W_X, W_S1, W_S2, W_GATHER, W_READY, W_STATUS, stamps). A second word tensor of
this piece, 32 uint32 on every core, host-zeroed: A_QA, A_LANES, A_POOL, A_QARR, A_QGO, A_COLARR, A_COLMASK,
A_ROWARR, A_ROWMASK, A_LOCAL, A_CTX, C_GROUP[8], C_ROW, A_SERVED, A_STATUS, stamps. A count is taken off by an atomic
of the waiting core on itself, never cleared. The pieces keep their own: projections' go words and meta-page
counters, sparse_mla's 6 global semaphores, the site's 3 program semaphores (root, P1), 2 per fabric direction on
the sender (allocated by `ttnn.setup_routing_plane_connection`).
P1 -> P2 through persistent L1 only: the gate tiles in the pre hub's out buffer (arena, a core with no P2 role in
that range), the query landings and A_QARR, the appended row in DRAM, the selection table (DRAM; host-written on a
shared layer in this build, kept from the last full layer later).

## 8. Wait graph across chips, and why it has no cycle
Nodes are (chip, role); A <- B: A waits for something only B produces. c ranges over all chips.

    P1  root.site           <- nothing (its own exchanges: the site's graph, board-proven)
        root.sender(X1)     <- root.site
        c.pre hub           <- root.sender (W_X)
        c.pre units         <- c.pre hub (go word)
        c.pre hub (feed Xa) <- c.pre units (units-done count)
        c.sender(Xa)        <- c.pre hub (ready bits)
        c.query hub         <- every sender(Xa) (A_QA, A_LANES = 32), its own lane-sum compute
        c.append            <- senders(Xa) of chips 0..17 (A_POOL)
        c.query units       <- c.query hub
        c.query hub (feed)  <- c.query units
        c.sender(X3)        <- c.query hub
        (the root's sender serves X1, Xa and X3 in the order they become ready; it waits for nothing else)
    P2  c.readers           <- nothing (selection table and rows are in DRAM before the step)
        c.relay(g)          <- the 4 senders(X3) of group g (A_QARR), of P1
        c.attention(b, g)   <- c.relay(g) (A_QGO), c.readers (K chunks), each other (in-chip merge tree: the piece's graph)
        c.coordinator       <- c.attention (C_GROUP), c.sender (served word), c.merge (C_ROW)
        c.sender(column)    <- c.coordinator
        c.relay(column r)   <- sender(column) of the chip in mesh row r of c's column
        c.merge(u)          <- c.attention(u, own row) (A_LOCAL), c.relays (A_COLMASK, A_ROWMASK)
        c.sender(row)       <- c.coordinator <- c.merge (column chain done)
        c.relay(row c')     <- sender(row) of the chip in column c' of c's row
        c.post hub          <- c.merge (A_CTX = 8)
        c.post units        <- c.post hub;   c.post hub (feed) <- c.post units
        X5: the transport's graph (layer_common/transport.py): senders of chips that are not heads <- post hub;
            stage 1 of a head <- its row; senders of the heads <- stage 1; stage 2 on the root <- every head
Rank: site 0, X1 1, pre hubs 2, pre units 3, Xa feeds 4, Xa sends 5, query hubs and append 6, query units 7, X3
feeds 8, X3 sends 9 | relays(query) 10, attention 11, coordinators (column part) 12, column sends 13, column
relays 14, merges (column part) 15, coordinators (row part) 16, row sends 17, row relays 18, merges (row part,
final) 19, post hubs 20, post units 21, X5 feeds 22 and on as in the transport. A role that appears twice
(coordinator, merge, sender) waits at its later rank only for earlier ranks, and its first part never waits for its
second. Every edge points to a lower rank: no cycle. Across the programs: P2 waits for P1 only through A_QARR, which
P1's senders count whether or not the receiving chip has started P2 (a fabric packet is an L1 write on arrival).
Between steps: the root starts step n + 1 (its P1) only after its P2 of step n ended, which needs F, which needs
every chip's partial, which needs every chip's merges, which need every column and row payload of step n to have
landed and been read. X1 of step n + 1 reaches a chip after that, so no landing of step n is still being read when
step n + 1 writes it, and one buffer per landing is enough (the argument of the MLP half). The pre hub's x buffer and
the query landings of step n are read in P1 and early P2 of step n only.
One exception to watch: a chip may still be in P2 of step n (its sender closing) when x of step n + 1 lands in its
pre hub's buffer: nothing in P2 reads that buffer or W_X.

## 9. Bounds
Every wait on a word is bounded: HY4L_WAIT_LIMIT polls (30 M, about 0.3 s) in our kernels, HY4_COLLECTIVE_WAIT_LIMIT
in the sender, HY4_SPIN_LIMIT in the projections, WAIT_SPINS / POLL_SPINS in sparse_mla. A wait that runs out writes
a code into the core's status word and the kernel carries on with what it has, so both programs end; the tests read
every status (transport, this piece's words, the projections' status pages, sparse_mla's status pages) and stop at
the first one, and `reset()` zeroes the words with the mesh idle. Not bounded, as in the MLP half: the fabric's own
open / close handshakes, and circular-buffer waits between the processors of one core.
Operation timeout 15 s for every first run.

## 10. What each piece gets, and what we ask of fused/projections
Ours, additive (defaults unchanged, the pieces' tests keep passing):
- sparse_mla: the K buffer declared first (`SparseMla(k_first=True)`); `attend_program(layer_io=...)`: the query
  pages from the landing after A_QGO, the final partial into the arena and one count, instead of the q and out
  tensors (kernel code under `#ifdef SM_LAYER`).
- layer_common: `Transport(arena=...)` (staging, landings and x as ranges of a given tensor), its ops added to a
  caller's `Sender` (`sender_ops`), `Sender(served=...)`.
- collective: the served word (section 6).
- merges: nothing changed; `lse_merge_compute.cpp` is the template of this piece's merge chain.
- ihc_site: nothing changed.
Asked of fused/projections (done from outside meanwhile, by rewriting the descriptor a ProjProgram returns):
1. hub buffers at caller-given L1 addresses (x, out, stat, meta, status), instead of tensors of its own;
2. the multicast rectangle and the "whole-grid" buffers limited to a rectangle the caller names; units on
   caller-given cores (we overwrite `core_of` and `hub`);
3. a circular-buffer id base, so two groups can share a program;
4. one mesh weight stream with a shard per chip (`ttnn.from_host_shards`), as layer_mlp does for the MoE;
5. the count of finished output units per group that the caller names (Xa could leave before the gate units end);
6. later: a unit that leaves row-major rows (pack_untilize), which would make X3's transposition 4 reads per page.

## 11. Rungs (each on the mock first; first board run of each alone, -x, 15 s; the lead gets the wait graph and the
list of code paths never run on the board before every multi-chip rung)
0. sender with the served word: transport's solo, pair_row, pair_col rungs with a consumer of the word.
1. P1 solo: the root alone without a fabric connection; the other 31 chips' Xa payloads written into the landings by
   the host, so the chip's query output is checked against the golden. Then P1 pair_row, pair_col, 32 chips (X3
   landings bit-equal on every chip).
2. sparse_mla with `k_first` and with `layer_io` on one chip (its own tests, plus the query assembly and the arena
   partial against the tensor form).
3. P2 solo: one chip, the other chips' column and row payloads written into the landings by the host; ctx, the
   chip's partial and F against the golden. Then pair_col (column stage), pair_row (row stage), 32 chips.
4. P1 + P2 under one trace on 32 chips, random weights then checkpoint layers 0 to 5 with rows from a prefill.
5. The latent append on the owner chips (the finishing kernel), stored row bit-equal to the prefill stack's pack.
   The pack's rounding is a parameter of the append (lead, 2026-11-20, after section 12a): "truncate" reproduces
   the prefill pack bit for bit (the bit-equality test against the prefill writer uses it), "nearest" is the other
   mode; format, scales and readers are the same. Both are built, the half's accuracy with decode-written rows is
   reported for each, and the default is decided when the prefill writer's owner has answered.
6. Latency by stage; then the full-indexer layer (scan, X2 hub form, cut) inside P2.
Until rung 5 the new token's row is appended by the host before the step.

## 12. Measured (2026-11-19, board; every log is /mnt/data/zni/hy4/logs/<name>.log)
State: P1 and P2 run on all 32 chips, and together with checkpoint weights of layers 0 to 5 against the reference
and HF. (P2's first two-chip rung hung the board: section 14.) What changed against sections 1 to 11: fused/projections took the
requests of section 10 as parameters (cores, hub, rect, hub_buffers, weights, done groups), so nothing is rewritten
from outside; Xa is two ops (no append yet); the X4 merge keeps the own partial and the merge results in separate
buffers (section 14).

Rung 0, the sender's served word and its parse-only build (tests/test_served.py): parse-only on 1 and 2 chips (pages
equal to the host tables: mk8a_parse_solo, _pair_row, _pair_col), then real sends on 2 and 32 chips with the
transport on an arena (3 rounds each: x bit-equal, F exact, served words 0x1 / 0xF: mk8a_served_pair_row, _pair_col,
_galaxy); the collective's own ladder (139 exact rounds, mk8a_coll_all) and the MLP half's transport and solo rungs
with the changed sender (mk8a_mlp_xfer_solo, _galaxy, mk8a_mlp_solo).

P1 (tests/test_p1.py), default fidelity (LoFi custom_mm), checkpoint site and norm of layer 1, random projections:
| rung | result |
|---|---|
| solo, pair_row, pair_col, 32 chips, each at its first run (mk8a_p1_solo2, _pair_row, _pair_col, _galaxy), parse-only before each | y within 8.9e-8 of the reference pre-mix; x its BF16 rounding, bit-equal on every chip; Xa and X3 landings bit-equal to what the sending chips produced, on every chip; q_a / gate against exact arithmetic on the stored weights pcc >= 0.99986 / 0.99947 (gain 0.980 to 0.984 on q_a), query >= 0.99980 (gain 0.973 to 0.976); lane sums within 1.3e-7; words at rest |
| traced, 32 chips, 8 rows (mk8a_p1_latency) | 118.9 us per call with 8 per trace, 146.9 as a trace of its own |
Stages of P1 (stamps of the last replay; a chip's stages on its own clock, us):
| stage | us |
|---|---|
| root: pre-mix + norm + x staged, broadcast op ready | 39.6 after its kernels start |
| X1 send side (x in the root's own pre hub) | 8.0 (at 47.6) |
| per chip after x arrived: pre hub has released its units (the piece's multicast of 99 KB to 16 cores) | 6.3 |
| q_a and pool units done / Xa handed to the sender | 19.5 / 20.0 |
| Xa complete on the chip (32 chips' q_a tiles and statistic tiles) | 29.8 to 37.5, median 33.5 |
| query units released (lane sum of 32 Float32 pages, RoPE tiles, the piece's multicast) | median 43.1 |
| query units done / X3 handed | 53.4 to 73.1, median 59.2 / 60.0 |
| last X3 landing on the chip | 75.4 to 81.0, median 77.5 |
Root start to the last X3 landing: about 125 us. Against the estimate (75 to 90): Xa and X3 are 2 to 3 times what
was assumed, the hubs' multicasts and the lane sum add 16 us. Not optimised (lead: P2 first). Candidates and what
each should take off (E): Xa as ONE op with the statistic tile in the same packet (4 to 6 us of the 13.5); the lane
sum over 8 pages of 4 chips each instead of 32 pages, or from the gathered q_a (3 to 4 of the 9.6); x landing in the
units' buffer without the hub's second multicast (5 of the 6.3, needs the broadcast to land on a rectangle); the
query group's two stages on fewer, larger units and its hub's multicast (4 to 6 of the 16); X3 has no cheap fix:
571 KB arrive on every chip (17.5 us).

P2 on ONE chip, no partners, queries and gate written by the host ("recommended" fidelity; mk8a_p2_attn, mk8a_p2_solo,
mk8a_p2_solo_timing; counts per user 64, 37, 128, 1, 200, 64, 0, 90 rows):
- attention stage in layer form: partial O pcc 0.99944 against the torch partial of the same rows; the partials at
  the fixed address bit-equal to the out tensor; counts right.
- whole P2: ctx against the merge of the device partial and the sink pcc 0.999996; post partial against exact
  arithmetic on the stored weights pcc 0.99999, gain 1.0002; F bit-equal to the reduce model.
- us after the chip's kernels start (untraced run): the last user's partial on its merge core 31.6; sink merge,
  division, ctx rows written 34.4; post units released 40.7; o_proj partial complete 50.6; handed to the reduce
  52.5; F on the site cores 54.6.
- L1 (mock, mk8a_p2_mock): 1,141,696 of 1,427,520 B on an attention core (its circular buffers 729,792 B).
sparse_mla's own board tests after the additive changes: 17 passed (mk8a_sm_board).

P2 after the board reset (the merge chain with one producer per buffer; tests/test_p2.py):
- ONE chip with host-written partners (rung solo_x4, mk8a_p2_solo_x4): all of X4 without the fabric: 7 column and 3
  row partials per user merged in arrival order, 7 column ops through the two staging slots with the served word,
  the row op: ctx against the merge of the device partial, the 10 partners and the sink pcc 0.99998; the last column
  op's payload equal to the chip's partials; F bit-equal; two steps. Stage times there (us after the kernels start,
  mk8a_p2_solo_x4_timing): own partial 32.3, column partials delivered 39.2, row partials 43.9, ctx written 48.7 (the
  7 + 3 + 1 merges, the row hand-over and the ctx writes take 16.4 together), post units released 55.0, o_proj
  partial 66.6, F 70.5.
- the ladder, every rung at its first run, parse-only of the same chips before each and the one-chip P2 after each
  (mk8a_p2_parse_<rung>, mk8a_p2_<rung>, mk8a_p2_health_<rung>): pair_col, pair_row, col4, square, col8, 32 chips.
  On 32 chips: ctx against the merge of the device partials of the 32 chips and the sink pcc >= 0.99989 (ten merges,
  each packed to BF16), post partial against exact arithmetic on the stored weights pcc 0.99999, gain 0.9995 to
  1.0004, F bit-equal to the two-stage sum of the 32 partials, all words at rest, two steps.

The half with checkpoint weights, layers 0 to 5, on 32 chips (tests/test_layer.py; P1 then P2; 8 users = the golden
prompt read up to positions 120..127, the reference's rows packed by the prefill stack's ops, 0 to 4 rows per chip
and user; logs mk8a_layer_acc_rec ("recommended" projections) and mk8a_layer_acc_lofi (custom_mm)):
| | recommended | custom_mm (LoFi) |
|---|---|---|
| x against the golden attn_in | pcc 0.999994 to 0.999996 | the same |
| absorbed queries against the reference, per chip | pcc >= 0.99997, gain 0.9995 to 1.0005 | pcc >= 0.99990, gain 0.973 to 0.984 |
| ctx (64 heads, merged over 32 chips and the sink) against the reference on the stored rows | pcc 0.99876 to 0.99998, gain 1.019 to 1.025 | pcc 0.99818 to 0.99998, gain 1.019 to 1.023 |
| F against the reference on the stored rows | pcc 0.99891 to 0.99994, gain 1.021 to 1.023 | pcc 0.99834 to 0.99981, gain 0.988 to 1.001 |
| F against the golden attn_out (HF) | pcc 0.99882 to 0.99993, gain 0.969 to 0.980 | pcc 0.99820 to 0.99979, gain 0.946 to 0.957 |
| F against exact arithmetic on the stored weights for the device's ctx and gate | pcc 0.99998 to 0.999995, gain 1.0003 to 1.0006 | pcc 0.99977 to 0.99995, gain 0.974 |
| F against the two-stage sum of the 32 device partials | bit-equal | bit-equal |
Reading: the projections at "recommended" add nothing measurable (queries and the post stage are at gain 1.000);
what is left is the attention itself. Two things are not explained here: ctx comes out 2 % LARGER than the
reference computes from the same stored rows, on every layer (sparse_mla's flash-attention LLKs run their two
matmuls at LoFi; not investigated), and the reference on the stored rows is itself about 4 % below the reference on
the unquantised latents and HF (derived from the two gains of F, not measured directly), although the rows agree at
pcc 0.99990 to 0.999997: the FP8 pack's rounding, or the softmax's sensitivity with the sink. Against HF the half is
2 to 3 % low at "recommended". The ttnn form's recorded |gain - 1| of attn_out is 0.008 to 0.019
(tests/test_decoder_layer.py). The stored rows and the selection are the
host's in this test (the append kernel is not built; the selection is every cached position).
(Both since explained: the 2 % is the merge chain, table below; the 4 % is the pack's truncation, section 12a.)

The attention half as ONE trace, P1 then P2, 32 chips, 8 rows (tests/test_layer.py test_latency, log
mk8a_layer_latency; "recommended" projections, random weights and rows, every user's 2048 picks spread at random
over the chips: 36 to 89 rows per chip and user, a slab of 1024 rows per user and chip; on a shared-indexer layer the
context length enters only through which rows are read):
| | us per step |
|---|---|
| 8 steps per trace | 274.3 |
| a trace of its own | 303.2 |
374 tokens/s for 8 rows if all 78 layers were this half alone; with the MLP half's 276 us the layer is 550 us:
186 tokens/s for 8 rows. The ttnn form of the same stages: PERF.md's attention rows (not re-measured here).
Stages of P2 inside that trace (the stamped build, log mk8a_layer_latency2: 274.1 us per step; us after each chip's
P2 kernels start, min / median / max over the 32 chips):
| stage | us |
|---|---|
| the last user's own partial on its merge core (X3 landed, query assembly, row read, FP8 conversion, attention) | 25.5 / 30.6 / 36.7 |
| column partials delivered to the merge kernel (X4 column stage: 7 x 69.6 KB in, merged as they land) | 47.9 / 64.9 / 83.8 |
| row partials delivered (row hand-over, row op, 3 more) | 61.2 / 77.2 / 96.5 |
| sink merge, division, ctx rows written | 65.1 / 81.2 / 100.4 |
| post units released (gate read, the piece's multicast) | 71.4 / 87.6 / 106.6 |
| o_proj partial complete / handed to the reduce | 81.5 / 99.8 / 116.7 and 83.4 / 101.4 / 118.3 |
| root reduce: stage 1 landed / stage 2 landed / F written (root's clock) | 95.8 / 127.6 / 140.9 |
So of the 274 us about 125 are P1 up to the last X3 landing (site 40, X1 8, pre 20, Xa 13.5, query hub 10, query units
16, X3 17.5) and about 141 are P2 on the root's clock, whose launch hides under X3: attention 31, X4 column stage 34
at the median chip and 47 at the slowest, row stage 12, sink and ctx 4, post hub 6, post units 12, X5 23 after the
last partial. The slowest chip sets the pace twice: the column stage ends at 83.8 us on it against a median of 64.9,
and X5 starts when the last partial is in (118 against a median of 101).
A run of the stamped build with a measurement kernel that took P2's arrival counts left status words on 31 chips
and every kernel still ended (same log): the bounded-wait path with garbage through attention and the merges ends
the program.

## 12a. Why attention over the stored rows is 4 to 5 % below attention over the unquantised rows (host, 2026-11-20)
Host only, the reference's arithmetic in float64, layers 0 to 5 of the checkpoint on the golden prompt, 8 users at
positions 120 to 127 (121 to 128 rows each), 64 heads: `tests/host_fp8_rows.py`, log mk8a_fp8_decompose. The pack is
emulated in torch: BF16 input (as test_layer.py feeds the cast), 4 power-of-two scales per row
(2^ceil(log2(max(|block|, 1e-4) / 448))), e4m3 with the mantissa TRUNCATED toward zero (what the cast's own
description says its packer does), the RoPE part in BF16. The emulation reproduces what test_layer.py measured on the
device's stored rows to four digits on every layer (ctx gain 0.9584 / 0.9561 / 0.9587 / 0.9524 / 0.9470 / 0.9548;
row gain 0.9998 / 0.9998 / 1.0000 / 0.9987 / 0.9965 / 0.9999), so the numbers below are the device's rows'.

**Answer: the packer's truncation, through the VALUES.** Every stored latent value is the exact one with its
magnitude cut down to 3 mantissa bits: mean of (|stored| - |exact|) / |exact| is -4.1 % on every layer (rms 4.9 %,
3 % of the elements are larger in magnitude, by at most 0.35 %, which is the BF16 input's rounding). ctx is
a convex combination of exactly these 512 values per row (the RoPE part is not a value), so it is 4.1 % short
whatever the weights are. A pack that rounds to nearest has mean -0.1 %, rms 2.7 %, and a ctx gain of 0.998 to
0.999. The row comparison did not show it because the 512 FP8 values hold 0.1 to 8.5 % of a row's energy and the 64
RoPE values (BF16, unbiased) the rest: whole-row gain = 1 - 0.041 x that share.

| layer | FP8 part: gain, mean magnitude error | its share of the row's energy | exact scores, stored values | stored scores, exact values | both (= device-measured) | nearest-rounding pack, both |
|---|---|---|---|---|---|---|
| 0 | 0.9589, -4.12 % | 0.67 % | 0.9582 | 1.0001 | 0.9584 | 0.9993 |
| 1 | 0.9590, -4.11 % | 0.28 % | 0.9589 | 0.9971 | 0.9561 | 0.9992 |
| 2 | 0.9587, -4.13 % | 0.13 % | 0.9587 | 1.0000 | 0.9587 | 0.9988 |
| 3 | 0.9591, -4.11 % | 3.27 % | 0.9590 | 0.9932 | 0.9524 | 0.9987 |
| 4 | 0.9588, -4.12 % | 8.53 % | 0.9588 | 0.9877 | 0.9470 | 0.9976 |
| 5 | 0.9587, -4.11 % | 0.17 % | 0.9587 | 0.9959 | 0.9548 | 0.9993 |
(ctx gain against ctx of the unquantised rows, pooled over users, heads and the 512 columns.)

1. Values. "Exact scores, stored values" is 0.957 to 0.963 on EVERY head of every layer and 0.9578 to 0.9595 on
   every user: a scalar, as measured. It is the whole of the deficit on layers 0 and 2 and 4.1 of the 4.4 to 5.3 %
   on the others.
2. Scores (the rest: 0 to -1.2 %). The same truncation multiplies the content part of every logit by 0.959 (gain of
   the stored FP8 part of the logits against the exact one, every layer); that part has a std of 0.27 to 0.91 logit
   units against 1.3 to 5.3 for the RoPE part, so the logit error is small: mean -0.004 to +0.005, rms 0.014 to
   0.041, largest 0.08 to 0.45. Its effect is not a scalar: per head the "stored scores, exact values" gain is
   1.000 +- 0.0005 on layer 2, 0.96 to 1.03 on layers 0, 1, 5, and 0.78 to 1.01 / 0.69 to 1.05 on layers 3 / 4
   (median head 0.995 / 0.985). Swapping the two parts of the rows separately: FP8 part stored with RoPE exact gives
   the same numbers as both stored (0.9934 / 0.9881 on layers 3 / 4); FP8 part exact with the RoPE part in BF16 gives
   0.9996 to 1.0006 (logit error rms 0.003 to 0.012, no sign).
3. The sink. Its mean share of the softmax mass moves by at most 0.003 (0.1996 -> 0.1993, 0.4082 -> 0.4090,
   0.0204 -> 0.0203, 0.5136 -> 0.5152, 0.5737 -> 0.5766, 0.5793 -> 0.5803; largest change in one head 0.011 to
   0.036). The rows' unnormalised mass against the sink (geometric mean over heads and users; range): x1.002
   (0.92 to 1.11), x0.992 (0.95 to 1.04), x0.998 (0.94 to 1.02), x0.982 (0.73 to 1.03), x0.951 (0.66 to 1.10),
   x0.994 (0.96 to 1.02). This is the score term of item 2 on layers 3 and 4, not the scalar: layer 2 has a sink
   share of 0.02 and the full 4.1 %.
4. The scales are applied as the writer means: block maximum / scale lies between 225 and 448 (448 is the format's
   largest value) in every block, nothing saturates, 0.003 % of the values become zero and 0.006 to 0.04 % are
   subnormal codes. From an FP32 input the same pack would be 0.25 % lower still (gain 0.9566, mean -4.37 %: a BF16
   input has only 4 bits below the kept ones).
5. Number of rows. The value term does not depend on it: 0.957 to 0.960 with the last 4, 16, 64 or all rows of the
   golden prompt, and with 513 and 2049 rows of random pre-normed inputs, on every layer. The score term does not
   depend on it on the golden prompt (layer 4: 0.9857 / 0.9841 / 0.9859 / 0.9877 for 4 / 16 / 64 / all rows; layer
   3: 0.9938 / 0.9927 / 0.9923 / 0.9932). With 2049 rows of RANDOM inputs it is 0.9985 to 0.9996 on layers 0, 1, 2,
   5 and 0.952 / 0.922 on layers 3 / 4 (total 0.912 / 0.883; a nearest-rounding pack: 0.997 / 0.999), so on a layer
   whose ctx is a contrast between many rows by content logits the truncation can cost several % more through the
   scores. Random inputs are not a real context; no golden longer than 128 positions exists here, so the score term
   at a real top-2048 is not measured. The 4.1 % holds there.

The prefill stack's own attention must show the same deficit wherever it reads this storage: the bias is in the
stored bytes (the numbers above come from the stack's own host decode of them, `reconstruct_scaled_fp8_kv_cache`),
the decode is exact, and its sparse path takes its rows from the same `kvpe_cache.storage`. Against HF that is ctx,
and so the attention's output, 4.1 % low on every layer plus the score term; a measurement of that stack that does
not show it is not reading the SCALED_FP8 storage. The remedy is on the writing side only (round to nearest in
`per_token_cast_to_fp8`'s pack; no change of format, scales or reader) and is the same choice for the append of
rung 5, which as planned reproduces the prefill pack. Nothing was changed on this account.

## 13. Cost per additional row, and what limits rows per pass (E, from the pieces' numbers)
| stage | 8 rows (E / piece) | per additional row | what holds 8 |
|---|---|---|---|
| root site + norm | 33 us (MLP half) | about 1.2 us (two row blocks through the same sweeps) | page layout of the site |
| X1 | 8 us | 0.75 us (bytes) | nothing |
| pre, query, post matmuls | 10 to 15 us each after their input | 0.05 to 0.1 us per unit (16-row matmul: +0.15 to +0.85 us per K 6144 unit for 8 more rows) | [8, 32] row tiles; hifi_mm16 exists |
| Xa | 3 to 6 us | bytes: 2.6 KB per chip for 8 rows | nothing |
| X3 | 8 to 12 us | 1 us (2.3 KB per chip and row) | nothing |
| query assembly | 10 to 20 us | 0 while every row is its own user on its own S-block; a 9th user doubles one S-block's pages | 8 S-blocks |
| row read + attention | 26 us (8 x 64 rows per chip), 22.5 for 1 | 0.56 us up to 8; beyond 8 two users share an S-block: about +3 us each (E) | 8 S-blocks, 8 users in the selection table |
| X4 | 35 to 50 us | 2 to 3 us: 61 KB more per chip in the column stage (the sender's 33 KB/us) and 7 + 3 + 1 merges on one more merge core | 8 merge cores (16 fit), staging slots by rows |
| post | 15 to 20 us | as the matmuls | row tiles |
| X5 | 36 to 40 us | 2.5 us (bytes, two sums) | L1 of the landings at 16 rows (MLP PLAN section 12) |
| launches | 2 programs | 0 | |
Sum for 8 rows: about 230 to 290 us (E), so the layer would be 500 to 570 us with the MLP half's 276: about
180 to 200 tokens/s for 8 rows over 78 layers. A row costs roughly 8 us more in this half up to 8 rows; the appends
and the per-user stages are where 16 rows need work (S-blocks, merge cores, the selection table), the transports
only bytes.

The merge chain's own error (tests/test_p2.py logs ctx against a float64 merge of the SAME device partials and the
sink; one chip, mk8a_p2_gain_solo, _solo_x4, mk8a_fp32_solo, _solo_x4): the 2 % of ctx above is not in a chip's
partial (O against the torch partial of the same rows: gain 0.989 to 0.999; O / sum 0.994 to 1.000: mk8a_layer_gain)
but in the chain of unnormalised sdpa_tail merges:
| merge kernel's DEST | 1 merge (own + sink) | 11 merges (7 + 3 + sink) |
|---|---|---|
| 16-bit (as the merges piece and sparse_mla run the LLK) | 0.9989 | 1.0180 |
| Float32, blocks of 4 tiles (the default since) | 0.9979 | 0.9943 |
With the 16-bit DEST the SFPU stores the running sum and the weights truncated to BF16 (+0.19 % of O / sum per
merge); with the Float32 DEST the sum is exact and O is multiplied by a weight held with 10 mantissa bits as a
source operand (-0.05 % per merge). Two forms that would take it to about 0.1 %, neither built (lead: decide after
the whole layer is checked against HF over several layers):
(a) scale once, then add: with a stage's max / sum tiles on the merge core, the global max and every partial's
    weight once in the SFPU (Float32), each partial's O multiplied by its weight ONCE and added in Float32
    (collective sum_slots): one truncated multiply per partial, about -0.05 % in all. A merge can then no longer
    start when its partial lands (only when the stage's last has): +5 to +10 us on the slowest chip's path (E).
(b) a merge tree instead of a chain (a partial passes 4 merges, not 10): about -0.2 % with the Float32 DEST.
sparse_mla's in-chip merges (a user with more than 128 rows on a chip) run the same LLK with a 16-bit DEST: to get
the same switch and a measurement of the 8 x 512 and 8 x 2048 cases.
With the Float32-DEST merge as the default (32 chips: mk8a_p2_parse_pair_col, mk8a_p2_pair_col, mk8a_p2_galaxy
re-run, ctx against the float64 merge of the device partials gain 0.9966 on 2 chips and 0.9972 on 32; accuracy on
layers 0 to 5, "recommended" projections, log mk8a_layer_acc_fp32; before -> after):
| | 16-bit DEST merge | Float32 DEST merge |
|---|---|---|
| ctx against the host merge of the device partials, gain | 1.0145 to 1.0186 | 0.9926 to 0.9944 |
| ctx against the reference on the stored rows | pcc 0.99876 to 0.99998, gain 1.019 to 1.025 | pcc 0.99872 to 0.99999, gain 0.9936 to 1.0005 |
| F against the reference on the stored rows | gain 1.021 to 1.023 | pcc 0.99885 to 0.99993, gain 0.9942 to 0.9992 |
| F against HF's attn_out | pcc 0.99882 to 0.99993, gain 0.969 to 0.980 | pcc 0.99880 to 0.99992, gain 0.947 to 0.955 |
So the half now follows the reference on the rows it reads to within 0.6 %, and what is left against HF is the
stored rows: the reference on the FP8 rows is 4.2 to 4.5 % below the reference on the unquantised latents in ctx
(gain 0.955 to 0.958, measured in the same log; the rows themselves agree at pcc 0.9999+, gain 0.9998). Yesterday's
0.969 to 0.980 against HF was that deficit with the merge chain's +1.8 % on top of it.

## 14. Rules that came out of the first two-chip run of P2 (2026-11-19 23:42; for this and later pieces)
What happened: the parse-only rung of P2 on (0,0)+(1,0) (no fabric connection, nothing sent) hit the operation
timeout. The merge chain wrote its result back into the buffer the chip's own partial was in (as
fused/merges/kernels/lse_merge_compute.cpp does). That buffer then had two producers, the merge core's data-movement
kernel and the pack thread; the pack thread publishes its OWN count of pushed tiles
(tt_metal/hw/ckernels/blackhole/metal/llk_io/llk_io_pack.h llk_push_to_brisc), so the shared count fell from 16 to 8
and the unpack thread's next cb_wait_front never returned. One chip without partners had never done a merge other
than the one with the sink. The next job then hung in its setup, inside the prefill stack's own pack programs,
before any kernel of this piece ran, while data-movement-only jobs of another piece passed: a compute kernel that
stops between acquiring DEST and receiving its sources seems to leave the Tensix compute side of its core in a state
the next device open does not clear (not verified). So a stuck compute kernel is worse than a stuck data-movement
kernel, with or without a fabric connection.
1. **Every circular buffer has exactly one producer processor and one consumer processor.** `program.cb_audit`
   lists, per core and buffer, the kernels that push and pop (from the kernels' own arguments, `_cb_roles`) and
   raises on two of either; it runs in the mock tests of P1 and P2 for the root, a head and another chip
   (log mk8a_audit_mock). A kernel that only reads a buffer's front without popping (the merge core's data-movement
   kernel on cb_send) is not a consumer.
2. **The full program on ONE chip with every partner's payload written by the host is a mandatory rung before any
   multi-chip rung** (here: `AttnLayer(virtual=...)`, rung solo_x4: 7 column and 3 row partials per user in the
   landings with their arrival counts, the column ops and the row op through the sender as own copies). The plain
   solo rung does not count: it runs no merge, no pull, no served-word wait.
3. A compute kernel must get every input it waits for on every path, also when a bounded wait of its data-movement
   kernel runs out (the merge core delivers the missing partials as the buffer holds them).
4. Parse-only before real sends for every new sender table stays (rung 0); it is what kept this hang free of open
   fabric connections.

## 15. E, first form: the selection made on the chips between P1 and P2 (plan and mock, 2026-11-20)
What runs, per step and under one trace: **P1 | Scan | TopkMergeHub (rounds of 6, 5, 5 bits) | Cut | P2**, five
programs, each as its piece built and ran it on the board; nothing in a kernel changes. The hand-overs between them
are tensors: the scan's survivor (DRAM) is the merge's input (`survivors=scan.out`), the merge's cut words (DRAM)
are the cut's (`cuts=cut.cuts`), the cut's table (DRAM) is P2's selection (`set_cache(sel=cut.table)`). P1 is the
shared-layer P1: the index query is the host's in this form (`Scan.set_query`); the index-query path (pre units of
the index projections, their Xa tiles, the scan's input assembly) belongs to the fused form below.
`tests/test_full.py`: 8 users at the AgentX contexts, stripes of 32,768 rows per chip and user (1,408 to 16,768
visible), index keys different on every chip, a slab of 17,408 cached rows per user and chip (it covers the
16,768 visible rows; 1,024 distinct rows, repeated, so the host knows every stored row from a read-back of 1,024;
ONE pack output per chip, since pieces of an FP8 storage cannot be assembled with anything that has run here;
`test_setup` runs the pack alone first and times it). Checked: every chip's table against the
host's cut of the chips' own survivors at the global top-2048 by (score, chip, rank): exact ids and counts, 2,048
per user in all; two chips' survivors against exact scores; then P2's checks (test_p2.py check_p2) with the rows
each chip selected and the queries as they landed.

L1 (mock, log mk8a_full_mock; 1,427,520 B per core): the persistent tensors of the three pieces together take
561,408 B on every core (the layer's 411,904, the merge site's landing 83,968, the rest the scan's).
| program | largest CB set, core | with the tensors |
|---|---|---|
| P1 | 263,808 B, (0, 0) | 825,216 |
| scan | 219,264 B, (0, 0) | 780,672 |
| merge | 8,480 B, (2, 0) | 569,888 |
| cut | 16,448 B, the users' root scan cores | 577,856 |
| P2 | 729,792 B, (1, 0) | 1,291,200 |

Wait graph. A chip runs the five programs in order (one command queue per chip); a program is complete on a chip
before the next starts there, and everything a later program reads from an earlier one (survivor, cut words,
table, the layer's words and landings) is written and drained before the writer's program ends. Chips do not
advance together: a chip in program k + 1 can wait for a chip still in program k. The cross-chip waits are the
same as in the pieces: P1 (X1, Xa, X3), the merge (per round: the hub core waits for its 8 user cores, then for the
site's 32 landings; bounded), P2 (X4, X5; bounded). The skew they must cover is the difference of the chips' scan
and cut times (the visible rows differ by at most 128 between chips), far inside the limits (30,000,000 polls).
Inside a chip the scan and the cut wait on program semaphores of their own (the scan's tree of survivors: credit
and data, a fixed tree per user; the cut: one count per user to user 0's core): unbounded, same chip, no cycle,
and run on the board as they are.

Rungs (each first on the mock; first board run alone, -x, 15 s; a note to the lead before each):
1. solo: chip (0, 0) alone. P1, scan, cut with "keep your own 2,048", P2; no merge (it has no partner; the hub
   form ran on 2, 4, 8 and 32 chips with host-written survivors). Two checked steps, then the step as one trace,
   replayed, and the checks again.
2. pair: (0, 0), (0, 1): the same with the merge between two chips (the pair the hub form was first run on).
3. galaxy: 32 chips; one step checked before anything else.
4. latency: the whole half 8 per trace and as a trace of its own; scan, merge, cut each alone.
Expected (E, from the pieces at these contexts): P1 + P2 274 us, scan 56 to 60 (one chip, mk4_agentx), merge 52 to
59 (mk6_hub_ladder), cut about 45 as a program of its own: about 430 us for the half, 706 with the MLP half; with
21 full-indexer layers of 78 that is an average layer of 592 us = 173 tokens/s for 8 rows.

Measured, rung 1 (one chip; logs mk8a_full_setup, mk8a_full_solo; health checks after it: mk8a_full_solo_health,
mk8a_full_solo_coll): the setup alone (the pack of 8 x 17,408 rows on 32 chips in one call, the storages read back:
chip 0 and chip 31 hold row r % 1,024 of the small pack bit for bit) is a job of 9.5 s; the read-back of the 32
storages takes 1.8 s. The rung: after P1, the scan and the cut the table passed the host's guard and P2 was
launched; ids exact (picks 1,536 / 2,048 x 7 = everything the chip's survivors hold; the worst survivor 0.018
below the exact 2,048th score at a BF16 step of 0.135); partials O pcc >= 0.9998 against the torch partial of the
selected rows with the queries as they landed (12 to 16 chunks per user), ctx against the float64 merge gain
0.9972 / 0.9993, post gain 0.9998 / 1.0001, F bit-equal, words at rest; the same after a second back-to-back step
and after 12 replays of the four programs as one trace: 619.8 us per replay as a trace of its own (one chip
attends 8 x 2,048 rows here: sparse_mla alone is 288 us at that shape).

Measured, rung 2 (the pair (0, 0), (0, 1); logs mk8a_full_pair, mk8a_full_overlap; P2 solo health after each):
the guard passed before P2 (merge flags 0, site idle; a later round counted again on 4 of 16 user cores); 0 tables
differ from the host's, 2,048 picks per user, 989 to 1,059 rows per chip and user (8 to 9 chunks); partials O pcc
>= 0.99973 with the queries as landed, ctx gain 0.9971 / 0.9988 against the float64 merge, F bit-equal, words at
rest; the same after the back-to-back step and after the five programs as one trace: 533.6 us per replay as a
trace of its own. From the second step on the 4 landed heads' queries are 5e3 instead of 3.6 and the partial's max
is off by its BF16 step (1.5e3): the arena constraint of section 4 with 30 chips absent, not a property of the
32-chip program.

Measured, rung 3 (32 chips; log mk8a_full_galaxy; P2 solo health and the 32-chip collective test after it clean):
the guard passed on all 32 tables before P2 (merge flags 0, site idle; a later round counted again on 59 of 256
user cores); 0 tables differ from the host's cut of the chips' own survivors, 2,048 picks per user, 40 to 84 rows
per chip and user; partials O pcc >= 0.99951, ctx against the float64 merge of the device partials gain 0.9940,
post gain 0.9998 to 1.0003, F bit-equal to the two-stage sum, words at rest, every head's landed query at the first
step's magnitude; the same after the back-to-back step and after the five programs as one trace.

Measured, rung 4, latency (32 chips, 8 rows at the AgentX contexts; log mk8a_full_latency; traced, a replay ends
when the slowest chip has; no stamped build of the scan exists, so there is no per-chip split of it here):
| | us per call, 8 per trace | as a trace of its own |
|---|---|---|
| the whole half: P1, scan, merge, cut, P2 | 389.4 | 416.2 |
| P1 and P2 alone, same rows (40 to 84 per chip and user) | 272.9 | 301.0 |
| scan, 8 users | 56.0 | 62.7 |
| merge (hub form, rounds of 6 + 5 + 5 bits) | 61.8 | 70.3 |
| cut | 5.0 | 32.1 |
The selection costs 116.5 us per full-indexer layer (the parts sum to 122.8; 6 us overlap between chips), not the
156 estimated: the cut inside a trace is 5 us, not 45. The scan one user at a time (the others see no row), us per
call with 8 per trace against the user's visible rows per chip:
| context | 45,609 | 71,284 | 92,682 | 115,666 | 144,011 | 175,480 | 215,110 | 535,958 |
|---|---|---|---|---|---|---|---|---|
| visible rows | 1,536 | 2,304 | 2,944 | 3,712 | 4,608 | 5,504 | 6,784 | 16,768 |
| scan us | 24.8 | 28.0 | 27.6 | 28.8 | 29.9 | 30.9 | 32.5 | 50.5 |
So the scan is about 23 us + 1.7 us per 1,000 visible rows of its longest user, and the 535,958 context alone sets
the 8-user figure (56.0): without that user the scan piece measured 37.6 us on one chip (mk4_agentx, short_only).
Tokens/s: 389.4 us = 263 tokens/s for 8 rows if all 78 layers were this half alone. With the MLP half's 276 us a
full-indexer layer is 665 us and a shared-indexer layer 549 us; with 21 full layers of 78 the average layer is 580 us
= 177 tokens/s for 8 rows (the model piece's own per-layer figures are in fused/model/PLAN.md).

What the fused form would save (E, not built; lead decides). Today the table exists 122 us after P1 has ended on the
slowest chip. The scan needs only the index query, which in the fused form lands with Xa, about 82 us into P1; the
rest of P1 (query hub, query units, X3: 43 us) and P2's query assembly do not depend on the selection. Run beside
them, the scan hides 40 to 45 of its 56 us; three program launches go (10 to 15 us); the cut's 5 us stay. About
50 to 60 us per full-indexer layer, 1.1 to 1.3 ms per 78-layer pass (2.5 to 3 % of a 45 ms pass). It needs 64 scan
cores that are idle in the second half of P1 (67 of the 120 cores are, but not the ones the scan's placement was
measured on) and the index-query path in P1 (pre units, Xa tiles, the scan's input assembly: about +3 KB per chip on
Xa). The merge's 62 us is the larger item and is not touched by fusing: one fabric round is about 20 us, and round 0
could be replaced by counts the scan cores take while they score, at thresholds around the previous step's cut
(merges' own note; needs the scan's compute kernel).

Decision (lead, 2026-11-20): the fused form is NOT built; 1.1 to 1.3 ms per pass is not where the time is.

The merge's 62 us as rounds (inputs for /mnt/data/zni/hy4/kernel/PASS_TIME.md; the round's parts are from the
merge piece's stamped build on 32 chips, log mk6_hub_ladder, median chip, a build that was started chip by chip so
that only round 1's fabric time is clean; the sum is checked against the traced 61.8 us here):
| part of one round | us |
|---|---|
| the 8 user cores count their vector (65 counts over the 2,048 survivors) and hand it to the sender | 1.5 to 2.5 |
| the chip's one payload (8 x 144 B) to the 31 others and theirs back: "on the fabric" | 8 to 13 |
| the hub core decides for 8 users (finds the bucket in 32 chips' 65 counts each), one after the other | 6 to 8 |
| the 16-byte records to the user cores, their count, the next ready | 1.5 |
A round is 18 to 20 us; three rounds and 4 us of start are the 62.
Why three: the cut is a 16-bit key and a round resolves log2(counts - 1) bits of it. Two rounds need 257 counts per
user: a 4.2 KB payload and 285 KB of landing in L1 on EVERY core, which does not fit beside the layer (P2's worst
core has 136 KB free); and it is no faster (58.2 us against 58.8 traced in the piece: the hub's decision over 257
counts and the 4x payload cost what the third round costs). Rounds of 6 + 5 + 5 bits take 84 KB.
What would take a round off (E, not built): (a) a WARM first round: the 65 thresholds not at the key's top 6 bits
but at the previous step's cut key of the user +- 32 steps of 32 keys (the hub core holds that key; the scan's
score centre can make it the origin). If the new cut is inside that window, which it is whenever the cut moved by
less than 1,024 keys since the last token, the round resolves 11 bits and one more round finishes: 2 rounds, about
-19 us per full-indexer layer (0.4 ms per pass); if it is outside, the three cold rounds follow (+19 us on that
step). It touches the merge's two kernels only (topk_user's thresholds, topk_hub's first decision and the
fallback). How often the cut stays in the window is not measured: it needs real consecutive tokens. (b) "round 0
from counts taken during scoring" (the merge piece's note): the scan cores count against the same warm thresholds
while they score, so the first vector exists when the scan ends. That saves the user cores' 2 us of counting, not
the fabric pass; it needs the scan's compute kernel and is not worth it on top of (a).

The selection chain against rows per pass, 8 -> 16 users (E from the pieces' structure; nothing here ran at 16):
- scan: 64 cores = 8 users x 8 DRAM banks, every user's chain its own, so 8 users cost what the longest user costs
  (56 us). 16 users need 128 scan cores and the chip has 120: either two users per core (a core's time is the sum of
  its two users' rows: 23 us + 1.7 us per 1,000 rows of the two together; with the 535,958 context about 60 to 65
  us) or 4 banks' cores per user (each user's row term doubles: 23 + 3.4 us per 1,000 rows, 80 us for that
  context). The key reads are not the limit (the stream alone runs at twice the scan's rate, mk4_agentx).
- merge: per round the hub's decision is serial over the users (+6 to 8 us per round for 8 more: about +20 us in
  all), the payload doubles (2.3 KB: +1 us per round), the user cores are 16 instead of 8 (two logical rows; the
  piece asserts users <= 8). L1: the site's landing is 2 parities x 32 chips x payload on EVERY core: 84 KB at 8
  users, 158 KB at 16 with 6 + 5 + 5, which does not fit beside P2 (136 KB free): 16 users need four rounds of
  17 counts (5, 4, 4, 3 bits; about 45 KB, +1 round = +19 us) or the warm round of (a) with small vectors.
- cut: one core per user, 5 us in a trace; 16 cores, same time; the count row has 16 entries.
- the table and its readers: sparse_mla holds 8 users in its count row copy (MAX_USERS = 8, two counts per word)
  and 8 S-blocks; 16 users are section 13's "two users share an S-block".
So the selection at 16 rows is about 116 + 5 to 25 (scan) + 20 to 40 (merge) = 140 to 180 us per full-indexer
layer (E), about +2 to +4 us per additional row beyond 8, and the scan's core count and the merge's landing are the
two things that do not simply scale.

The count row and the rows' reader (lead, 2026-11-20). Row 0 of the selection table is read from DRAM by four
data-movement kernels of sparse_mla, each at its own start (sm_reader; sm_mcast, sm_krecv and sm_attn_io through
`sm::read_counts`), and the attention compute kernel takes sm_attn_io's copy, two counts of 16 bits per word. All
of them turn the count into chunks with the same functions, so with a table that does not change during P2 they
agree, EXCEPT that a count of 65,536 or more reached the compute kernel cut to 16 bits: reader and compute kernel
then disagree about the chunks and a compute kernel is left waiting, which no timeout recovers. Since commit
1fb56dafc16 every reader clamps a count to the table's capacity at the read (sm_dm.hpp `COUNT_CAP`, 8 compares per
kernel at start, no buffer, no wait): whatever the count row holds, every core has the same counts <= 2,048
(sparse_mla tests/test_attend.py test_count_clamp: counts 2,049 / 65,535 / 65,536 / 0xFFFFFFFF end like 2,048, bit
for bit). In this form the table is final before P2 starts on the chip (the cut has ended there). In the rungs'
first step the host stands between the cut and P2 and launches P2 only if every count is at most 2,048, at most the
user's visible rows and at most the chip's valid survivors, and every id is a visible row inside the slab
(`FullCase.guard_table`).
RULE for the fused form: the counts must be final before ANY of the four reads, or come to the four kernels from
ONE reader (new words and bounded waits on three kernels, a few us (E)); a selection written while P2's kernels
are already running may not be read at four different times.

The fused form (after this one is measured; each step with its own rungs and notes): the cut's work inside the
merge's user cores (they hold the survivor: no second DRAM read, no program launch), the scan and the merge as
kernels of P2 started by P1's index-query landing instead of the host's query, and the selection kept on the chip
for the shared layers that follow.

## 16. For the 78-layer step (fused/model/PLAN.md section 11, items 2 and 9; board-proven 2026-11-20)
- `AttnLayer(sink_args=True)`: the sink peer is no L1 tensor per layer but 8 runtime arguments of the merge cores'
  data-movement kernel (the max values of the chip's head group as BF16 bits, arguments 20 to 27 of
  attn_merge_dm.cpp); the kernel builds the peer (max, sum = 1, O = 0) in a program buffer of 17 tiles at its start,
  while the attention cores still work, and pushes it; the compute kernel is unchanged. Per layer in L1: 8,704 B
  less on every core (mock: 1,132,992 instead of 1,141,696 B on P2's worst core). The default is still the tensor
  form (the kernel's old path under `#ifndef HY4A_SINK_ARGS`), until the argument form has run on the board.
- `AttnLayer.layer_set()` returns the current layer's set as an object (`LayerSet`: pre / query / post groups, sink
  tensor and peer, gamma, site table and index, cache slot, and the descriptors built for it); `p1(post, layer=)`,
  `p2(stage, layer=)`, `run_p1`, `run_p2` take one and bind it for the build, so nothing has to be assigned from
  outside. `set_weights(lw, free=False)` leaves the groups set before allocated (a set owns them),
  `set_sink(sink, new=True)` gives the tensor form a tensor of its own, `release_set(layer)` frees a set.
  Every method keeps its old call form. `tests/test_p2.py::test_sets` runs two sets (other weights, another sink)
  on one AttnLayer in the order A, B, A, each against its own golden, in both sink forms.
Board proof (each a job of its own, the default-form P2 solo between rungs; logs mk8a_sets_*, mk8a_sinkargs_*):
P2 solo in the default form; test_sets in both sink forms (A, B, A again: every run against its own golden, ctx
gain 0.9979, F bit-equal); with the argument form P2 solo, solo_x4 (ctx gain 0.9943 over 11 merges, as the tensor
form), pair_col (0.9966), 32 chips two steps (0.9972, F bit-equal), the collective test after it, and E's latency
rung: 389.2 us for the whole full-indexer half and 273.5 for P1 + P2 alone, against 389.4 and 272.9 with the tensor
form: the peer built by the kernel costs nothing measurable. The default stays the tensor form until the model
piece's owner switches.

## 17. The latent append on the owner chips (rung 5; plan, 2026-11-20)
Is it on this step's critical path? YES, by the reference (reference/attention_decode.py, the module's own
account and `new_token` / `DecodeCache.append` / `select`): the new token's row and index key go into the cache
BEFORE the selection, the selection is over every cached key "the new token's included", and the attention reads
the selected rows from the cache; a shared layer uses the picks the nearest full layer below made in this same
step. So the row of position P must be readable by the owner chip's row reader in THIS step's P2, and on a
full-indexer layer the key of position P must be in the key cache before THIS step's scan. Today the host writes
the row before the step (test_layer.py). The append therefore belongs to P1, and P1 on a chip does not end before
its append kernel has ended and drained its write; P2's readers start after P1 has ended on that chip, so no word
or wait is needed between the two. What it may cost: nothing, if it is done before the chip's P1 ends anyway (the
last X3 landing, about 125 us): the pool tiles land with Xa at about 82 us, which leaves 43 us for finishing and
writing 8 rows (E: 15 to 25 us; stamped in the latency rung).

What exists already: every chip 0..17 computes one [8, 32] tile column of the RAW latent row kv_a(x) (its "pool"
unit; columns 0..15 are k_pass, 16..17 k_rope) and the pre hub already copies it into the sender's Xa staging
(A_XA + 1024); the sender op that carries it, the word A_POOL and the append core (11, 0) are in the plan of
section 5 and are not built.

Stages (all in P1; `AttnLayer(append="truncate" | "nearest")`, default None = today's programs):
1. Xa pool: one more sender op on chips 0..17: 512 B from the Xa staging to the append core of all 32 chips,
   arena offset A_AP_RAW + 512 x column, counted in A_POOL there (18). The pre hub's ready bits get the op's bit.
2. `attn_append_dm.cpp` (append core, data movement 0): waits (bounded) for A_POOL = 18 and takes it; lays the 18
   [8, 32] tiles out as standard [32, 32] tiles for the compute kernel (rows 0..7 = the 8 users, rows 8..31 zero:
   a tile's first 8 rows of faces 0 and 1 are the small tile's two halves, so this is two 256-byte copies per
   tile); reads the layer's kv norm weight (16 tiles from a DRAM tensor, address a runtime argument: no per-layer
   L1) and the step's cos / sin tiles from the query hub core (the host-written `rope` tensor); pushes them.
3. `attn_append_compute.cpp` (append core, Float32 DEST), on standard tiles with the LLKs the prefill stack's own
   kernels use: sum of squares of the 16 pass tiles per row, 1 / sqrt(mean + eps), x . that . weight -> k_pass,
   packed to BF16; k_rope' = k_rope cos + rotate_half(k_rope) sin on the 2 rope tiles -> BF16; then the cast, call
   for call the sequence of `per_token_cast_to_fp8`'s compute kernel (block maximum, clamp at 1e-4, / 448, up to a
   power of two, reciprocal, multiply, pack-untilize to e4m3): 4 blocks of 4 tiles.
   "truncate": exactly that. "nearest": before the pack, in the SFPU, half a step of the value's own binade is
   added to its magnitude (2^(e - 4), 2^-10 below 2^-6), so the packer's truncation rounds half away from zero.
4. `attn_append_write.cpp` (append core, data movement 1): for every user whose position this chip owns
   ((P / 128) % 32 = chip) and whose frame is mapped: the 656-byte row [512 e4m3 | 4 Float32 scales | 64 BF16
   RoPE values] assembled from the compute kernel's outputs and written to
   `kv_frames::locate(table of the user, layer x slot_bytes, row(P), 704)` (fused/kv_store/kernels/kv_frames.hpp),
   row(P) = (P / 4096) x 128 + P % 128; write barrier before the kernel ends. Every chip computes all 8 rows and
   writes only its own (0 to 8 of them): the buffers' tile counts do not depend on the positions.
Positions: a host-written uint32 tensor [8] per step (as the selection and the scan's step tensor), read by the
write kernel at its start. Frame table: `kv_store.device.FrameTables` over the append core (8 rows x 128 words, 4
KB of L1), written by the host; with today's slot-major storage it is `Geometry.contiguous(LATENT, C).identity_table
(user)` and slot_bytes = C x 22,528, so the append writes the very bytes sparse_mla's reader reads today; with the
frame-major pool only the table and slot_bytes change. (rows per slot must then be a multiple of 256: the tests
use 256 or more.) sparse_mla's `sm_append.cpp` (a packed row from a tensor) is superseded by this.

The row's exact bytes against the prefill writer's:
- the roundings before the cast: x arrives BF16 (the root's norm output); the pool unit packs kv_a(x) to BF16
  (packer: to nearest); the append packs k_pass after the kv norm to BF16 (to nearest) and k_rope after RoPE to
  BF16. Those BF16 values are the cast's input, and they are also kept in the arena (A_AP_LAT) for the tests.
- "truncate" must give, for those BF16 values, the bytes `per_token_cast_to_fp8(round_scale_to_power_of_two=True)`
  + `pack_scaled_fp8_kv_cache` give: test = the BF16 values read from the arena, packed by the prefill ops on the
  same chip, against the row read back from the storage, 656 bytes per row, bit for bit.
- "nearest": same scales, same format; e4m3 codes may differ by one step. Host emulation on BF16 inputs: stored
  magnitude +0.21 % on average (half away from zero; ties are 1 value in 16 with a BF16 input), against -4.11 %
  for "truncate" and -0.10 % for ties-to-even (rms 2.7 % against 4.9 %).
- against the reference's k_pass (float): pcc and gain reported per layer in both modes, and the half's accuracy
  against HF with decode-written rows in each mode (the default is decided by the prefill writer's owner's answer).

The index key of the 21 full-indexer layers (not built with this rung; it needs the full layer's index units in
P1, which E's first form replaces by a host-written query): on a full layer the pool has 5 more columns (chips
18..22: the raw key's 4 tiles and the head weights), which the same Xa op carries. The key cache holds BFP8 tiles
(4 tiles of [32, 32] per 32-row block; a tile row is 2 face rows of 16 mantissas with one exponent each, so a row
does not share an exponent with another row). Appending row r = packing the finished key into BFP8 tiles with
the row at tile row r % 32, reading the row's 32-row block (4,352 B) at `locate(table, slot_bytes, row, 0)`,
replacing 2 x 16 mantissa bytes and 2 exponent bytes per tile, writing the block back; before the chip's P1 ends,
so that this step's scan sees position P.

Every buffer operation of the append core's compute kernel, against what feeds it at that moment (read from the
sources, 2026-11-20; the one library helper is `compute_kernel_lib::reduce`, ttnn/cpp/ttnn/kernel_lib/
reduce_helpers_compute.inl, called as `reduce<SUM, REDUCE_ROW, cb_sq, cb_mean, cb_stat>(single())`, i.e. input
policy WaitAndPopPerTile, no accumulator, Ht = Wt = 1; every other call is the kernel's own `cb_*` or an LLK call
that takes a buffer id and performs no buffer operation: copy_tile, mul_tiles, mul_tiles_bcast_cols, reduce_tile,
pack_tile, pack_untilize_dest):
| where | waits | pops | reserves / pushes | provided by, at that moment |
|---|---|---|---|---|
| start | cb_mean 1, cb_one 1, cb_w 16, cb_cs 4, cb_raw 20 | - | - | the feeder: the scalers at its start, w and cs after its DRAM reads, raw after its BOUNDED wait for the pool tiles, in every outcome |
| 1. squares | - | - | cb_sq 1 / 1 | - |
| the library reduce (lines 408, 539 to 541, 562 to 567) | cb_mean 1 (line 408), cb_sq 1 | cb_sq 1 (never cb_mean) | cb_stat 1 / 1 | cb_mean present since the start; cb_sq pushed by step 1 |
| 2. rsqrt | cb_stat 1 | cb_stat 1 | cb_inv 1 / 1 | the library reduce's push |
| 3. k_pass | cb_inv 1; per block cb_tmp 4 | cb_tmp 4 per block; cb_inv 1 at the end | cb_lat 16 and cb_keep 16 reserved before the loop, pushed after it; cb_tmp 4 / 4 per block | its own pushes; cb_keep is popped only by the row writer, at its end (capacity 16) |
| 4. rotation | - | cb_raw 20, cb_w 16, cb_cs 4, cb_mean 1 | cb_rope 2 / 2 | - |
| 5. cast, per block of 4 | cb_lat 16 (once); cb_tile 4; cb_abs 4; cb_invs 1 | cb_abs 4, cb_tile 4, cb_invs 1; at the end cb_lat 16, cb_one 1 | cb_tile 4 / 4, cb_abs 4 / 4, cb_scale 1 / 1, cb_invs 1 / 1, cb_e4m3 4 / 4 | its own pushes; cb_scale (capacity 4) and cb_e4m3 (16 pages) take all 4 blocks without the row writer having popped |
The row writer waits for cb_keep 16, cb_rope 2, cb_scale 4, cb_e4m3 16, all pushed by the compute kernel whatever
the data, and pops them at its end. No buffer is waited for by two processors or pushed by two; no count depends on
the data, the positions or the frame table.

L1 (A): arena on the append core 2 x 9,216 B (inside the arena's 307,200); CBs on the append core about 190 KB
(18 + 16 + 2 standard BF16 tiles in, 16 + 2 out, 4 Float32 tiles of work, the cast's small ones, 4 x 4 KB of
e4m3 rows); the frame tables 4 KB on every core. P1's worst core today: 825,216 of 1,427,520 B with the tensors.
Sender: P1 has 3 to 4 ops per chip today, 4 to 5 with this one (16 allowed); its argument table changes, so the
parse-only rung comes first.
Rungs (mock first; each first board run alone, 15 s, a note before): parse-only on the pair; solo (root alone, the
17 absent chips' pool tiles written into the append core's landing by the host: the full program on one chip with
host-written partners) with the bit-equality test in "truncate" and the same rows in "nearest"; pair_row; pair_col;
32 chips one step, then two; then test_layer.py with the append instead of the host's row (accuracy, both modes)
and the stamped P1 for its time.
For the record (lead, 2026-11-20): after the append, the pass-time study's items 5, 7 and 8 are this piece's (P1's
candidates and q_a on 4 cores; row-major query landing with early row read; X4 on two sender processors: item 8
needs the lead's go before any second fabric-opening core). The frame-table patch for sm_reader.cpp and
scan_reader.cpp goes behind a switch, default off; sparse_mla's Float32 merges last.

Measured, parse-only and one chip (2026-11-20; logs mk8a_append_parse, mk8a_append_solo_truncate,
mk8a_append_solo_nearest; the P2 solo health check after each, sparse_mla's attend as compute health after the
first): the senders' tables with the pool op are parsed as the host built them (5 ops on the root, 4 on (0, 1));
on chip (0, 0) with the 17 other pool tiles written by the host, both steps: the chip's pool tile against exact
arithmetic on the stored weights pcc 0.99993; the finished BF16 rows against float64 on the landed tiles: k_pass
pcc 0.999997 gain 0.9994 (median relative error 1.8e-3, the BF16 step), k_rope pcc 0.999998 gain 1.0000;
"truncate": the two rows the chip owns (stripe rows 5 and 131) are bit-equal to the prefill stack's pack of the same
BF16 rows; "nearest": the prefill pack's scales and RoPE bytes, every e4m3 value within half a step of the BF16
value, mean of (|stored| - |value|) / |value| +0.06 % on these two rows; in both, no other byte of the 32 stores
changed (the unmapped frame, the idle row and the absent chips' positions are left alone) and the words are at rest.

Measured, more chips (logs mk8a_append_pair_row_truncate, mk8a_append_pair_col_truncate, mk8a_append_parse_galaxy,
mk8a_append_galaxy_truncate, mk8a_append_galaxy_nearest; the P2 solo health check after each, the collective test
after the last): pair_row and pair_col: 3 of 3 owned rows bit-equal to the prefill pack, written by chips 0 and 1 /
0 and 4. Parse-only on 32 chips: all 32 senders' tables as the host built them (4 ops on a pool chip, 3 on the
others, 5 on the root). 32 chips, two steps each: the same 18 landed tiles and the same finished rows on 32 of 32
chips (k_pass against float64 on the landed tiles pcc 0.999997 gain 0.9996, k_rope pcc 0.999999 gain 1.0000; a
chip's own pool tile against exact arithmetic on its stored weights 0.99987 to 0.99993, which is the pre unit's
figure); the 6 rows that have an owner and a mapped frame are written by chips 0, 0, 1, 4, 17 and 31: "truncate" 6
of 6 bit-equal to the prefill stack's pack of the same BF16 rows; "nearest" the prefill pack's scales and RoPE
bytes, every e4m3 value within half a step of the BF16 value, mean magnitude error +0.30 %; in both no other byte of
the 32 stores changed, words at rest.

The half with decode-written rows (tests/test_layer.py, layers 0 to 5 of the checkpoint on the golden prompt, 32
chips, "recommended" projections; the new token's row of each of the 8 users written by P1's append and read by the
same step's P2; the other 120 to 127 rows per user are the host's, through the prefill pack; logs
mk8a_layer_acc_host, mk8a_layer_acc_truncate, mk8a_layer_acc_nearest):
| | new rows written by the host (as before) | append "truncate" | append "nearest" |
|---|---|---|---|
| the 8 new rows before the cast (BF16) against the reference's latent | - | pcc 0.999997, k_pass gain 0.9992 to 0.9994, k_rope gain 1.0000 to 1.0004 | the same |
| the 8 new rows as stored, k_pass against the reference | (prefill pack: gain 0.959) | pcc 0.99960 to 0.99962, gain 0.9567 to 0.9593 | pcc 0.99963 to 0.99964, gain 1.0008 to 1.0022 |
| F against HF's attn_out, pcc | 0.99880 to 0.99992 | 0.99887 to 0.99992 | 0.99878 to 0.99991 |
| F against HF's attn_out, gain | 0.9471 to 0.9546 | 0.9467 to 0.9546 | 0.9510 to 0.9570 |
So the append reproduces the host's rows ("truncate": the half is unchanged to the fourth digit) and "nearest"
removes the cut's bias from the rows it writes (stored k_pass gain 1.001 to 1.002 instead of 0.957 to 0.959); with
one decode-written row among about 125 the half's gain against HF moves by +0.1 to +0.4 %. A whole context of
"nearest" rows needs the prefill writer to round the same way (or decode to have written every row).

What the append costs (tests/test_append.py test_latency, 32 chips, log mk8a_append_latency): P1 alone as a trace,
8 per trace: 120.1 us without the append, 126.5 us with it (148.4 and 156.1 as traces of their own). Stamps of the
build with the append, us after x arrived on the chip, min / median / max over the 32 chips:
| | us |
|---|---|
| pool tiles arrived on the append core | 33.8 / 37.0 / 40.9 |
| tiles laid out and handed to the compute kernel | 37.9 / 41.3 / 45.3 |
| rows written (the write drained) | 65.3 / 68.3 / 75.5 |
| the chip's X3 handed over | 59.2 / 63.9 / 71.4 |
| the chip's last X3 landing (where P1 ended without the append) | 75.7 / 80.1 / 82.7 |
| rows written, relative to the last X3 landing | -15.8 / -11.3 / -8.6 |
The append core needs 31 us after its tiles arrive (4 to lay them out, 27 for the norm, the rotation, the cast and
the write) and is done 9 to 16 us BEFORE the chip's last X3 landing on every chip: it is not on P1's critical path.
The 6.4 us it adds to the traced P1 are therefore not its arithmetic but what the bigger program costs at launch
(3 more kernels, 20 more buffers and a frame-table buffer on one more core) and one more sender op per pool chip;
in the P1 + P2 trace of the layer (tests/test_layer.py test_latency, 32 chips, 8 per trace, logs mk8a_layer_lat_plain,
mk8a_layer_lat_append) it is 3.0 us: 275.1 us per step without the append, 278.1 us with it (303.6 and 308.7 as
traces of their own).

If the truncating cast's bias is undone by ONE scalar at read instead (lead, 2026-11-20; a host control is running
in the model piece): c = 1 / 0.959 on the FP8 part of every stored row. In this half the stored k_pass is read in
exactly two places, both inside sparse_mla's attention and both linear in it:
- as the content part of a key: logit = q_abs . k_pass + q_rope . k_rope, with q_abs = q_nope W_k made by the query
  units. The scalar goes into `LayerWeights.w_k` ([64, 192, 512], the absorption): w_k x c.
- as the value: ctx = sum of prob x k_pass, then the post units apply W_v. The scalar goes into `LayerWeights.w_v`
  ([64, 512, 256]): w_v x c.
`AttnLayer.set_weights(lw)` is where both are multiplied, before the three groups' streams are packed (one line on
a copy of `lw`; the streams are quantised after the fold, so nothing is rounded twice). Nothing else reads the
latent part: the kv norm is on the WRITING side (before the cast), the RoPE part is BF16 and has no bias, the sink
is a logit of its own, the merges only carry sums of exp x k_pass and the logits' max / sum, and the index keys
are another store. The fold is exact for the mean; what it leaves is the cut's spread around its mean (rms about
2.7 % of a value, the same size as a to-nearest pack's rounding). It requires every row to carry the SAME bias: the
append then stays "truncate" (a "nearest" row would be 4.3 % over-corrected), and the prefill writer's input type
matters at the 0.25 % level (the cut costs 4.12 % from a BF16 input, 4.37 % from a Float32 one; the append's input
is BF16). The default of `append=` is decided by that control's result; both modes are measured below.

Built and measured (2026-11-20): `AttnLayer(latent_scale=1.0430)`, default None; `set_weights` folds it into w_k
and w_v (`AttnLayer.scaled(lw)`), the append stays "truncate" (asserted). The 78-layer control in the model piece
found ONE global scalar enough (logits pcc against HF 0.98927 -> 0.99304; HF's own rows 0.99344).
- Host emulation, layers 0 to 5 (log mk8a_scalar_host): ctx against the unquantised rows, gain 0.9584 / 0.9561 /
  0.9587 / 0.9524 / 0.9470 / 0.9548 with the stored rows -> 0.9994 / 1.0002 / 0.9999 / 0.9999 / 1.0001 / 1.0003 with
  the scalar on their FP8 part, pcc equal or better (layer 4: 0.99967 -> 0.99989).
- 32 chips, the same job without and with it (tests/test_layer.py test_latent_scale, log mk8a_latent_scale), F
  against HF's attn_out:
| layer | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| gain without | 0.9547 | 0.9540 | 0.9530 | 0.9531 | 0.9471 | 0.9514 |
| gain with 1.0430 | 0.9957 | 0.9963 | 0.9935 | 0.9960 | 0.9981 | 0.9974 |
| pcc without | 0.999924 | 0.999389 | 0.999852 | 0.999278 | 0.999214 | 0.998802 |
| pcc with | 0.999926 | 0.999392 | 0.999859 | 0.999369 | 0.999429 | 0.998792 |
  What is left of the gain (-0.2 to -0.65 %) is the merge chain's (section 13: -0.57 % over 11 merges).
- The scaled weights' own storage: the streams hold stored(c w) (BFP8); against c w its gain is 0.99985 to 0.99988
  with rel rms 7.1e-3 to 7.4e-3, the same rounding as stored(w) against w (7.4e-3 to 7.8e-3), and stored(c w) /
  stored(w) = 1.04279 to 1.04287 on chip 0's shares of the six layers: the storage takes 0.015 % of the 4.3 %. The
  units' fidelity setting acts on stored(c w) exactly as on stored(w).

## 18. The frame-table switch of the row reader and of the key reader (fused/kv_store/PATCH.md; mock and host, 2026-11-20)
The patch's kernel changes are in, each behind a define that is OFF by default (the old lines stay, textually
unchanged and exactly once, so fused/kv_store's own patch test still applies to the files):
- `sparse_mla/kernels/sm_reader.cpp`, `SM_FRAMES`: a row's address is `kv_frames::locate(table of the user, layer x
  slot_bytes, row, 704)`. `SparseMla(cfg, device, frames=True)` (identity tables on today's slot-major store) or
  `frames=<kv_store Geometry>` with `set_frames(tables)`; `AttnLayer(reader_frames=True)` passes it on; the table
  tensor (4 KB of L1 under buffer 9 of the reader cores) joins the io lists (`SparseMla.io_extra()`).
- `indexer_scan/kernels/scan_reader.cpp`, `HY4_SCAN_FRAMES`: block j of a (user, bank) key stream is read at
  table[j], a packet is cut where consecutive frames are not back to back in the bank and at the end of cb_k.
  `Scan(..., frames=(layers, rank))` (identity tables on today's slot-major key cache) or `(Geometry, rank)`.
- `sm_append.cpp` is not patched: the layer's own append (section 17) resolves its address through `locate`.
Tests: the environment switches HY4_SM_FRAMES=1 / HY4_SCAN_FRAMES=1 turn the frames on in every existing test of the
two pieces and of the layer (mock: both off and both on compile, logs mk8a_frames_mock_*, mk8a_sframes_mock_*);
board (logs mk8a_frames_*, 2026-11-20): with the switch on, sparse_mla's one-chip cases (17, read_rows bit-exact against
the host decode), the scan's one-chip cases (17, its own exact checks), the layer's P2 solo / pair_col / 32 chips
and the chained full-indexer rung on 32 chips (exact ids) all pass; the switches stay off by default;
host: `sparse_mla/tests/test_layout_host.py::test_frame_identity_addresses`, the slot arithmetic and `locate` with
identity tables give the same (bank, offset) for every row sampled of five store shapes. The patched kernels as
copies ran on one chip in the kv_store piece (bit-equal outputs, PATCH.md section 4). 
## 19. Rows per pass and blocks (PLAN ONLY, 2026-11-20; nothing below is built; for the lead to read before any code)
Why: speculative decoding with the checkpoint's own MTP layer verifies 1 + k rows of ONE conversation per pass, and
it buys nothing while a pass holds 8 rows (/mnt/data/zni/hy4/kernel/AGGRESSIVE.md section 0). R = rows per pass.

### 19.1 What the attention half needs for R = 16 and R = 32
Everything is laid out in [8, 32] row tiles (8 token rows per tile); "x2 / x4" = tiles or bytes at R = 16 / 32.
Times: M = measured at R = 8 (sections 12, 15, 17), E = estimate from the per-row slopes of section 13.
| stage | R = 8 (M) | what scales with R | R = 16 / 32 (E) | what is built for 8 |
|---|---|---|---|---|
| root site + norm | 39.6 us | one more row block through the same sweeps per 8 rows | 49 / 68 us | the site's rows pages (y, x, F, the statistic) hold 8 rows; fused/ihc_site |
| X1 | 8.0 us, 98 KB | bytes: 12,288 B per row | 14 / 26 us; 197 / 393 KB | pre hub x buffer and the sender's staging: 98 KB each in the 307 KB arena |
| pre units (q_a, pool, gate) | 20 us | a 16-row matmul per unit per 8 more rows (+0.15 to +0.85 us per K-6144 unit); output tiles x2 / x4 | 24 / 32 us | row tiles of 8; projections has hifi_mm16 |
| Xa | 13.5 us | q_a 1,024 B, pool 512 B per chip and 8 rows; the statistic page | 15 / 18 us | query hub x buffer 64 tiles (32 KB) |
| query hub + units | 26 us | as the pre units; the lane sums per row | 30 / 38 us | [2 heads, 8 rows, 576] = 36 tiles per chip |
| X3 | 17.5 us, 18.4 KB per chip, 571 KB land per chip | bytes x2 / x4 | 26 / 42 us; 1.1 / 2.3 MB land per chip | the landing: 73.7 KB on each of the 8 landing cores |
| the append | off the critical path | nothing up to 32 rows: its standard tiles have 32 rows, 8 are used today | the same 31 us after the tiles arrive | positions tensor, frame tables and the row writer's loop are 8 wide |
| attention (rows + cores) | 30.6 us at about 64 rows per chip and row | a row's chunks go to S-block (row + chunk) % 8: 16 / 32 rows put 2 / 4 rows on every S-block, one after the other | 50 / 90 us | 8 S-blocks, MAX_USERS = 8 (count row copy, two counts per word), table of 9 rows |
| X4 column stage | 34.3 us (22 to 47), 7 x 69.6 KB out and in | 8,704 B per row and head group; one merge core per row | 55 / 100 us; 7 x 139 / 278 KB | 8 merge cores, 2 staging slots of 69.6 KB, a 69.6 KB landing per partner |
| X4 row stage, sink, ctx | 16.3 us | as the column stage per row | 22 / 34 us | the same |
| post hub + units | 18.6 us | row tiles; the gate and ctx rows | 23 / 32 us | row tiles of 8 |
| X5 | 22.6 us, 4 x 24.6 KB | bytes x2 / x4, two sums | 43 / 83 us | the reduce landings' L1 (layer_mlp PLAN 12) |
| selection chain, full layers | +116.5 us | section 15: scan cores 64 = 8 rows x 8 banks; merge decisions serial per row | +140 to 180 / not sized | 64 scan cores of 120; the merge site's landing in L1 |
Half, shared-indexer layer: 274 us at R = 8 (34 us per row), about 340 at 16 (21 per row), about 470 at 32 (15
per row) IF the structural limits are solved, which are, in order of difficulty:
1. **L1.** P2's worst core has 136 KB free today. At R = 16 the query landing (+74 KB per landing core), the
   column landings and staging (+70 KB each), the X1 buffers (+98 KB) and X5's landings all double. The arena
   (307 KB on every core, sized by its largest role) would be about 600 KB at 16 and does not fit at 32 at all. Way
   out: two SUB-PASSES of 8 rows through the same buffers inside one program (the site, X1 and the units already
   work on a row tile at a time; the transports would send tile by tile), i.e. R = 16 as 2 x 8 sharing launches,
   fabric connections and the weights' streams (the projections' K blocks are read once per program, not once per 8
   rows: that is where the gain is), rather than every buffer doubled.
2. **The attention cores' loop.** sparse_mla serves 8 rows side by side on 8 S-blocks. More rows queue on the same
   S-blocks (time x2 / x4 in that stage) unless the 64 + 16 cores are re-cut; MAX_USERS, the count row's 16-bit
   pairs and the selection table's 9 rows are constants to widen.
3. **Merge cores**: one per row; 16 fit in the column they use, 32 do not.
4. **The selection chain** (section 15: 16 rows need a second way of sharing the 64 scan cores and a smaller merge
   landing).
Smallest rungs that show 16 rows on one chip, in this order: (a) sparse_mla alone, 16 rows x 64 selected rows on
one chip against 8 x 64 (26 us today): the stage whose structure is hard-wired for 8; (b) P2 on one chip with
host-written partners at 16 rows (merge cores, staging, post at 16); (c) P1 on one chip at 16 rows (site with two
row blocks, units at 16, the three Xa ops and X3 as own copies). (a) needs only fused/sparse_mla.

### 19.2 A block: 1 + k rows bound to one conversation, visible lengths L + 1 .. L + 1 + k
What already holds:
- Every per-row input is per row today: the position (RoPE tiles, the append's position word), the frame table
  (fused/kv_store: one table per DECODE ROW, so k + 1 rows simply carry the same table), the scan's visible length
  (its step page per row), the selection table's count and ids. The slot arithmetic (row u <-> slot u) cannot
  express two rows on one store slot; the frame-table path can (`reader_frames=True`, `Scan(frames=...)`,
  section 18): blocks need the switch ON.
- The append writes each row at `locate(table of the row, layer, stripe_row(position))`: k + 1 rows of one
  conversation are k + 1 different positions, hence different rows of the store, usually on the same owner chip
  (128 consecutive positions per chip) and in the same 32-row shard; each is its own 656-byte write. Nothing in
  the append's kernels assumes distinct conversations.
- Row j must see the rows of positions <= its own that THIS pass's P1 wrote: every chip's append drains its writes
  before its P1 ends, and P2's readers start after that (section 17); a row written by ANOTHER chip's append
  is read only by that chip's reader, so no cross-chip ordering is involved.
- Row j must NOT see the rows of positions > its own, although they are in the store when P2 reads: that is the
  selection's job. On a full layer the scan masks by the row's visible length; a shared layer uses the picks the
  full layer below made for the same row. (Tests with "every cached position" must cut at the row's own position.)
What changes:
- The scan reads the same keys k + 1 times (each row has its own query, so the scores differ: "once with k + 1
  cuts" is not available). First form: k + 1 independent chains as today. Later: one key stream per bank feeding
  k + 1 scoring cores (the stream is about half of a chain's time, mk4_agentx: 24 of 56 us).
- The index-key append (full layers, not built): a key row is patched into its 32-row BFP8 block by read, modify,
  write. Two rows of one block in one pass (the normal case in a block) must be patched into ONE read of the block
  and written once; two independent read-modify-writes would lose one of them.
- The frame of position L + 1 + k must be mapped before the pass (the host reserves it; an unmapped frame is
  skipped by the append, as tested).
Rejected drafts. A row written for position P whose draft is rejected stays in the store and is overwritten by the
next pass that writes position P: the address depends on (table, layer, P) only, the write is the whole 656-byte
row, so nothing of the stale row survives; until then it is invisible, because every selection is cut at its row's
visible length and no visible length of a later pass exceeds the accepted length + its own block. The same holds
for a key row on a full layer (its two exponent bytes and 32 mantissa bytes per tile are all rewritten), with the
one-read rule above. Not safe would be only a reader that takes rows by "everything in the frame"; none does.

### 19.3 Live rows (4 to 32 of R) as the normal case
What an idle row costs today (R = 8; an idle row = no selected rows, position idle):
| stage | does an idle row cost? | why |
|---|---|---|
| site, pre / query / post units | yes, fully | a row tile of 8 rows is one matmul; the 8 rows are not separable |
| X1, Xa, X3, X4, X5 | yes, fully | fixed payloads: 12,288 B (X1), 2,304 B (X3) and 8,704 B per head group and op (X4) per row |
| row read + attention | no | a count of 0 makes no chunk (1 row: 22.5 us, 8 rows: 26 us, sparse_mla alone) |
| merges | partly | the empty partial is merged like any other |
| append | no write; the arithmetic runs | fixed tile counts |
| scan, merge of the selection | the launch floor only | a row that sees nothing reads no key |
So at R = 8 an idle row saves about 0.5 us today. What a row mask (one word per pass, read by the hubs and the
senders) would save, per idle row (E): X4 8,704 B x 8 ops = 2 to 3 us, X3 1 us, X1 0.75 us, X5 2.5 us, the merges
about 1 us: about 8 us, the per-row slope of section 13 turned around; with 4 live rows of 8 about 30 us of 274
(the MLP half measured 12 to 16 us for its hub's mask). The units' arithmetic is saved only by whole row tiles:
at R = 16 with at most 8 live rows the second tile of every unit, transport and sub-pass is skipped, which is the
large case (a pass of 16 at the price of a pass of 8). So: build R > 8 as sub-passes of 8 (19.1) with live rows
packed into the first tiles, and the mask as "number of live row tiles" first, per-row trimming of the
transports second.

### 19.4 Rung (a): sparse_mla with 16 token rows on one chip (built on the mock, 2026-11-20)
Decisions of the lead (2026-11-20): R = 16 as two sub-passes of 8 through the same buffers in one program, R = 32
as four after 16 is measured; blocks with the frame-table path on and the index-key append with its one-read rule
as part of the block work; the row mask built together with the sub-pass form.
The K sender's multicasts do not slow each other (measurement, one chip, log mk8a_mcast_timing, 20 launches): with
8 reader cores issuing side by side, the slabs leave the core 4.28 us after the first issue (4.24 to 4.36), are
acknowledged 0.19 us later (0.18 to 0.20), the counter multicast's call takes 0.03 us and is acknowledged after
0.30 us, on all 160 core-launches; with one issuing core the same four figures (4.25 / 0.19 / 0.03 / 0.30). Each
S-block multicasts over its own rectangle of 8 attention cores; the lesson's stall needs multicasts over the same
rectangle. (The sender's kernel runs 12.3 us with 8 users against 9.8 with one: its slabs arrive later, not its
multicasts.)
Choice for 16 rows: they QUEUE on the same 8 S-blocks (chunk c of row u on S-block (u + c) % 8, as the kernels'
arithmetic already has it); no re-cut. Re-cutting cannot add attention cores (16 S-blocks of 8 would need 128; the
piece holds 80 of the chip's 120) and 16 S-blocks of 4 cores make every core do two head groups in turn, which is
the queue again with half the readers' rectangle; the queue keeps 8 cores multicasting, not 16. Stage times (E,
from the piece's stage split: 8 x 64 rows 26.4 us, 1 x 64 22.5, nothing live 13.6, a second chunk on every S-block
+7.2): 16 x 64 about 33 us; 8 live of 16 as today's 8 x 64; 4 live of 16, each alone on its S-block, about 23 us;
4 live as two pairs about 26 us.
What is built (`SparseMlaConfig(users=16)`; the kernels' form under SM_ROWS, which the program builder defines only
when users > groups: with the switch off the three kernel files are the committed text, checked):
- MAX_USERS 16. The count row's copy for the compute kernel stays two 16-bit counts per word: 8 words of the
  64-byte control page. The selection table is [17, 2048]; q and out have 16 x 8 pages.
- A user's partial ends on S-block u % 8, so an S-block is the root of two users: the io kernel takes the final
  partials in the order the compute kernel pushes them (first the users it does not merge for, then the merged
  ones, users ascending) and writes each to its own out page; a user without rows gets the empty partial from a
  buffer of its own (the compute kernel may be packing the other user's final at that moment); the status page
  goes to both users' pages.
- Receive slots only for the (user, step) pairs in which a merge partial is due on the S-block (at most 7 per 8
  users instead of 24): with one slot per pair the attention cores' buffers are 1.70 MB at 16 rows, beyond L1; the
  io kernel publishes, the sender addresses and the compute kernel consumes the due pairs in the same order (users
  ascending, steps ascending; `sm::due_slot`). At 8 rows the same compaction would free 148 KB on every attention
  core; it is not switched on there.
- The layer form (LayerIo) is unchanged and asserts users == groups: it hands over one partial per attention core;
  16 rows in the layer are the sub-passes of 19.1, not this.
Tests: `tests/test_attend.py::test_attend_rows16` (all 16 live; 4 live each alone on its S-block; every way two
rows meet on a root, with empty ones and 2,048-row ones; a mix), every user's partial against the torch partial of
its rows; `tests/test_latency.py::test_rows16_latency`. Mock: compiled, within L1.
Before the board: the io kernel, the compute kernel and the senders take their receive slots from ONE list in the
header (`sm::DueList`), and `tests/test_due_slots.py` compiles that header on the host: 100,000 count rows of 16
users (zeros, 1, 2,047, 2,048, values above the capacity, all empty, one live) x 8 S-blocks, 5.2 million due pairs,
longest list 14 (what the buffers hold): the sequence the io kernel publishes (partials arriving in any order, and
when it gives up waiting part-way) equals the sequence the compute kernel consumes, every slot has exactly one
sender, and the lists equal a model written independently on 20,000 rows.
Measured (one chip, run from the worktree /mnt/data/zni/hy4/kernel/wt-attn; logs mk8a_rows16_*): the unchanged 17
cases with the switch off pass; `test_attend_rows16` live4, all_64, pairs, mixed pass at their first run (every
user's partial against the torch partial of its rows: O pcc >= 0.9992, status pages on both users' pages, no wait
flag); sparse_mla's attend and the layer's P2 solo as health checks after them pass. The attend program, traced, 64
selected rows per live row (mk8a_rows16_latency2; the first job's 148 us for the old form did not repeat):
| token rows | live rows | us |
|---|---|---|
| 8 (the old form) | 8 | 26.2 to 27.3 |
| 8 | 1 | 22.7 |
| 16 | 16 | 38.9 |
| 16 | 8 (rows 0..7, each alone on its S-block) | 27.1 |
| 16 | 4, each alone on its S-block | 24.6 |
| 16 | 4, as two pairs on two S-blocks | 32.5 |
| 16 | 0 | 16.4 |
So 16 rows cost 12 us more than 8 in this stage (1.5 us per additional row), a pass of 16 with 8 or 4 live rows
costs what 8 or 4 rows cost today when the live rows are spread over the S-blocks, and two live rows that share an
S-block cost about 4 us per pair more than two that do not: live rows should be placed on different rows modulo 8.

### 19.5 Rung (b): P2 at 16 rows as two sub-passes of 8 (PLAN DETAIL, 2026-11-20; nothing built; three decisions asked)
A sub-pass p (rows 8 p .. 8 p + 7) is P2's chain run once more inside the same program: the same kernels, fabric
connections and launch. What can and cannot be "the same buffers":
| buffer | written by | reused by sub-pass 1? | why |
|---|---|---|---|
| attention cores' buffers, final partial at its fixed address | the chip itself | yes | the merge cores' pull of sub-pass 0's partials is counted before sub-pass 1 packs (a local word) |
| the sender's two staging slots (X4), row staging, X5 staging | the chip itself | yes | the served word already frees a slot op by op |
| merge cores' buffers, post hub and units, ctx rows | the chip itself | yes | local hand-over words |
| query landings (X3), column and row landings (X4), reduce landings (X5) | OTHER chips | **no** | a partner's sub-pass 1 payload may land before this chip has taken sub-pass 0's out of the landing; nothing but a cross-chip acknowledgement could order the two, and that is a new fabric op per partner and a new wait between chips |
So the remote-written landings get one slot PER SUB-PASS and every chip-local buffer is reused. L1 (A): query
landing + 73,728 B, column landing + 69,632, row landing + 69,632 on a merge core (its arena use 231,936 ->
444,928), reduce landings + 196,608 on a reduce core (294,912 -> 491,520): the arena, sized by its largest role,
grows from 307,200 to 491,520 B on every core. P2's worst core: 1,141,696 -> 1,326,016 of 1,427,520 B (shared
layer, fits); the chained full-indexer form (+149,504 B of the selection's tensors) does not fit unless the
attention cores' receive slots are compacted as in the SM_ROWS form (-148 KB, proven on one chip at 16 rows).
The stages:
1. Queries: both sub-passes' queries are landed by P1 before P2's attention starts (rung (c); in rung (b) the host
   writes them). 2 x 73,728 B per landing core.
2. Attention: the 16 rows together in the queue form of rung (a) (38.9 us against 2 x 26.2 for two runs of 8;
   live rows spread over the S-blocks), in the layer form: an attention core holds two final partials (the users
   b and b + 8 of its S-block) at two fixed addresses and counts each where it is merged.
3. X4, merges, sink, ctx, post, X5: sub-pass 0 for rows 0..7, then sub-pass 1 for rows 8..15, through the same
   staging slots, merge buffers, post buffers; each remote landing has its sub-pass's slot. A sub-pass whose 8
   rows are all idle is skipped by every kernel (one mask word, below): no op is handed to the sender, no arrival
   is waited for, nothing is merged or projected.
4. The row mask: a host-written word per pass (bit r = row r is live), in the layer's words on every core. A
   masked row's partial is not sent in X4 (the payload of a column or row op holds the live rows only, their
   count in the op's length), it is not merged, its ctx rows are written as zeros locally, and X5's partial of an
   all-idle sub-pass is not sent. Sender ops with a payload length that varies per pass are the collective
   sender's existing argument (length per op at hand-over) or need it: to be read from its source before the note.
What it needs from other pieces (requests through the lead):
- fused/collective (mine): an op that can be handed over a second time in one program with ANOTHER landing slot
  (sub-pass 1's), since 12 ops per sub-pass x 2 exceed the sender's 16 ops: an additive form "round" in the op's
  hand-over word (landing address + round x stride), parse-only rung first, as for the served word.
- fused/projections (not mine): its row tile is 8 rows (`layout.ROWS = 8`) and a group runs once per launch. P2's
  post group at 16 rows needs either a 16-row unit (two row tiles through one pass of the weights' stream: the
  form that makes a pass of 16 cheaper than two passes of 8) or its hub and units running a second time in the
  same program (the weights read twice: the time of two programs minus a launch). The same holds for the pre and
  query groups in rung (c). This is the piece's owner's change or the lead's decision that I make it.
- fused/ihc_site (no active owner; rung (c)): two row blocks behind a switch, default text unchanged.
NoC use, one index per RISC on every core of this half (lead, 2026-11-20: no two RISCs of a core on one NoC
index); as built today, and unchanged by the sub-pass form:
| core | data movement 0 (BRISC) | data movement 1 (NCRISC) |
|---|---|---|
| sender (6, 8) | collective_sender.cpp, NoC 0 (and the fabric) | attn_coord.cpp, NoC 1 |
| merge cores (5, 0..7) | attn_relay.cpp, NoC 0 | attn_merge_dm.cpp, NoC 1 |
| append core (11, 0) | attn_append_dm.cpp, NoC 0 | attn_append_write.cpp, NoC 1 |
| sparse_mla reader cores | sm_mcast.cpp, NoC 0 | sm_reader.cpp, NoC 1 |
| sparse_mla attention cores | sm_krecv.cpp, NoC 0 | sm_attn_io.cpp, NoC 1 |
| reduce cores | - | reduce_dm.cpp, NoC 1 |
| scan cores | scan_writer.cpp (the writer descriptor's default) | scan_reader.cpp, NoC 0 by default (`reader_noc`) |
| hubs and units of the projection groups, site cores | the pieces' own (fused/projections, fused/ihc_site): to be listed by reading their descriptors before the note |
Not mine to state from memory: the scan writer's NoC index (the default of `WriterConfigDescriptor`) and the
projections' and the site's assignments; `layer_common/transport.py` has one kernel on RISC 0 with NoC 1
(xfer_hub.cpp, the MLP half's X1 hub). I will read all of them from the built descriptors on the mock and put the
table of every core into the note.
Host checks before any board run: the mask and sub-pass enumeration that two kernels of a core (or a sender and
its receiver) must agree on goes into one header, compiled on the host as `sm::DueList` is: which rows of a
sub-pass are in a payload and at which offset (sender, relay, merge core), which sub-passes exist (coordinator,
merge cores, post hub, reduce), over all 65,536 masks.
Decisions asked of the lead: (1) remote-written landings per sub-pass (L1 above) instead of a cross-chip
acknowledgement; (2) the attention as one queue over 16 rows (rung (a)) rather than twice 8; (3) who changes
fused/projections for 16 rows (a 16-row unit, or a second run per program).

### 19.6 The projections' 16-row unit (lead's decisions of 2026-11-20; what the unit needs around hifi_mm16)
Decisions: remote-written landings get one slot per sub-pass (no cross-chip acknowledgement); the attention is one
queue over 16 rows; fused/projections is this implementer's now, changed additively in the worktree: a 16-row UNIT
(one pass of the weight stream for two row tiles), `layout.ROWS` 8 by default, the piece's tests unchanged with the
switch off. Order: this unit on one chip first, then rung (b), then (c), then blocks.
Read from the piece's sources (fused/projections/kernels, fused/fidelity/kernels/hifi_mm.h):
- The matmul. `hifi_mm16_block` takes [16, 32] row tiles (two faces of 16 rows) against the same [32, 32] weight
  tiles and runs 8 MVMULs per (K tile, output tile) and pass where the 8-row form runs 4. It writes the whole 32-row
  DEST slot of an output tile (Dense layout): no split accumulators, so no merge step. The weights' stream, its
  reader and the block structure (kb K tiles x ct output tiles) are untouched: that is the "one pass for two row
  tiles".
- DEST. The 8-row form already gives every output tile a 32-row slot (Dense layout, its two faces' 8 rows at rows 0
  and 16 of the slot), and the finishing addresses a tile as unit 16 t + 8 h + 2 g + p with row group g < 2. With
  16 rows the same formula holds with g < 4: the output tiles, the gate tiles (slots 2..), cos / sin (slots 5, 6),
  the statistic tile (slot 6) and the limit ct <= 14 stay where they are. Only the constant page changes: its face
  0 holds scale[row] in rows 0..7 and the lane sums in rows 8..15; with 16 rows the scales take all 16 rows of face
  0, so the lane sums move to face 2 (and the norm's scratch stays in face 1).
- The finishing (`proj_sfpu.hpp finish`): its two loops over g run to ROWS / 4; nothing else in it knows the row
  count.
- The compute kernel (`proj_compute_hifi.cpp`): with ROWS == 16 the three hifi_mm calls become the hifi_mm16 ones
  and the merge is dropped; arguments, buffers and the pack are the same ([16, 32] output tiles of 1,024 B).
  `proj_compute.cpp` (the "custom_mm" fidelity) has no 16-row form: 16 rows need a fidelity that goes through
  hifi_mm.
- The meta page: scale[ROWS] at 256 and lanes[ROWS][8] behind it (288 at 8 rows = 256 + 4 ROWS, the same formula);
  the unit's data-movement kernel builds the constant page from it (to be changed for the new place of the lane
  sums); the hub multicasts x and the page by sizes that follow ROW_TILE_BYTES = 64 ROWS (a macro already).
- Python: `layout.ROWS` is a module constant used by the tile helpers, the goldens and the buffer sizes; the 16-row
  form needs it as a parameter of ProjProgram (a `rows=` argument that reaches the kernels as the ROWS define, the
  tile descriptors and the parameter page), with 8 as the default everywhere.
- Cost (E): the FPU part of a unit doubles (8 MVMULs instead of 4 per tile pair and pass), the stream does not:
  +0.15 to +0.85 us per K-6144 unit as section 13 has it; L1: the x buffer and every unit's input and output
  tiles double (x: 98 -> 197 KB on the cores that hold it).
Proof before P2 uses it: the piece's own tests with the switch off (text of the default path unchanged), then its
one-chip cases with rows = 16 against exact arithmetic on the stored weights at "recommended" fidelity (pre, query,
post groups: the same thresholds as at 8 rows), each first board run with a note.

### 19.7 The 16-row unit: built and measured (2026-11-20; fused/projections `ProjProgram(rows=16)`, commit 2fe816eb731)
What 19.6 lists, behind `rows=` (default 8; with 8 the four kernel files are the text they were, checked by resolving
their `#if ROWS` groups). One chip, the piece's own programs, pre / query / post on chips 13 and 0, bfp8, fidelity
"recommended" (`fused/projections/tests/test_rows16.py`; logs `mk8a_proj16_a`, `_b`; the 8-row cases from the same
tree `mk8a_proj16_c8`; all passed first time; health cases between and after). Relative rms error against exact
arithmetic on the stored weights:
| output | 16 rows | 8 rows |
|---|---|---|
| q_a | 3.37e-3 .. 3.44e-3 | 3.35e-3 .. 3.42e-3 |
| gate | 1.62e-3 | 1.61e-3 .. 1.63e-3 |
| lane sums | 3.1e-3 .. 3.9e-3 | 3.2e-3 .. 4.4e-3 |
| pool | 1.65e-3 .. 1.84e-3 | 1.69e-3 .. 1.70e-3 |
| q_abs / q_rope | 3.72e-3 .. 3.82e-3 / 2.04e-3 .. 2.07e-3 | 3.79e-3 .. 3.94e-3 / 2.04e-3 .. 2.09e-3 |
| post partial | 3.75e-3 .. 3.76e-3 | 3.71e-3 .. 3.76e-3 |
Rows 0..7 and 8..15 alike. Not measured: its latency inside a group (the lab's matmul table in fused/fidelity's
GUIDE is all there is).

### 19.8 Rung (b) as built on the mock (2026-11-20; worktree branch hy4-kernel/attn-rows; NOTHING of it has run)
Decisions it follows (lead, 2026-11-20): remote-written landings get a slot per sub-pass and nothing is
acknowledged across chips; the attention is one queue of 16 rows; the projection groups are 16-row units; the host
picks the program by live count (up to 8 live rows: today's 8-row programs; 9 to 16: the 16-row programs), so tiles
carry all 16 rows where rows are interleaved (pre / query / Xa / X3, post / X5) and the mask skips rows only where
they are separate objects (attention queue, X4, merges, ctx).

**What P2 at 16 rows is** (`AttnLayer(rows=16)`; `Layout` in program.py has every size and offset):
| stage | 8 rows | 16 rows |
|---|---|---|
| queries | landing of [8, 32] tiles per head group | one landing of [16, 32] tiles (X3 once a pass) |
| attention | sparse_mla, layer form | its SM_ROWS queue in the layer form (`SM_LAYER_ROWS`): an attention core packs the final partial of row b at the fixed address and the one of row 8 + b 8,704 B behind it (two pairs of buffers, so neither is overwritten before it is fetched) and counts each in byte p of the word that counted it |
| X4 column | 7 ops, one hand-over each, 2 staging slots | the same 7 ops handed over once per sub-pass (the sender's hand-over words, below): payload = the sub-pass's LIVE rows in row order, landing slot p on the receiver, staging slots still used in turn |
| X4 row | 1 op | the same op handed over once per sub-pass: row staging p, landing slot p |
| merge core i | one chain, row i | a chain per sub-pass in which row 8 p + i is live (`attn_merge16_dm.cpp` runs them one after the other and tells `attn_merge16_compute.cpp` how many through a one-word buffer) |
| ctx | rows of [8, 32] tiles of the post hub's x | rows 8 p + i of [16, 32] tiles; a row that is not live is not written (it keeps what the buffer held: finite, read by nobody) |
| post, X5, F | [8, 32] tiles, 4 reduce cores | [16, 32] tiles once; 8 reduce cores ((6, 0..7); a part is 24,576 B as before); F in a buffer of its own on the site's cores (the site at 16 rows is rung (c)) |
The row mask is one host-written word, the same on every core (`AttnLayer.set_mask`, an L1 tensor of its own so that a
write between passes touches no count). `kernels/attn_rows.hpp` holds everything two kernels must agree on (live
rows of a sub-pass, a row's place in a payload, which arrival is which sub-pass, the bytes of a count word), and
`tests/host_rows.cpp` runs the parties against each other with that header for all 65,536 masks and 7, 3 and 1
sources (`tests/test_rows_host.py`: passes; waits and partials equal a model written separately in Python; two
seeded errors in the header are caught). sparse_mla applies the mask where the count row is read (`SM_MASK`, in
`sm::read_counts` and the row reader), so a row that is not live has no rows for any of its kernels whatever the
table holds.

**The sender's hand-over words** (fused/collective `collective_sender.cpp`, `HY4_COLLECTIVE_HANDOVERS`; without the
define the file is byte for byte the committed one; `layer_common.sender.Sender(handovers=...)`). There is no
per-pass payload length in the sender as it is: an op's bytes are a runtime argument, the ready word has two bits an
op, an op is served once. The form: a persistent, host-zeroed table on the sender core, 4 words per op, written by
whoever hands the op over BEFORE it adds the ready bit: `1 << 31 | payload bytes` (0: nothing is copied, sent or
counted), an offset added to the op's landing slot, an offset added to its staging address; bits 16..23 of the op's
routes word: how many more times than once the op is handed over. After each hand-over the sender takes the op's
ready bit off the word itself and then adds its served bit; the next hand-over of the same op is made only after
the served bit was seen and taken off, so neither word gets the same bit twice. An op whose words were never
written (X5's) is served as before. Test: `tests/test_handover.py` with `kernels/attn_handover_test.cpp` (three
hand-overs of one op: whole payload | 0 bytes | half a payload from a second staging into a third slot; one op with
words, one without), parse-only case first; mock-compiled.

**L1, from the mock build** (`tests/test_p2.py::test_mock16`, log `mk8a_p2_16_mock2`; 8-row figures: `test_mock`):
| | 8 rows | 16 rows |
|---|---|---|
| arena | 307,200 B | 475,136 B: sender 475,136 (X5 staging 196,608, two column staging slots 139,264, a row staging per sub-pass 139,264), merge core 425,984 (query landing 147,456, column landing 2 x 69,632, row landing 2 x 69,632), reduce core 294,912, post hub 248,640, query hub 238,464, pre hub 227,136, attention core 17,408 |
| persistent tensors per core | 411,904 B | 572,480 B |
| worst core (an attention core): buffers | 729,792 B | 772,800 B |
| with the tensors | 1,141,696 of 1,427,520 B | 1,345,280 of 1,427,520 B (82,240 B free) |
| sender ops, chip that is not the root | 12 | 16 of 16 (8 X5, 7 column, 1 row); root 8 |
Two figures of 19.5 were wrong and are replaced by these. (1) "reduce landings + 196,608, arena 491,520": with 4
reduce cores BOTH landings double (589,824 B on a reduce core); 8 reduce cores keep them at 294,912. (2) "P2's
worst core 1,326,016": that left the attention cores' buffers at their 8-row size, which one queue of 16 rows does
not: as first built they were 859,840 B and the program did NOT fit (4,800 B over). It fits because two buffers of
the 16-row layer form are sized by what can be due on an S-block instead of one partial per row: partials held for a
merge 8 (only rows with an even relative index are merged on a block), partials to send 14 (all but the block's own
two); no wait was added.
**The chained full-indexer form does not fit as things stand.** It adds 149,504 B of persistent tensors at 8 rows
(the scan's and the merge site's: `test_full.py::test_mock`), 67,264 B more than is free, and the selection chain
for 16 rows (scan cores are 8 users x 8 banks) is not designed. Reserves, none built: one row staging with a wait
inside the chip for the row op's first hand-over (- 49,152 B: the arena is then the merge cores' 425,984); the
site's three row tensors (98,304 B of address space on every core for 16 cores' use) moved into the arena on the
site's cores (an interface change of fused/ihc_site).

**NoC index per processor**, from the built descriptors (`program.noc_audit`, which asserts that no two processors of
a core are on one NoC index; logged by the mock tests):
| cores | RISC 0 (BRISC) | RISC 1 (NCRISC) |
|---|---|---|
| sender core | collective_sender.cpp, NoC 0 | attn_coord.cpp / attn_coord16.cpp, NoC 1 |
| merge cores | attn_relay.cpp / attn_relay16.cpp, NoC 0 | attn_merge_dm.cpp / attn_merge16_dm.cpp, NoC 1 |
| sparse_mla reader cores | sm_mcast.cpp, NoC 0 | sm_reader.cpp, NoC 1 |
| sparse_mla attention cores | sm_krecv.cpp, NoC 0 | sm_attn_io.cpp, NoC 1 |
| reduce cores | - | reduce_dm.cpp, NoC 1 |
| projection units (pre, query, post) | proj_writer.cpp, NoC 1 | proj_reader.cpp, NoC 0 |
| hubs (attn_pre_hub, attn_query_hub, attn_post_hub) | NoC 1 | - |
| site cores (P1) | ihc_site.cpp, NoC 1 | ihc_site.cpp, NoC 0 |
| scan cores | scan_writer.cpp, NoC 1 | scan_reader.cpp, NoC 0 |
| top-k merge: hub and user cores; its sender core | - ; collective_sender.cpp, NoC 0 | topk_hub.cpp / topk_user.cpp, NoC 1 ; - |
| append core (from its descriptors' source; not in these builds) | attn_append_dm.cpp, NoC 0 | attn_append_write.cpp, NoC 1 |
(`layer_common/transport.py`'s xfer_hub.cpp, RISC 0 on NoC 1, is alone on its core; it is the MLP half's.) From
Python these enums do not compare equal to their module constants; the audit reads their names.

**Not built**: the 8-row programs on the 16-row layout (they share the arena and every persistent tensor: the
16-row offsets with the 8-row sizes; two traces of the step, one per program set: fused/model/PLAN.md measured
417,792 B of trace buffer per bank for a 78-layer step, so a second trace is that much DRAM again and no L1); P1 at
16 rows (rung (c)); the selection chain at 16 rows; latency of anything here.

### 19.9 Rung (b) on the board (2026-11-20; from the worktree, each job alone, 15 s operation timeout)
**The sender's hand-over words** (`tests/test_handover.py`; the sender also counts the hand-overs it closed per op in
word 3 of the op's words, so that "every hand-over taken exactly once" is read off the device):
| rung | log | result |
|---|---|---|
| parse only, row pair | `mk8a_handover_parse` | both chips' pages equal the host's table (46 words: flags 3, the table's address, 3 ops with 3 / 1 / 1 hand-overs); nothing served |
| one chip (own copies) | `mk8a_handover_solo` | 2 launches: all 24,576 landing words as asked (whole payload | 0 bytes | half a payload from the second staging into the third slot; one op with words, one without), arrivals 2 / 1 / 1, ready and served words 0, closed 3 / 1 / 1 |
| row pair, column pair | `mk8a_handover_pair_row`, `_pair_col` | the same on both chips, twice |
| 32 chips (each to the next in row-major order) | `mk8a_handover_galaxy` | the same on 32 chips, twice (64 of 64) |
P2 solo after each and the 32-chip collective test after the three fabric rungs passed.

**P2 at 16 rows, one chip** (`tests/test_p2.py::test_rung16[rung-mask]`, two steps each; `test_chain2`):
| rung | log | result |
|---|---|---|
| attention stage, all rows / mask 0xA5C3 | `mk8a_p2r16_attn_solo_all`, `_sparse` | the two final partials of every attention core equal the out tensor's pages for the live rows; O pcc min 0.999354 / 0.999457 against the torch partial of the same rows (8 rows: 0.999436); counts per sub-pass byte as the mask says |
| whole P2, no partner, all rows | `mk8a_p2r16_solo_all` | two chains per merge core; ctx pcc min 0.999997 against the float64 merge of the device's partials (gain 0.9979); post partial (16-row units) pcc 0.999993 against exact arithmetic on the stored weights; F = the partial, 0 of 98,304 elements differ |
| the second chain against itself run alone (rows 8..15 with mask 0xFFFF, then 0xFF00, then 0xFFFF) | `mk8a_p2r16_chain2_solo` | ctx and the post partial of rows 8..15 bit-equal in all three |
| host-written partners (7 column, 3 row), all rows | `mk8a_p2r16_solo_x4_all` | 8 ops x 2 hand-overs closed as asked; ctx pcc min 0.999974 (gain 0.9986) over 11 partials per row; post 0.999993; F exact |
| host-written partners, masks 0x01FF (9 rows), 0xA5C3, 0xFF00 (first sub-pass without a live row: its 8 ops handed over with 0 bytes), 0x0100 (one row) | `mk8a_p2r16_solo_x4_nine`, `_sparse`, `_second`, `_one` | each: hand-overs closed 2 per op as asked, counts and arrival bits at rest, ctx pcc min 0.999980 / 0.999978 / 0.999974 / 0.999980, post 0.999992 to 0.999994, F exact; two steps each |
| the full chain (7 column, 3 row partials, sink) run twice against the second run alone | `mk8a_p2r16_chain2_solo_x4` | ctx and the post partial of rows 8..15 bit-equal (0 of 8,192 ctx values differ), also when run with both again |
P2 solo (8 rows, main tree) passed after every job, the one-chip attention case after the first two-chain run and
after the last.

**P2 at 16 rows on real chips** (two steps each; every check asserts on every chip that the sender closed as many
hand-overs per op as were asked; P2 solo and the 32-chip collective test passed after each):
| rung, mask | log | chips | ctx pcc min (gain) | post partial pcc min | F against the two-stage sum |
|---|---|---|---|---|---|
| column pair, all | `mk8a_p2r16_pair_col_all` | 2 | 0.999996 (0.9973) | 0.999993 | 0 of 98,304 differ |
| row pair, all | `mk8a_p2r16_pair_row_all` | 2 | 0.999996 (0.9971) | 0.999993 | 0 |
| square, all | `mk8a_p2r16_square_all` | 4 | 0.999994 | 0.999993 | 0 |
| galaxy, all | `mk8a_p2r16_galaxy_all` | 32 | 0.999946 (0.9968 over 448 chip-row results) | 0.999992 | 0 |
| galaxy, 0x0100 (one row, second sub-pass: every X4 op's first hand-over is a 0-byte one) | `mk8a_p2r16_galaxy_one` | 32 | 0.999970 (0.9979) | 0.999992 | 0 |
| galaxy, 0x01FF (9 rows) | `mk8a_p2r16_galaxy_nine` | 32 | 0.999952 (0.9968) | 0.999992 | 0 |
| galaxy, 0xA5C3 | `mk8a_p2r16_galaxy_sparse` | 32 | 0.999958 (0.9971) | 0.999993 | 0 |
On 32 chips every chip that is not the root has 16 sender ops (8 X5 handed over once, 7 column and the row op
twice), the root 8; all closed as asked in every run. ctx is compared with the float64 merge of the device's own
partials and the sink (the gain is the BF16 merges' known drift); the attention partials themselves: O pcc min
0.999354 against the torch partial of the same rows, as at 8 rows.

### 19.10 P2 at 16 rows: time against live rows (2026-11-20, 32 chips, traced; log `mk8a_p2_lat16`)
P2 ALONE as a trace (`AttnLayer(p2_alone=True)`: the relays wait for no arrival count of X3, so the program replays
on the queries and gates one prefill left), 8 launches per trace, 20 replays, 3 rounds (the rounds within 0.3 us of
each other everywhere); every live row's 2,048 picks spread at random over the chips (36 to 89 rows per chip and
row, mean 64); fidelity "recommended"; `tests/test_p2.py::test_latency16`. us per launch (with stamps: the same
within 0.3):
| live rows | 16-row P2 | 8-row P2 | tokens/s if a pass were 78 launches of this program alone |
|---|---|---|---|
| 16 | 202.6 | (two launches: 248.0) | 1,012 (two 8-row launches: 827) |
| 9 (0x01FF) | 165.4 | - | 698 |
| 8 on one sub-pass | 140.0 | 124.0 | 732 / 827 |
| 4 | 123.9 | 116.4 | 414 / 441 |
| 1 | 116.8 | 114.8 | 110 / 112 |
- 16 rows in one P2 cost 202.6 us against 248.0 for two 8-row P2s: 45 us (18 %) less, 12.7 us a row against 15.5.
- The 16-row program with 8 rows or fewer live is 2 to 16 us slower than the 8-row program (the 16-row tiles of
  post and X5, the queue's pages for 16 rows): the host picking the 8-row programs for 8 live rows or fewer is worth
  16 us a layer at 8 rows.
- In the 16-row program: one live row 116.8 us; rows 2 to 8 of the first sub-pass 2.4 to 4.0 us each (123.9 at 4,
  140.0 at 8); the first row of the second sub-pass 25.4 us (165.4 at 9: its hand-overs, a second chain on one merge
  core, a second arrival on every landing); rows 10 to 16 5.3 us each (202.6 at 16).
Stages, from the stamps of one launch (us after the chip's kernels started; median over the chips; at 16 rows the
merge cores' stamps are those of the LAST chain, the second sub-pass's):
| stage | 8-row P2, 8 live | 16-row P2, 16 live |
|---|---|---|
| local partial on the merge cores (queries, rows, attention) | 23.6 | 127.3 (second chain) |
| column partials merged in | 62.2 | 135.4 |
| row partials merged in | 91.5 | 160.0 |
| ctx written | 95.6 | 164.1 |
| post units released / post partial complete | 102.0 / 113.2 | 171.1 / 184.6 |
| partial handed to the reduce | 114.8 | 187.4 |
| F written on the root (its reduce core's clock) | 113.0 | 178.9 |
What the stamps say and do not say: a merge core runs the second sub-pass's chain after the first one's, so the
second chain's local partial is taken at 127 us although the attention left it earlier, and its column stage then
takes 8 us (the partners' payloads were already there) where the first one's takes about 39. Not stamped: when the
first chain ended, when the attention's queue finished, when each hand-over was served. Derived, not measured: with
a merge core per token row (16 instead of 8) the two sub-passes' chains would overlap and the second sub-pass would
be bounded by the sender's bytes rather than by the first chain.

### 19.11 The 8-row programs on the 16-row layout (mock only, 2026-11-20)
Required by the serving loop (it switches program set from pass to pass by live rows): `Layout(rows, cap)` lays the
offsets out for `cap` rows and the sizes for `rows`; `AttnLayer(rows=8, host=<the 16-row layer>)` is the host's
second program set: the host's arena at the 16-row offsets, its words, rope tiles, site and the groups' weight
streams; it owns its transport's words and its groups' go words. `tests/test_p2.py::test_mock_shared` (log
`mk8a_shared_mock2`): its P1 and P2 compile for 32 chips beside the 16-row P2.
| L1 per core | bytes |
|---|---|
| the 16-row layer's persistent tensors (with F's own buffer, 12,288 B) | 584,768 |
| with the 8-row program set beside it | 597,696 (+ 12,928) |
| worst core, 16-row P2 | 772,800 + 597,696 = 1,370,496 of 1,427,520 (57,024 free) |
| worst core, 8-row P2 / 8-row P1 on the shared layout | 1,327,488 / 861,504 |
**On the board (2026-11-20; ladder S1 to S4, each job alone, P2 solo after each, the collective test after the
multi-chip ones; all passed):** the two P2s in turn on one arena (8 rows | 16 rows with 9 live | 8 rows | 16 rows
with 16 live; `test_p2.py::test_shared`; the words never written after the layers exist, at rest after every
launch, hand-overs closed as asked x launches) on one chip, with host-written partners, on a column pair, a row
pair and 32 chips (`mk8a_shared_solo`, `_solo_x4`, `_pair_col`, `_pair_row`, `_galaxy`); the 8-row P1 at the 16-row
offsets on 1, 2 and 32 chips (`HY4_ATTN_SHARED=1 test_p1.py`, `mk8a_shared_p1_*`); and the whole 8-row step (P1 +
P2, layer 1) in turn with the 16-row P2 on 32 chips, running each time on the arena as the 16-row P2 left it
(`test_layer.py::test_shared_step`, `mk8a_shared_step3`):
| F of the 8-row step, layer 1 | relative rms difference |
|---|---|
| between three runs on a layer of its own (the yardstick: the merges take partials in arrival order) | 2.36e-3 (17,792 and 15,917 of 49,152 elements differ) |
| between the turns on the shared layout | 1.45e-3, 1.84e-3 |
| shared layout against own layer | 2.47e-3 |
| against the reference on the stored rows, shared layout / own layer | pcc 0.999422 / 0.999422, gain 0.9969 / 0.9969, rel rms 3.406e-2 / 3.405e-2 |
So the step on the shared layout is the step on its own layer within what two runs of the latter differ by. (Two
earlier runs of that test failed through the test: an assert of bit-equal F, and a 16-row host holding other
weights than the 8-row set was given, which the set then silently ran on; the latter is fixed and asserted:
`streams_from`.) Still open: the alternation without any host arena write needs P1 at 16 rows (rung (c)).

### 19.12 The two sub-passes' merge chains interleaved on one merge core (ESTIMATE ONLY, 2026-11-20; nothing built)
The question (lead): instead of 16 merge cores, can a merge core take the second sub-pass's local partial and column
partials as they arrive and interleave the two chains' merges, so that the second chain is not queued behind the
first chain's waits?
**The DEST budget is not what limits it.** The running partial of a chain does not live in DEST between merges:
every merge (`sdpa_tail`) takes the running partial from a circular buffer, the arriving one from another, and packs
the result into a third (4 blocks of 4 O tiles through a Float32 DEST, then the max / sum tile); DEST is empty
between two merges. A second chain therefore needs no second accumulator in DEST, only its own set of buffers: own
partial, the two alternating results, the column result (cb_send), the final ctx: 5 buffers of 16 or 17 tiles =
about 43 KB (51 KB with a sink peer of its own), on a core whose buffers are 69 KB today beside 598 KB of tensors
(1,427 KB of L1): no L1 question.
**What has to change is who decides the order.** A compute kernel can only wait; it cannot look at two buffers and
take whichever has a tile. So the data-movement kernel becomes the scheduler: it already sees every arrival bit of
both sub-passes; it delivers the next partial of WHICHEVER chain has one ready into the one input buffer and puts
one control word per delivery (chain, stage) into the control buffer that today carries the chain count; the merge
kernel reads a control word (its only wait besides the partial itself), runs that merge on that chain's running
partial and keeps two small states (where the chain's running partial is, how many merges it has had). One producer
and one consumer per buffer as now. `attn_merge16_dm.cpp` turns from a sequence into a polled state machine over
two chains (local partial, column partials, the column result to row staging p once its pages are there, row
partials, sink, ctx rows), about the size of the present file; the merge kernel changes by a few tens of lines. The
host check grows by the scheduler's fairness and by "every control word has its partial".
**What it would save, from the stamps of 19.10** (medians, 16 live rows; estimates, not measurements):
- today the second chain takes its local partial at 127 us, finishes its column stage 8 us later (7 merges with
  everything landed: 1.2 us a merge), its row stage at 160, ctx at 164; the first chain's ctx is at about 96 (the
  8-row timeline; not stamped at 16 rows). The second chain's 11 merges are about 13 us of work; 22 merges in the
  first chain's 70 us window do not make the merge core the bound.
- interleaved, the second sub-pass ends when ITS partials arrive, which is bounded by the attention's queue (16 rows
  38.9 us against 26.2 for 8: + 13 us) and by the sender serving sub-pass 1's column ops after sub-pass 0's (487 KB
  at the 33 KB/us measured for one sender: + 15 us; the row op + 4 us): its ctx about 15 to 20 us after the first
  chain's instead of 68. P2 with 16 live rows about 150 to 158 us instead of 202.6 (9.4 to 9.9 us a row).
- "the first row of the second sub-pass" (25.4 us today, 140.0 -> 165.4): with one row the second chain's partials
  are 8.7 KB per op behind sub-pass 0's payloads (about 2 us of sender time over the 7 column ops), so that row
  would cost about 5 us (3 to 8) instead of 25.4.
- against 16 merge cores: the same overlap, without 8 more cores and their landings; the sender's serial bytes
  bound both variants alike.
Not known and to be stamped before building: when the first chain ends at 16 rows, when the attention's queue hands
over each sub-pass's final partials, when each hand-over is served (three stamps in kernels that exist).

### 19.13 State of the 16-row work and what comes next (2026-11-20, 07:50 UTC)
In hy4-kernel/dev: rung (b) as one commit, 4aaa7b8739b (the sender's hand-over words, SM_LAYER_ROWS / SM_MASK, the
16-row kernels, `AttnLayer(rows=16)`, `AttnLayer(rows=8, host=)`, `p2_alone`, the tests). Board-proven: 19.9, 19.10.
In the worktree only (/mnt/data/zni/hy4/kernel/wt-attn, branch hy4-kernel/attn-rows; to go into dev with the
shared-layout rung once its last job has passed):
- a second program set reads its host's weight streams ONLY when it is given the host's own weights object (dev's
  copy takes them whenever the host has groups: wrong weights if the two were given different ones; nothing in dev
  uses `host=`); a set's own rope tiles; the shared-layout tests (`test_shared`, `HY4_ATTN_SHARED=1` for test_p1 /
  test_layer, `test_layer.py::test_shared_step`).
- The shared-layout ladder: S1 to S4d passed (the two P2s in turn on 1, 2 and 32 chips; the 8-row P1 at the 16-row
  offsets on 1, 2 and 32 chips; logs `mk8a_shared_*`). S4e (`test_shared_step`: the 8-row step in turn with the
  16-row P2, against the step on a layer of its own) failed twice through the test (an assert of bit-equal F, which
  merges in arrival order do not give; then the weights fault above); its third run is `mk8a_shared_step3`.
In the development worktree only (/mnt/data/zni/hy4/kernel/wt-attn2, branch hy4-kernel/attn-rows-dev): stamps of the
16-row data-movement kernels (per chain on the merge cores; the coordinator's hand-overs per sub-pass) and their
report in `test_latency16`, mock-built; for the measured version of 19.12.
Found while placing those stamps, and part of 19.12's answer: the COORDINATOR is sequential too. It hands sub-pass
1's column ops over only after sub-pass 0's row op, which waits for every merge core's column stage of sub-pass 0.
Interleaving the merge chains pays only if the coordinator also becomes a polled loop (column ops of either
sub-pass as their final partials are counted, the row op of a sub-pass when its merge cores have counted).
Known and not fixed: `AttnLayer.release()` leaves 384 B of L1 per layer (which tensor is not found yet); harmless
at 8 rows, it fragments the address space enough that a 16-row pair built AFTER a released layer does not fit
(the shared step test therefore builds the pair first).
Order from here (lead, 2026-11-20): the index-key side of the append (single row first), then the index query on
the chips (the full layer's index units in P1), both at 8 rows, each with its plan section and notes; then rung (c)
(P1 at 16 rows, with the index units); then blocks; then the interleaved chains (after the stamps are measured).
For the two index tasks, read so far: fused/projections' pre group already holds a full layer's units (the raw
key's 4 pool columns and the head weights on chips 18..22; the chip's own index query as tiles 19..22 of its
output), so P1 lacks routing, not arithmetic: the key columns to the append core (the Xa pool op on 5 more chips),
the append core's key work (LayerNorm, rotation with tables from tt/frames.py, the BFP8 patch of one row in its
32-row block: section 17), a gather of every chip's index-query tiles to every chip, and the scan taking its
query (32 heads x 128 per user, the head weight's magnitude folded in, the signs and scalars in its per-user page)
from a landing instead of `Scan.set_query`. The rope rows of keys and queries go through tt/frames.py
(HY4_ROPE_PAIRING); corrected goldens are in /mnt/data/zni/hy4/golden_interleaved.

### 19.14 A fixed merge order in X4: what it costs (ESTIMATE from existing stamps, 2026-11-20; nothing built)
The question (lead; fused/model/PLAN.md 42): the traced step is not the same from replay to replay at contexts above
the top-k, and the order of arrival enters in one place: a merge core takes the partners' partials as their arrival
bits appear (`attn_merge_dm.cpp pull_stage`: the lowest bit SEEN) and every merge packs to BF16.
**The change:** `pull_stage` takes the lowest bit still MISSING and waits for it (two lines behind a define; the
bounded wait, the top-up to `count` and the status are as they are). The chain of a row is then: own partial, the
7 column partners in mesh-row order, the 3 row partners in column order, the sink: one sequence on every replay.
**What it costs.** A merge is 1.2 us (19.12: 7 merges in 8 us with everything landed). In arrival order a stage
ends one merge after its last arrival; in index order it ends (partners behind the last arrival in the order + 1)
merges after it: at most 6 merges later in the column stage (7.2 us, when the first partner in the order lands
last), at most 2 in the row stage (2.4 us), nothing when the last to land is the last in the order. A chip's 7
column payloads leave their senders in the same op slot (every partner serves its destination rows in ascending
order, so the payloads FOR one chip are each partner's op of about the same index), which is why their order is a
matter of hops and jitter, and why waiting for a given one costs merges, not transit.
| | 8 rows (stamps of section 12) | 16 rows (19.10) |
|---|---|---|
| column partials merged, median / slowest chip today | 64.9 / 83.8 us | first chain as at 8 rows; second chain 135.4 (median) |
| + fixed order, a chip with the last arrival placed at random | + 3.6 us (0 to 7.2) | the first chain the same; the second chain's partials have all landed when it starts and are already taken in index order: + 0 of its own |
| row partials merged | + 1.2 us (0 to 2.4) on top | the same per chain |
| P2 (ends with the slowest of 256 merge cores; the worst case of the two bounds is likely somewhere) | 124.0 -> about 130 to 134 us (E) | 202.6 -> about 209 to 212 us (E) |
So about 5 % of P2 at 8 rows and 3 to 5 % at 16, per layer (6 to 10 us x 78 = 0.5 to 0.75 ms a pass at 8 rows), for a
step that gives the same answer twice. Not known from the stamps: how often the last arrival really is early in
the order (the bound assumes nothing), so the first latency run of the define is the measurement.
**Built and measured (2026-11-20, 12:25 to 12:45 UTC; `AttnLayer(fixed_order=True)`, HY4A_FIXED_ORDER, off by
default; `HY4_ATTN_FIXED_ORDER=1` in the P2 tests).** `pull_stage` of `attn_merge_dm.cpp` and `attn_merge16_dm.cpp`
runs the stage loop of `kernels/attn_order.hpp` with the lowest partner still missing (default text of both
kernels identical with the define off). Host (`tests/test_order_host.py`, the header's own loop): every order of
arrival of a stage's partners x 3 gap patterns x every subset that never lands x both orders of taking, 3,870,720
stages per 7-partner mask: deliveries + blank partials == count in every one, the fixed sequence ascending and
independent of the arrival order. Board, each job alone at its first run, no timeout, health checks after each
(`mk8a_order_*`): 8 rows solo, solo_x4, pair_col, 32 chips; 16 rows solo_x4 (all rows, mask 0xA5C3), 32 chips (all
rows): the rungs' own checks pass as in arrival order (ctx against the float64 merge of the device partials pcc >=
0.999945, F bit-equal to the two-stage sum).
**The same traced step, replayed** (`tests/test_layer.py test_replays`: P1 + P2 as ONE trace on 32 chips, 8 rows,
2,048 picks a row spread over the chips, 50 blocking replays, F read after each; logs `mk8a_order_replays_arrival`,
`mk8a_order_replays_fixed`):
| | distinct F in 50 replays | replays that differ from the first | rows | worst row pcc / largest relative rms difference of F against the first replay |
|---|---|---|---|---|
| arrival order (the default) | 50 | 49 | all 8 | 0.999963 / 8.1e-3 |
| fixed order | 1 | 0 | none | bit-equal |
So the order of arrival in X4 is the ONLY thing that makes two replays of the attention half differ, and with the
define a replay is bit for bit the one before. (In arrival order no two of 50 replays agree.)
**What it costs** (same day, same tree, with and without the define):
| traced, us | arrival order | fixed order | |
|---|---|---|---|
| P1 + P2 as one trace, 8 rows, 8 steps per trace (`mk8a_order_lat8_arrival`, `_fixed`) | 275.1 | 281.0 | + 5.9 (2.1 %) |
| P2 alone as a trace, 8-row program, 8 / 4 / 1 live rows (`mk8a_order_lat16_arrival`, `_fixed`) | 123.9 / 116.2 / 114.8 | 135.1 / 127.6 / 126.3 | + 11.2 / 11.4 / 11.5 |
| P2 alone, 16-row program, 16 / 9 / 8 / 4 / 1 live rows | 202.5 / 165.2 / 139.8 / 123.9 / 116.9 | 215.0 / 176.5 / 151.4 / 134.8 / 128.0 | + 12.5 / 11.3 / 11.6 / 10.9 / 11.1 |
Stamps of one launch (us after the chip's kernels started, median chip / slowest chip): 8 rows in the P1 + P2
trace: column partials merged 66.5 / 82.4 -> 71.5 / 96.3, row partials merged 77.6 / 90.1 -> 87.0 / 111.8; 16 rows,
16 live, P2 alone: column 136.3 / 151.1 -> 145.4 / 157.2, row 161.0 / 164.6 -> 169.9 / 174.1, F written 181.8 ->
196.0. Against the estimate above: the layer's traced step pays what was estimated (+ 5.9 against "about + 5"); P2
replayed ALONE pays about twice that, + 11 to + 12.5 us whatever the live rows, a little over the bound of 9.6 us
derived from 1.2 us a merge: a delivery in a waiting chain is the pull (a NoC read of 8.7 KB and its barrier) and
the merge, nearer 1.5 to 1.8 us, and the bound took the merge alone. OPEN: why the layer's trace hides half of it
(P2 starts under X3 there; the arrival pattern is another). To look at with the next stamps taken in the layer's
trace (rung (c) takes them): whether P2's tail was already waiting for something else there (the post hub, the
reduce), so that a later ctx costs less than its own delay. For a 78-layer step: + 0.46 ms
a pass at 8 rows if every layer pays the layer trace's + 5.9 us.
**Decision (lead, 2026-11-20):** the fixed order is the configuration of record for the step (the model piece
passes `fixed_order=True`); `AttnLayer`'s own default stays arrival order, so nothing of this piece changes text or
figures by default.

**The interleaved chains (19.12, 19.13).** Yes: the scheduler form can keep a fixed order WITHIN a chain and
interleave only BETWEEN chains, and that is deterministic per chain: each chain has its own running partial and
buffers and DEST is empty between two merges, so a chain's result depends only on the sequence of its own merges;
the data-movement kernel offers per chain its next partner in index order and delivers whichever chain's next one
has landed; the control word (chain, stage) is what the merge kernel needs either way. It costs each chain the same
bounds as above and makes the host check simpler (per chain one sequence, for every arrival order, instead of
every interleaving of arrivals within a chain). The same holds for the coordinator's polled loop: which sub-pass's
op is handed over first changes when a payload leaves, not what is merged with what. Order of work if determinism
is wanted for the accuracy runs: the define at 8 rows first (one latency run, the replay test of fused/model 42
again), then the interleave built on it.

### 19.15 Rung (c): P1 at 16 rows (2026-11-20, from 13:40 UTC; branch hy4-kernel/attn-p1r16 in wt-attn)
**P1 has no sub-passes.** Its units are the 16-row units (one pass of the weights' stream for [16, 32] row tiles),
so every remote-written landing of P1 is written ONCE a pass and sized by the row tile: X1's x buffer, Xa's q_a
tiles, lane pages, pool tiles and index tiles, X3's query landing (which P2 at 16 rows already reads as [16, 32]
tiles: 19.8). "A landing slot per sub-pass where a remote chip writes" is P2's rule (X4); in P1 nothing is written
twice.
**What was a parameter and what was not** (read from the sources before any change):
| part | already follows the row tile | did not (now does, behind `rows=16`; default text and values unchanged) |
|---|---|---|
| root site | nothing: a rows page is 4 faces of [8 rows x 32 columns] and the SFPU sweeps address 8 token rows | see below: two sites side by side |
| X1 | `Transport(payload=lay.payload)`, `Layout.staging / pre_x` | - |
| pre / query groups | `ProjProgram(rows=16)` (19.7), the hubs' wrappers through ROWS / `hy4proj::ROW_TILE_BYTES` (statistic tile at 4 row tiles of Xa's staging, the query hub's 16 x 8 lane sums from face 0 of the Float32 sum, the RoPE tiles) | `_p1_chip`'s Xa and X3 ops (ROW_TILE, QUERY_OUT, the statistic's offset 2,048), `set_rope`, `read_p1`, `xa_prefill` |
| latent append | the compute kernel (standard 32-row tiles, no row count), the positions tensor (16 words), `kv_frames` | the feeder's small tile (TINY = 512) and the writer's USERS = 8 and TINY: `HY4A_APPEND_ROWS`; the landing offsets (16,384 is inside the second final partial an attention core holds at 16 rows: `Layout.ap_raw / ap_lat`), the row pages, the frame tables' rows, the cos / sin rows |
| key append | `attn_key_rows.hpp` (templates over the row count; a packed row at tile row u <= 15 is in faces 0, 1), the compute kernel (standard tiles) | `attn_key_dm.cpp` TINY = 512, `attn_key_write.cpp` USERS = 8 and its keep offsets, `KY_BLOCKS` pages, the key frame tables' rows, `key_prefill / read_key`: NOT yet changed (a full layer at 16 rows is asserted off) |
| index query | `Layout.idx_*`, `attn_idx_rows.hpp`, `attn_idx_dm.cpp`'s `rows` | `_p1_chip`'s two ops (now the row tile's size); `_idx_chip`: 4 cores x 2 processors x ONE row, and its destination: a `Scan` is 8 users (item 5: the selection chain at 16 rows): NOT yet changed |
**The root's site at 16 rows: two sites side by side, not two blocks through one site.** Token rows 0..7 stay on
the site as it is ((5..6, 0..7), its tensors, shared with the 8-row program set and with fused/model); rows 8..15
get a second `IhcSite` on 16 cores that are free in P1, (0..3, 4..7), running the SAME kernel text at the same
time. Why not a second row block through the same kernels: (1) the site's compute kernel keeps its constants,
coefficients and running sums in DEST for the whole program and is paced by three program semaphores and two
multicasts: a second block is a change of that compute kernel and of every wait in it; side by side nothing in a
compute kernel changes; (2) time: side by side costs one site's time (E), in turn 39.6 -> about 49 us (19.1); (3)
the L1 is the same either way.
- **L1: no address space.** The second site's rows are ranges of the root's ARENA on its 16 cores (`ihc_site.op.View`:
  a site tensor as a range of another L1 tensor; `IhcSite(coef=, stat=)`): streams 49,152 B, y 12,288, x 6,144,
  coefficient page 4,096, statistic page 4,096 per core, arena [32,768, 108,544) on (0..3, 4..7). Those cores are
  sparse_mla's in P2 (readers (0, 4..7): no arena use; attention cores (1..3, 4..7): the two final partials,
  [0, 17,408)) and nothing's in the 8-row set's P1. As tensors of its own the second site would take 76 KB on
  every core; 57 KB are free (19.11).
- **Decision (lead, 2026-11-20): they stay arena ranges, and the arena stays scratch.** Two of those ranges
  outlive a program: the second block's streams (read and updated by every site program of the step) and its
  coefficient page (a pre-mix's, read by the post-mix after the sublayer). Both are state WITHIN a step and never
  across steps: the step's first program (the embedding) writes the streams of both sites, the coefficients are
  computed in the step before they are read, and a pass of other programs (a prefill) falls between steps, never
  inside one. So nothing of them is restored. **For the model piece's `hw.scratch(...)`, in its words:** "the
  attention's arena is scratch: every range of it is written by a step before the step reads it. At 16 rows this
  includes, on the ROOT chip, the second site's rows on cores (0..3, 4..7) (`AttnLayer.site2`; arena offsets
  `Layout.s2_x` .. `s2_end` = [32,768, 108,544): streams 49,152 B, y 12,288, x 6,144, coefficient page 4,096,
  statistic page 4,096 per core). The rule that makes it true: the step's FIRST program writes the streams of BOTH
  sites (rows 8..15 into `s2_x` on those cores) before any program of the step reads them; y, x and the statistic
  are written by every pre-mix before its norm reads them; the coefficient page by the pre-mix before the post-mix
  of the same sublayer. No range of the second site must be zero at rest (no addition to `zero_ranges`). The MLP
  half keeps its arena ranges off those cores' [32,768, 108,544)." The check: `tests/test_step16.py test_scribble`
  (a step; random bytes over all five ranges on all 16 cores; the streams written again; the step again: F bit for
  bit, fixed order). In this piece's tests `set_streams` stands for the embedding: it writes rows 8..15 through
  `write_arena` (a whole-arena host write: before a step, never between P1 and P2).
- **The hand-over (`HY4_IHC_ROW_BLOCK`, the site's data-movement side only; `NormOut(block=, blocks=,
  gather_core=)`; default text of ihc_site.cpp identical with the define off, checked).** X1's staging holds
  [16, 32] tiles: a tile is two faces of [16, 16], a face the two blocks' [8, 16] halves in turn. A site core's
  shard is 12 [8, 32] tiles of two halves: each half goes to its place by a NoC write of its own (24 writes of 256
  B a core in place of one of 6,144 B; `tests/test_row_blocks_host.py` replays the writes on bytes: the staging is
  x [16, 6144] as `to_row_tiles` lays it out, every byte written once). Every core of both sites counts itself in
  the gather word of site core 0 of block 0, which alone waits (bounded as before, status 0xC5) for 32 counts and
  makes the broadcast's op ready.
- The norm's weight comes from the site table for both sites at 16 rows (`site_table(gammas=)`, the form
  fused/model runs): no L1 tensor per norm.
- **Not built:** the post-mix at 16 rows (`p1(post=True)` asserts). F of a 16-row P2 lies as [16, 32] tiles on the
  FIRST site's cores (19.8); each site needs its 8 rows as rows pages: the same 24 halves a core, read by the
  site's reader before it presents cb_f (data movement only, the same switch). It belongs with the 16-row MLP
  half (whose F it is in a chain) and has no consumer before that.
**The site stage at 16 rows costs 12 us more than one site, and what would remove it (measured; the remedy is
PLAN ONLY).** One chip, stamps of site core 0 (its writer's start -> the broadcast's op made ready), 4 launches
each, `tests/test_p1.py test_site_time16`, log `mk8a_site16_time`: 8 rows 38.2 / 38.6 / 38.2 / 39.5 us; 16 rows
50.6 / 50.2 / 50.7 / 50.3 us (x in the root's own pre hub 1.6 us and 3.0 us after that: the own copy of twice the
bytes). Two sites in parallel should cost one site's time. The two stamps do not separate the causes; the reading
that fits the numbers: every site core fetches its 48 fn^T pages (196,608 B, fp32) and its 3 pages of the norm's
weight from the DRAM site table, and both sites fetch the SAME pages: 6.6 MB instead of 3.3 MB through the same 8
banks at the same time (E: 3.3 MB at the 200 to 350 GB/s a chip's DRAM gives = 9 to 16 us; the site's own
measurements put its work with L1-resident data at about 15 us of the 38). The 32 unicast counts into one gather
word and the 768 writes of 256 B into the sender core are the other two candidates (E: under 3 us together: 196 KB
into one core at the 33 KB/us one core takes is 6 us for either form).
**The fetch, stamped** (`tests/test_p1.py test_site_fetch`: the site's reader and writer built with
`HY4_IHC_FETCH_STAMPS`, data-movement side only, default text identical; one chip, log `mk8a_site_fetch`), us after
a core's reader started, min / median / max over a site's 16 cores:
| | 8 rows | 16 rows, site 0 | 16 rows, site 1 |
|---|---|---|---|
| the constants page landed | 1.3 / 3.9 / 6.5 | 1.0 / 4.1 / 9.5 | 4.6 / 9.5 / 10.6 |
| the core's fn^T and gamma pages landed | 14.0 / 19.4 / 23.0 | 17.0 / 27.2 / 32.0 | 19.0 / 26.0 / 32.2 |
| the projection's partial seen by the writer | 22.6 / 28.0 / 31.6 | 25.5 / 35.8 / 40.5 | 27.6 / 34.6 / 40.8 |
| the mix's sum seen | 34.2 / 35.0 / 35.0 | 43.3 / 44.1 / 44.1 | 43.5 / 44.3 / 44.3 |
| x seen (the norm done) | 37.7 / 37.8 / 38.0 | 46.8 / 46.9 / 47.1 | 47.0 / 47.0 / 47.2 |
| the shard written to the sender | 38.0 / 38.5 / 39.1 | 47.6 / 48.9 / 49.9 | 48.5 / 49.0 / 49.7 |
| the broadcast's op ready (site core 0's writer) | 39.5 | 50.3 | |
So: (a) the fetch BOUNDS the site already at 8 rows: on every core the projection's partial follows the core's own
pages by 8.6 us (the compute waits for them), and the stage is the last core's pages (23.0) + 8.6 + 7.9 (exchange
and coefficients, mix, norm, hand-over); (b) at 16 rows the last pages land 9.0 us later on both sites (the same
pages fetched twice at once) and everything behind keeps its distance; the 24 writes of 256 B a core cost 1.6 us
more than the one write (x seen -> shard written 2.9 against 1.3). 9 of the 12 us are the doubled fetch.
What would remove it, with its cost (nothing built; no build before the step's figures, lead):
1. **The second site reads the first site's L1 copy.** Core k of both sites needs the same pages (the same columns).
   Under the row-block switch the second site's READER (data movement; no compute kernel changes) does not go to
   DRAM: it waits for one count from core k of the first site (that core's reader adds it, by one atomic, after
   its own read barrier) and reads the 208,896 B from that core's `cb_w` / `cb_gamma` (the same CB layout on both
   sites, so the same L1 address; one NoC read each, core to core, 16 disjoint pairs). The first site's fetch then
   runs alone, as at 8 rows; the second site's projection starts one core-to-core read later (E: 3 to 6 us; to be
   stamped), so the stage would be 42 to 45 us instead of 50. Cost: about 25 lines in the reader behind the same
   define, two more runtime arguments (the partner core, the count's word), one more wait in the graph
   (`site 2 core k reader <- site 1 core k reader`, no cycle: the first site waits for nothing of the second
   before its hand-over count); the reader's waits are the site's own unbounded semaphore waits, so the count is a
   program semaphore of the second site (a 4th; 4 us of launch by RULES' figure: to be measured, it may eat the
   gain) or a persistent word. A page read while its owner's compute is using it is only read.
2. **One site, two blocks through one fetch** (the form 19.15 set aside): the pages are fetched once and each
   streams page of both blocks meets them in DEST. It changes the site's compute kernel in every stage, and its
   time is one fetch plus two blocks' work: 49 us by 19.1's estimate, what the two sites cost now. No gain.
3. **fn^T as BF16 pages in the table** (the checkpoint's dtype; widened exactly on the way into DEST, as F is
   today): half the bytes for BOTH sites, and for the one site of every 8-row program too (attention P1 and the
   MLP half's P1: 156 site programs a step). A change of the site's compute kernel (how `cb_w` is unpacked: through
   SrcA instead of straight to DEST; the block unpack of 4 pages in one run is lost for it) and of the table's
   layout; E: 6 to 8 us a site program if the fetch is the bound as read above, less whatever the slower unpack
   costs: unknown until measured on the site's own one-chip latency test (`test_latency_site_dram` has the L1 and
   DRAM forms side by side). Named here because it is larger than the 16-row question; it is the site piece's
   design, not this rung's.

   After the stamps: remedy 3 gives the 16-row step what remedy 1 would at best (the two sites then fetch together
   what one site fetches today) and takes about 10 us off every 8-row site program if the SrcA copies cost less
   than the fetch they save; remedy 1 is looked at again after it. The note for remedy 3 is with the lead.

**Wait graph, what P1 at 16 rows adds to section 8:** `root.sender(X1) <- site core 0 of block 0 (its writer's
bounded wait for 32 counts) <- every site core's writer of BOTH sites <- that core's compute (cb_xn) <- its own
site's exchange` (each site's own graph, unchanged, on its own semaphores: the two sites wait for nothing of each
other). Everything else is section 8 with larger payloads.
**Latent append at 16 rows:** as the table says (`HY4A_APPEND_ROWS=16` on the feeder and the writer; the compute
kernel's text and arguments are the 8-row ones). The writer assembles a row with 164 word copies (2.1 us a row by
the measured 13 ns a word): 16 rows on ONE owner chip (a block of one conversation) are 34 us behind the compute,
on a core that ends 9 to 16 us before P1 at 8 rows: to be stamped when blocks are built (item 3).

**Rung (c) on the board (2026-11-20, 14:05 to 14:50 UTC; from wt-attn, every job alone, 15 s operation timeout, each
at its first run with no timeout; the 8-row P2 solo from the main tree after every job, sparse_mla's all_64 after
the first, the 32-chip collective test after every multi-chip job: all passed).** Two steps a job.
| rung | log | result |
|---|---|---|
| P1 at 16 rows, one chip (the absent chips' Xa host-written) | `mk8a_p1r16_solo` | both sites' y against the reference pre-mix 9e-8 / 2e-7, 1 / RMS 6e-7, x = the BF16 rounding of the reference norm; q_a and query against exact arithmetic on the stored weights pcc 0.999994 (rel rms 3.3e-3), gate 0.99962, lane sums 1e-7; Xa and X3 landings bit-equal |
| parse-only, 32 chips | `mk8a_p1r16_parse_galaxy` | 32 of 32 sender pages equal the host's tables |
| P1 row pair, column pair, 32 chips | `mk8a_p1r16_pair_row`, `_pair_col`, `_galaxy` | the same figures on 32 chips (q_a 0.999994, gate 0.99958, query 0.999994); x bit-equal in 32 of 32 pre hubs; every chip's Xa tiles and every head group's X3 landing bit-equal on every chip |
| the append at 16 rows, one chip, 32 chips | `mk8a_app16_solo`, `_galaxy` | 4 of 4 / 13 of 13 owned rows bit-equal to the prefill stack's pack of the same BF16 rows (three rows on chip 0 in three slots, one in a second frame, an unmapped frame and two idle rows not written); 0 bytes changed elsewhere in the 32 stores; k_pass gain 0.9996, k_rope 1.0001; the same rows on 32 of 32 append cores |
| the STEP (P1 + P2), one chip, column pair, row pair | `mk8a_step16_solo_all`, `_pair_col_all`, `_pair_row_all` | with P1's own queries and gates: partials O pcc min 0.99987, ctx 0.999990, post 0.999993, F = the two-stage sum (0 of 98,304), hand-overs closed as asked |
| the step on 32 chips, masks all / 0x01FF / 0xA5C3 / 0x0100 | `mk8a_step16_galaxy_all`, `_nine`, `_sparse`, `_one` | partials O pcc min 0.99947 to 0.99961 against the torch partial of the same rows; ctx against the float64 merge of the device partials pcc min 0.999930 (gain 0.9961 to 0.9971 over 32 to 448 chip-row results); post 0.999992; F = the two-stage sum; every sender closed 1 hand-over of its 8 X5 ops and 2 of its 7 column ops and its row op; every word at rest; the second step with nothing written by the host |
| the second site's ranges scribbled between two steps (fixed order) | `mk8a_step16_scribble_solo`, `_galaxy` | random bytes over all 75,776 B on each of its 16 cores (read back from the device), the streams written again: 0 of 98,304 elements of F differ, on one chip and on 32 |
On a part of the mesh a second step needs the arena image written again: P2 leaves an attention core's partial
where the query hub holds the ABSENT chips' host-written q_a tiles (section 4's constraint; on the one-chip rung
the landed queries' max / sum error went from 0.8 to 60 in the second step before the test did so).
**The alternation** (`tests/test_step16.py test_alternation`; `AttnLayer(rows=16)` and its 8-row program set
`AttnLayer(rows=8, host=)`, both `fixed_order=True`; logs `mk8a_alt_solo`, `mk8a_alt_galaxy2`): on 32 chips the host
writes its inputs once; then 16, 16, 8, 16, 8, 16, 8 with nothing but launches between them: every 16-row F equals
the first (0 of 98,304 elements differ in the 3 later runs), every 8-row F equals the first (0 of 49,152 in 2);
[8-row step, 16-row step] as ONE trace, 20 replays: 0 replays whose 8-row or whose 16-row F differs from the
untraced one; words at rest after everything, hand-overs closed as asked (2 per launch on the twice-handed ops, 24
launches); then, with both released, the 8-row step on a layer of its own: 0 of 49,152 elements of F differ from
the shared layout's. On one chip the same sequence with the arena image rewritten before every step (the two
sets' host-written Xa of the absent chips share the query hub's buffer): all equal. (A trace capture launches
nothing: the first 32-chip run failed in the test's own count of launches.)
**Latency** (`test_step16.py test_latency`, `test_p1.py test_latency16`; 32 chips, traced, 8 steps per trace,
"recommended", 2,048 picks a live row spread over the chips, 36 to 89 rows per chip and row; logs
`mk8a_step16_latency`, `_fixed`, `_stamps`, `_stamps_fixed`, `mk8a_p1_latency16`), us per step:
| live rows | 16-row step, arrival / fixed order | the 8-row program set on the same layout, arrival / fixed | tokens/s if a pass were 78 of this half (arrival) |
|---|---|---|---|
| 16 | 388.8 / 395.3 (24.3 us a row) | two 8-row steps: 549.6 / 561.6 | 528 against 373 |
| 9 | 355.1 / 361.6 | an 8-row step and one with 1 live: 533.6 / 546.1 | 325 |
| 8 | 328.3 / 334.3 | 274.8 / 280.8 (34.4 us a row) | 312 against 373 |
| 4 | 297.4 / 301.6 | 263.8 / 269.6 | 172 against 194 |
| 1 | 285.9 / 289.2 | 258.8 / 265.3 | 45 against 50 |
- From 9 live rows the 16-row step saves 160 to 180 us (29 %) against two 8-row steps; with 8 or fewer the 8-row
  set is 27 to 54 us faster: the host picks the set by the pass's live rows (19.8), now for the whole step.
- The 16-row step costs 116.4 us more than the 8-row step for 8 more rows: 14.5 us an additional row; inside the
  16-row program a live row costs 2.4 to 4.2 us in the first sub-pass (285.9 -> 297.4 -> 328.3), the first row of
  the second sub-pass 26.8 us (item 4's figure, 25.4 in P2 alone), rows 10 to 16 4.8 us each.
- The fixed order costs + 6.5 us at 16 live rows and + 6.0 at 8 rows in the step's trace (19.14 measured + 5.9).
  19.14's open question (P2 alone paid twice that): from the stamps of this trace the tail is NOT waiting for
  something else; the last chip's ctx is itself only that much later (8 rows: column partials merged, slowest chip
  86.9 -> 89.8, row partials 98.5 -> 102.8, ctx written 102.6 -> 107.9, partial handed to the reduce 122.4 -> 127.9;
  16 rows: ctx written 166.0 -> 175.9). The waits for the partner next in the order are shorter in the step than
  in P2 replayed alone, where every chip's attention starts at once on queries that are already there.
- P1 alone, traced: 8 rows 120.4 us, 16 rows 150.2 us. Where the 29.8 us are (stamps): the site 38.4 -> 50.1 us
  (+ 11.7: the fetch, above); the broadcast of twice the bytes, op ready -> x in the root's pre hub 7.9 -> 15.4;
  per chip after x arrived: q_a units done 19.9 -> 24.0, Xa complete 34.0 -> 38.4, query units released 43.5 ->
  50.6 (the query hub copies the two RoPE tiles word by word: 512 words, 6.9 us at 16 rows against 3.4: a NoC read
  would take it off both), query units done 61.2 -> 70.8, last X3 landing 79.1 -> 98.5 (X3's transit 17 -> 27 us).
**Not built at 16 rows:** the post-mix (above); the key append and the index query (a full layer at 16 rows:
19.17); the remedies of the site's fetch.

### 19.16 Blocks: 1 + k rows of one conversation in a pass (2026-11-20; first form, 8 token rows; `tests/test_block.py`)
19.2's reading, checked against the code as it is now: **nothing has to be built for the first form.** A block is a
choice of per-row inputs on the full-indexer half as built (21.4), with both readers on frame tables:
| what a block needs | where it is | state |
|---|---|---|
| k + 1 token rows on one conversation's rows and keys | the row's FRAME TABLE: `AttnLayer(reader_frames=True)` + `sm.set_frames`, `set_frames` (latent append), `set_key_frames` (key append), `Scan(frames=...)` + `set_frames`: the block's rows carry the same table (the slot arithmetic, row u <-> slot u, cannot say it) | exists; the four tables are the caller's |
| the scan's k + 1 chains over the same keys | a scan "user" is a token row: its own query tiles and step page (P1's idx kernel writes them per token row), its own chain of 8 banks; k + 1 rows with one table read the same key blocks independently | exists (the first form: independent chains; one key stream feeding k + 1 scoring cores is the later form, 19.2) |
| the per-row visible length | `scan.set_contexts` (position + 1 per token row): the scan masks what a row may not see, the merge and the cut are per row | exists |
| the keys of k + 1 rows of one 32-row block by ONE read and write | `attn_key_write.cpp` groups the pass's rows by block (20.2; proven with 2 rows of a block) | exists |
| the latent rows of this pass visible to the block's later rows | every chip's append drains before its P1 ends; a row is read only by its owner chip's reader in P2 | exists (section 17) |
| rows beyond a row's own position invisible to it | the selection: the cut's table holds what the scan saw | exists |
So item 3 is a TEST, and what it must show is what no test showed yet: rows written by THIS pass's P1 are seen by
the block's rows that may see them (keys in the scan, latent rows in P2) and by no other; the rows of rejected
drafts are overwritten by the next pass and invisible meanwhile.
**The test** (`BlockCase`, on `test_full.py`'s `FullQueryCase`, whose slot arithmetic got a `slot_of` hook): token
rows 0..3 = one conversation (slot 0) at positions B .. B + 3, rows 4..7 four other conversations at AgentX
contexts. The block's conversation is short (B = 92 on one chip: everything on chip 0; B = 1,500 on 32 chips: rows
on chips 0..11, the block's positions on chip 11), so every position a row may see is in its table and what P2
reads is known exactly. Pass 2 is the pass after ONE accepted draft: positions B + 1 .. B + 4, i.e. the rows of the
rejected drafts B + 1 .. B + 3 are written again by other token rows with other contents, and the block crosses a
32-row block of the key store (two groups). Before pass 1 every key row the two passes write, and B + 5 (a draft
nobody accepts), holds a planted key that outscores every real row for each of the block's queries. Checks beyond
`FullQueryCase`'s: each block row's tables on all chips hold exactly the positions up to its own; the scan's score
of every block position up to the row's own is the exact score on the key store as it is AFTER the pass (a planted
or a stale key scores differently); the key core's groups are the block's rows by 32-row block; on the heads where
this pass's latent rows carry weight (the row's attention over the chip's rows moves by more than 20 % when they
replace what the store held), the device's partial is the one of the rows as they are after the pass; after pass
2, B + 5 still holds its planted key.
**Limits of the first form** (not built): the block's rows are scanned by k + 1 full chains (cost: each row a row,
as today; the shared key stream of 19.2 is the remedy when the scan's time matters); one position given to two
token rows is the caller's error (status 0xDE, 20.2); a block at 16 rows needs the full-indexer layer at 16 rows
(19.17).

### 19.17 The full-indexer layer at 16 rows: L1 (NOTES ONLY, 2026-11-20; the design section is not written; nothing built, nothing run)
What is known when the work was paused, for whoever writes the section (item 5; no build before the lead answers):
- The figures of record have moved since 19.8 / 19.11: with the norm's weight from the site table the 16-row layer
  holds 572,480 B of persistent tensors, 586,432 B with the 8-row program set beside it; the worst core (an
  attention core of the 16-row P2, 772,800 B of buffers) is at 1,359,232 of 1,427,520 B: 68,288 B free (19.15's
  mock, log `mk8a_step16_mock`). The selection chain's persistent tensors were 149,504 B at 8 rows (19.8, `test_full.py
  test_mock`): 81,216 B more than is free, before anything a full layer adds at 16 rows (two frame-table tensors of
  16 rows, 8 KiB each).
- Three reserves were named (19.8 two, the lead's brief the third); what this session adds to them: (1) one row
  staging with a wait inside the chip: - 49,152 B on every core (the arena is then the merge core's 425,984 B);
  (2) the site's rows into the arena: the mechanism exists now (`ihc_site.op.View`, 19.15) and carries the second
  site; the FIRST site's cores (5..6, 0..7) are P2's merge and reduce cores, whose arena copies are full at 16 rows
  on the merge cores (49,152 B free, 0 after reserve 1), so its rows fit only on other cores, and the site is
  shared with fused/model and the MLP half; (3) the selection chain in its 8-row form twice inside the 16-row step:
  no second set of the chain's tensors, at the price of the chain's time twice (109.6 us each at 8 rows, 21.4).
  A fourth, in the piece's own spirit: the chain's persistent L1 tensors (the merge site's landing is most of the
  149,504 B) as ranges of the arena on their cores, as every other buffer of the half is (fused/merges and
  fused/indexer_scan are this piece's owner's): to be sized from the mock.
- `tests/test_full16_mock.py` (WRITTEN, NEVER RUN, not even on the mock) puts what exists side by side on the mock
  and names every tensor of the selection chain with its bytes: the 16-row layer, a full-indexer layer's 8-row
  program set on its layout (`FullQueryCase(host=)`: also never built), the scan, the merge, the cut, and every
  program's largest buffer set against what is left. Run it first.
- What P1 of a full layer needs at 16 rows beside L1 (19.15's table): the key core's feeder and writer under a row
  count (as the latent append got), the idx kernel for 16 rows (two rows a processor on the 4 idx cores, or 8 idx
  cores (11, 2..9): free in P1) with its destination settled by the choice above (two 8-user scans' tensors for
  reserve 3).

## 20. The index-key side of the append, one row a user (PLAN ONLY, 2026-11-20; nothing built)
What serving at 8 rows needs on the 21 full-indexer layers: a decode step's own position must be in the layer's
key store before THAT step's scan runs (the key at position P is visible to the query at P), so the key is written
by P1, like the latent row (section 17), on the chip that owns the row.
**What a key is** (read from reference/indexer.py `keys`, tt/frames.py `index_to_device`, fused/projections
layout.py): `k = LayerNorm(wk x)` over 128 dims (weight, bias, eps 1e-5), RoPE on the 64 rope dims, stored as
`[rope, interleaved | pass]` in the Hadamard basis (`k_dev = k[perm] @ H`, H the orthonormal 128 x 128 Sylvester
matrix with BF16 entries), BFP8, 4 tiles of [32, 32] per 32-row block (1,088 B a tile: 64 exponent bytes, one per
face row of 16 values, then 1,024 mantissas; a token row is 2 face rows per tile, so it shares no exponent with
another row). `wk`, the norm's weight and bias are already in the device's column order in the streams
(`frames.indexer_weights`): the pool columns of chips 18..21 of a full layer ARE the raw key's 4 tiles, [8 rows, 32]
each, with the deferred input norm's scale applied by the unit (FIN_SCALE), and chip 22's column is the head
weights (section 21). Nothing in fused/projections changes.
**Steps, all on the append core (11, 0) of the owner chip, beside the latent row's** (the same kernels grown, or a
second compute pass in them: decided when the buffers are counted):
1. Xa pool on a full layer already runs on chips 0..22 (program.py: `has_pool` follows `layout.pool(full)`); its
   landing on the append core gets 5 more tiles (18..22). The append's feeder waits for A_POOL == 23 (18 on a shared
   layer) and copies tiles 18..21 into 4 standard tiles of the key's buffer.
2. LayerNorm over 128 per row: mean and mean of squares by the same L1-accumulate + `reduce<SUM, REDUCE_ROW>` the
   latent row's rms uses (one more reduce for the mean), `(x - mean) * rsqrt(var + eps) * weight + bias` in the
   SFPU; weight and bias (128 each) from a DRAM tile, as the kv norm's weight comes today.
3. RoPE on tiles 0, 1 (the 64 rope dims are first in the device order): the latent row's rotation, with the same
   cos / sin tiles (the index and the attention use the same positions and theta; the tables come from
   tt/frames.py `rope_tables`, i.e. through HY4_ROPE_PAIRING, like every table: no new place fixes the pairing).
4. `@ H`: one matmul [8 rows, 128] x [128, 128] with H as 16 resident BF16 tiles (a constant tensor, as the prefill
   indexer loads it); HiFi4, Float32 DEST (entries are +- 2^-3.5 rounded to BF16: the product must not lose the
   key's 8 BFP8 bits).
5. Pack to BFP8: the 8 rows as rows 0..7 of 4 [32, 32] BFP8 tiles (the packer's own exponent per face row is the
   store's format); the bytes of row u in tile t are exponent bytes `t x 1088 + {u, 16 + u}` (faces 0 and 1 hold
   rows 0..15) and mantissas `t x 1088 + 64 + {u x 16 .., 256 + u x 16 ..}`, 16 each: to be confirmed against a
   block the prefill stack wrote (a host test: pack a known row with ttnn, find it in the tile's bytes), before any
   kernel is written.
6. Patch, in the append's writer (NCRISC, NoC 1): for row u of user u at position P_u: `locate(table of the key
   store, slot_bytes(layer rank), P_u, 0)` gives the 32-row block (kv_store frames.py: row_stride 0 = "the block
   that holds the row"); read its 4,352 B, replace 4 x (2 exponents + 32 mantissas) at tile row P_u % 32 by the
   packed row's (which sits at tile row u: the two rows' face-row positions differ, the bytes are moved one face
   row at a time), write the block back; an unmapped frame is skipped, as for the latent row.
7. The scan must not start before the patch is acknowledged: the append core's write kernel ends after its write
   barrier, and a program ends on a chip when all its kernels have; the scan is the next program on that chip's
   queue. So the order is given by the queue on the OWNER chip and nothing else has to wait (the other chips do
   not read that row: a stripe row lives on one chip).
**One read per block.** With one row a user the 8 patches are in 8 different slots: 8 independent read-modify-writes
are safe. Two rows of one user in one 32-row block (blocks, rung after (c)) must share ONE read and ONE write: the
writer will already be written as "group the rows by block, read each block once, patch every row of the group,
write once", with the single-row case as groups of one, so the block work adds rows to a group and no new path.
**Cost (E, from section 17's measured append and the lab):** 5 more Xa landings on 5 chips; on the owner chips one
LayerNorm, one rotation, a 4 x 16-tile matmul at HiFi4 (about 1 us), a pack, and per row a 4.4 KB read and write
(the latent row's write is 656 B): a few us, on a core that today finishes 9 to 16 us before P1 would end. To be
measured as the latent append was (stamps on the append core; P1's traced time with and without).
**Ladder:** host: the BFP8 byte layout of a row (step 5) and the device arithmetic against `Hy4Indexer.keys` +
`index_to_device` on a checkpoint layer; mock; one chip with host-written pool tiles: the patched block against the
prefill stack's block of the same rows (bit-equal exponents and mantissas is the aim; the packer's rounding
against the prefill indexer's is the thing to find out, as it was for the FP8 cast); a parse-only run of the
changed sender table (5 more Xa ops' landings); 2 chips; 32 chips; then with a real scan after it (section 21).
**Needs from other pieces:** nothing new from fused/projections; from fused/kv_store its key geometry and frame
tables on the append core (the latent append has them for the row store; the key store is a second table);
`AttnLayer(full=True)` itself (today it asserts "not built"): the pre group with the full layer's units and 23
pool columns, the query group unchanged.

## 21. The index query on the chips (PLAN ONLY, 2026-11-20; nothing built)
Today (section 15) the scan's query is the host's (`Scan.set_query`): a traced step cannot do that, the layer's
input exists only mid-step.
**What the scan takes** (read from indexer_scan.py and its kernels): per user `qt` [128 dims, 32 heads] as 4 BF16
[32, 32] tiles in DRAM (the reader copies the user's 4 tiles into `cb_qt`; `matmul_block(cb_k, cb_qt, ...,
transpose = false)`), and a step page per user: word 4 the context length, word 5 the score centre, words 16..31
the 32 head-sum multipliers, from which the reader builds the resident selector tiles (`selectors = "l1"`, the
default). `device_query(q, w, fold)`: with `fold` (the default) |w| is multiplied into the query and the
multipliers are the signs; with `fold = False` the query is q and the multipliers are w.
**What P1 has:** on a full layer chip h's pre group leaves head h's query for the 8 rows, after RoPE and in the
Hadamard basis, as tiles 19..22 of its output ([8 rows, 32] row tiles, dims 32 t ..); chip 22's pool tile is the
head weights w [8 rows, 32 heads].
**The path:**
1. One more Xa op per chip, "Xa idx": the chip's 4 index-query tiles (2,048 B at 8 rows) to every chip, into a
   landing `[chip h][tile t][face][row]` of 32 x 2,048 = 65,536 B on one core per chip, counted in a word there
   (32 arrivals); the head weights: chip 22's pool tile to every chip (the Xa pool op of chip 22 gets the scan's
   landing core as a second destination, or a 6th op on that one chip: decided with the op count: P1 has 5 ops
   today, 6 on the root; + 1 on every chip, + 1 on chip 22).
2. The scan's reader builds the user's query from the landing instead of reading `qt`: user u's page is row u of
   every chip's tiles. As [32 heads, 32 dims] tiles (heads as rows) that is 32-byte pieces moved whole (chip h,
   tile t, face f, row u -> row h of tile t, face 2 (h / 16) + f): 256 one-packet reads a user, X3's transposition
   (10 to 20 us a page on one processor as measured there, less if the user's 8 scan cores share it: one assembles,
   seven copy 4 tiles). The FPU needs [dims, heads]: `matmul_block`'s transpose of in1 on unpack gives it from
   the [heads, dims] tiles, a one-word change in scan_compute.cpp behind a switch (to be proven on the scan's own
   one-chip test first: transposed query tiles against today's).
3. The multipliers: `fold = False` (the weights' magnitudes stay out of the query, which no single chip could
   fold: the query of head h is on chip h, w on chip 22): the reader takes row u of the head-weight tile (2 pieces)
   as the 32 multipliers instead of the step page's words 16..31. The scan's stated precision is for the folded
   form; the unfolded one is in its tests' parameters and has to be measured at the AgentX contexts before this is
   relied on (the selection must stay exact against the host's cut: section 15's check).
4. Context length and score centre stay in the step page: they are the host's per pass (positions) and do not
   depend on the layer's input.
**What per-layer state the scan then still has** (for the model piece's chain of full layers; so that it is solved
once): (a) the key reader's runtime argument "the layer's slot step" (or, through frame tables, the layer's rank):
per layer, like a `LayerSet`'s fields: a descriptor per full layer over the SAME tensors; (b) the step page:
context length per user (per pass, the same for all 21 layers), centre (0 unless a layer's previous cut is fed
back; if it is, it is per layer and user and the only per-layer WORDS left), no multipliers any more; (c) no query
tensor and no selector tensor (selectors are resident and rebuilt from the landing's weights every launch); (d)
the survivors' tensor: written by the scan and consumed by the merge of the same step: one for all layers. So one
`Scan` object with one step tensor serves the 21 layers if its reader's layer argument comes per descriptor.
**Is 8 rows first and 16 again wasted work?** No, with one condition. The new op, its landing and the reader's
assembly are written against the row tile's size (the landing is `[chip][tile][face][rows]`, a piece is still 32
B, a page has `rows` of them): at 16 rows the payload and the landing double and nothing else changes on P1's
side. The scan itself is the part that is not a parameter (its cores are 8 users x 8 banks); that is the separate
16-row design the lead has already split off (the 8-row selection chain twice inside a 16-row step, or 16 users
on the scan cores), whichever form it takes it reads the same landing. The condition: the landing core and the
arrival word must be chosen now so that both a "users 0..7" and a "users 8..15" scan can read them (the landing
keeps all rows of a tile; a scan launch takes its 8).
**Ladder:** the scan's own one-chip tests with a host-written landing in place of `qt` (transposed tiles; unfolded
multipliers) against today's results; the precision of the unfolded form at the AgentX contexts; P1 full-layer
mock and parse-only for the two new ops; one chip (P1 full then the scan, the host comparing the device's query
with `Hy4Indexer.queries` in the device frame); 2 chips; 32 chips: P1 | scan | merge | cut | P2 with no host query,
every chip's table against the host's cut as in section 15; then with section 20's key append in the same step:
the step's own position in the selection.

### 21.1 The unfolded query, measured first (2026-11-20; nothing of the routing is built)
The risk named above, settled with the scan as it is and host-written queries (`device_query(fold=False)`, by
`HY4_SCAN_FOLD=0`: the multipliers are the head weights themselves; a path the scan's own fidelity test ran before):
| run | folded | unfolded |
|---|---|---|
| one chip, the AgentX shape, 8 users, random keys, hifi4 (`test_agentx` chips 0 and 16; logs `mk8a_scan_fold_agentx`, `mk8a_scan_unfold_agentx`): score error against the reference | max 1.120e-2 (2.47e-3 of the largest sum of terms), pcc 0.9999952 | max 1.209e-2 (2.66e-3), pcc 0.9999954 |
| the same: selection against the reference's | real errors 0; near-ties 28 of 15,872 and 28 of 15,744 picks | real errors 0; near-ties 22 and 24 |
| the same: top-2048 against the top-k of the device's own scores; the cut's row lists | 0 rows differ; match | 0 rows differ; match |
| 32 chips, the full-indexer form P1, scan, merge, cut, P2 (`test_full.py` galaxy; `mk8a_full_galaxy`, `mk8a_full_galaxy_unfold`): tables against the host's cut of the chips' own survivors | 0 of 256 differ, 2,048 picks a user | 0 of 256 differ, 2,048 picks a user |
| the same: the worst survivor below the exact 2,048th score (a BF16 step of the scores is 0.12 to 0.13) | 1.80e-2, 6.98e-3 | 7.96e-3, 1.01e-2 |
| one user, checkpoint weights, 32,768 positions, hifi4 (an earlier run, `mk4_board_d2`) | max error 6.33e-3; near-ties 12, real 0 | 6.87e-3; near-ties 8, real 0 |
So the unfolded form selects as the folded one does: no real error in any run, differences from the reference's
selection only among near-ties, in both forms. The Xa op can be designed around it; no broadcast of the weights
with every query and no extra multiply on the scan cores is needed. Not yet measured: the transposed-in1 switch
(the scan's own one-chip test first), and the unfolded form on checkpoint weights at the AgentX contexts (the
corrected goldens in /mnt/data/zni/hy4/golden_interleaved include a 3,000-token case that exercises the indexer).

### 20.1 Host tests under the key append (2026-11-20; worktree, `tests/test_key_row_host.py`: 5 passed)
- A row of a BFP8 tile is its own (ttnn's own packer and unpacker on host tensors): with one row of a 32-row block
  replaced, the other 31 rows' stored values are unchanged; and the replaced row's stored values equal those of
  the same row packed at tile row 0, 3 or 7 among other keys (rows 0, 7, 15, 16, 31 as targets, rows of very
  different magnitudes around them). So a row packed at tile row u can be moved to tile row P % 32 of its block.
- The key's arithmetic in the device's order (raw key in the device's column order, LayerNorm with the permuted
  weight and bias, rotation of interleaved pairs with tt/frames.py's tables, the Hadamard basis) equals
  `Hy4Indexer.keys` + `frames.index_to_device` to 1e-5, under HY4_ROPE_PAIRING = half_split and = interleaved (run
  in a checkout that has the switch).
- NOT covered on the host: the BYTES of a row in a tile (ttnn gives no raw view of a BFP8 host tensor). The layout
  is read from tt_metal/impl/data_format/blockfloat_common.cpp (64 exponent bytes, one per face row, then the
  mantissas face by face) and is to be confirmed by the first one-chip rung: a raw dump of a block the prefill
  stack wrote, before anything is patched.

### 20.2 The key append as built (2026-11-20; branch hy4-kernel/attn-idx; mock and host only so far)
`AttnLayer(full=True, append="truncate")` + `set_keys(keys, rank, layers, tables=)`: P1 of a full-indexer layer with
the pre group's index units, the latent append as before and the index-key append. The default path is untouched:
no existing kernel file changed; the new arguments default to off; a layer without `full=` allocates what it did.
**A core of its own, (11, 1), not the append core's kernels grown.** Three reasons, from the buffers and the
stamps: (1) the append core is busy for 31 us after its tiles land and ends 9 to 16 us before P1 does (section 17):
the key's work behind it would sit on P1's end; on its own core it runs beside it; (2) the two compute kernels
together need 37 buffers on one core; (3) no text of the latent append changes. The Xa pool op is the same op with
another landing: chips 0..17 (the latent row's columns) land on the append core, chips 18..21 (the key's 4 tiles)
on the key core, each counted in word A_POOL of its landing core; chip 22's tile (the head weights) has no op yet
(section 21). The latent feeder's count is now "chips with a kv column" (18), not "chips with a pool tile" (23).
**Kernels** (`kernels/attn_key_dm.cpp`, `attn_key_compute.cpp`, `attn_key_write.cpp`, `attn_key_rows.hpp`):
- feeder (RISC 0, NoC 0): the reduce scaler 1 / 128; from DRAM the LayerNorm's weight | bias (12 BF16 tiles), the
  step's cos / sin (the latent append's tensor: the same positions and the same tables from tt/frames.py), the
  Hadamard matrix (16 BF16 tiles, `frames.hadamard`); a bounded wait for the 4 key tiles; lays them out as standard
  tiles twice (once for the mean's reduce, which pops them) and makes the two rope tiles' TWINS with the members of
  every pair exchanged (integer operations, no sign).
- compute (HiFi4, Float32 DEST): mean over 128 (the library reduce over a row of 4 tiles, scaler 1 / 128); x - mean
  (column broadcast); variance (squares of the 4 key tiles, the same reduce); 1 / sqrt(var + eps); times that, times
  weight, plus bias: 6 tiles, the twins with weight sign(j) w[j ^ 1] and bias sign(j) b[j ^ 1] (sign -1 on even
  columns), so that the normalised twin IS the rotation's second operand (-k[2 i + 1], k[2 i]): the rotation needs
  no permutation in the compute kernel, as for the latent row; rotation of tiles 0, 1 (the key's rope dims come
  first in the device order); the 4 tiles packed to BF16 (the matmul's input, and a copy for the tests); @ H with
  the standard `matmul_tiles` (16 calls), packed straight to BFP8 as the prefill indexer's `ttnn.matmul(...,
  dtype=bfloat8_b)` does. A Float32 DEST holds FOUR [32, 32] tiles, not eight (ckernel.h `get_dest_max_tiles`:
  SyncHalf with 32-bit accumulation): the 6 tiles go through in two batches of 3.
- writer (RISC 1, NoC 1): positions and frame tables as the latent writer; `kv_frames::locate(table, slot bytes of
  the layer's rank, stripe row, 0)` = the row's 32-row block (4 BFP8 tiles, 4,352 B, one DRAM bank of the owner
  chip). **Block by block from the start:** the token rows of the pass are grouped by block (`key_rows::group_rows`),
  ONE read per block (issued at the kernel's start, while the compute kernel works), every row of the group moved
  from the packed tiles (tile row u) to its tile row P % 32 of the block's copy (2 exponent bytes and 2 x 16
  mantissa bytes per tile: `key_rows::move_row`), ONE write per block, drained before the kernel ends.
**Two decode rows of one pass in one block: GROUPED.** They share the read and the write and both are in the block
that is written (the blocks case of 19.2 needs nothing more from this kernel). Two token rows at the SAME stripe
row of the same block (one position given to two token rows of a conversation: the caller's error): the pass
completes, the higher token row's key stays, and the key core's status word holds 0xDE << 24 | u | v << 8 for the
first such pair (`key_rows::same_row`, `program.ST_KEY_SAME_ROW`; the test asserts the word in that case and an
empty status otherwise). Host proof with the kernel's own header: `tests/test_key_rows_host.py` (1,200 passes: one row a
user; 1 + k rows of one conversation; the same row twice; anything): every touched block read once and written
once, the store after the pass equal to a model written separately, every byte outside the patched rows unchanged.
**A block is on ONE chip.** A 32-row block is 32 consecutive stripe rows of one chip's share of a slot, one ND
shard in one DRAM bank (fused/kv_store Kind INDEX); no block has parts on two chips. The test reads the touched
blocks on their owner chips and every chip's whole store.
**Where the bytes are checked** (`tests/test_key_append.py`; ttnn gives a host no raw view of a BFP8 tile, so the
raw bytes come from the writer itself): with `append_keep` the writer leaves in its core's arena every block as it
READ it and every block as DRAM holds it after its writes drained (a second read). The test decodes those bytes
with a model of the tile written separately (`tests/key_bytes.py`) and requires: the values of the bytes read ==
ttnn's own read of those rows of the store before the pass (the byte layout of a tile, and the address); after
the pass each patched row's bytes == the packed row's, and the other rows' bytes of the block bit-equal to the
bytes read before; the values of the bytes after == ttnn's read after; and through ttnn on all 32 chips nothing
changed outside the patched rows. First rung "dry" (`AttnLayer(key_dry=True)`): the writer reads and keeps the
blocks and writes nothing: the layout check before anything is patched.
**Mock** (logs `mk8a_key_mock`, `mk8a_key_mock_rungs`): P1 of a full layer with both appends compiles for 32 chips;
40 kernels on the root, 37 elsewhere; sender ops 5 on the root, 4 on a chip with a latent or key column, 3 on the
others (chip 22 included); persistent L1 420,096 B per core (the key store's frame tables are 4,096 B more), worst
core 685,952 of 1,427,520 B; the key core's buffers 258,368 B; one producer and one consumer per buffer
(cb_audit), RISC 0 on NoC 0 and RISC 1 on NoC 1 on the key core (noc_audit).
**Found on the way:** the prefill indexer normalises its keys with `epsilon=1e-6`
(models/demos/deepseek_v3_d_p/tt/mla/indexer.py:728) where the reference and this append use the model's 1e-5
(reference/indexer.py). Keys have variance of order 1, so the difference is of order 5e-6 relative; reported, not
changed (the prefill stack is not this piece's).

### 20.3 The key append on the board (2026-11-20, 09:30 to 10:05 UTC; every job alone, at its first run, no timeout)
Each rung two steps; P2 solo (main tree) after every job, sparse_mla's `all_64` compute case after the first, the
32-chip collective test after every multi-chip job; all passed.
| rung | log | blocks read (chip: bank, offset) | rows patched | other rows of those blocks, bytes before = after | rows changed elsewhere in 32 stores | status |
|---|---|---|---|---|---|---|
| one chip, dry | `mk8a_key_dry` | 2 on chip 0 | 0 (nothing written) | 64 of 64 | 0 | empty |
| one chip, one row a user | `mk8a_key_solo_single` | 2 on chip 0 | 2 | 62 of 62 | 0 | empty |
| one chip, block | `mk8a_key_solo_block` | 3 on chip 0 | 4 (rows 5, 6 of one block by one read and one write; row 37; the row given twice) | 92 of 92 | 0 | key core: 0xde000403, as asserted |
| row pair | `mk8a_key_pair_row` | 3 on chips 0, 1 | 3 | 93 of 93 | 0 | empty |
| parse only, 32 chips | `mk8a_key_parse_galaxy` | - | - | - | - | all 32 sender pages equal the host's tables: 5 ops on the root, 4 on 21 chips, 3 on 10 |
| 32 chips, dry | `mk8a_key_galaxy_dry` | 6 on chips 0, 0, 1, 4, 17, 31 | 0 | 192 of 192 | 0 | empty |
| 32 chips, one row a user | `mk8a_key_galaxy_single` | 6 | 6 | 186 of 186 | 0 | empty |
| 32 chips, block | `mk8a_key_galaxy_block` | 4 on chips 0, 31 | 5 | 123 of 123 | 0 | 0xde000403 on chip 0 |
| the PREFILL STACK's own index tensor, chip (0, 0), dry / patch | `mk8a_key_prefill_dry`, `_patch` | 2 (bank 0 offset 4,352; bank 3 offset 17,408) | 0 / 2 | 64 of 64 / 62 of 62 | 0 | empty |
In every run: the bytes of each block as the writer read them decode (tests/key_bytes.py) to exactly the values
ttnn reads for those 32 rows, and the bytes read back after the pass to the values ttnn reads afterwards; on 32
chips all 32 key cores hold the same key tiles, finished keys and packed tiles; the latent append's own checks pass
on the same step (6 of 6 rows bit-equal to the prefill pack on 32 chips).
**The byte layout against a block the prefill stack wrote** (the plan's first open item): the stack built for layers
0..5 (its index tensor per chip [24, 256, 128]: 8 users x the full layers 0, 1, 5), 300 tokens prefilled into users 0
and 1, weights freed; the key core with the stack's tensor as its store (rank 1): the bytes of the two blocks, packed
by the device in the stack's own program, decode to the stack's reader's values (rms 1.13 where it wrote, 0 beyond);
patched, the 62 rows the stack wrote around the two new rows are bit-equal before and after.
**Arithmetic.** Key tiles of chips 18..21 against exact arithmetic on the stored weights pcc 0.99991 (the pre
unit's figure). Finished keys before the Hadamard basis against float64 on the landed tiles: pcc 0.999996, gain
0.9990 to 0.9994, median relative error 2.2e-3 (the BF16 step). The packed keys are BIT-EQUAL in value to
`ttnn.matmul(k, H, dtype=bfloat8_b)` of the same BF16 keys on the device (0 of 1,024 values differ, every run): the
prefill indexer's last operation; both are up to 0.76 of a step of the face row's exponent from float64 (mean 0.27
to 0.29): the device's BFP8 pack does not round to nearest.
**Latency** (`mk8a_key_latency`, 32 chips, traced, fidelity "recommended"): P1 of a full layer 123.0 us without any
append, 126.3 us with the latent and the key append (8 per trace; 155.2 and 160.8 as traces of their own). Stamps,
us after x arrived on the chip, min / median / max over the chips: key tiles arrived 33.2 / 38.4 / 43.0; handed to
the compute kernel 35.8 / 41.0 / 45.6; key blocks written 42.3 / 47.4 / 54.7; latent rows written 60.5 / 64.1 / 69.8;
X3 handed over 60.9 / 65.0 / 72.7; last X3 landing 76.4 / 80.7 / 84.6. The key core is done 29.6 to 37.3 us before
the chip's P1 would end and 17 us before the latent rows: not on P1's critical path on any chip; +3.3 us on the
traced P1 for both appends together (launch: 6 more kernels on 2 cores, and the pool ops).
**Not done:** the key append at 16 rows (rung (c)); the key store as a frame-major pool (only `geometry=` differs;
not run); in a chain behind a real scan (section 21: the step's own position in the selection).

### 21.2 The transposed query in the scan: bit-equal (2026-11-20; `ScanConfig(query_rows=)`, `HY4_SCAN_QT_ROWS=1`)
`scan_compute.cpp` under HY4_SCAN_QT_ROWS: the transpose argument of `matmul_block_init` and `matmul_block` of
K @ Qt is 1; the host writes the query's 4 tiles as [32 heads x 32 dims] (the same 4 pages a user; reader, buffers and
waits untouched; without the define the file's text is what it was). One chip: the first case alone
(`mk8a_scan_qtrows_first`), health, then the 10 cases of `test_scan` with the switch and without it from the same
tree (`mk8a_scan_qtrows_all`, `mk8a_scan_qtcols_all`): the 40 logged lines identical; and
`tests/test_indexer_scan.py::test_query_rows` (`mk8a_scan_qtrows_equal`): both forms on the same inputs in one
process, three cases (8 users ragged, 8 users at the AgentX shape, 1 user on checkpoint weights): 0 of 16,180 /
43,915 / 32,768 visible scores differ in their BF16 bits, 0 words of the top-2048 differ. The unpacker's transpose
only reorders what the matmul reads.

### 21.3 The rest of the path: P1 writes the scan's own inputs (PLAN DETAIL, 2026-11-20; nothing below is built)
Changed against section 21's sketch after reading the scan's reader: the scan reads its query (`Scan.qt`, 4 BF16
tiles a user) and its step pages (`Scan.step`, 128 B a user: words 16..31 the 32 multipliers as BF16 pairs) from
DRAM tensors at every launch. So the scan needs NO landing of its own and no kernel change beyond 21.2: **a core of
P1 assembles the 8 users' query tiles and writes them into `Scan.qt`, and writes row u of the head-weight tile into
words 16..31 of user u's step page** (64 B, the tile row's own bytes: `set_query` packs the same BF16 pairs). The
order is the key append's: P1 ends on a chip after that core's write barrier, the scan is the chip's next program.
Context length and centre stay the host's words 4, 5 of the page (other bytes of the same page; a NoC write is a
byte range). The scan then runs with `query_rows=True` and the unfolded multipliers (21.1, 21.2: both proven).
1. `attn_pre_hub.cpp` under a define (full layers; the file's default text unchanged): the step's cos / sin row
   tiles into its x buffer's tiles 192, 193 before the units are released (a NoC read of the query hub's rope
   tensor: the idx.rope unit's aux; today those tiles are never written, they hold zeros, so the rope dims of the
   index query a full layer's P1 computes are ZERO: nothing reads that query yet, and nobody may until this is in); after the units are done, output tiles 19..22 (the
   chip's head's query for the 8 rows) to the Xa staging at + 6,144 (the 2,048 B the staging has free at 8 rows).
2. Sender: one more Xa op on EVERY chip (the 4 tiles, 2,048 B, to the idx core of every chip, landing
   `[chip h] x 2,048 B`, counted in a word there: 32 arrivals) and chip 22's pool op (the head weights) to the idx
   core as chips 18..21's go to the key core. Ops: 6 on the root, 5 on chips with a pool column, 4 elsewhere.
   New over the fabric: parse-only first.
3. `attn_idx_dm.cpp` on an idx core, (11, 2), both data-movement processors (users 0..3 and 4..7; no compute
   kernel): a bounded wait for the 33 arrivals; per user the 256 pieces of 32 B (chip h, tile t, half f, row u ->
   tile t, face 2 (h / 16) + f, row h % 16: a head a row, the form 21.2 proved) by word copies into a buffer, 4 x
   2,048 B written to the user's 4 pages of `Scan.qt`; the 2 x 32 B of the head-weight row to the step page.
   The pieces are intrinsic (a face row of the final tile holds one head = one chip); 2,048 of them for 8 users is
   about 40 us of copying on one processor (E), about 20 on two, inside the 43 us between Xa's landing and P1's end
   (E; to be stamped). The piece arithmetic in a header compiled on the host, as `attn_key_rows.hpp` is.
   Written against the row tile's size: at 16 rows a tile row is 64 B apart and the landing doubles; a scan launch
   takes its 8 users' pages.
4. Tests: host (the header against `Hy4Indexer.queries` + `frames.index_to_device` laid out by `device_query(fold=
   False)` in the rows form); one chip with the 31 absent chips' tiles host-written: `Scan.qt` and the step pages
   read back against the host's assembly of the landed tiles, then the scan launched behind P1 with nothing from the
   host: its top-2048 against the host's top-k of exact scores on the device's own query; parse-only; pair; 32 chips:
   `test_full.py` with a full layer's P1 (key append and query), scan, merge, cut, P2: every chip's table against the
   host's cut, and the step's own position among the picks; then on the corrected goldens' 6-layer P3000 case.
   Per-layer state of the scan in a chain: unchanged from section 21 (one `Scan`, the reader's layer argument per
   descriptor); the query and multipliers are no longer per-layer tensors at all (P1 rewrites them every layer).

### 21.4 The index query as built and measured (2026-11-20, 11:00 to 12:20 UTC; `AttnLayer(index_query=True)`, `set_scan`)
21.3's design, with one change the measurement forced: the pieces are moved by the NoC on 4 idx cores, not copied
by two RISCs on one.
**What is built** (off by default; no existing kernel's default text changes: `attn_pre_hub.cpp` with its
`#ifdef HY4A_PRE_IDX` groups resolved is the committed text, checked):
- `attn_pre_hub.cpp` under HY4A_PRE_IDX: at its start one NoC read of the step's cos | sin row tiles (1,024 B) from
  the query hub core's RoPE tensor into tiles 192, 193 of its x buffer (the idx.rope unit's aux; X1 writes x only),
  so the index query's rope dims are rotated; at Xa's hand-over the output tiles 19..22 (the chip's index head's
  query for the 8 token rows) go to the sender's staging at + 12 row tiles.
- Sender: one more Xa op on every chip (2,048 B; own copy and the 4 mesh branches of Xa's other ops) to the first
  idx core (11, 2), arena offset 32,768 + chip x 2,048, counted in its word 0; chip 22's pool op (the head weights,
  512 B) to the same core at 98,304, counted in its word 2. Ops: 6 on the root, 5 on chips 1..22, 4 on the other 9.
- `kernels/attn_idx_dm.cpp` on the idx cores (11, 2..5), both data-movement processors of each (RISC 0 on NoC 0,
  RISC 1 on NoC 1; noc_audit), ONE token row per processor, no circular buffer, no compute kernel. The master
  (RISC 0 of (11, 2)) waits (bounded) for word 0 == chips that take part and word 2 == 1, takes the counts off and
  releases the other 7 processors by one atomic per idx core into its word 10 (1 on its own core, 2 on each other);
  a released processor takes 1 off on its own NoC (its bound is three of the master's). Every processor reads its
  token row's 256 pieces of 32 B (`attn_idx_rows.hpp pieces`: chip h, tile t, half f, row u -> tile t, face
  2 (h / 16) + f, row h % 16) by `noc_async_read_one_packet` from the landing straight into the row's 4 tiles in its
  own arena copy (the call `sm_attn_io.cpp` assembles its query pages with), and the head-weight row's 2 pieces;
  read barrier; 4 x 2,048 B to user u's pages 4 u .. 4 u + 3 of `Scan.qt` and 64 B to bytes 64..127 of user u's
  page of `Scan.step` (its words 16..31; words 4, 5 stay the host's); write barrier; end.
- The scan is unchanged: `ScanConfig(query_rows=True)`, selectors "l1", the multipliers the head weights (unfolded).
- For a chain of full layers on ONE AttnLayer and ONE Scan: `LayerSet` carries the layer's key LayerNorm tensor and
  its rank in the key store (`key_wb`, `key_rank`; `set_key_rank`), and `Scan.descriptor(slots=, rank=)` /
  `append_to(..., slots=, rank=)` build a descriptor per layer over the one query, step and survivor tensor.
**The order (the lead's requirement).** A chip's scan reads `Scan.qt` and its step pages from DRAM at its start. On
every chip the master's wait is for the 32 arrivals in a word of ITS OWN core; an arrival is the fused write +
increment of the last packet of the source chip's op (the own chip: counted after its NoC copy is acknowledged), so
a count follows its data; all 8 processors end only after `noc_async_write_barrier`; a program ends on a chip when
all its kernels have, and the scan is that chip's next program. A late or missing arrival: the master's wait runs
out (`wait_limit` polls), status word 18 of (11, 2) = 0xDF << 24 | arrivals seen (0xE0: the head weights; 0xE1 on a
core whose processor was not released), the counts are NOT taken, all 8 processors are still released and write
what the landing holds: the scan runs on a query that is partly the step before's (wrong ids), nothing waits for
ever. Run deliberately on one chip (`test_missing`, `AttnLayer.idx_expect`: one arrival more awaited than can
come): status {word 0: 1, word 18: 0xdf000001} as asserted, P1 returned, 8 of 8 rows of `Scan.qt` equal the
assembly of the landing as it was, the key core's rows in the store, the scan after it ran and returned; after
`reset()` the next launch clean in every check (logs `mk8a_idxq_missing`, `mk8a_idxq4_missing`).
**The copy, measured** (`tests/test_idx_query.py test_latency`, 32 chips, traced, "recommended"; stamps on the
data-movement side, us after x arrived on the chip, min / median / max over the chips):
| | first form: 1 idx core, 2 RISCs copying 4 rows each (`mk8a_idxq_latency2`) | as built: 4 idx cores, 8 processors, NoC piece reads (`mk8a_idxq4_latency`) |
|---|---|---|
| every chip's index tiles on the idx core | 44.7 / 46.9 / 50.8 | 43.6 / 47.3 / 50.1 |
| a processor's work until its writes drained | 109.9 / 110.2 / 110.3 (4 rows: 8,192 words: 13.4 ns a word) | 6.0 / 8.3 / 9.4 (1 row: 258 reads, 5 writes) |
| the last row's query in DRAM | 154.7 / 157.1 / 160.9 | 52.9 / 56.5 / 59.4 |
| the chip's last X3 landing (where P1 ends otherwise) | 83.5 / 88.3 / 92.5 | 82.5 / 87.5 / 90.8 |
| the query in DRAM relative to it | + 65.4 / + 69.3 / + 72.1 | - 32.8 / - 31.4 / - 28.3 |
| P1 of a full layer with both appends, traced, 8 per trace (a trace of its own) | 126.7 (161.5) | 126.2 (161.7) |
| the same with the index query | 214.8 (249.4) | 133.1 (170.3) |
PLAN 21.3's "20 us on two processors" was wrong by a factor of 5.5: a word copied by a RISC costs 13.4 ns
(RULES.md has the lesson; the key core's 128-word loop shows the same rate). As built the query is in DRAM 9 us
after the tiles are complete and 28 to 33 us before the chip's last X3 landing on every chip: not on P1's critical
path. The 6.9 us it adds to the traced P1 are the larger program (2 more kernel groups on 4 cores, 1 or 2 more
sender ops a chip, 2 KB more of Xa a chip), as the appends' 3.3 us were. A piece read costs about 30 ns with 8
processors reading one core's L1 (8.3 us for 258 reads and the writes). Not tried, and not needed at 8 rows: the
transposition done by whoever sends (it cannot be: a face row of the scan's tile is one chip, a row tile of a chip
is 8 users, and a fabric op lands one contiguous range), or by a matmul with a selector on an idx compute kernel.
**Ladder** (`tests/test_idx_query.py`; P1 of a full layer with the latent append, the key append and the query,
then the scan with nothing from the host but the context lengths; key store 16 slots x 4,096 stripe rows, the scan
reading the tensor the key append writes; two steps, the second one position on; every job alone, first run of
each, no timeout; P2 solo after each, sparse_mla's all_64 after the first, the collective test after multi-chip):
| rung | first form | as built | result (as built) |
|---|---|---|---|
| one chip, host-written partners | `mk8a_idxq_solo` | `mk8a_idxq4_solo` | below; own tiles bit-equal to the pre group's output |
| the missing arrival, one chip | `mk8a_idxq_missing` | `mk8a_idxq4_missing` | above |
| parse-only, 32 chips | `mk8a_idxq_parse_galaxy` | (tables unchanged) | 32 of 32 pages equal the host's tables |
| row pair | `mk8a_idxq_pair_row` | `mk8a_idxq4_pair_row` | as below on 2 chips, 3 own rows |
| 32 chips | `mk8a_idxq_galaxy` | `mk8a_idxq4_galaxy` | below |
| two LayerSets on one AttnLayer and one Scan, order A, B, A, one chip | - | `mk8a_idxq_sets` | each launch against its own weights and its own rank's slots; the other rank's slots unchanged |
32 chips, both steps: the landed tiles and head weights the same on 32 of 32 chips; `Scan.qt` read back bit-equal to
the host's assembly of the landed tiles on 32 of 32, the step pages as wanted (multipliers = the landed head
weights, context the host's, nothing else); a chip's index query against exact arithmetic on its stored weights
pcc 0.999992, gain 0.9994 to 1.0004 (its rope dims alone, before the Hadamard basis, 0.999991: they are rotated
now); against the reference (`Hy4Indexer.queries`, `index_to_device`) pcc 0.99997 per token row, gain x q_a's norm
scalar 0.9998 to 1.0002; head weights against the reference 0.99998. The scan behind P1: survivors against exact
arithmetic on the device's own query and the key store AFTER the step: score error at most 2.2e-3 of the user's
largest sum of terms, the worst survivor 0.18 BF16 steps below the exact 2,048th on the 64 (chip, user) pairs with
a cut; the score of the step's OWN position is the exact score with the key P1 wrote in that step on all 6 owned
rows of both steps (the key the row held before scores differently); the same scan on the same query written by
the host (`Scan.set_query`): 0 survivor words differ. (At "custom_mm" the query's gain is 0.979 to 0.983: the
LoFi units' known loss; the rungs run "recommended", as the model piece does.)
**The full-indexer half as ONE traced unit with nothing of the selection from the host** (`tests/test_full.py
FullQueryCase`, `test_query_rung`; corrected pairing, input streams from the corrected goldens; logs
`mk8a_fullq_solo3`, `mk8a_fullq_galaxy2`): P1 (latent append, key append, query) | scan | merge | cut | P2 on 32
chips at the AgentX contexts, 8 users, step 1 program by program with the guard, step 2 one position on back to
back, then step 2 as one trace, replayed: in all three 0 of 256 tables differ from the host's cut of the chips'
own survivors, 2,048 picks a user, 41 to 86 rows per chip and user; merge flags 0; partials O pcc >= 0.99949, ctx
gain 0.9945, post 0.999993, F bit-equal to the two-stage sum, every status at rest; 435.3 us per replay as a trace
of its own (416.2 with a shared layer's P1 and the host's query, section 15). The key rows of both steps' own
positions held a PLANTED key before step 1 (3 times the best other visible row's score under the reference's
estimate of the query): no survivor list ever shows one. On the 16 (user, step) own rows the scan either has the
exact score of the key P1 wrote (8, at the exact rank within 9) or the row is rightly below the chip's cut (exact
rank 2,199 to 4,247 in step 2); step 2's scan scores step 1's position with the key step 1's P1 wrote. NOT shown by this
test: an own position in the final table (none of the 16 is in a global top-2,048 here; the golden case shows it).
**Checkpoint weights on the corrected goldens' P3000 case** (`tests/test_full_golden.py`; HY4_ROPE_PAIRING =
interleaved with /mnt/data/zni/hy4/golden_interleaved, `latent_scale` 1.0430, "recommended"; the layer given the
golden's own input; every user's stores hold the golden's cache of the layer, positions 0 .. 3,004 striped as the
model stripes them, the own position's row zero in both stores before the step; 8 token rows = the 6 decode steps
at positions 2,999 .. 3,004 and steps 0, 1 again on two more slots; logs `mk8a_fullgold_L1`, `mk8a_fullgold_L0_L5`):
| full layer | device's index query vs the reference's, pcc | picks shared with the reference indexer's top-2,048, per row | of the differences: near-ties of the cut / real | own position picked (device, reference, recorded) | F vs HF's attn_out: pcc (per row), gain |
|---|---|---|---|---|---|
| 0 | 0.99999 | 2,036 to 2,043 | 10 to 24 / 0 | 8 of 8 on all three | 0.999911 (0.999904 to 0.999924), 0.9971 |
| 1 | 0.99999 | 2,029 to 2,040 | 16 to 38 / 0 | 8 of 8 | 0.999619 (0.999516 to 0.999788), 0.9911 |
| 5 | 0.99999 | 2,032 to 2,037 | 22 to 32 / 0 | 8 of 8 | 0.998358 (0.994872 to 0.999566), 0.9889 |
0 of 256 tables differ from the host's cut of the chips' own survivors on every layer; the two repeated rows' picks
equal their originals'; the same step again (the stores now holding the rows the first run wrote) gives the same
figures. "Near-tie": the reference score within |cut| / 64 of the reference's 2,048th score (the device ranks BF16
scores that are not centred: a step is |score| / 256 to / 128, and the cut sits at -4.2 to -9.4 here, 6.0 to 8.2
below the best score); a centre (the scan's step word 5) would sharpen it and is not fed back by anything yet. The
recomputed reference differs from the golden's recorded picks by 0 to 10 positions a row (the reference's own
spread between its cached and its full-sequence pass). Here the own position IS picked, so P2 reads in the same
step the latent row P1's append wrote.
**The half's time in this form** (`test_full.py test_query_latency`, 32 chips, 8 rows at the AgentX contexts, traced;
log `mk8a_fullq_latency`): P1 | scan | merge | cut | P2 395.2 us per step with 8 per trace (430.7 as a trace of its
own) = 260 tokens/s for 8 rows if all 78 layers were this half alone; P1 + P2 of the same full layer alone 285.6
(320.7); the selection 109.6 us of it. Against section 15's form (a shared layer's P1, the host's query): 389.4 and
272.9: the full layer's P1 with both appends and the query costs 12.7 us more than a shared layer's, the selection
7 us less inside this trace.
**Not done:** the query at 16 rows (the landing, the ops and the kernel take the row tile's size; rung (c)); a score
centre.

### 21.5 A score centre for the scan (PLAN ONLY, 2026-11-20; nothing built; host figures from the corrected goldens)
**What is lost today.** The scan packs a score to BFloat16 as it is (the step page's centre word is 0), and the
merge and the cut rank those 16 bits. On the P3000 golden the cut of the 2,048th score sits at -4.2 to -9.4 with
the best score 6 to 8 above it, so a BF16 step at the cut is 1/64 to 1/32 and 160 to 340 scores lie within |cut| / 64
of the cut (row 0 of each layer). Host emulation of the device's two roundings on exact operands (the reference indexer on the golden's
inputs, full layers 0 / 1 / 5, the 6 decode rows; picks of 2,048 that are not the reference's; `tests/host_centre.py`,
a host script: torch only, run with HY4_ROPE_PAIRING=interleaved and HY4_GOLDEN_DIR set):
| emulated | layer 0 | layer 1 | layer 5 |
|---|---|---|---|
| the score packed to BF16, not centred (as the device ranks today), exact head terms | 0 to 11 | 4 to 10 | 4 to 21 |
| the same with every head's relu(q . k) packed to BF16 before the head sum (the scan's arithmetic) | 3 to 10 | 6 to 14 | 7 to 21 |
| head terms packed, the score minus a centre AT the cut, then packed | 1 to 5 | 2 to 6 | 2 to 5 |
| head terms packed, the centre = the cut of the step BEFORE (one position earlier) | 1 to 5 | 2 to 7 | 2 to 5 |
| centred, exact head terms | 0 | 0 | 0 |
(The board's figures of 21.4 count missing + extra, twice these: 10 to 38 a row.) So a centre removes the final
pack's share entirely (two thirds of the differing picks here) and leaves the per-head pack's 1 to 7 picks a row;
the previous step's cut is as good a centre as the step's own. At AgentX lengths more scores crowd the cut and the
uncentred loss grows with them; the centred one does not (it resolves |score - centre| / 256 around the cut).
**What exists.** `Scan.set_contexts(contexts, centres)`: word 5 of a user's step page, a BF16 value; the reader
builds two tiles that subtract it in Float32 before the pack (`cb_centre`); the same centre must reach every chip
of a user (the merge compares the packed keys across chips). The hub form of the merge ends with every chip
holding the user's cut key (each chip's hub core decides from all 32 chips' counts, the same on every chip).
**The feedback, as it would be built** (each step with its own note and rungs; in this order):
1. Per full layer and user ONE word: centre' = BF16(centre + cut), where cut is the packed score of the last pick
   (in centred units). The merge's hub core writes it (4 bytes, one DRAM write per user and chip, drained before the
   merge program ends: the next reader of it is the NEXT step's scan of that layer). All 32 chips compute it from the
   same counts and the same old word, so they agree without a fabric op; a chip whose merge timed out writes
   nothing and says so in its flags (the host must then rewrite the word on every chip: a centre that differs
   between chips breaks the merge's order, the only new failure this adds).
2. The word's place: the step page is one per user for ALL full layers today (P1 rewrites its multipliers every
   layer); a centre is per layer. Either a second small tensor [layers x users] the reader reads beside the page
   (one more 64-byte NoC read per scan core at its start, behind a define in `scan_reader.cpp`; the scan's
   descriptor of layer L names its row), or a step tensor per layer (then P1's idx kernel and the host's contexts
   take the layer's tensor: more to keep in step). The first.
3. The first step of a conversation (and a context still below the top-k, where there is no cut): centre 0, as
   today; the host zeroes the word when it binds a row to a conversation. A cut that moves by more than the centred
   BF16 range between two steps is impossible by construction (the pack is relative to |score - centre|; a far
   score only loses resolution, as every score does today).
4. Cost (E): one DRAM write of 4 B per user on the hub core (under 1 us, off the critical path of the cut, which
   follows), one small read per scan core; no fabric bytes, no new wait between chips.
**What it does not remove:** the per-head pack before the head sum (1 to 7 picks a row above), which is the scan's
compute kernel (a Float32 head sum would need the relu'd products kept in DEST across the selector matmul: the
piece's own design question), and the keys' BFP8 storage (not in this emulation: the keys here are the golden's).
**Measured first, before any build:** the emulation above at an AgentX length with real keys (the corrected
goldens stop at 3,005 positions; a longer golden or the prefill stack's keys of a long prompt), and the warm merge
round of section 15 (thresholds around the previous cut) shares the same word: decide both together.

### 21.6 The centre, measured before it is built: at AgentX lengths it is not enough by itself (host, 2026-11-20)
The emulation of 21.5 (the device's two roundings on exact operands; a pick counts when it is not among the
reference's top-2,048), now on every real key the corrected goldens hold and, for layer 0, at the AgentX contexts.
**All 21 full layers at context 3,000** (`tests/host_centre.py 78 3000`: the 78-layer P3000 golden's cached keys
are usable: full layers 0, 1, 5, 9, .. 77, 6 decode rows each; logs `mk8a_centre_host_L78`, `_L78_trunc`, `_L6`).
Picks of 2,048 a row that differ, mean (max) over 126 rows:
| | packs to nearest | packs truncating |
|---|---|---|
| as the device ranks today (head terms BF16, the score BF16, no centre) | 3.99 (19) | 4.34 (18) |
| centre = the cut of this step | 2.05 (6) | 2.12 (7) |
| centre = the cut of the step before | 2.14 (7) | 2.22 (7) |
| the head terms' pack alone (the floor any centre leaves) | 2.05 (6) | 2.12 (7) |
| head terms as the FPU's 19-bit operands (a Float32 buffer) + centre of the step before | 0.52 (2) | 0.52 (3) |
The crowded layers are the lower seven (0 .. 21: the cut at -4 to -9, 160 to 340 scores within |cut| / 64 of it:
5 to 19 picks today, 1 to 7 centred); from layer 25 up the scores are spread (the best 8 to 11 above the cut) and
0 to 5 picks differ whatever is done.
**Layer 0 at the AgentX contexts, on real keys** (`tests/host_centre_long.py`, log `mk8a_centre_long`). Layer 0's
keys and queries depend on the tokens alone (embedding -> the layer's iHC pre-mix -> input norm -> wk / q_a /
weights_proj), so its index of ANY length is a few matmuls on the host: checked on the P3000 golden (host keys
against the golden's cached keys rel rms 2.96e-3, the BF16 arithmetic of the recording; 2,043 to 2,046 of 2,048
picks shared with the golden's recorded ones), then run on a stream of 535,964 real tokens (this tree's documents
and sources through the model's tokenizer). Rows at positions N .. N + 5; mean (min .. max) picks that differ:
| context N | cut / best score | scores within one BF16 step of the cut | today | centre = the step before's cut | head terms' pack alone | Float32 head terms, no centre | Float32 head terms + centre |
|---|---|---|---|---|---|---|---|
| 3,000 | -4.715 / +2.323 | 47..130 | 9.2 (6..12) | 4.7 (2..7) | 4.5 (2..7) | 7.7 (0..14) | 1.5 (0..4) |
| 45,609 | -4.061 / +1.668 | 120..250 | 17.7 (10..32) | 9.5 (7..12) | 9.3 (6..12) | 15.3 (5..34) | 2.2 (0..4) |
| 71,284 | -4.258 / +2.071 | 110..254 | 18.7 (9..29) | 12.0 (7..17) | 10.7 (6..14) | 16.3 (2..32) | 3.7 (1..7) |
| 92,682 | -4.025 / +2.094 | 113..258 | 20.5 (12..29) | 13.3 (10..17) | 13.3 (10..18) | 17.2 (8..30) | 2.3 (1..3) |
| 115,666 | -2.310 / +2.618 | 119..145 | 15.7 (12..22) | 12.3 (7..20) | 13.0 (7..20) | 9.0 (3..15) | 2.0 (1..3) |
| 144,011 | -4.081 / +1.954 | 127..283 | 21.2 (12..35) | 14.2 (9..20) | 14.2 (8..20) | 11.2 (3..26) | 3.2 (2..5) |
| 175,480 | -3.754 / +2.354 | 113..263 | 17.8 (13..25) | 14.2 (11..16) | 13.8 (10..16) | 15.5 (1..26) | 3.0 (1..6) |
| 215,110 | -3.951 / +2.069 | 100..157 | 15.3 (6..18) | 13.3 (6..18) | 13.2 (6..18) | 11.0 (1..18) | 3.0 (0..8) |
| 535,958 | -3.681 / +1.731 | 138..177 | 18.5 (11..26) | 12.7 (9..15) | 12.0 (9..14) | 11.2 (2..27) | 3.8 (0..6) |
| the 8 AgentX contexts, 48 rows | | | 18.2 (max 35) | 12.7 (max 20) | 12.4 (max 20) | 13.3 (max 34) | 2.9 (max 8) |
**What this says, against 21.5.** 21.5 expected that at AgentX lengths "the uncentred loss grows and the centred
one does not". It does not behave so: from 3,000 to the AgentX contexts the loss of today's form doubles (9.2 ->
18.2 picks a row) and the CENTRED one nearly triples (4.7 -> 12.7), because what a centre leaves is the head
terms' BF16 pack, and that floor grows with the number of scores near the cut (a head term is packed relative to
ITS size, 8 bits, whatever the centre). Either remedy alone removes about 30 % (centre: 18.2 -> 12.7; Float32 head
terms: 18.2 -> 13.3); the two together 84 % (-> 2.9, max 8). The previous step's cut is as good a centre as the
step's own at every length. Not in this emulation: the keys' BFP8 storage (the keys here are exact) and the
device's FPU products (operands are exact here).
**What the head terms' pack would cost to change** (read from `fused/indexer_scan/kernels/scan_compute.cpp`; not
built): the scan packs P = relu(K @ Qt) per 32-position block as a BF16 tile into `cb_p` (relu in the packer) and
reads it back as the left operand of the head sum P @ Sel. As Float32 pages the operand is the FPU's 19-bit form
(11 significant bits instead of 8: RULES.md, second batch). The change is the scan's COMPUTE kernel (a note, the
compute health case, its own ladder): `cb_p`'s format and the two `reconfig_data_format` calls around the head
sum (srcB Float32 beside a BF16 selector), nothing in the reader or the writer; L1: `cb_p` holds 32 tiles on
every scan core, 65,536 B today, + 65,536 B as Float32; time (E, to be stamped from the reader's side): the packer
and the unpacker move twice the bytes of 32 tiles a score tile, the FPU's work is the same (HiFi4 already); the
key stream, half of a chain's time, is untouched.
**What the differing picks do to F** (the figure that decides whether they ever matter; same script, same 48
rows: the token attends over each selection through the reference's layer-0 attention on the exact cache rows;
F against F with the reference's own top-2,048):
| selection | relative rms of the difference in F: mean / median / max | rows above 1e-3 | 1 - pcc, worst row |
|---|---|---|---|
| today's (18.2 picks a row differ) | 6.2e-4 / 6.1e-4 / 1.35e-3 | 2 of 48 | 8.9e-7 |
| centre = the step before's cut (12.7) | 5.5e-4 / 4.7e-4 / 1.39e-3 | 3 of 48 | 9.3e-7 |
| Float32 head terms + that centre (2.9) | 2.1e-4 / 2.0e-4 / 9.1e-4 | 0 of 48 | 4.1e-7 |
(At 3,000: 1.6e-4 to 2.4e-4 today.) Against what F already carries: two runs of the same step in arrival order
differ by 2.4e-3 (19.11), the fixed order's cost in accuracy is none, and F against the reference on the stored
rows is 3.4e-2 (19.11), against HF 1e-2 to 6e-2 (21.4). So the picks that differ move F by a quarter of what
arrival order moved it and by about a fiftieth of the half's error against the reference; the centre does not
reduce the maximum at all. **Decision (lead, 2026-11-20): neither the feedback nor the Float32 head terms is
built; the centre stays 0.** The item is closed unless the half's other errors fall below 1e-3.
**The recommendation as it was made, before the F figure:** do NOT build the feedback alone. By itself it
buys 5.5 picks of 2,048 a row at the AgentX contexts and adds a per-layer word of state on 32 chips and the one
new failure mode 21.5 names. If the selection's last picks matter (every differing pick is a near-tie of the cut:
the 2,048th against the 2,049th of 45K to 536K scores; what they do to F is not measured at these lengths: at
3,000, with 10 to 38 such picks a row differing, F against HF was pcc 0.9984 to 0.9999, 21.4), the remedy that is worth its cost is BOTH: Float32 head terms in the scan's compute kernel
first (no state, no failure mode, measurable on the scan's own one-chip tests against the exact scores it already
logs), then the centre word on top. Until then the centre stays 0, as today.

## 22. The RoPE part of decode-appended rows in a chain: 1.3 to 1.7 % low at layers 1 to 3 is the layer's input (host, 2026-11-20)
The model piece's question (fused/model/PLAN.md 32): in the chained real path the append's rows have the golden's
RoPE part at layer 0 (gain 1.0001) and 1.3 to 1.7 % less at layers 1 to 3, at pcc 0.9999, before any cast.
Answer: it is not made by kv_a's rope columns (the pool units of chips 16, 17) nor by the rotation; it is in x.
`tests/host_rope_gain.py` (host only): kv_a's rows from the checkpoint, exact, float64, applied to the device's own
attn_in of each layer (the dumps of fused/model's chained runs, /mnt/data/zni/hy4/logs) against the same rows applied
to the golden's attn_in; gain over the 8 rows, layers 0 to 5, prompt P1022:
| | raw k_rope | raw k_pass | k_pass after the kv norm | attn_in itself |
|---|---|---|---|---|
| old golden, no latent scalar (`mk11_chain_P1022_p02.pt`) | 1.0001 / 0.9877 / 0.9832 / 0.9874 / 0.9982 / 1.0101 | 1.0001 / 1.0172 / 0.9812 / 1.0068 / 1.0025 / 1.0008 | 1.0000 / 0.9996 / 0.9999 / 0.9989 / 0.9988 / 0.9988 | 1.0001 / 0.9996 / 0.9994 / 0.9977 / 0.9981 / 0.9982 |
| measured on the board in that form (fused/model 32, the append's rows against the golden's) | 1.0001 / 0.9857 / 0.9827 / 0.9867 / 0.9996 / 1.0106 | | | |
| corrected golden, latent_scale 1.0430 (`mk11_chain_P1022_p02_scaled_interleaved.pt`) | 1.0000 / 1.0004 / 0.9969 / 1.0013 / 1.0023 / 1.0061 | 1.0000 / 1.0014 / 0.9999 / 0.9993 / 0.9996 / 1.0002 | 1.0000 / 0.9997 / 1.0000 / 0.9991 / 0.9993 / 0.9990 | 1.0001 / 0.9996 / 0.9995 / 0.9984 / 0.9987 / 0.9980 |
The host's arithmetic on the device's input reproduces the board's figure to 0.2 % with nothing of the pool unit or
the append in it. Mechanism: without the scalar the attention outputs of the layers below are 4 to 5 % low (the
truncating cast of the stored rows, section 12a); that is one component of the stream with gain 0.95 while x as a
whole keeps gain 0.9994 to 0.9996. The rope rows read 15 to 29 % of |x|^2 and 4 to 9 % of the error's energy, and
nothing normalises their output; the pass rows take the same hit before their norm (raw gain up to 1.7 % off) and
the kv norm removes it. With the scalar folded in (the corrected runs) the component is no longer low and the RoPE
part is within 0.3 % at layers 1 to 3 (+0.6 % at layer 5, where the MLP's own losses are in x).
The append's own arithmetic was measured in section 17: k_rope against float64 on the landed tiles gain 1.0000; and
1.0000 to 1.0004 against the reference at layers 0 to 5 when each layer is given the golden's input.
Not measured: the appended rows themselves on the board on the corrected goldens in a chain (needs the prefill
stack on the corrected pairing, or a chained run that keeps the append core's rows).

## 23. State at the hand-over (2026-11-20, 10:15 UTC)
**In hy4-kernel/dev** (each after a mock regression from a clean checkout, fused/model's logged figures compared with
dev's line by line): the shared-layout tests and a set's own rope tiles; `release()` dropping the sparse
attention's semaphores; `HY4_SCAN_FOLD`; the key-row host tests (4 commits, regression `mk8a_idx_regress`); then, as
off-by-default forms: the index-key append (`AttnLayer(full=True, append=)`, `set_keys`: section 20.2, 20.3) and the
scan's transposed query (`ScanConfig(query_rows=)`: 21.2), with `kernels/attn_idx_rows.hpp` and the host tests
(regression `mk8a_key_regress`). Board-proven: everything in 20.3 and 21.2. Nothing of this piece is running or
queued on the board; the last jobs were health checks, all passed.
**Worktrees.** `/mnt/data/zni/hy4/kernel/wt-attn`, branch hy4-kernel/attn-idx: equal to dev after the merge (work
from here). `/mnt/data/zni/hy4/kernel/wt-attn2`, branch hy4-kernel/attn-rows-dev (00669c641c5): the data-movement
stamps of the 16-row merge chains and the coordinator, mock-built, never run, NOT rebased on dev (it predates the
host fix; rebase before use). `/mnt/data/zni/hy4/kernel/wt-merge2`: the clean checkout the regressions ran from
(detached; throwaway). Branch hy4-kernel/attn-rows is fully in dev.
**What a caller of `AttnLayer(full=True)` must do** (the one place; current as of section 21.4):
- Build: `AttnLayer(full=True, append="truncate", index_query=True, ...)`; `set_weights(lw)` with a full layer's
  `LayerWeights` (the key LayerNorm goes with it); `set_cache(cfg, kv, sel=cut.table, layer)`; `set_keys(keys, rank,
  layers[, geometry, tables])` with the key store the scan reads; `set_scan(scan)` with ONE
  `Scan(ScanConfig(users=8, query_rows=True), keys, slots)` (selectors "l1"); the merge and the cut over that scan
  as in section 15. Nobody calls `Scan.set_query`.
- Several full layers on one AttnLayer: a `LayerSet` per layer (`set_weights(lw, free=False)`, `set_key_rank(rank)`,
  `layer_set()`); it carries the layer's key LayerNorm and rank. The scan of layer L is `scan.descriptor(slots=[user x
  layers + rank(L) ...])` (with frame tables: `rank=`) over the same Scan's tensors: one query tensor, one step
  tensor, one survivor tensor for all full layers (`test_idx_query.py test_sets`).
- Per pass, from the host, before the trace: the positions (`set_positions`; 0xFFFFFFFF = idle row), the RoPE tiles
  of those positions (`set_rope` with `tt/frames.py rope_tables`: the pairing is the process's), the scan's context
  lengths (`scan.set_contexts`: position + 1, a query sees the key of its own position; 0 for an idle row; the
  centre stays 0), the frames of the positions mapped in both stores' tables. `set_contexts` rewrites the whole
  step pages from the host's copy: it belongs before P1, never between P1 and the scan.
- Per step, back to back under one trace on every chip: P1 | scan | merge | cut | P2. P1 writes the row and the key
  of the step's own position into the stores and the query tiles and multipliers into the scan's tensors; all of
  it has drained on a chip before that chip's P1 ends. A shared layer after it reads the same `cut.table`.
- After a run that left a status (a late arrival: word 18 of core (11, 2) on a chip): `reset()` before the next
  launch; the counts of the arrivals that came late are in the words.
- Limits: 8 token rows (16: rung (c)); one row a conversation (blocks: the key writer groups rows of a block, the
  scan's per-row chains over one slot and the per-row visible length are open); the idx cores (11, 2..5), the append
  core (11, 0) and the key core (11, 1) are P1's on a full layer; L1 as the mock gives it (P1 of a full layer with
  everything: worst core 751,488 of 1,427,520 B beside one scan).
**Next at the hand-over (done or carried on in section 24)** (sections 21.3, 19): (1) 21.3 steps 1 to 4: the pre hub's rope tiles and index tiles under
a define, the Xa idx op and chip 22's op (parse-only first), `attn_idx_dm.cpp` on (11, 2) writing `Scan.qt` and the
step pages, the one-chip rung with the scan behind P1, pair, 32 chips, then `test_full.py` with a full layer's P1
and nothing from the host, exact ids against the host's cut, on the corrected goldens' P3000 case where the
reference is compared; (2) rung (c), P1 at 16 rows; (3) blocks (the key writer already groups rows by block; the
scan's k + 1 chains and the visible-length cut per row are the open parts); (4) the interleaved merge chains (take
wt-attn2's stamps first; the coordinator must become a polled loop with the merge kernel).
**Findings for other pieces:** the prefill indexer's key LayerNorm uses epsilon 1e-6, the reference 1e-5 (20.2);
"custom_mm" (LoFi) projections give q_a a gain of 0.985 against exact arithmetic on the stored weights (log
`mk7_final_board_1`; the model piece runs "recommended"); a Float32 DEST under SyncHalf holds 4 tiles (RULES.md).

## 24. State at the hand-back (2026-11-20, 13:35 UTC)
**In hy4-kernel/dev**, each as an off-by-default form after a mock regression from a clean checkout (fused/model's
logged lines equal dev's):
- 168f41c56ed + 6706573de4c: the index query on the chips (21.4); the full-indexer half as one traced unit with
  nothing of the selection from the host; `LayerSet` key fields; `Scan.descriptor(slots=, rank=)`. Regression
  `mk8a_query_regress` (337 passed).
- 27fbcdc9f9e: the fixed merge order of X4 (19.14), `AttnLayer(fixed_order=True)`: the model piece's configuration
  of record (lead), this piece's default unchanged. Regression `mk8a_order_regress` (315 passed).
Nothing of this piece is running or queued on the board; the last jobs were health checks, all passed.
**Worktrees.** `/mnt/data/zni/hy4/kernel/wt-attn`, branch hy4-kernel/attn-next = dev's head at the hand-back, clean
(work from here, a new branch per item; hy4-kernel/attn-query and hy4-kernel/attn-order are fully in dev). `/mnt/data/zni/hy4/kernel/wt-attn2`,
branch hy4-kernel/attn-rows-dev (00669c641c5): the 16-row data-movement stamps, mock-built, never run, NOT rebased.
**Next, in this order (lead):**
1. Rung (c): P1 at 16 rows, with the true alternation of the 8-row and the 16-row step on one arena (19.x). For the
   index query at 16 rows, what is a parameter and what is not: `Layout.idx_*` and `attn_idx_rows.hpp` take the row
   tile's size (the header is host-tested for 16 rows) and `attn_idx_dm.cpp` takes `rows`; but `_p1_chip`'s two ops,
   `idx_prefill` and `read_idx` use the 8-row ROW_TILE, `_idx_chip` asserts 8 rows = 4 cores x 2 processors (16 rows:
   two rows a processor, 17 us by the measured 8.3 us a row, still inside the window, or 8 idx cores), the pre hub's
   staging offset HY4A_XA_IDX_TILE = 12 row tiles holds at 16 rows (the staging is 16,384 B there), and a scan
   launch takes 8 users' pages. When stamps are taken in the layer's trace: 19.14's open question.
2. The scan's centre (21.5): measured on real keys at an AgentX length first, then built (the hub core writes it,
   the reader reads it; the failure mode named there gets its status and a deliberate run).
3. Blocks (19.2). 4. The interleaved chains in the fixed-order-per-chain form (19.12 to 19.14; wt-attn2's stamps
   first, rebased).
**Open, in view:** the chained full-indexer form at 16 rows does not fit in L1 (19.8); `AttnLayer.release()` leaves
384 B per layer (19.13); the query's 6.9 us and the appends' 3.3 us on the traced P1 are launch and sender ops, not
work on the critical path: a leaner program (the idx kernels as one group with the key core's, fewer ops) is the
place to look if P1 of a full layer matters; no own position reached a final table in the AgentX test's random
keys (the golden case shows it); the corrected goldens stop at 3,005 positions.

## 25. State at the pause (2026-11-20, 15:00 to 16:30 UTC; the project owner paused the work; no board job since)
**In hy4-kernel/dev** (landed during the pause at the lead's word, mock only): on top of beadae2e035, one commit an
item: 1af17042d0d fused/sparse_mla `layout.selection_table_frames` (host-tested); 75387cb318e rung (c): P1 at 16 rows
(fused/ihc_site `View`, `NormOut.block` / HY4_IHC_ROW_BLOCK, the fetch stamps HY4_IHC_FETCH_STAMPS; layer_attn
`AttnLayer(rows=16)` P1, the latent append at 16 rows, the tests); and the commit that holds this section (the
scan's centre measured, the host scripts, this file). Regression before it: from a clean checkout of dev
ef12abf6ab0 with the three commits, one mock session over fused/model, collective, projections, sparse_mla,
layer_attn, indexer_scan and ihc_site (log `mk8a_p1r16_regress`): fused/model's 249 logged lines equal dev's own
(`mk8a_p1r16_regress_base`) once wall-clock figures, source line numbers in labels and the print order of one set of
addresses are masked; 503 passed, 49 skipped; the 148 failures were all fused/ihc_site's cases finding the mock's
L1 full (dev's own behaviour in a mixed session: fused/model's host-write registry stayed installed and held every
L1 tensor written from the host; fixed in dev by beadae2e035; fused/ihc_site alone from the same checkout: 250
passed, `mk8a_p1r16_regress_ihc`). Then the three commits replayed onto beadae2e035 without a conflict and one more
mock session on that tree with fused/model's test_mock.py, layer_attn and ihc_site together (log
`mk8a_p1r16_regress2`): 460 passed, 18 skipped, no failure, ihc_site's cases among them. (A control on dev
ef12abf6ab0, `test_p2.py` then ihc_site in one session without fused/model, `mk8a_p1r16_regress_base_p2_ihc`: 312
passed, 1 skipped: the 16-row mock cases of test_p2.py that return without releasing their layer are not a second
holder of L1.) Default text of the three changed kernels identical to dev's
with their switches off.
**Only in worktrees** (all local, nothing pushed):
- `/mnt/data/zni/hy4/kernel/wt-attn`, branch `hy4-kernel/attn-p1r16` (based on 9993a7f687d, NOT rebased): the
  session's work-in-progress commits; what it has that dev has not: the BF16 form of fn^T, `tests/test_block.py`
  with the `slot_of` hook and `**kw` in `tests/test_full.py`, `tests/test_full16_mock.py`. Take those files from
  its tip onto a new branch from dev; everything else of it is in dev.
- `/mnt/data/zni/hy4/kernel/wt-reg-new`, branch `hy4-kernel/attn-p1r16-land`: what was landed (equal to dev).
- `/mnt/data/zni/hy4/kernel/wt-reg-base`: a clean checkout of dev at ef12abf6ab0 (detached; throwaway).
- `/mnt/data/zni/hy4/kernel/wt-attn2`, branch `hy4-kernel/attn-rows-dev` (00669c641c5): untouched (item 4's stamps).
**Built and proven on the board this session** (19.15; every job at its first run, no timeout, health checks after
each): P1 at 16 rows, the latent append at 16 rows and the 16-row step on 1, 2 and 32 chips; the scribble check;
the alternation of the 8-row and the 16-row step bit for bit, also as one trace; the latency by live rows in both
merge orders; the site's fetch stamps. Measured on the host: the scan's centre (21.6: closed, nothing to build).
**Built, mock only, NEVER on the board:**
- fn^T as BF16 pages in the site table (`IhcSite(w_bf16=True)`, HY4_IHC_W_BF16 in the site's reader and COMPUTE
  kernel, default text identical with the three defines off, checked; `fused/ihc_site/tests/test_w_bf16.py`; mock
  log `mk8a_wbf16_mock`). The lead approved the note; the ladder: `test_w_bf16.py -k equal` on one chip, alone, -x,
  15 s (acceptance: y, coefficients, 1 / RMS and streams bit-equal to the fp32-table form), all_64 and the P2
  solo after it; then `-k time` (the three forms as traces, the fetch stamps of both table forms); report the
  site's time to the lead BEFORE going further; P1 solo and 32 chips at 8 rows, then 16, only if it is faster (the
  SrcA copies of 48 pages a core under about 10 us); `AttnLayer` has no switch for it yet (`SITE` / `SITE2` take
  `w_bf16` through `IhcSite(**SITE)`; the table's dtype follows the site). If it loses: say what a block copy of 4
  pages in one unpacker run would need. Its first board job was queued behind another owner's job at the pause and
  was cancelled before it started (no log exists).
- `tests/test_block.py` (19.16) with the `slot_of` hook and `**kw` in `tests/test_full.py`: mock-built (log
  `mk8a_block_mock`); one chip (`-k "rung and solo"`), then 32 chips, each with a note to the lead first (every
  kernel form in it has run; new are four token rows on one frame table in both readers, the appends and the scan).
- `tests/test_full16_mock.py`: written, never run (19.17).
**What was running at the pause and how it ended:** no board job of this piece was running; the last ones were the
three step-latency jobs (`mk8a_step16_latency_fixed`, `_stamps`, `_stamps_fixed`), each followed by a passing P2 solo
and 32-chip collective test. The queued BF16 job was cancelled by its own pids while it waited for the lock.
**Order of what remains (lead, 2026-11-20):**
1. (done: rung (c) is in dev.)
2. The BF16 fn^T form on the board by its ladder; the site's time to the lead; then remedy 1 of 19.15 (the second
   site reading the first's L1 copy) looked at again with the BF16 fetch as the baseline.
3. The block test on the board with its note (19.16); its results into 19.16; then into dev with the regression.
4. The interleaved merge chains in the fixed-order-per-chain form (19.12 to 19.14): cherry-pick 00669c641c5 (the
   data-movement stamps) onto dev first; the scheduler's host check over every arrival order before any board run;
   the figure to beat is the first row of the second sub-pass: 26.8 us in the step (19.15), 25.4 in P2 alone.
5. The design section for the full-indexer layer at 16 rows (19.17's notes; L1 from the mock; no build before
   the lead answers).
Smaller things in view: the key append and the index query at 16 rows (19.15's table); the post-mix at 16 rows
(19.15); the query hub's word copy of the RoPE tiles (3.4 us at 8 rows, 6.9 at 16, on P1's path: a NoC read);
`AttnLayer.release()`'s 384 B (19.13).
