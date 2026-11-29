# sparse_kv_dispatch_2d: plan (v2, after review)

A new op pair that replaces the sparse MLA KV push (`sparse_kv_push` + most of `sparse_push_plan`). It moves the KV rows
the current chunk's top-k selected to the chips that need them, over a store-and-forward tree modelled on
`sparse_dispatch_2d` (#64987, on main).

Rows land in the existing full-size gather buffer at the **same owner-major page HBAG writes**, so sparse SDPA runs
unchanged on the gather path's call (block-cyclic remap of the natural top-k indices). HBAG and dispatch then fill one
buffer in one layout, and a per-layer cutoff can pick either inside one trace.

Branch: `pjosipovic/topk-push-experiment`. Mesh: Blackhole Galaxy 8x4, FABRIC_2D_TORUS_XY (the op also supports
torus-Y-only and open meshes, as dispatch does), 2 links per neighbour direction at 25 GB/s each. KV row: 704 B.
Cache: block-cyclic, 160-row blocks.
- Owner of row `g`: `(g / 160) % 32`.
- Owner-major page of `g`: `owner * (max_rows / 32) + (g / 160 / 32) * 160 + g % 160`. This is the dense-page formula
  in `sparse_push_plan_work.hpp` and the layout `sparse_sdpa`'s block-cyclic remap reads.

Review log: v1 reviewed by a separate Claude Code instance and Codex gpt-6.2-astra (medium). Their blockers and
majors are folded in below and listed in section 8.

## 1. Goal and north star

The target is the Ethernet roofline, computed per layer from real top-k. The op must beat `high_bw_all_gather` (HBAG)
by a large margin wherever it is used, on both models.

Today's numbers (serial runs, real 1M prompts, per layer per 5k chunk):
- **HBAG:** 4.38 ms (K3.1) and 4.25 ms (GLM) at 1M. Its floor is per-chip ingress: KV x 31/32 x 704 B / 200 GB/s =
  1.07 ms at 312k and 3.56 ms at 1M. It runs at about 81% of that floor.
- **Today's push:** K3.1 measures 1.07-2.81 ms at 1M, on its modelled unicast roofline. GLM L62 measures about 1.4 ms
  against a 0.91 ms unicast roofline; the Y links forward about 13 of 25 GB/s. So GLM still has a push-efficiency gap
  on top of the routing gap.
- **Traffic:** it grows with KV until each chip receives 160 queries x 2048 = 327,680 rows, then it is capped. Real 1M
  layers need 0.25-4.6 M deliveries per chunk, against 32.4 M for the gather. Explainer:
  https://claude.ai/artifact/SrXsxNLv8uFweyqPaYpyp4

## 2. Rooflines and targets

### 2.1 Roofline formulas

| quantity | formula | notes |
|---|---|---|
| tree link roofline | `max over directed neighbour pairs of rows_on_pair x 704 B / 50 GB/s` | assumes even striping over the pair's 2 links; Phase 1 also reports the busiest physical link |
| transit ingress floor | `max over chips of rows landing on the chip (needed + relayed) x 704 B / 200 GB/s` | the real ingress bound for a given routing |
| needed-only ingress floor | `max over chips of foreign rows needed x 704 B / 200 GB/s` | lower bound for any routing |
| HBAG floor | `KV x 31/32 x 704 B / 200 GB/s` | 1.07 ms @312k, 3.56 ms @1M |
| per-packet issue | `packets on the busiest port / packets per us per sender` | Phase 0 measures packets/us at the production payload |
| relay DRAM | `(rows landed + rows read back + owner reads) x 704 B / sustained scattered DRAM BW` | Phase 0 measures it with 8 ports active |
| planner | bitmap build (Q x K indices), exchange (~128 KB per chip each way), mask transpose, own lists | fixed capacity plus active-prefix terms; Phase 2 measures each |

`tools/roofline.py <dump dir> <8x4|4x4|4x4rr>` computes the per-layer numbers with `sparse_dispatch_2d`'s routing
(`tools/kvd2d_routing.py`, exact per-row hash). It reports unicast, tree per neighbour pair and per physical link,
transit and needed ingress, the HBAG floor and the deepest tree. The first version broke ring ties one way (about 25%
pessimistic); this one does not. Results: `tools/roofline_real_topk_<topology>.jsonl`. Every perf number in this plan
is read against it, as `measured / roofline` per layer and KV.

### 2.2 Per-layer rooflines on real top-k (per 5k chunk, ties split)

| case | foreign rows, busiest chip | unicast (today's push model) | tree (min-edge, hash ties) | transit ingress floor | needed ingress floor | HBAG floor / measured | tree vs HBAG floor |
|---|---|---|---|---|---|---|---|
| K3.1 312k, DSA #0-#4 | 31k-89k | 0.44-1.29 ms | **0.18-0.44 ms** | 0.16-0.41 ms | 0.11-0.31 ms | 1.07 / ~1.33 ms | 2.4-6.0x |
| K3.1 1M, DSA #0-#4 | 64k-159k | 0.92-2.26 ms (measured 1.07-2.81) | **0.37-0.96 ms** | 0.33-0.86 ms | 0.23-0.56 ms | 3.56 / 4.38 ms | 3.7-9.6x |
| GLM 1M, L6 / L14 / L30 | 9k-14k | 0.15-0.23 ms | **0.055-0.10 ms** | 0.04-0.08 ms | 0.03-0.05 ms | 3.56 / 4.25 ms | 34-65x |
| GLM 1M, L46 / L62 / L74 | 35k-54k | 0.49-0.74 ms (L62 measured ~1.4) | **0.19-0.27 ms** | 0.17-0.26 ms | 0.12-0.19 ms | 3.56 / 4.25 ms | 13-19x |

Per layer, from `roofline_real_topk_8x4.jsonl`: K3.1 1M #0..#4 tree 522 / 790 / 960 / 372 / 899 us; GLM 1M L62 274 us, L14 59 us.
The deepest tree is 8 hops (GMAX = 9 is the protocol's bound); the busiest physical link carries half its pair's
rows (the two links split evenly by hash). Relays raise the busiest chip's landed rows 10-55% over its needed rows, which
is why the transit floor sits above the needed floor.

GLM 312k has no real staged top-k (only the last 1M chunk is staged). Rescaled indices are synthetic and are not used
for targets.

### 2.2a Rooflines per stage topology

The op supports every stage topology in use: per-axis wrap flags as in dispatch, and GMAX = (C - 1) + (R - 1) - 1.

| topology | chips | chunk per stage | queries per chip | GMAX | deepest tree seen |
|---|---|---|---|---|---|
| 8x4, ring X + ring Y (FABRIC_2D_TORUS_XY, today's CI legs) | 32 | 5120 | 160 | 9 | 8 hops |
| 4x4 tray half, ring X + line Y (`single_bh_galaxy_2x4x4`, two stages per galaxy) | 16 | 2560 | 160 | 5 | 5 hops |
| 4x4, ring X + ring Y (the 4x4 torus being worked on separately) | 16 | 2560 | 160 | 5 | 4 hops |

**Per layer, per stage chunk**, on real top-k. For 4x4, the query sets of 16 chips of the same 1M traces stand in for
one stage's 2560-token chunk; owners are 16 in row-major order. All columns are ranges over K3.1 DSA #0-#4, or over
GLM L6/14/30/46/62/74.

| case | topology | unicast | **tree** | transit floor | needed floor | HBAG floor | tree vs HBAG floor |
|---|---|---|---|---|---|---|---|
| K3.1 312k | 8x4 ring-ring | 0.44-1.29 ms | **0.18-0.44 ms** | 0.16-0.41 | 0.11-0.31 | 1.07 ms | 2.4-6.0x |
| K3.1 312k | 4x4 ring X, line Y | 0.46-1.30 ms | **0.21-0.59 ms** | 0.17-0.47 | 0.14-0.41 | 1.37 ms | 2.3-6.5x |
| K3.1 312k | 4x4 ring-ring | 0.23-0.65 ms | **0.15-0.39 ms** | 0.14-0.37 | 0.11-0.31 | 1.03 ms | 2.7-7.1x |
| K3.1 1M | 8x4 ring-ring | 0.92-2.26 ms | **0.37-0.96 ms** | 0.33-0.86 | 0.23-0.56 | 3.56 ms | 3.7-9.6x |
| K3.1 1M | 4x4 ring X, line Y | 0.83-2.23 ms | **0.43-1.21 ms** | 0.34-0.88 | 0.28-0.65 | 4.60 ms | 3.8-10.6x |
| K3.1 1M | 4x4 ring-ring | 0.44-1.17 ms | **0.28-0.76 ms** | 0.26-0.72 | 0.21-0.55 | 3.45 ms | 4.5-12.3x |
| GLM 1M | 8x4 ring-ring | 0.15-0.74 ms | **0.055-0.27 ms** | 0.04-0.26 | 0.03-0.19 | 3.56 ms | 13-65x |
| GLM 1M | 4x4 ring X, line Y | 0.13-0.67 ms | **0.054-0.35 ms** | 0.05-0.28 | 0.04-0.23 | 4.60 ms | 13-85x |
| GLM 1M | 4x4 ring-ring | 0.07-0.36 ms | **0.044-0.26 ms** | 0.04-0.22 | 0.03-0.17 | 3.45 ms | 13-78x |

Notes:
- **Line Y:** the line-Y edge rows have 3 neighbours (150 GB/s ingress), so that topology's HBAG floor is 4.6 ms at
  1M. The tree pays for the missing wrap too: worst K3.1 layer 1.21 ms against 0.76 ms on ring-ring.
- **Per-token cost:** a 4x4 stage chunk carries half the tokens of an 8x4 chunk at the same queries per chip. Per-layer
  traffic per chunk is about the same, so per token it is about 2x. But each 4x4 stage holds half the layers, and two
  stages run as a pipeline, so per-token totals per galaxy are comparable.
- **Data:** files `push_experiment/tools/roofline_real_topk*.jsonl` (8x4, 4x4, 4x4rr); tool `roofline.py <dir> <8x4|4x4|4x4rr|8x4y>`.

### 2.3 Targets

Three times are reported separately:
- **traversal:** fence to END(GMAX);
- **whole op:** plan + traverse, device time;
- **exposed:** host-observed time the layer waits for the push.

| item | Phase 3 target (hash tree) | Phase 5 target (balanced) | stretch |
|---|---|---|---|
| Phase 0: useful landed GB/s per link, 704 B rows, production payload | >= 22 GB/s (88% of 25) | | 24 GB/s |
| Phase 0: saturated relay, 4 dirs x 2 links full duplex | >= 160 GB/s landed + forwarded per chip, no DRAM or NoC limit below that | | 180 GB/s |
| plan op, per call at 1M (K3.1 and GLM full layers; cached for GLM shared layers) | <= 60 us | <= 40 us | 30 us |
| fixed traversal cost (fence + END(GMAX) drain + launch), empty plan | <= 30 us | <= 20 us | 15 us |
| traversal vs its own roofline, every layer and KV | <= 1.25 x tree roofline | <= 1.25 x transit floor of the shipped routing | 1.1 x |
| K3.1 1M traversal, worst layer (#2) | <= 1.2 ms | <= 0.8 ms | 0.65 ms |
| K3.1 312k traversal, worst layer | <= 0.55 ms | <= 0.45 ms | 0.38 ms |
| GLM 1M traversal, L62 / L14 | <= 0.35 / 0.08 ms | <= 0.3 / 0.06 ms | 0.25 / 0.05 ms |
| whole op vs HBAG measured, K3.1 | >= 2x at 312k, >= 3.5x at 1M | >= 2.5x at 312k, >= 5x at 1M | 6x at 1M |
| whole op vs HBAG measured, GLM 1M | >= 10x on every layer | >= 12x | |
| below 312k | never slower than HBAG at KV >= 2 slabs; below that the per-layer cutoff picks the faster | same | |
| end to end, CI 1M (exposed time) | K3.1 L24 SC1 and GLM SC1 @1020k tok/s >= current branch +5% | +8% | +10% |
| per topology, Phase 3, worst layer at 1M | K3.1: 8x4 <= 1.2 ms, 4x4 line-Y <= 1.5 ms, 4x4 ring-ring <= 0.95 ms. GLM L62: <= 0.35 / 0.44 / 0.32 ms | Phase 5: <= 1.25 x transit floor | |
| correctness | needed-row bytes exact vs torch and vs the HBAG path; SDPA output equal; determinism soak 14x6/6; sparse MLA gate 5x6/6 | same | |

Scaling to verify in Phase 4: traversal time tracks the per-layer tree roofline (sublinear in KV, capped when each
chip receives 327,680 rows), not KV. Every measurement is reported as `measured / roofline` per layer and KV.

## 3. Key facts that shape the design

- **Routes are almost unique per row.** Consecutive rows with identical destination masks: 1.0-1.3 rows per run.
  - Rows can be reordered, and different masks can share one multicast leg, so this alone doesn't rule out multicast.
    Phase 0 benchmarks a multicast hybrid (section 6).
  - A one-hop unicast packet to a neighbour can carry any rows going there.
- **Packet size.**
  - Issue rate: 704 B rows need many rows per packet to hold 25 GB/s per link. Phase 0 measures packets/us.
  - Payload: the default fabric payload is 4,352 B (6 rows). The BH max is about 15 KB, and model runners raise it
    (GLM 6,144 B).
  - Hence `B <= payload / (704 + entry bytes)`. Phase 0 runs with the production fabric config.
- **Fan-out:** mean 4-9 targets per sent row; most rows go to 1-4 chips. A few rows go to all 31 chips (hot rows).
- **Tree depth:** with dispatch's span rule (fewest edges, then the shallowest cover), trees on 8x4 reach depth 8,
  and 6 on 4x4. GMAX = (C - 1) + (R - 1) - 1 (9 on 8x4, 5 on 4x4) is the protocol's bound, as in dispatch.
- **Layout rule:** `max_rows % (N x stripe) == 0` (whole slabs), or owner-major pages collide.

## 4. Design

### 4.1 Interface

v1 is one op, `sparse_kv_dispatch`, that takes the existing plan op's owner-major table (the need bitmaps) and does the
slice exchange, the masks and the traversal. Splitting the exchange + masks into a cacheable plan op for GLM's shared
layers is a Phase 4/5 item (GLM's 57 shared layers reuse the full layer's top-k, so the exchange and masks repeat).

```
ttnn.experimental.sparse_kv_dispatch(
    input_tensor,     # the KV cache storage (source rows; trace-safe slot select as the push and HBAG take it)
    output_tensor,    # the full-size gather buffer, owner-major pages, filled in place
    table,            # this chip's owner-major plan table (sparse_push_plan owner_major, dense_below 0)
    inbox,            # N slots, as push v2
    scratch,          # DRAM: own-row lists and onward queues (see 4.3)
    *, stripe_chunk, max_rows, semaphores (fence, arrived, credit, inbox; persistent, left at zero),
    rows_per_packet, landing_slots, num_links, core_grid, batch slot args)
```

- **Plan requirement:** the table must come from a plan without a dense threshold (a dense plan rewrites only slot 0's
  header in owner-major mode).
- **Landing contract:**
  - When the op ends on chip `i`, every row chip `i` needs is at its owner-major page on chip `i`. That includes the
    rows `i` owns, copied locally.
  - Relays may also write rows they don't need, at their own pages. Harmless, but tests compare only needed rows.
  - The op is a barrier.

### 4.2 Plan part

1. **Need bitmap.** The existing `sparse_push_plan` (owner-major, dense_below 0) builds it. Its rank/rewrite work is
   wasted here; a bitmap-only flag is a Phase 5 item.
2. **Slice exchange to owners.** As push v2: each chip sends owner `o` its slot `o` (header + bitmap words of `o`'s
   blocks) into `o`'s inbox slot `my_rank`, with a fused write + inc on `o`'s inbox word, multi-hop over the fabric
   (the first hop picks the port). Slices larger than the payload go in several packets, the last one fused.
   - **Why the inbox is free when a slice lands:** a chip sends slices only after starting this call, so after its
     previous call ended. A call ends on a chip only after END(GMAX) from every input, and END(GMAX) depends on END(0)
     of every chip within GMAX + 1 hops, which covers the mesh (diameter 6 on 8x4, 5 on 4x4 line-Y). END(0) comes after
     a chip's mask phase, so every inbox's previous reads are done.
3. **Masks.** The port cores split the owner's blocks. Per word of 32 rows, the 32 slices' words are transposed into
   a destination mask per row (only rows some chip needs). The owner copies the rows it needs itself to `output`.
4. **Route words** per own row with a foreign mask: mask (32 bits), order, link. Ring ties use the row hash (bit 30 on
   every leg, bit 31 for the order, bit 29 for the link), the same rule as `sparse_dispatch_2d`'s `span_entry`; the
   tools use one Python port of it (`tools/kvd2d_routing.py`). Each row's first-hop ports at the owner get an own-list
   entry (8 B, the queue entry format) in DRAM, one list per (port, producing core).
5. **Hot rows (Phase 5 option).** Rows needed by at least F chips (e.g. 24 of 31) can move to a small HBAG of their
   blocks instead. Both paths land in the same layout, so the hybrid is cheap.

### 4.3 Traversal: hop-by-hop store-and-forward with packed hops

Per chip, per direction with a neighbour and per link, there is a **port core** (fixed index `link x 4 + direction`,
E/W/N/S, so the same logical core faces the same way on every chip):
- **sender** (BRISC): owns a direct fabric connection to the neighbour that way (no mux); also does the exchange and
  mask work of 4.2;
- **unpacker** (NCRISC): takes the packets that same neighbour sends here into this core's landing ring, and its
  credits go back through this core's sender (same connection, reverse traffic).

**Wire layout (one landing slot = one packet).**
- Header, 16 B: word 0 the number of entries, word 1 the number of rows.
- Entries, 8 B each: word 0 = `row (22 bits) | hops left << 22 (3 bits) | generation << 25 (4 bits) | order << 29 |
  END << 31`; word 1 = the destination mask. An END entry is `END | generation << 25`.
- Rows, 704 B each, in entry order (END entries carry no row), starting at `align64(16 + 8 B)`: Blackhole DRAM <-> L1
  transfers need 64 B alignment, and every L1 buffer the kernels move rows through starts 64 B aligned.
- `B` = the most rows with `align64(16 + 8 B) + B x 704 <= payload`: 8 at GLM's 6,144 B payload. Slot stride rounded
  to 64 B.

**Landing ring.**
- **Where:** a CB of the port core's L1 (the program's first CB, so the same address on every chip), `slots` slots.
- **Single destination:** a fabric write needs a contiguous destination, so a packet lands in one L1 slot, never in
  scattered DRAM pages.

**Per-port sequence (the ordering contract).**
1. **Fence:** the sender increments the neighbour's opposite port's `fence` word, waits for its own, and takes it back
   to zero. Only then does it send packets, so the neighbour's landing ring and words belong to this call.
2. **Sender:** fill a packet from its input queues (forwarded entries first), then its own list. Read rows from
   `output` (forwarded) or the KV cache slot (own rows) into L1, barrier, then send one fused write + inc (flush) into
   landing slot `sent % slots` of the neighbour and its `arrived` word.
3. **Unpacker:** sees `arrived` rise and processes every slot that has arrived as one batch:
   - (a) writes each row to its owner-major page in `output`;
   - (b) writes the onward entries (continue / turn + / turn -) into the consumer queues' DRAM; one
     `noc_async_write_barrier` then covers (a) and (b);
   - (c) only then raises each consumer queue's tail (a local semaphore on the consumer core); a consumer reads entries
     only below the tail it sees;
   - (d) frees the slot by raising its `credit_out` word.
4. **Credit return:** the sender sends `credit_out - returned` to the neighbour's `credit` word when at least
   min(4, landing slots) are owed (at the start of every pass and after every packet it builds), and all of them
   whenever it would wait or idle (no free landing slot, nothing ready, waiting for its own lists, done). Its only
   other waits (the fence, the slice exchange) do not depend on credits.
5. **Lanes:** a port is (lane, direction); every hop of a row stays on its lane, so lanes are independent instances
   of this protocol. Lanes sharing a link share its mux and router FIFO; that cannot deadlock because the router
   only ever forwards into landing slots the receiving lane has already credited, so the shared FIFO always drains.

**Progress invariant (deadlock freedom).**
- No loop ever blocks on a remote event while it holds work that frees a remote resource.
  - The unpacker waits only on `arrived` and its own local writes, never on a queue or a CB a sender fills.
  - A sender out of credits keeps polling and keeps returning credits.
- Landing slots free after local writes, so ring occupancy never depends on the next hop.
- **Onward queues** live in DRAM: one single-producer queue per (port, input stream, link). The producer is the
  unpacker of that link only; an unpacker must never write another link's queues (the model caught exactly that bug,
  as an END leaking across links). Each holds at most `max_rows + GMAX + 1` entries: a row crosses a directed link at
  most once, plus one END per generation. v1 uses 8 B entries on every stream: (max_rows + 10) x 8 B x 3 streams x 8
  ports, about 200 MB per chip at 1M. No counts, all-reduce or fallback are needed.
- **The host model checks this** (`tools/kvd2d_model.py`): bounded fabric FIFOs, separate visibility steps (row writes,
  barrier, entry writes, barrier, tail), one-way traffic with lagging reverse ports, slots = 1 and B = 1, two calls over
  persistent words with staggered starts, and three broken variants that must fail (tail before the barrier: reads an
  unwritten entry; no credit return while waiting: deadlock; a credit batch of 4 never drained with fewer slots:
  deadlock).

**Completion (END generations, from dispatch).**
- A sender emits END(g) on every outgoing stream after its own rows, and after every input delivered END(g - 1),
  behind all work the input covered.
- A port's sending side is done when END(GMAX) is out and every input delivered END(GMAX).
- **Leaving cleanly:**
  - The unpacker is done after it processed a slot holding END(GMAX); it subtracts what it processed from `arrived`.
  - The sender leaves only when its own core's unpacker is done, every credit it owes is returned, and `credit` equals
    the slots it sent; then it subtracts them. Otherwise the upstream sender's last credit never arrives and it hangs.
  - Every persistent word is zero between calls, which trace replay requires.

### 4.4 Routing choices

- **Phase 3:** dispatch's tree: fewest edges, then shallowest, ties (order, ring direction, link) by row hash.
- **Phase 5:** balanced choices toward the transit ingress floor. Owners only know their own rows, so the balance uses
  a static per-link weight (uniform-traffic load) plus the hash. The global oracle (greedy over all rows, offline)
  bounds what owner-local balancing can get. Ship it only if the simulation beats the hash tree by at least 1.2x on the
  busiest link.

### 4.5 Integration (mla.py)

- **Full layers (K3.1 and GLM):** top-k → plan → dispatch → SDPA on the gather path's call. Keep the per-layer cutoff,
  decided from device metadata in one trace:
  - below it: today's overlapped HBAG beside top-k;
  - above it: dispatch.
  - Expect the cutoffs to drop a lot. Sweep both sides of each cutoff on one captured trace, per layer, for full and
    shared layers separately.
- **GLM shared layers:** cached plan → dispatch → SDPA.
  - **Prefetch:** today's next-layer PREFIX prefetch writes a separate compact parity buffer while the current SDPA
    reads. Dispatching into the shared gather buffer in place would race the current SDPA.
  - Phase 4 compares (a) serial dispatch into the shared buffer, no prefetch, with (b) a second full-size buffer (750 MB
    per chip at 1M, only where DRAM allows), prefetch on its own sub-device grid with its own rings, words and buffer.
  - Keep today's stage-local slot guard, the disjoint sub-device grids and the manager join.
- **Top-k overlap:** dispatch needs final top-k, so its overlap partner is the Q/KV stems, at most ~0.42 ms. Realising
  that needs a restricted-grid schedule; it is optional, after Phase 4.
- **Traces:**
  - The program hash covers topology, links, port placement, layout, ring and queue capacities and the packet config.
  - On a cache hit every tensor, persistent word and backed CB is rebound (dispatch's `write_program_addresses`).
  - Chunk start and slot come from metadata tensors.

## 5. Build, test, debug (every phase)

- **Build:** `./build_metal.sh --release` only. Never edit headers while a build runs.
- **Tests:** `scripts/run_safe_pytest.sh <test>` only. Device tests cover 8x4 torus XY, and 4x4 tray halves (ring X,
  line Y) where the host allows; 4x4 ring-ring once that fabric config is available.
  - Perf runs use `TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR` with `TT_METAL_ENV` unset.
  - Perf gates are host-observed or serial RT-profiler only; the RT profiler can't time sub-device overlap.
- **Hangs:** debug with tt-triage. Read `generated/tt-triage/triage.csv` callstacks and semaphores first; then DPRINT.
  No manual `tt-smi -r`. Before any reset, run `check_dram_health`.
- **Test order:** cheap first. Host model, then unit tests on synthetic top-k, then the staged real top-k bench, then
  one full-depth model run per model. Long runs only after the key piece works.
- **Reviews:** every commit is reviewed by a separate Claude Code instance and Codex gpt-6.2-astra (medium) before the
  next phase.

## 6. Phases

**Phase 1: host model and corrected rooflines (CPU only, first).** **Done:**
- `tools/kvd2d_routing.py`: `sparse_dispatch_2d`'s span rule, ported once for every tool.
- `tools/roofline.py` + `roofline_real_topk_{8x4,4x4,4x4rr}.jsonl`: per layer unicast, tree (pair and physical link),
  transit and needed ingress, HBAG floor, deepest tree.
- `tools/kvd2d_model.py`: all cases pass on 8x4 ring-ring, 4x4 line-Y, 4x4 ring-ring and 2x4 (random, dense, empty,
  own-only, one-hot; B/slots/wire of 8/4/2, 1/1/1, 3/2/1); one-way traffic with lagging reverse ports; two calls over
  persistent words with staggered starts. The two broken variants fail as they must. Wrapped 2-chip axes are rejected.
- `tools/kvd2d_model_real.py`: real GLM L14 top-k on 8x4 lands every row, busiest pair 4,214 rows (59 us), matching
  `roofline.py`.
- **Pending:** egress and cut loads, owner-local balancing against a global oracle, queue maxima and a B / slots
  recommendation (Phase 5 inputs).

**Phase 0: transport micro-benchmarks (device).** Folded into Phase 3: the op takes rows per packet, landing slots and
links as knobs, and the staged real top-k bench measures them. The transport comparison below stays the goal.
- One saturated relay chip, full duplex on all 4 directions x 2 links at the production fabric payload. It receives
  into an L1 landing ring, scatters to owner-major DRAM pages, reads back and sends, with credits and wraparound,
  realistic fan-out, on the intended core grid.
- It measures:
  - useful landed GB/s per link and per chip;
  - router packets/s and actual packet fill;
  - credit stalls;
  - DRAM read/write throughput for scattered 704 B pages;
  - NoC contention near the Ethernet row.
- It compares four transports on staged real top-k, so the choice is measured, not argued:
  - (a) packed hop-by-hop (this plan);
  - (b) `sparse_dispatch_2d` minimally adapted: slot widened, writes straight to the final page, 2 rows per packet,
    bounded manifest windows;
  - (c) Y-line multicast + X unicast hybrid (HANDOFF: 1.57x lower busiest link on GLM L62);
  - (d) today's compact push.
- Decide: transport, B, ring_slots, cores per port. If (b) or (c) is within 15% of (a) at 1M, take the simpler one.

**Phase 2: plan part.** Exchange, masks and own lists inside the op (4.2), on the existing plan op's bitmaps. Tests:
own lists and landing equal the host model on random and real top-k (both models); empty, own-only, duplicate and
sentinel indices, the last valid row, nonzero slots.

**Phase 3: traversal op.** Est. 2-3 days. Tests:
- needed-row bytes equal torch on 8x4, with row- and slot-tagged bytes across stripe and slab boundaries, for random,
  real GLM 1M and real K3.1 top-k;
- the adversarial set from Phase 1 on device;
- 1 and 2 links, torus XY and Y-only;
- 100+ back-to-back calls and trace replays with changing chunk start, user and slot, against poisoned prior output;
- interleaved with HBAG in one trace;
- consecutive calls with a delayed unpacker and an empty second call;
- SDPA output compared against the HBAG path.

**Phase 4: integration and measurement.** Est. 1-2 days. mla.py behind `SPARSE_MLA_KV_DISPATCH=1`. Serial per-op runs
(`chainscale.py`): traversal, whole op and plan against their rooflines and HBAG, at every KV length, both models, full
depth, real prompts. Production path with cutoffs. GLM prefetch variants. CI A/B on both legs, the determinism soak
(14x6/6) and the sparse MLA gate (5x6/6).

**Phase 5: balance and tune.** Est. 1-2 days. Balanced routing, the hot-row hybrid, B, ring_slots, cores per port.
Target: the transit ingress floor.

**Phase 6: cleanup.** Remove the compact push path wherever dispatch wins. Hand-off notes.

## 7. Risks

- **Relay DRAM bandwidth** (landing writes + read-backs + owner reads at up to about 300 GB/s of scattered 704 B
  traffic on the busiest K3.1 chip at 1M). Phase 0 measures it first. The mitigations are an L1 landing ring (already
  in), forwarding straight from the landing slot when the next hop has credit (the DRAM copy still frees the slot), and
  the hot-row hybrid.
- **Issue rate at the production payload.** If one sender can't hold a link, add senders per link (several workers or
  a mux).
- **Owner-local balancing** may not close the gap to the transit floor; the oracle tells how much is left.
- **GLM prefetch memory and races:** see 4.5.
- **Planner budget:** bucket/scatter alone measured about 66 us; the plan is cached across GLM shared layers, so it
  matters mostly for K3.1 and GLM full layers.

## 8. Review log (v1 → v2)

| finding (reviewer) | fix in v2 |
|---|---|
| GMAX = 5 wrong (both) | GMAX = (C-1)+(R-1)-1 = 9 on 8x4, as dispatch; deepest real tree 8 hops (3, 4.3) |
| `output[g]` is not HBAG's layout; SDPA would read wrong rows (Codex) | land at the owner-major page; SDPA call unchanged (header, 4.1) |
| credit-return path and RISC sharing can deadlock (both) | progress invariant, credits on the reverse sender, unpacker never blocks on egress; host model checks it (4.3, 6) |
| ordering of rows, entries, credits; clean exit for trace replay (both) | option A in-band fused write + inc; explicit per-port sequence; drain credits and zero counters at exit (4.3) |
| queue sizing unsafe; owner masks can't see relay load (both) | single-producer queues sized by the provable bound `max_rows + GMAX + 1` (4.3) |
| roofline.py breaks ties one way (+25%); its gather line is wrong (Claude) | dispatch's span rule in one module; transit ingress, physical link and depth added; HBAG floor is ingress-based (2) |
| targets contradict each other (both) | traversal / whole op / exposed separated; phase-compatible targets (2.3) |
| relay DRAM traffic is not negligible; DRAM landing ring doubles it (both) | L1 landing ring; Phase 0 measures the saturated relay first (4.3, 6, 7) |
| GLM shared layers would re-plan (both) | split plan / dispatch ops; plan cached as today (4.1) |
| fabric payload default 4,352 B (both) | B from the production payload; Phase 0 runs with it (3) |
| simpler transports not ruled out (Codex) | Phase 0 compares packed hop, adapted dispatch, multicast hybrid and today's push (6) |
| GLM "already on roofline" not true (Claude) | corrected (1) |
| prefetch into the shared buffer races SDPA (Codex) | two variants measured; separate buffer, grid, rings and words for prefetch (4.5) |
| cutoffs and top-k overlap need the production chain (Codex) | per-layer device cutoffs kept; sweep on one trace; stems overlap optional (4.5) |
| fresh-buffer cache hit does not test replay (Codex) | replay tests with changing metadata, poisoned output, SDPA compare (6) |
| reuse dispatch helpers rather than fork (Claude) | shared span/tie/END helpers (4.2) |
| torus variants, 22-bit rows, entry layout (both) | specified (header, 4.3) |
| hot rows to all chips (Claude) | hot-row HBAG hybrid as a Phase 5 option (4.2) |
| Phase 1 before Phase 0 (both) | reordered (6) |

### Review log, Phase 1 commit (1c7ec8d3bd0)

| finding | fix |
|---|---|
| model, roofline and plan used three different tie rules; dispatch takes fewest edges, then shallowest, tie bit 30 on every leg (both) | `kvd2d_routing.py` ports `span_entry`; both tools import it; tables regenerated (depth 8, not 10) |
| the model made its safety properties true by construction (both) | separate visibility steps, bounded fabric FIFOs, blocking negative variants that must fail, one-way lagging ports, two calls with staggered starts |
| plan still described per-link counts / all-reduce / fallback (Claude) | removed; queues sized by the provable bound |
| queue bound ignored END entries (both) | `max_rows + GMAX + 1`, asserted on every append |
| wire layout unspecified (both) | 4.3 wire layout: 16 B header, 8 B entries, 704 B rows, B from the payload |
| publish order and clean exit missing from the plan (Claude) | 4.3 steps (a)-(d) and "leaving cleanly" |
| inbox protection pointed at a missing section; reuse across calls untested (Codex) | 4.2 step 2 argument (END(GMAX) covers the mesh); two-call model run |
| wrapped 2-chip axis broke the model (both) | rejected |
| page formula needs whole slabs (Claude) | 3 layout rule |
| Phase 1 "done" over-claimed (both) | listed what is done and what is pending |
| moved `exp_block_maxima.py` lost its fixtures (Codex) | imports `variant`, `config_only` from the DeepSeek conftest |

## 9. Status (2026-11-22)

`sparse_kv_dispatch` is implemented (sparse_kv_push/dispatch) and exact on 8x4:
- random top-k over three calls (uniform, per-chip extents after a longer call, empty), fp8 and bf16, 1 and 2 lanes a
  link; the output is poisoned before every call and only pages of needed or relayed rows may change;
- real GLM 1M top-k (L14, L62) on the checked chips.
The host model (`tools/kvd2d_model.py`) matches the kernels' batching (credits in batches of min(4, slots), drained
whenever a sender waits or idles; one barrier per unpack batch); three broken variants fail as they must.

Measured (traced, per call, real GLM 1M top-k):

| layer | v1 (8 planners, 1 lane) | 32 planners, 1 lane, 16 slots | 48 planners, 2 lanes a link | tree roofline | HBAG |
|---|---|---|---|---|---|
| L14 | 1.80 ms | 0.67 ms | 0.52 ms | 0.06 ms | ~4.25 ms |
| L62 | 6.17 ms | 2.33 ms | 1.44 ms | 0.27 ms | ~4.25 ms |

What moved it: per-requester extents and interleaved planner blocks, 16 landing slots (credit stalls gone),
multi-packet sender rounds with queue entries prefetched into L1, batched unpacking and credit returns, then lanes
(independent core pairs per direction and link, sharing the link through a fabric mux).

Where it stands: about 3x under HBAG on L62 and 8x on L14, but 5-9x over the tree roofline. Lanes beyond 2 a link
add nothing (4: 1.62 ms) and mux buffering is not the limit (2 vs 8 buffers: same); the links carry about 6 GB/s, so
it is not bandwidth. The remaining costs are the planner (about 0.4 ms on L62) and per-hop latency in the
store-and-forward pipeline (each hop: build, send, land, unpack, publish, before the next hop can start).
Next levers: overlap the planner with the start of traversal (stream own lists as they are produced), cut per-hop
latency (forward from the landing slot instead of DRAM when the next hop has credit), and the GLM shared-layer plan
reuse (the exchange and masks repeat per layer today).

## 10. Diagnosis: implementation, roofline or design? (2026-11-22, ablations)

Method: `KVD_ABL=<knob>[,<knob>=<v>]` compiles `KVD_ABL_<knob>` into every kernel (in the program hash);
`test_dispatch_ablate` runs a JSON list of configs in one bring-up (~1 min a batch), traced, real GLM 1M top-k.
Knobs: NO_ROW_READ, HDR_ONLY (no rows on the wire), NO_ROW_WRITE, NO_COPIES, EMPTY_OWN (planners emit nothing: bare
END protocol), NO_TRAVERSE (fence + exchange + planners only), SYNTH=<rows>,CHUNKS=<0|1|2|4> (synthetic transport:
rows straight from L1 to the neighbour; 0 = today's B-row L1 packet, 1 = one row a packet into a DRAM page, 2/4 =
fabric scatter into DRAM pages). `KVD_STATS=1` adds per-core phase counters (DPRINT).

### 10.1 Where L62's 1374 us goes (L14 in brackets)

| piece | L62 | L14 | knob |
|---|---|---|---|
| fixed: fence, slice exchange, planner go/read/publish | 105 | 105 | NO_TRAVERSE + EMPTY_OWN |
| planner compute (gates every sender) | 210 | 81 | NO_TRAVERSE − fixed |
| relay with no row data (entries, DRAM queues, packets, END) | 739 | 206 | no_row_data − NO_TRAVERSE |
| row bytes (DRAM read, wire, DRAM write) | 320 | 69 | default − no_row_data |
| local copies | ~0 | ~0 | NO_COPIES |

Per core (L62, stats): sender build 125–145 ns a row, "send" ~530 ns a packet (mostly the round's DRAM read barrier:
queue prefetch + rows), unpacker ~190 ns a row busy (row write + routing + DRAM queue appends). Same per-packet cost
direct (1 lane) and through the mux (2 lanes): the mux is not the per-packet cost; 4 lanes add nothing.
Port placement next to the link's Ethernet core (as sparse_dispatch_2d / HBAG): 1374 → 1304 us, exact.

### 10.2 Transport ceiling (SYNTH, direct EDM, 1 sender a link and direction, all 32 chips at once)

| packet | ns a row a link | GB/s a link | ns a packet |
|---|---|---|---|
| 8 rows (5.7 KB) into the L1 landing ring | 40 | 17.4 | 323 |
| 1 row into a DRAM page (sparse_dispatch_2d style) | 325 | 2.2 | 325 |
| scatter 2 rows into DRAM pages | 188 | 3.7 | 375 |
| scatter 4 rows into DRAM pages | 118 | 6.0 | 472 |
| 8 rows, 2 lanes through the mux | 62 | 11.4 | |
| scatter 4, 2 lanes through the mux | 60 | 11.7 | |

A link moves ~3.1 M packets/s whatever their size up to the full payload; the 50 GB/s pair (25 a link) assumed in
2.1 is ~70% achievable (17.4) and only with full packets.

Is that floor the worker or the link? (reviewers' question) Flushing only at the end: 40.3 → 38.5 ns a row. Sender
cycle split (KVD_STATS, 2500 packets): per-call headers → 463 cycles a packet, 6% waiting for an EDM slot (the worker
was the limit); headers built once (`*_set_state` / `*_with_state<DstAddr>`) → 342 cycles a packet, **56% waiting
for an EDM slot**, and the elapsed time does not move (~40 ns a row). So with a lean sender the floor is the
EDM/link: ~340 ns a 5.7 KB packet, ~17 GB/s a link at the 6144 B payload the model runs (HBAG reaches ~21 GB/s a
link at 1M). A larger fabric payload is a model-wide setting and is out of scope here.

### 10.3 Verdict

- **Roofline: optimistic, and incomplete.** Achievable transport is 40 ns a row a link (17.4 GB/s) with full
  packets, not 28; plus a fixed ~95–105 us (fence, exchange, planner sync) every call. Corrected floor with today's
  trees: L62 9.8k rows a link × 40 ns + ~95 = **~490 us**; L14 2.1k × 40 + 95 = **~180 us**. (Push today: 1673 /
  546 us including its plan.)
- **Design: the relay path is the problem.** Every hop costs software and DRAM: the unpacker writes each row and
  its onward entries to DRAM, the next sender reads both back (four DRAM trips and ~330 ns of RISC time a row a
  hop on the busiest cores, vs 40 ns of wire). The mux costs ~50% on full packets. Copying sparse_dispatch_2d
  literally (fabric writes each row into the neighbour's DRAM) is 3–8x worse at 704 B rows: the link is packet-rate
  bound, so rows must travel in full packets.
- **Implementation: secondary.** Planner gating (~260 us of sender wait), serial build/send and own-list stalls are
  real, but fixing them alone lands near ~0.8 ms on L62.
- **Coalescing:** no row crosses an edge twice (trees); 22% (L62) / 45% (L14) of edge rows share (mask, order) with
  another row on the same edge, so entries could be shared; owner-major pages on an edge are mostly not contiguous
  (runs of 1.25 / 1.38 rows), so scatter-chunk coalescing buys little.

### 10.4 Design v3 (to review): full packets, L1 relay, no mux, no DRAM queues

1. **One fabric core a (direction, link), direct EDM, next to its Ethernet core.** It only sends finished packets
   (header + entries + rows) from an L1 TX ring: per-packet work only (~323 ns a 5.7 KB packet is the link's rate).
2. **Landing slots are the relay source.** A packet lands in the receiving port's L1 ring (as today). Worker cores
   (K a link-direction, landing slots dealt round robin) route each row: if this chip needs it, one NoC write to its
   gather-buffer page; for every onward port, append the row (L1→L1 NoC write, 704 B) and its entry into that port's
   TX ring slot it is filling. No DRAM queues, no DRAM read back.
3. **Bounded L1 rings without deadlock.** TX rings are per (producer, class) single-producer rings; classes separate
   order 0 / order 1 trees and use a dateline per ring axis (Dally/Seitz), so the channel-dependency graph is acyclic.
   Landing slots free when their rows are copied out (L1 only, no downstream wait). To be proved in
   `tools/kvd2d_model.py` (bounded rings, adversarial schedule) before kernels.
4. **Own rows enter the same TX rings** from the planners as each planner finishes (no all-planner gate); END(0) after
   every planner's rows for that port are queued.
5. **Keep the fixed part small:** fence and slice exchange stay; the planner sync's 45 us slice read is next after
   the relay.

Budget at L62 per link-direction: 9.8k rows → K workers × ~150 ns a row (route + 1–3 L1 copies + gather write)
needs K ≥ 4 to stay under 40 ns a row; 8 link-directions × (1 TX + 4 workers) = 40 cores + planners.
Gate for v3: SYNTH-style microbench of steps 1+2 (relay through K workers, L1 only) reaching ≥ 80% of 17.4 GB/s.

### 10.5 Review of v3 (Claude CLI + Codex gpt-6.2-astra, 2026-11-22) and decisions

Both: direction right (direct EDM, full packets, L1 relay), but the deadlock argument is incomplete, and 10.2 did not
yet prove the floor was the link (now done, 10.2).
- **Deadlock: classes must exist end to end.** Separate TX rings are not enough: a shared landing ring blocks at its
  head and reconnects the cycle. Each class (order × dateline crossed, or hop-index g as the class: acyclic by
  construction, GMAX + 1 pools) gets its own landing pool and its own credits on the receiver; ready classes are
  served fairly. An order-0 (X first) row never turns Y→X.
- **Landing slots are not free of downstream waits**: a worker frees a slot only once its onward copies are in TX
  rings, which wait on downstream credits; the class structure is what makes this acyclic. Credits advance only over
  a contiguous completed prefix.
- **END with K workers**: END(g) leaves a port only after every input delivered END(g − 1) and every worker that
  took slots before it has drained them into TX (a fast worker must not carry END past an older row); END(0) after
  every planner's partial packets are out.
- **Land directly in the worker's L1** (the upstream sender deals slots round robin to the K workers' landing pools)
  instead of landing on the port core: a core can only write from its own L1, so a landing core would need a read and
  a write a row.
- **Pre-route at the origin** where possible (carry the onward-port set so relays only copy), and barrier gather writes
  before reporting a slot done.
- **Alternative (Claude): let the fabric relay.** Pack rows by final destination (always full packets) and send
  multi-hop unicast: no relay software. Costs unicast bytes: L62 unicast busiest link 738 us at 25 GB/s (≈1.06 ms at
  17 GB/s) vs tree 275 / 395 us. Not for the dense layers; possibly a hybrid for low fan-out rows. Parked.
- **User (2026-11-22): no DRAM in the relay, L1 only; when a class needs more buffering, use a few neighbouring cores
  as L1 SRAM banks** (L1→L1 NoC, ~hundreds of ns) rather than DRAM. Budget: 4 classes × 16 slots × 6 KB ≈ 384 KB a
  landing core (fits 1.5 MB); bank cores only add depth. DRAM traffic left: own rows from the KV cache, and one write a
  row into the gather buffer only on chips that need it.
- **User: coalescing = several rows a fabric packet when they share a hop.** Already done (B = 8 rows a packet a edge
  stream, any masks); the lever is fill: L62 busiest senders average 6.5 of 8 rows (+23% packets on a packet-rate
  bound link) because a packet closes when the input runs dry. v3: a TX slot stays open while its producer is active,
  closes early only when idle or for END. Scatter into DRAM is capped at 4 (fused: 2) chunks, another reason to keep
  rows in full L1 packets.

Next (in order): (1) extend `tools/kvd2d_model.py` with v3's bounded per-class L1 pools, K workers and END joins, and
check progress under adversarial schedules (one-slot pools, stalled branches, delayed credits); (2) relay
microbench on device (SYNTH packets relayed through K workers, L1 only) gated at ≥ 16 GB/s a link; (3) v3 kernels.

### 10.6 v3 kernel spec (model: `tools/kvd3_model.py`)

Cores per chip (placed per chip, nearest the link's Ethernet core first):
- **TX(d, l)**, 8 on a torus: BRISC owns the direct EDM connection (no mux). NCRISC idle or helps pulling.
- **W(f, l, k)**, K a (face, link), K = 4 to start: the landing side of the packets the neighbour in direction f sends on
  link l. BRISC and NCRISC split the classes (even / odd) so a core serves two classes at once.
- **Planners** P (32–48): unchanged plan part; own rows go out as class-0 staging slots in the planner's own L1.

Classes: c = the rows' hop generation, 0..GMAX (10 on 8x4, 6 on 4x4 ring-ring). Everything below is per class.

L1 per worker: landing pools `pool` slots × G classes (6 KB slots: 2 × 10 × 6 KB = 120 KB) and staging `stage` slots
per (out port, class) (3 ports × 10 × 1–2 × 6 KB ≤ 360 KB); more depth goes to neighbouring bank cores (L1, NoC).
Packet = slot: 16 B header (class, entries, END flag), B × 8 B entries, rows at align64; B = 8 at 6144 B payload.

Protocol:
1. **TX loop** (never blocks except on an EDM slot): forward owed credits (one atomic-inc packet per (worker, class)
   batch); pick a producer with a published slot of a class that has a downstream credit (round robin over producers,
   classes deepest first); NoC-read the slot into a send buffer (2–4 buffers, transaction ids: the read of packet n + 1
   overlaps the send of n); fused write + atomic inc into worker k's class pool on the neighbour (k round robin with
   credit); free the producer's staging slot (atomic inc on the producer). Close class c (END(c) to each of the K
   workers, after its last class-c packet) once every producer is done with c and none has a class-c slot published.
2. **Worker loop**: classes deepest first; for the head slot of a class: if every onward copy fits its (port, class + 1)
   staging, copy rows (local NoC writes), gather-write the rows this chip needs (DRAM), barrier, publish filled staging
   slots (atomic inc on the TX), free the landing slot (credit owed: atomic inc on TX(f, l), which forwards it). A
   blocked class is skipped, never waited on. Idle → publish partial staging slots. END(c) at a pool head → publish
   class c + 1 partials, report done(c + 1) to every TX it feeds.
3. **Planner**: own rows into class-0 staging per port as now, but published slot by slot as soon as each fills (no
   all-planner gate); done(0) after the last.

Model results so far: deadlock-free only with (a) a landing pool and credits per class, (b) staging bounded per
(port, class), (c) workers serving classes independently (deepest first, skip blocked). Checked on 8x4 torus, 4x4
line-Y and 4x4 ring-ring (random, dense, empty, one-hot; K 1–3, B 1–8, one-slot pools and staging): every needed row
lands. Negative variants caught: one shared landing pool (deadlock), lowest class first with blocking (deadlock),
END(c) before every published class-c slot is sent (a row after END). Publishing partial staging slots when idle is
only a latency rule (they are published at END anyway).

### 10.7 Review of 08c2f47149d (Claude CLI + Codex) and status

- Model (both): the staging bound ignored the open slot, planners never blocked, TX pull/free/send was one step.
  Fixed: staging counts the open slot (lazily, the rule the kernel uses: waiting + full + open <= stage), planners are
  bounded actors publishing slot by slot, TX reads a slot (in flight, still occupying the producer's staging) and
  frees and sends it in a later step, and closes a class only with nothing in flight. All positive cases pass (8x4,
  4x4 line-Y, 4x4 ring-ring; K 1–3, B 1–8, pool and stage 1–2); the three negative variants are caught.
- Test (Codex): test_dispatch_ablate now poisons the output before a checked config, asserts exactness, and skips when
  the GLM trace is not staged.
- Placement (both): placing a neighbour's cores needs its device: single-host meshes only (documented).

v3 kernels (kvd3_tx.cpp, kvd3_worker.cpp, kvd3_planner.cpp; `KVD_DESIGN=3`, knobs `KVD3=K=..,POOL=..,STAGE=..,IDLE=..`,
both hashed) are in: first exact case passed on device.

### 10.8 v3 on device (2026-11-22)

Exact: test_dispatch_exact 8/8 (24 calls) and real GLM L14/L62 on chips 0 and 17. Traced, GLM 1M real top-k:

| step | L14 | L62 |
|---|---|---|
| v2 (placed) | 455 | 1303 |
| v3 first (K = 4) | 1017 | 4365 |
| credits as one cumulative snapshot write (was one atomic packet + flush a slot) | 552 | 1901 |
| TX: two buffers, no modulo scans, owed-total word | 415 | 1319 |
| TX split: NCRISC reader picks and reads slots into a 4-buffer ring, BRISC only sends | 347 | 1022 |
| reader batches its reads (one barrier for every free buffer); K = 3 default | 331 | 945 |

At 945 us (L62): the TX writer sends at the floor (0.34 us a packet, the worker's NoC write of 5.7 KB into the
EDM, not the wire) but waits ~356 us for the reader; planners wait ~390 us (max 541) for class-0 slots, the lowest
priority at the TX. Next: planner staging depth / class-0 priority, and fewer, fuller packets.

Review of 004a2d3bd1f (Claude CLI + Codex), fixed: planners now stay until TX has pulled every published slot and the
TX reader ends with an atomic barrier (no write to an exited core); the credit snapshot compares the lagging owed-total
signed (no stale duplicate snapshot after the peer exits); the TX send CB holds a full slice-exchange chunk; the
remotely addressed CBs (ctrl, stage, pool) are on the whole grid so their base is the same on every chip; IDLE and
PSTAGE validated; the model's TX now finishes only with every credit back, and any packet or credit reaching a finished
core fails it. Knobs added: PSTAGE (planner staging depth), SHALLOW_FIRST (class priority): neither moves L62.

Review of 95804d64403 (Claude CLI + Codex): fixes confirmed correct. Codex found that the v3 factory never passed
`KVD_ABL` defines (earlier v3 knob results were the default build): fixed (shared parser); knob values bounded; send CB
+64 B slack; the model now separates done(0) from a planner's exit and fails a TX freeing a slot on an exited producer.

Tuning with the knobs working (traced, GLM 1M, exact):

| config | L14 | L62 |
|---|---|---|
| K 3, pool 2, credit batch 4, ring 4 | 330 | 936 |
| credit batch 1 / 16 | 394 / 328 | 1378 / 926 |
| shallow class first | 329 | 1072 |
| K 4, pool 4, credit batch 32 | 326 | 886 |
| + reader ring 8 (one barrier per batch of reads) | 300 | 779 |
| ring 12 / 16 | 299 / 301 | 771 / 776 |
| default now (K 4, pool 4, credit 32, ring 8, O3) | 292 | 750 |

Hang on the way (ring 12): the writer allocated one packet header per ring buffer and ran the packet-header pool dry
(tt-triage: every TX writer in PacketHeaderPool::allocate_header); headers now rotate over 4 (at most 2 sends in
flight). Breakdown at 750-800 us (L62): TX writer 48% busy (0.34 us a packet: the floor), TX reader ~73% (choose
0.31-0.34 us a packet: not the scan length, not -Os vs O3, only partly L1 contention with landing reads), workers ~56%,
planners wait ~235 us. Versus: push 1673 us, corrected floor ~490 us (L62); 546 / ~180 us (L14).

### 10.9 Where v3 stands (L62 ~750 us) and what is ruled out

Ruled out as the limit (each changed alone, L62 within run noise of 750 us unless noted):
- data movement: reader pulls header only, workers skip row copies, workers skip gather writes, all three: 735 us;
- buffering: landing pool 4 -> 8, worker staging 2 -> 3/4, planner staging 2 -> 4/8, reader ring 8 -> 12/16;
- reader throughput: a second reader lane per link (LANES=2: producers and neighbour workers split by parity, lane 1
  on a helper core pushing into ring B): exact, 773 us (each reader ~50% busy, the writer waits more);
- class priority (shallow first: 1072, worse), compile level (O3 vs Os: same).
Credits: more frequent snapshots are slower (batch 4: 911, 8: 813, 16: 760, 32: 750), and two lanes pay twice.

What the timeline shows: the TX writer sends at a steady ~0.6 us a packet from ~110 to ~660 us (64 packets every
~39 us) while needing ~0.39 us of its own per packet; every role has slack (writer ~55%, readers ~50%, workers ~55%,
planners wait ~240 us). So the remaining gap to the ~490 us floor is latency in the feedback loops (credits ride their
own packets on the reverse link and wait for a batch; partial staging slots wait for an idle round; END waves), not a
throughput limit of any core, link or NoC. Next: credits piggybacked on reverse-direction data packets (free, every
packet, no batching delay), then per-hop latency (partial-slot flush policy) with the timeline as the gauge.

Credits piggybacked on reverse data packets (KVD_ABL=PIGGY: up to 12 packed deltas in the slot's spare bytes, the
landing worker adds them to its chip's TX; idle: header-only atomic increments): exact, but slower (L62 1002 us; 893 with
per-worker owed totals to cut the writer's scan) vs 756 with batched snapshots. Faster credit return does not help;
extra per-packet work on the writer or the workers costs directly. Off by default.

Review of 138f30b0118 (Claude CLI + Codex): no default-path bugs. Off-by-default knobs flagged: LANES=2 sends both
readers the whole credit snapshot (a write to an exited helper is possible), PIGGY hides credits behind a blocked class
head (a lower-class dependency): both stay off and are marked unsafe here; three reader knobs (DEFER_READS,
NO_STICKY_CLASS, SHALLOW_FIRST) no longer change the rewritten reader.
Tested from the diagnoses: receiver fence (fused arrival without flush): no change; streaming reader (each read its own
transaction id, buffers handed to the writer in order as their own read lands): 285/743 (was 292/752); stateful
fabric sends (route and fields set once a header, a packet patches destination, arrival word, size): 273/734, the
writer's fabric time halves to ~0.19 us a packet. Hang found on the way: ring 16 with streaming used transaction id 16
(ids are 1..15): ring capped at 15. Worker count: K 2/4/6/8 -> 1242/732/755/812 (K 4).
All 256 TX writers (L62) finish together at ~740-760 us with 835-1311 packets each; even the busiest writer waits
~320 us. Combined deeper buffers (pool 6, stage 3, planner stage 4, ring 12): no change. The mesh moves in lockstep at
~0.55-0.6 us a packet a link: the remaining gap is not a single core's throughput.

Review of eb4bf6c81a8 (Claude CLI + Codex): default path correct. Fixed: the read transaction id is reset at reader
exit, R_HDR_ONLY sets its id, kMaxRing = 15, the hard-coded L1 budget check removed (the ring-16 hang was the
transaction id, not L1), the out-of-bounds L1 probe removed.

Arrival visibility (L62): the fused write + flushed increment costs ~0.52 us a packet on a link vs ~0.33 without the
flush (synthetic); v3 without the flush (unsafe, timing only): 704 us vs 734. A safe replacement, batched arrivals
(plain writes, the S-th packet to a (worker, class) or END a fused write carrying the pending count, idle: header-only
flushed increments; KVD_ABL=BATCH_ARRIVE=S): exact but 933 (S 2) / 977 (S 4): holding visibility back costs more than
the flush. Also no gain: idle credit thresholds with an age-out (CREDIT_IDLE/CREDIT_AGE; without the age-out an idle
writer sitting on credits hung, as it must), class 0 first at the reader, shallow first at the workers, planner staging
16 (planners then never wait and finish injecting by ~240 us, the total does not move). Reader failures are ~98%
"nothing published" (not credit). Conclusion: per-hop latency (visibility of a landed row to the next hop) is what
sets the pace now; host load from other builds makes single runs swing (one baseline run read 1053 us): compare within
a batch.

Workers on both RISCs (KVD3=WSPLIT=2: BRISC serves even classes, NCRISC odd; class c + 1 staging stays single-writer):
exact, no gain (K 2/3/4: 826/764/746 vs 733). Fabric payload (test override KVD_PAYLOAD; model-wide setting, GLM53 uses
6144): at staging 2 / pool 2, L62 784 us at 6144 B vs 680 us at 10240 B (14 rows a packet), exact: per-packet cost is
what paces the mesh. Default depths do not fit L1 at 10 KB slots (G = 10 classes; real trees use ~6): shrinking G would
be needed. Staging 1 is catastrophic (9.2 ms): a slot cannot fill while its only copy waits for TX.

Classes from the span tables: G = deepest X span + deepest Y span (2 + 6 = 8 on the 8x4 torus) instead of gmax + 1
(10): exact (test_dispatch_exact 8/8), 263/724 us at 6144 B. With the freed L1 the default depths fit 10240 B slots:
256/645 us (L14/L62), exact; 12288 B no longer fits L1. Review of b12a6a7294d / 182f818ff34 (Claude CLI + Codex): no
findings.

### 10.10 Tree vs DOR unicast, measured on real traffic (tools/hybrid_unicast.py)

Fabric DOR as the routing tables do it: mesh dim 0 (rows, N/S) first, then columns (E/W), shortest way on each ring,
half-ring ties by the source coordinate's parity (rows: even north = row - 1; columns: even east = column + 1)
(routing_table_generator.cpp, mesh_graph.cpp; earlier versions of this table had X first, then the row tie sign wrong:
corrected after two reviews). Unicast times assume ideal striping over the 2 links: a lower bound. Busiest link, per link (2 links a chip pair, ideal
striping, 17.4 GB/s measured per-link ceiling), GLM 1M real top-k; relay = tree edges leaving a non-owner chip:

| layer | tree (v3) | fan-out <= 1 unicast | <= 2 | <= 4 | DOR unicast only |
|---|---|---|---|---|---|
| L14 link | 85 us | 86 | 92 | 120 | 215 us |
| L14 relay edges | 289k | 255k | 229k | 183k | 0 |
| L62 link | 395 us | 394 | 412 | 458 | 1022 us |
| L62 relay edges | 1.70M | 1.57M | 1.45M | 1.24M | 0 |

Pure unicast cannot beat v3 on L62 even with perfect packing and no software (its busiest link alone is ~1.02 ms vs
v3's 724 us); on L14 its transport bound (215 us) is below v3's 263 us, but with the ~60 us startup and plan it would
roughly tie. A hybrid (fan-out <= 2 by unicast) moves 15-21% of the software relay hops to the routers for +4-8% link
load: since relay latency is what is left, a modest lever.

Other things tried at this point (exact, no gain): planner word groups sharing a 64 B line (PDEAL 4/8/16: 277/338/468 us
on L14, planner balance beats fewer reads; default stays 1), planner count 56/64 (same as 48; 32 worse).

### 10.11 At the models' real fabric payloads (2026-11-22)

The models open the mesh with moe_fabric_payload_size: GLM-5.3 12352 B (fabric2d MoE: a whole routed bf16 token),
Kimi K3 7168 B (= EMB_SIZE); earlier measurements here used 6144. The test now defaults to 12352 (KVD_PAYLOAD
overrides). The v3 send CB is sized from the actual ring depth and lane count so 12352 B slots fit L1. GLM 1M real top-k,
traced; the plan op (sparse_push_plan bitmaps, shared by both) counted for both; v3 exact everywhere:

| payload | layer | plan | push (v2, inbox) | push total | v3 | v3 total |
|---|---|---|---|---|---|---|
| 12352 (GLM) | L14 | 215 | 314 | 529 | 260 | 475 |
| 12352 (GLM) | L62 | 224 | 1464 | 1688 | 639 | 863 |
| 7168 (K3) | L14 | 214 | 331 | 545 | 255 | 469 |
| 7168 (K3) | L62 | 223 | 1436 | 1659 | 669 | 892 |
| 6144 | L14 | 210 | 338 | 548 | 264 | 474 |
| 6144 | L62 | 217 | 1454 | 1671 | 728 | 945 |

v3 is ~2x the push end to end on L62 at both real payloads, 10-14% on L14. The plan op is now ~45% of v3's L14
total and ~25% of L62's: the next lever outside this op.

Knob re-sweep at the real payloads (traced, GLM 1M; exact where checked). With 17 rows a packet (12352 B) the per-slot
work grows and more workers pay: K 3/4/5/6 at pool 3-4 -> L62 784/640/563/545 us; at 7168 B K 5 pool 4 is best
(658-669 for the others). New default K = 5, pool = 4 (test_dispatch_exact 8/8 at both payloads):

| payload | L14 | L62 | v3 total (+ plan) | push total |
|---|---|---|---|---|
| 12352 (GLM) | 260 | 560 | 475 / 784 | 529 / 1688 |
| 7168 (K3) | 258 | 655 | 472 / 878 | 545 / 1659 |

(K 6 pool 3 reaches 545 us on GLM L62 but is worse at 7168.) A reader-driven flush of open staging slots when a TX
starves (KVD_ABL=HUNGRY=n) and idle/credit thresholds: no gain at 12352.

### 10.12 Relay gate and startup (2026-11-22)

Relay gate (plan: >= 16 GB/s a link through the relay): measured on v3 itself (GLM 12352 B, L62, all 256 TX writers):
the busiest links carry 15.5-15.9 GB/s of useful rows over their active window (first to last packet), ~91% of the
17.4 GB/s per-link ceiling: the relay runs near link rate once it is going; what separates the op from the floor is the
start (first packet ~90 us) and the tail.
Inbox in L1 (interleaved; the caller allocates it, ~135 KB a chip): the planners' slice reads (~33k 64 B reads a chip)
drop from ~46 to ~19 us. GLM 12352 B: L14 258 -> 227 us, L62 561 -> 540 us, exact (test default now L1;
KVD_INBOX_L1=0 for DRAM). L14 now: first packet ~48 us, traffic to ~200 us (floor ~85), END tail ~40 us (8 class
waves).

### 10.13 Advisor ideas, measured (2026-11-22)

Ideas from a second Claude CLI / Codex round (GLM 12352 B, L1 inbox, K 5 pool 4; base L14 225 / L62 534-541 us, all
exact):

| knob | L14 | L62 | |
|---|---|---|---|
| EAGER_END (close a class while other classes still move) | 226 | 537 | noise |
| FIRST_TILE=2 / 4 (route the first slice groups while the rest land) | 226 / 223 | 535 / 535 | noise |
| EAGER_END + FIRST_TILE=2 | 224 | 535 | noise |
| W_AGE=1500 / 4000 / 10000 / 30000 cycles (worker flushes partial slots by age) | 308 / 290 / 260 / 237 | 1117 / 1017 / 830 / 652 | worse |

Rows that leave a worker only when END closes their slot (KVD3E end_rows, chip 0): L14 71k of 255k (28%), L62 73k
of 1.40M (5%). Releasing them early by age is strictly worse: at W_AGE=4000 L62 slots go 98k -> 271k (14.2 -> 5.2 rows
a packet), blocked 8k -> 112k, worker busy cycles x1.9. Per packet, a TX spends ~250 cycles in the fabric send
whatever the row count, and a worker ~2.4-3.4k cycles a slot (L1 copies + write barrier + 5 signals). The op is
packet-count bound, not row bound: emptier packets cost almost as much as full ones, which is also why the larger
fabric payload helps. Base L62: workers ~53% busy, TX writers ~45% waiting: per-hop latency through the
copy -> barrier -> publish -> read -> send chain, not one saturated stage.

Next levers in this light: fewer, fuller packets per hop (zero-copy relay: the TX reader gathers rows straight from
the pool slot instead of a worker copy into staging), and a cheaper per-slot handshake.

### 10.14 Startup and planner work (2026-11-22)

Bare protocol (KVD_ABL=EMPTY_OWN, no rows): 93 us on both layers; L14's roofline is 59. Where the start goes (L14,
chip 0): chip barrier 8.9 us after kernel start, of which ~5 us was every core zeroing its 2304-word control block
one store at a time -> now NoC reads of the hardware zero region (4.0 us; L14 222 -> 215). Planner phases then:
slice reads ~10 us (latency over outstanding reads, not issue: stateful reads alone changed nothing; slice-outer with
a staggered start bank does), compute mean ~30 us.

Planner critical path: delaying every planner by 10 / 20 us (KVD_ABL=P_DELAY) costs L14 +8 / +19 us, L62 nothing.
Planner work is skewed (median 36 entries, max 258: a few hot words hold rows nearly every chip wants), but a
two-pass balance (count, planner barrier, equal row shares) made L14 219 vs 207: the slowest planner finished
earlier (83 vs 105 us) and the median later (66 vs 52 us). What gates the start is when most planners publish, not
the slowest; balancing was dropped.

Kept: control block zeroed by NoC; words dealt in pairs (PDEAL 2: fewer reads); a row's chip mask built only from
the slices with a bit in the word; loop-free RowTree for the 8x4 mesh; the source address once a row; slice reads
slice-outer and staggered. GLM 12352: L14 225 -> 209, L62 534 -> 515, exact (8/8 at 12352 and 7168, DRAM inbox too).

END waves (reader close-ready -> closed -> END sent -> next class ready, chip 0): local close and send take < 2 us;
each wave is the wait for END(c) from all four neighbours before class c + 1 can close (3-8 us bare, compounded by
chip skew): ~30-40 us of L14 over 8 classes.

Count-based completion instead of END (measured, dropped): every chip knows the rows it will gather (the plan's
per-owner counts); workers count gathers, a chip that has all of them tells every other chip, all done -> release.
Exact, but L14 342 / L62 650 (IDLE 8 + HUNGRY 4 at best: 229 / 567; HUNGRY 4: 230 / 532) vs 210 / 516 with END: the
END(c) wave is also the flush schedule, publishing class c + 1's partial slots exactly when they can no longer grow;
idle or starvation flushes either wait or send emptier packets.

### 10.15 Workers: two RISCs, fewer cores (2026-11-22)

The 17.4 GB/s "ceiling" (10.2) was measured at the 6144 B payload: a link moves ~3.1 M packets/s, so at 12352 B the
link itself is the cap (HBAG ~21 GB/s), and the busiest L62 links at 15.5-15.9 GB/s are fed too slowly. TX readers
mostly find nothing published: the producers (workers) set the rate. A worker slot (14.3 rows, L62) costs ~3.3k
cycles: capacity check 612 (decoding every entry and its turn span), row loop 2171 (copies + DRAM gather writes),
write barrier 196, signals 220; an incoming link's K workers must take ~225 cycles a row at link rate.

- Entries decoded once (the row loop reuses the capacity pass): L62 515 -> 508.
- Buffering is not the limit: pool 2/3/4/5 = 564/521/516/520 us (L62), stage 2/3/4 at 7168 B within noise.
- WSPLIT=2 (a second worker kernel on the worker core's idle NCRISC, classes split by parity) with fewer workers:

| WSPLIT, K, pool | L14 | L62 |
|---|---|---|
| 1, 5, 4 (old default) | 208 | 508 |
| 2, 5, 4 | 204 | 571 |
| 2, 4, 4 | 197 | 518 |
| 2, 3, 4 | 190 | 509 |
| 2, 3, 5 (new default) | 191 | 497-499 |
| 2, 2, 4 / 5 | 220 | 634 / 626 |
| 1, 3, 4 | 235 | 732 |

Fewer landing workers a link means fewer END packets a wave (K a class a TX) and fuller pools; two RISCs a core
keep the relay throughput. Planners 48 / 56 / 64 at the new config: 191 / 190 / 195 (L14), within noise. At 7168 B:
old 217 / 625, new 206 / 615.

Planner work stealing (buddy p + P/2 takes groups from the end; duplicates at the meeting point are harmless):
exact, 192 / 498 = no change; planner done p90 stays 98 us. A heavy planner is stuck in one hot group (two words of
~20 rows each wanted by ~30 chips); group-level stealing cannot split it. Dropped.

### 10.16 Fuller class-0 packets (2026-11-22)

Rows a packet by class at the TX (chip 0, GLM 12352, 17 fit): L14 class 0 6.9 (35% of packets), classes 1-4
12.4-13.6, 5/6/7 7.6/4.7/1.0; L62 class 0 13.7, 1-4 15.6-16.3, deep 4.5-12.4. Packets, not rows, are the cost, and
every planner spread its ~55 entries over 8 ports (4 directions x 2 links by row hash). One link a planner ((planner / lanes3) % links:
parity at LANES=1; KVD_ABL=ROW_LANE for the old hash): 4 ports a planner, ~2x fuller class-0 packets: L14 190 -> 186-188, L62
496 -> 476-481, exact (8/8 at both payloads; 7168: 206/615 -> 198/607). Planners 40/48/56/64 with it: 200/187/188/193
(L14), 486/478/481/478 (L62).

Also measured, no gain: deferring a planner's own-row copies until after done(0) (189/495 vs 190/497); a fixed landing
worker for deep classes (STICKY 2/4/6: 192/491, 189/479, 189/479 vs 188/481).

Knobs re-swept at the new defaults (K 3, pool 5, WSPLIT 2, one link a planner; base 184-188 / 475-480): IDLE 16 /
256 / 1024 / 4096 = 196/570, 190/474, 188/474, 188/474; PSTAGE 1 / 3 = 190/497, 184/479; RING 12 = 187/478. Defaults
stay. State: GLM 12352 L14 184-188, L62 474-480 (target ~180 / 450-490); 7168 198 / 607.

### 10.17 Barrier release by multicast (2026-11-22, dropped)

Chip barrier (planner 0, L14): every core has counted in 1.0 us after start; the unicast release to ~100 cores ends
at 3.5 us; the planners' go costs ~1.6 us more. A multicast of a control word (the control block CB spans the grid;
Blackhole's virtual Tensix columns skip x 8-9, so two rectangles; source and destination at the same offset in 16 B,
or the write is lost) works and is exact, but interleaved A/B x3 on L14: multicast 187/184/187, loop 186/185/185 --
the release hides behind the wait for the other chips' slices. Dropped. Reading inbox lines with the slice headers
(SPEC_READ): 183/185/184, ~1 us, and it would cost short contexts; not taken.

### 10.18 Bounds at the current config (2026-11-22)

L14 / L62 (base 185-188 / 474-482): no relay copies (W_NOCOPY) 185 / 479 -- a copy-free relay no longer pays; no
gather writes (W_NOGATHER) 180 / 473 -- the DRAM gathers cost ~7 us; no rows at all (EMPTY_OWN) 78 / 79; the planners' final class-0 publish and done(0) 5 us
later (P_DELAY) 190 / 480. Gathers off the publish path, measured (copies and gathers on write transaction ids 1 / 2,
publish after the copies land): holding the slot's credit until its gathers land across later slots 190-191 /
485-487; crediting it within the same slot 190-192 / 484-486 -- both worse (the upstream TX waits for landing slots,
and the per-trid barriers cost); dropped.

State: GLM 12352 L14 184-188 us, L62 474-483 us (exact); 7168 198 / 607. L62 meets the 450-490 target; L14 is
~5 us over ~180. What is left on L14 is fixed protocol (78 us bare: barrier, exchange, planner reads, 8 END waves) and
the DRAM gather traffic; the next steps are structural (a sparse row list instead of the dense bitmap inbox, which
needs the plan op to change; fewer hop classes).

Also at the current config, no gain: credit return CREDIT_MIN 8 / 1, CREDIT_AGE 8 = 187/489, 196/576, 188/479 (base
187-188 / 478-480); PIGGY 193/479; plain branch-free word loads in the planner (load cycles 12k -> 11.1k: L1 latency
bound) 184-186 / 480-482 vs 186-187 / 477-479. The planner's cost is the dense bitmap inbox itself (32 slice loads a
word, ~95% zero); removing it needs the plan op to hand each owner a row list.

### 10.19 Nonzero-word summaries in the plan table (2026-11-22)

The planner's load phase was the dense bitmap inbox: 32 slice loads a word, ~95% of them zero, latency bound (plain
loads did not help). The plan op (owner-major slots only) now also writes each slot's nonzero-word summary in header
words 96-127 (one bit a bitmap word, slots of at most 1024 words; kWordHasSummary = header word 10 = "SUM1", else 0) --
set while it copies the words; the push ignores words 10 and 96-127 (its inbox path reads them, it uses words 0-95),
so the push is unchanged. The summary travels
to the owner's inbox with the slice (the exchange already sends header + words). Planners read the 32 summaries with
the slice headers (one round trip), then read and load only the (word, slice) lines with bits; any slice
without a summary makes that planner read every line (KVD_ABL=NO_SUMMARY forces that).

Interleaved A/B x2: L14 182 / 183 vs 188 / 188, L62 481-482 vs 478-479; median planner compute 31k -> 21k cycles.
Exact: test_dispatch_exact 8/8 at 12352 and 7168, DRAM inbox 186 (L14). 7168: 200 / 612. Word dealing re-swept:
PDEAL 1 / 2 / 4 = 188-191 / 182 / 232 (L14); 56 planners 184.

State: GLM 12352 L14 182-183 us (target ~180), L62 478-482 (target 450-490).

Planner read phase after the summaries (L14, median): header + summary round trip 1.9k cycles, the summary-driven
issue loop 14.2k, the line wait ~0. The loop was slice-outer (352 volatile summary loads, mask read-modify-writes,
stateful reads). Group-outer with each word's slice mask built in registers from plain loads, stored once, and a read
only for each marked line: 10.9k. Exact (8/8 at both payloads, DRAM inbox 183). Repeats x4: L14 176 / 179 / 180 /
185, L62 476-479; 7168: 195 / 613.

State: GLM 12352 L14 ~180 us (target ~180), L62 476-479 us (target 450-490); 7168 195 / 613.
