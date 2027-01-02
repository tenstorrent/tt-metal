# `chunk_gated_delta_rule`, fused program: the producer → receiver hand-off protocol

The fused program of `ChunkGdnDeviceOperation` (`chunk_gdn_fused_program_factory.cpp`) runs the prep ("producer") cores
and the scan ("receiver") cores of one GDN layer in a single program and hands each chunk's seven prep intermediates
from producers to receivers over the NoC, with no DRAM intermediates. This document specifies that hand-off: the
memory it uses, the per-chunk protocol, the invariants it rests on, and what is checked at compile time.

The compute kernels take no part in the protocol. They see ordinary dataflow buffers (DFBs) and are the two-phase
program's. The protocol lives in two dataflow kernels:

| side | kernel | RISC / NoC |
|---|---|---|
| producer | `kernels/dataflow/writer_chunk_gdn_fused.cpp` | BRISC, NOC_1 |
| receiver | `kernels/dataflow/reader_chunk_gdn_scan.cpp` compiled with `GDN_FUSED_RECEIVER` | NCRISC, NOC_0 |

and the constants both sides must agree on are in `kernels/dataflow/chunk_gdn_handoff.hpp`, compiled into the host
factories and the GDN kernels.

## 1. Participants

| role | cores | duties |
|---|---|---|
| producer p | `prod_set` | computes the items (head, chunk) the item map assigns it, in map order; hands each item's intermediates to that head's NV receivers |
| receiver (h, v), v < NV | `rcv_set` | carries state columns [v·Vtl, (v + 1)·Vtl) of head h; consumes every chunk of the head in order c = 0 … NC − 1 |

The two core sets are disjoint. The owner of chunk c of head h is `gdn_fused_owner(map, h,
c)` of `kernels/dataflow/chunk_gdn_fused_map.hpp`, one formula the host factory and the three dataflow kernels
evaluate. In the per-head geometry (NP producers per head, no extras) it is producer h·NP + (c mod NP), and producer
(h, j) owns chunks c = j, j + NP, … of head h. In the producer pool it is one of the head's NPH home producers for the
chunks the extras do not take, and otherwise one of the NX extras, which serve every head; each producer's chunks are
non-decreasing. Each side addresses the other by virtual worker coordinates in common runtime args: the writer has
every head's NV receivers (and a bitmask of the heads it serves), the receiver has all P producers, two packed
coordinates per word.

## 2. Memory

### 2.1 Hand-off DFBs (the data channel)

Seven fp32 hand-off regions, laid out one after another (`fused_handoff_tiles`) in one SRAM arena that `chunk_gdn`
reserves per call at the same L1 address on every core and releases after the launch. On a producer, prep compute's
output DFB (consumed by the fused writer) sits at the region's arena offset; on a receiver, the scan input DFB (produced
by the fused receiver reader) sits at the same offset:

| region | DFB | tiles per chunk, producer | tiles per chunk, receiver |
|---|---|---|---|
| t_inv | `Tinv` | cc = Ct² | cc |
| v_beta | `vbeta` | cv = Ct·Vt | cvl = Ct·Vtl |
| nkd | `nkd` | ck = Ct·Kt | ck |
| q_decay | `qdecay` | ck | ck |
| intra | `intra` | cc | cc |
| dl·I | `dl` | 1 | 1 |
| k_dec_t | `kdec_t` | kc = Kt·Ct | kc |

Each DFB holds `NBUF` producer-sized slots. The **producer** computes the receiver's slot address from the global chunk
index; nothing is exchanged at runtime:

- six shared tensors: `slot(c) = base + (c mod NBUF) · n · tile_bytes`, valid because the receiver reserves and pushes
  exactly n tiles per chunk, so its write pointer walks the same ring;
- v_beta: the DFB is producer-sized (cv tiles per slot) but a receiver reserves only cvl per chunk, so its ring has
  NV·NBUF slots of cvl tiles: `slot(c) = base + ((c · cvl) mod (cv · NBUF)) · tile_bytes`; row r of receiver v's slice
  is source tiles [r·Vt + v·Vtl, +Vtl) of the producer's front slot.

Both formulas assume one tile size across the seven DFBs; the factory declares all seven fp32.

### 2.2 Sync words (credits, flags, canaries)

Plain 32-bit L1 words in the dl hand-off region, behind the dl DFB's NBUF entries (`sync = dl base + NBUF · tile_bytes`),
so again at one address on every core (`gdn_handoff::kSync*`):

| tile | words | on | meaning |
|---|---|---|---|
| `kSyncCreditTile` (0) | `credit[h][slot]`, BH × NBUF | producers | receivers write them remotely by NoC atomic increment; each producer zeroes and reads only its own (§4). The host caps `BH · NBUF` at the words of one fp32 tile |
| `kSyncFlagTile` (1) | `valid[slot]`, NBUF | receivers | "chunk c, slot c mod NBUF, is in your DFBs" (VALID / INVALID); a producer's own copies are the payload of its remote sets |
| `kSyncCanaryTile` (2) | `canary[slot]`, NBUF | receivers | C8, `handoff_checks` only |

The arena's memory holds whatever its last user left, so each side initialises the words it reads before anyone may
write them: the producer zeroes its credit words before its init increments, the receiver sets its flags to INVALID
(and its canaries) before its first credit.

### 2.3 Semaphore (producer → receiver: init)

One semaphore, `init`, on the receivers, zeroed by dispatch: "my credit words are zeroed"; the
receiver waits for N_INIT increments, the distinct producers that serve its head (NP per head; the home producers plus
the extras that own at least one of its chunks in the pool). It is a semaphore because dispatch zeroes it on every
launch, before any producer can bump it.

## 3. Parameters

| symbol | source | default | constraint |
|---|---|---|---|
| NBUF | `ChunkGdnFusedProgramConfig::handoff_depth` | cost model (2 or 3) | 1 ≤ NBUF ≤ 8; BH · NBUF ≤ 1024 |
| D | NBUF − 1 (1 if NBUF = 1) | 1 or 2 | credits issued ahead of the chunk being waited for |
| NP | producers per head; with `producer_pool`, the pool size P | cost model | 1 ≤ NP ≤ NC; P ≤ BH · NC |
| NPH, NX | home producers per head and extras of a pool (`fused_pool_home_producers`, P − BH · NPH) | the layout | NPH ≥ 1 |
| num / den | the extras' share of every head's chunks (`pool_extra_share`, den = P) | cost model | 0 ≤ num ≤ den |
| NV | receivers per head | cost model | NV divides Vt; the receivers form a dense rectangle (multicast transport) |
| UNICAST | `unicast` | true | per-receiver unicast writes; false = the linked multicast chain |
| POSTED | `posted` | false | posted data writes; requires UNICAST |

The writer derives `Vtl = Vt / NV` itself (asserting `Vt % NV == 0`) rather than taking it as an argument, so the two
cannot be swapped.

## 4. Initialisation (once per launch)

Producer:
1. sets its local copies of `valid[s]` to VALID for all s (the remote set sources its 4-byte payload from the local
   word at the same address, read asynchronously by the NIU, §7);
2. zeroes all BH·NBUF credit words in its own L1;
3. `init.up(+1)` on each of the NV receivers of every head it serves (non-posted atomics).

Receiver: sets its `valid[s]` to INVALID, then `init.wait(N_INIT)`, N_INIT = the distinct producers serving its head
(the host counts them from the item map). No credit may be sent before this returns. Then it pre-issues chunks 0 … min(D, NC) − 1 (§5.1).

## 5. Steady state, one chunk

### 5.1 Receiver

```
issue(c):
    reserve_back(D · n) on each of the 7 DFBs       # succeeds iff compute popped chunk c − NBUF
    valid[c mod NBUF] = INVALID                      # local store, BEFORE the credit
    atomic_inc( producer owner(h, c) : credit[h][c mod NBUF], +1 )   # owner from the item map

for c = 0 … NC−1:
    wait valid[c mod NBUF] == VALID
    push_back(n) on each of the 7 DFBs               # compute may start chunk c
    if c + D < NC: issue(c + D)
```

`reserve_back` does not remember earlier unpushed reservations, so asking for D chunks' worth is the exact condition
that slot `c mod NBUF` is free (compute has popped chunk c − NBUF); the v_beta ring (NV·NBUF chunks deep for one slice)
is free a fortiori.

### 5.2 Producer

```
for each item (h, c) of this producer, in map order:   # per head: c = j, j + NP, …
    slot = c mod NBUF
    wait_front on the 7 DFBs                         # compute pushed item (h, c)
    wait credit[h][slot] == NV                       # all NV receivers reserved the slot
    credit[h][slot] = 0
    for v in 0..NV−1, r in 0..Ct−1:                  # v_beta slices
        write Vtl tiles → receiver v, v_beta slot(c) row r
    for each of the 6 shared tensors:                # nkd, q_decay, intra, k_dec_t, dl, t_inv
        write n tiles → every receiver, slot(c)      # NV unicasts, or one linked multicast
    async_write_barrier()                            # all writes ACKed (POSTED: flush only, §7)
    set valid[slot] = VALID on every receiver        # 4-byte unicast per receiver, or multicast
    pop_front on the 7 DFBs                          # compute may reuse the slots
```

The credit wait requires **exactly** NV: an over-credit is a protocol bug and manifests as a hang, never as corrupt
output.

## 6. Invariants

- **I1. One hand-off per (head, slot) in flight.** `credit[h][slot]` is incremented for chunk c only after the receiver
  reserved slot `c mod NBUF`, i.e. after compute popped chunk c − NBUF, which the producer's VALID for c − NBUF
  preceded, which its zeroing of the same word preceded. Hence the word counts one chunk at a time for any owner map,
  and zeroing it after the wait never races a later increment.
- **I2. In-order delivery without sequence numbers.** The static owner map (the item map) plus I1 means receiver (h, v)
  sees VALID for chunk c only on slot `c mod NBUF`, and the main loop consumes the slots in order. VALIDs of different
  chunks cannot interleave on one slot.
- **I3. No overwrite of unconsumed data.** A producer writes slot(c) only at credit == NV, which every receiver grants
  only after reserving the slot, which succeeds only after compute popped the slot's previous chunk.
- **I4. Data before flag.** With UNICAST the barrier before VALID waits for the acknowledgement of every data write; a
  flush would prove only that the NIU read the source. With the multicast transport the six shared tensors and the flag
  chain on one static VC with `linked = true`, and the unlinked v_beta slices still need the barrier. With POSTED, same
  NIU, command buffer, VC and destination give in-order delivery of the flag behind the data.
- **I5. Slots are returned to compute only after the NIU has read them.** The pops follow the barrier (POSTED: the
  flush), so compute's next item cannot overwrite a slot the NoC is still reading.
- **I6. No lost wakeup.** The receiver stores INVALID into `valid[slot]` before crediting; a producer that sets VALID
  right after the credit lands cannot be overwritten by a late reset.
- **I7. Payload-source rule.** A local write to a `valid[s]` word on the producer must be preceded by a write barrier,
  because an in-flight remote set reads that word asynchronously: hence the preset at init, and with `handoff_checks`
  the sequence value is written only after the item's barrier.

## 7. Transport variants

| variant | data writes per chunk | VALID ordered behind the data by |
|---|---|---|
| UNICAST (default) | NV·Ct slice writes + 6·NV shared writes, non-posted | `async_write_barrier` (ACKs), then a 4-byte write of the flag per receiver |
| multicast | NV·Ct unlinked 1×1 multicasts + 6 linked multicasts to the head's rectangle | the barrier, then an unlinked 4-byte multicast of the flag that ends the chain; the rectangle arrives pre-ordered for NOC_1 (bottom-right → top-left) |
| POSTED (needs UNICAST) | as UNICAST with `NocOptions::POSTED` | in-order delivery on one NIU / command buffer / VC; `async_writes_flushed<POSTED>` before the pops; the VALID write is non-posted and drained at teardown |

## 8. Teardown

Producer: `async_write_barrier` (then `async_writes_flushed<POSTED>` if POSTED), `async_atomic_barrier` (the init
atomics return their ACKs on this NoC while the credits that prove they landed arrive on the other). Receiver:
`async_atomic_barrier` to drain the credit atomics. No NoC transaction may be outstanding at kernel exit. Relaunch
correctness rests on dispatch zeroing `init` and on each side initialising the sync words it reads (§2.2).

## 9. Pipelining

With depth NBUF the receiver keeps D = NBUF − 1 credits ahead of the chunk it is waiting for, so the credit → write →
ACK → VALID round trip is hidden behind D receiver steps instead of sitting on the chain. Each slot costs its seven
hand-off region slots of L1 on every core.

## 10. Compile-time guards

Everything the protocol fixes at build time is checked where the kernels are compiled:

| premise | check |
|---|---|
| `Vt % NV == 0`, Vtl derived | writer `static_assert`; no separate Vtl argument |
| `Vt_full % Vt == 0` on the scan reader | `static_assert` |
| every argument a kernel reads is one the factory set | the kernels read named arguments (`get_arg(args::...)`), so a missing one fails to compile |
| the credit tile holds BH · NBUF words; NV divides Vt; receivers form a rectangle | host `TT_FATAL`s |

## 11. Failure modes

| symptom | cause |
|---|---|
| producer hangs at `tx_wait_credit` | a receiver never credited: wrong owner map, N_INIT mismatch, an over-credit, or a receiver stuck in compute |
| receiver hangs at `rx_wait_valid` | VALID lost (reset after the set), a flag carrying INVALID (payload-source rule violated), or a producer stalled on its DFBs |
| wrong output | not from this protocol by design: every protocol error is a hang; a data race needs a pop before the NIU read the slot (I5) or a slot-address mismatch, which the shared arena offsets and the compile-time guards prevent |

Device-profiler zones: `tx_wait_cb`, `tx_wait_credit`, `tx_issue`, `tx_barrier`, `tx_valid` on the producer;
`rx_reserve`, `rx_wait_valid` on the receiver.

## 12. Extension points

The protocol does not depend on the owner function: any static item map works as long as the receiver can name the
owner of chunk c when it credits, every producer's chunks of one head are non-decreasing, and N_INIT counts the
distinct producers that serve the head. The per-head form (`c mod NP`) and the producer pool (home producers
round-robin plus extras with a share of every head) are the two maps in use; the host factory checks at construction
that the map covers every (head, chunk) exactly once and that each producer's n-th item names it as the owner. A
dynamic owner (producers claiming items at runtime) needs the receiver to learn the owner before it credits; I1 and I2
then rest on the claim order instead of the static map.

## 13. Runtime checks

The invariants above that only hold at run time are checked in the kernels where the watcher's `ASSERT` is compiled
(`WATCHER_ENABLED`); release kernels are unchanged. The CI legs that run the fused tests with the watcher exercise them
on every chunk.

| id | invariant | where | check |
|---|---|---|---|
| C1 | exact-NV credits (I1) | producer, credit poll | `ASSERT(credit <= NV)` on every poll: an over-credit reports instead of hanging |
| C2 | every credit consumed | producer, teardown | all BH × NBUF credit words are zero after the barriers |
| C3' | the producer's rings advance by exactly n per item | producer, before the sends of its n-th item | `get_read_ptr(cb) == base + (n mod NBUF) · n_tiles · tile_bytes` for the seven DFBs |
| C3 | slot-address agreement (§2.1) | receiver, at the push of chunk c | `get_write_ptr(cb) == base + (c mod NBUF) · n · tile_bytes` for the six shared DFBs and `base + ((c · cvl) mod (cv · NBUF)) · tile_bytes` for v_beta: both rings advance exactly as the producer's formulas assume |
| C4 | flag state before the reset (I2, I6) | receiver, in `issue(c)` | `valid[s] == VALID` for c ≥ NBUF (the consumed chunk c − NBUF left it so), `INVALID` for the first round |
| C5 | end state | receiver, teardown | every chunk issued and consumed; each used slot's flag still VALID |
| C7 | the flag belongs to this chunk (I2, I4, I6, I7 end to end) | both, `handoff_checks` | the producer sets `valid[s]` to **c + 1** after its barrier and the receiver waits for exactly `c + 1`; a flag of the wrong chunk, a stale flag or a reordering across slots hangs the equality wait instead of passing; C4 and C5 take their sequence-value forms |
| C8 | data before flag (I4), slot written only after consumption (I5) | both, `handoff_checks` | one canary word per slot in the canary tile of the sync words: the producer writes the chunk index there as the LAST data write before its barrier, the receiver asserts it after VALID and poisons it |
| C9 | liveness | both, `handoff_checks` | the credit wait and the VALID wait are bounded (`kHandoffSpinLimit` polls, ~0.2 s): on expiry the core pushes a timeout trace word and asserts, so a deadlock names the wait, the chunk, the slot and the value seen |
| C10 | event trace | both, `handoff_checks` | one packed word per protocol step (`handoff_trace_word`: stage, chunk, slot, value) in the watcher's ring buffer: credit seen, barrier done, flag sent on the producer; issued, flag seen on the receiver; Blackhole keeps the last 32 per core, printed by the watcher when an assert trips and in its log dumps |
| C6 | stage of each core in a hang dump | both | `WAYPOINT`s `TXCB` (DFB wait), `TXCR` (credit wait), `TXBR` (barrier), `TXVL` (flag) on the producer; `RXRS` (reserve), `RXVL` (VALID wait) on the receiver; `DONE` at exit on both |

C1 to C6 need only the watcher. C7 and C8 change protocol-visible state (the flag value, one extra 4-byte write per
receiver per chunk), so they are compiled in only with `ChunkGdnFusedProgramConfig(handoff_checks=True)`, a hashed
field that is a define on the two hand-off kernels; they report through the watcher's `ASSERT`, so run them with the
watcher enabled.

**Fault injection.** `ChunkGdnFusedProgramConfig(handoff_checks=True, handoff_fault=n)` compiles one deliberate breach
into the kernels (`gdn_handoff::HandoffFault`, the `GDN_HANDOFF_FAULT` define): 1 the receiver credits chunk 0 twice
(C1 or C2 on the owner; or, when one receiver's doubled credit alone satisfies the owner, the early send reaches the
other receiver before its reset: C4 there, or C9 after the reset erased the flag — the lost wakeup of I1), 2 the producer writes c + 1 as the canary (C8), 3 the receiver pushes chunk 1's nkd
block one tile short (C3 at the slot's next push), 4 the receiver credits chunk 1 to the producer after its owner in the map (C9 on both sides), 5
the receiver never credits chunk 3 (C9). `test_chunk_gdn_handoff_faults.py` runs each fault in a child process under
the watcher, asserts that the named check tripped on the expected RISC and waypoint, and resets the board between
faults, since a tripped assert leaves the device stopped; it is opt-in (`GDN_HANDOFF_FAULT_TESTS=1`). A skipped
INVALID reset is not a fault: with the sequence-valued flags of C7 the reset is redundant (the receiver waits for
exactly c + 1), which is what makes the flag-only protocol of the extension points viable.

**Host side.** The factory's build-time checks (NV divides Vt, dense receiver rectangles, the credit tile holds BH ×
NBUF words) and the item-map audit at program construction (every (head, chunk) owned
exactly once, each producer's n-th item names it as the owner, the distinct producers per head counted for N_INIT) are
the only host checks; the geometry test brute-forces the same map properties host-only. A post-run read-back of the
credit words and flags would need L1 addresses the test harness does not expose; C2 and C5 cover that end state in
every watcher run.
