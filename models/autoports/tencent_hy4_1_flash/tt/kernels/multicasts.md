# Decode's multicasts and the path-reservation fault

Rule (tt-isa-documentation, BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE): a multicast with path reservation, tt-metal's default, can
lose a flit and hang the NoC if its reservation is refused at a router two or more hops past the sender, because another multicast, from
any sender, holds the virtual channel there. So one that is not linked to the last starts only when that one is acknowledged.
Prefill's table: [PREFILL.md](../../PREFILL.md), "Multicasts: the rule, and who breaks it". Probe: `tools/probes/m_mcast.py`.

## Bound per pattern (probe, 2026-12-26, four chips, 20 s per case)

**The probe never provoked the fault.** It bounds the rate for the patterns it ran, up to 2 KB per multicast; it does not refute the
documentation and does not show that it could trigger the fault. Overlaps with other senders are expected numbers (from the measured
share of time a multicast is under way), not counted ones, and an overlap is not yet a refused reservation. Bound: 3 / overlaps, 95%.

| Case | Multicasts | Overlaps | Lost | Bound per overlap |
|---|---|---|---|---|
| in turns after acknowledgements, rows / 8 x 8 (controls) | 1.46e9 / 1.01e8 | 0 | 0 | |
| own: one sender's next three to the same row, not acknowledged | 4.10e9 | 4.10e9 (counted) | 0 | 7e-10 |
| lanes: (4,0), (5,0) to all cores, data and flag linked | 1.72e8 | 1.0e8 of the other lane, 1.3e8 own (counted) | 0 | 3e-8, other lane |
| box: 8 senders into 8 x 8 | 1.48e8 | 6.6e8 | 0 | 5e-9 |
| row: 11 senders in every row | 2.86e9 | 1.4e10 | 0 | 2e-10 |
| hubs, NoC 1: root to all cores; four hubs, WCORE, HOME to K1, then K2, in no order | 1.74e8 | 5.4e8, own 5.0e7 (counted) | 0 | 6e-9 |

**No reservation is no way out where trees cross.** Straight lines without path reservation (rows and columns, NoC 0, none round the edge,
64 KB blocks; case lines_free) got stuck after about 8.5e4 expected crossings: a deadlock, not the fault above. Among the stuck senders were
rows that columns cross; the same kernel's other senders ran for 20 s.

## One user

K1 = (2,6)-(5,9), K2 = (7,7)-(10,8). Trees: NoC 0 right, down, right; NoC 1 left, up, left, from the far corner; both go round the edges.

| Multicasts | NoC | Can they meet | What keeps the rule |
|---|---|---|---|
| dec_lane.cpp `to_all`: lane 0, lane 1, each lane's own trains | 0 | always, 145 exchanges of 8 trains per token | not kept: the lanes' trees join at router (5,0), at most one hop from the sender, and are the same from there. A lane's own trains follow each other on one path (probe: own, lanes) |
| d_lane.hpp `to_k`: QI, QV of both lanes to K1 and K2 | 0 | likely, 12 items per token | not kept: as above. 18 KB trains and two boxes in turn were not in the probe |
| dec_root_dm.cpp: HDR, X | 1 | would be back to back | one linked train |
| dec_root_dm.cpp: MX, ID | 1 | no dependency, the choice's several us lie between | time only |
| d_b.hpp, HUB: first list, then HDR2 and second list | 1 | same sender | acknowledgements of the first list; HDR2 and the second list are one linked train per box |
| d_b.hpp: WCORE's head weights, HOME's row | 1 | they cross two or more hops out | WCORE waits for its acknowledgements, then counts at HOME (C_SENT); HOME waits for that |
| d_b.hpp: HOME's row, HUB's first cut | 1 | they cross | HOME's acknowledgements before its histogram, which HUB needs for the cut |
| d_b.hpp, HUB: cut, further cuts, first list | 1 | no | each needs an answer from all K cores to the one before |
| `to_k`: one sender's train to K1, then to K2 | 0, 1 | always, on the 1 to 7 links that both boxes' trees share | not kept: same sender, same path up to the fork |

## 16 users (version 2)

Only the hub multicasts (u_hub_dm.cpp, NoC 1), so no two senders meet.

| Multicasts | Per step | What keeps the rule |
|---|---|---|
| SCORES, MX | 41 | one linked train |
| QF, Q (sparse layers) | 12 | one linked train |
| UNI, TW, MS, K, X, and the next item's | | order and time, not acknowledgements: each waits for answers to the one before, but only from the cores that use it (16 user cores, owners or W cores), after their work on it. That the other cores have it too is a matter of time |
| HDR, ROPE | 1 | time only: DRAM reads between them |
| MX, UNI | 41 | time only: the choice of the experts, several us |

## Verify pass and drafter

s_hub_dm.cpp as u_hub_dm.cpp, linked too; the drafter's further ones (an embedding, then 128 values, per draft) each wait for answers of all 32 W cores to the one before.
The lanes (s_d_lane.hpp) are as for one user. In the sparse layers the K cores (four hubs, WCORE, HOME; several rows, in no order) do not multicast: `to_each` writes to the
24 cores one by one, at most 2 KB and a flag, under 1 us (NoC writes without path reservation, to one core each, are what the fault does not touch).

## Why nothing gets into an open train

While a linked train is open, any other request of the same NIU stops the NoC (tt_metal/hw/inc/internal/debug/sanitize.h,
`debug_sanitize_check_linked_transactions`). For each train that was made longer:

| Train | Same rectangle | Other RISC of the core | This RISC |
|---|---|---|---|
| dec_root_dm.cpp HDR + X | all cores, one address `box` | root has one data-movement kernel; compute threads have no NoC | between first and last command only the train's own commands; before the first, `pair` waits until the read, register and atomic command buffers are empty |
| u_hub_dm.cpp, s_hub_dm.cpp SCORES + MX, QF + Q | the same | the hub has one data-movement kernel | the same |
| d_b.hpp HDR2 + list | K1's train is closed before K2's begins | the other data-movement kernel (d_a, k_a) is on NoC 0, another NIU | the same in `to_k`; tests/test_noc_order.py runs it with a stand-in that reports any other request or rectangle inside a train |

Interrupts: the only one armed is the L1 ECC handler on BRISC (tt_metal/hw/firmware/src/tt-1xx/brisc.cc, `l1_ecc_check`), and all three
kernels run on BRISC. For a false alarm it writes debug registers and returns, no NoC command. For a real double-bit error it halts the core
for good and sends one message to ARC, inside an open train too; the program is lost then in any case, and it is the same for every
data-and-flag train before. The firmware's own NoC commands come before a kernel starts and after it ends.

Answers to other cores' reads of this core's L1 are responses, not requests of this NIU, and go on as with every data-and-flag train before.

Alignment, read at the same time (a write from L1 to L1 needs source and destination equal modulo 16): all 4-byte flags that decode and the
verify pass multicast keep it; tables of 4-byte words have a source table of the same shape (dec_lane.cpp FLG_SRC, s_d_b.hpp FLAG_B + 4 row).
