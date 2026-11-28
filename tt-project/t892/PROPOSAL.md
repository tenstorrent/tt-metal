# Task 892: cut D gate (start each core on its home rows before the swap lands)

2026-11-27 PST. Gate not met, nothing built. This is a proposal to the user, not a close of the row.

## Gate

The spec's gate: go only if task #873 shows the cross-chip row swap causes at least 0.2 ms a call of
the wait for K/Q.

| ms a call, 10 s shape, mask `sol:s5l24` (21.8% kept) | swap on | swap off |
|---|---|---|
| op total, unprofiled (exabox job 242186) | 11.645 | 12.291 |
| op total, unprofiled (blx04 broker job 897) | 11.612 | 12.262 |
| compute waits for K/Q, mean core (slowest chip) | 0.973 (1.698) | 0.974 (1.697) |
| reader waits for the chip's imported row blocks | 0.000 | 0.000 |
| unit-table wait (balance pre-pass) | 1.126 | 1.014 |
| - row copy + sort on the balance core | 0.120 | 0.016 |
| - `plan_unit_tables` | 0.721 | 0.716 |

- The swap's share of the K/Q wait: 0.00 ms a call (0.973 on, 0.974 off). Gate: 0.2 ms.
- The most an overlap with the travelling rows could save is the swap's whole cost, 0.11 ms a call
  = 5 ms a sparse step = 0.04 s a 10 s clip. The swap itself nets 0.65 ms a call and stays on.
- Source: `tt-project/t873/ANSWER.md`, `tt-project/t873/table873.txt` (exabox job 242186 on
  bh-glx-120-a06u08, 17:00-17:14 PST 11-27; blx04 broker job 897, 16:45-16:55 PST).

## Proposal

Do not build the swap overlap (cut D as specified). The user decides; the row stays open.

## What the 0.97 ms K/Q wait is (code read, not a new measurement)

The profile's "K/Q wait" (compute mark 20, `tt-project/t840/prof840.py:62-63`) starts before
`cb_qkt_im.reserve_back` and ends after `cb_q_in.wait_front` in `sparse_ring_streaming.hpp:496-498`
(#871's head ee405fbbaf9), inside `sdpa_resident_piece_step_compact`, which runs once per step
group (`run_step`, `:112`), and it adds up over every step group of a call. So it is the sum of
each step's wait for its K pieces and Q, not one wait before a core's first row. #873's answer words it as "its reader's first K/Q"; the
mark does not separate the first step from the later ones.

What follows for the design in the spec (the reader pushes Q and the first home K pieces ahead of
the unit-table wait): it could reach only the first step's part of the 0.97 ms, and that part is
not measured. The bucket is 0.03 ms on the diagonal mask, 0.25 ms on rand0.4 and 0.97 ms on the
real mask, so most of it depends on the mask, not on the Q push.

## What stays open in this row

- Unit-table wait, 1.01 ms a call (planning 0.72, collecting costs 0.21): tasks #901 (plan cache),
  #904 (member tables) and #891 (marks in the balance kernel) already own it.
- K/Q wait, 0.97 ms a call: one profile job that splits it into the first step and the later steps,
  and times the reader between the unit table and each K delivery (ring shard arrival, mask slice
  reads, K piece reads, Q push). Exabox only (no profiler build on blx04). Not started: follow-up.

## Required lines

- cells: op-ms-before 11.645 (exabox) and 11.612 (blx04 job 897), both from #873; op-ms-after,
  clip10s-before, clip10s-after, unit-tests: not run, no change exists to measure or test.
- reconcile: no clip was run. On record for ltx-rt: 13.15 s = preamble 0.1 + first step 1.4 +
  7 x 1.414 + VAE 1.35 + other 0.35, residue 0.05 s.
- ab-check: no new profile bucket. #873's swap bucket, net 0.646 ms a call x 48 = 31.0 ms a step,
  equals its unprofiled A/B (31.0 ms a step); `fasth3-reconcile bucket` passes. The swap's cost
  part (0.112 ms x 48 = 5.4 ms a step) has no A/B of its own on record. No A/B of the K/Q wait or
  of the unit-table wait is on record. Profiler cost is its own bucket in #873 (0.37 ms a call,
  taken out). #840's 1.40 ms a call attributed to the swap is retired by #873.
- gap: the 10 s Sol clip is 13.15 s against the 3.7 s target; the sparse step is 1414 ms against
  the 1217 ms that 1.55x needs. This task adds no cut: cut D as specified is worth at most 0.04 s a
  clip (measured ceiling). Open cuts in this row: unit-table wait up to 1.01 ms a call = 0.39 s a
  clip at 384 calls (estimate, shared with #901 and #904); K/Q wait up to 0.97 ms a call = 0.37 s a
  clip (estimate, not attributed yet). Table: /home/smarton/fasth3/private/gap-table/index.html.
