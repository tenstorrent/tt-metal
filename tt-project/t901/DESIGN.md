# Task 901: plan cache for held Sol masks (design note)

Written 18:25 PST 2026-11-27. Order o93; follow-up of task 872 (`tt-project/t872/ANSWER.md`).

## What is cached

The sparse ring attention op plans every call from the mask: 2.28 ms a call at the 10 s shape (task 872).

| part | ms a call | cached here |
|---|---|---|
| balance pre-pass (cost rows, cost pages round the ring, sort, swaps, unit tables) | 1.13 | yes, stage 1 |
| mask read and step plan pages | 0.39 | no: stage 2 (`continue:` follow-up) |
| member tables (`step_pieces`) | 0.77 | no: another task rewrites that build tonight |

## Where the plan lives

One DRAM page per layer and chip: a uint32 row-major mesh tensor the caller allocates and passes as the new
optional op input `plan`. Layout, in words:

    [ partner page: q_blocks rounded up to 16 ][ unit tables: cores x 64 ]

At the 10 s shape: 224 + 110 x 64 = 7264 words = 29 KB a layer a chip, 1.45 MB a chip for 50 layers
(task 872 sized 34 MB a chip for all three parts; stage 2's plan pages are 33 MB of that).
The held mask and pooled K/V themselves cost about 1 GB a device at 10 s (task 773's held mode).

## Build and reuse

- `plan` given, `plan_reuse=False`: the op plans as today, and the balance core also writes the partner page
  and every core's unit table to the plan page.
- `plan` given, `plan_reuse=True`: each reader takes its unit table from the plan page (no mask rows read, no
  costs, no wait on the balance core); the balance core reads the partner page from the plan, hands it to the
  gather writers and runs only the swap exchange. No cost page goes round the ring.
- no `plan`: today's program and kernels, unchanged.

One cached program serves build and reuse: `plan`'s presence is in the program hash, `plan_reuse` is not; on
a cache hit the host patches one runtime word of the readers and one of the balance kernel. The gather
writers learn it from the flag semaphore the balance core raises (4 = reuse, partner page ready; 5 = outputs
ready), so they take no new argument.

## How a held mask is recognised; invalidation

The op cannot tell that a mask is the one its plan was built from: the caller says so. `SolPrepass` under
`H3_SOL_HOLD=1` (default off) keeps each layer's first routed result of a request (mask and pooled K/V, the
held mode task 890 judges) and returns it on later calls; the attention module passes `plan_reuse` for those
calls. `reset_mask_reuse()` (every new request and every `prepare`) drops the hold, so the next call builds
and overwrites the plan. A plan is valid only for the mask, shape and program it was built with.

## Risks to measure

- The pre-pass wait may partly move into the K/Q wait: the timing A/B decides, not the bucket.
- The global fabric counters are never reset: the reuse path sends no table and no `tables_read` increment,
  and consumes every `imports_arrived` / `returns_arrived` increment it causes.
