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

## As coded (2026-11-27, commits 38e769ecd08 and 7b803fb972e): where this differs from the text above, this holds

- Stage 1 only: the plan page holds each core's unit table (64 words a core) and then the partner page (the Q
  block count rounded up to 16 words). About 32 KB a layer a chip at the 10 s shape, 1.6 MB for 50 layers. The step
  plan pages (stage 2, about 33 MB a chip) and the member tables are not saved.
- The plan is an optional input tensor of the op (`plan`), one DRAM page per layer, allocated by the caller. Whether
  it is given is part of the program hash; `plan_reuse` is not: it is reader runtime argument 8, set again on every
  cache hit. A plan given without load balancing is ignored.
- Reuse signals: host to the readers (the runtime argument); reader core 0 to the balance core (the cost semaphore
  raised by `kReuseCosts`); balance core to the gather writers (the flag counts its steps from `kReuseFlag`). A
  reader sets its own table semaphore after reading its table from the plan.
- A reuse call still waits for every device to start it: the writers send the `tables_arrived` count without the
  cost page and the balance core takes it before any row moves. Without it a device one call ahead could write
  rows into import buffers a slower device still reads for the previous call (review finding, fixed in 7b803fb972e).
- Model: `H3_SOL_HOLD=1` (default off) holds each layer's mask (the pre-pass's own `mask_reuse`) and its plan from
  a generation's first forward. Pool and both gathers still run every call. Every generation starts afresh
  (`_set_sol_attention` resets the hold). The switch is ignored under denoise traces (the 4x8 denoise runs eager).
