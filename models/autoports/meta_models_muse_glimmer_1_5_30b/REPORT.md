**Status:** item: speculation (verify and acceptance tests, acceptance of the drafter on fp32) and ring prefill acceptance · started 2026-12-26 02:41Z · next: long-context accuracy, mixed load, gated evals · decode DRAM utilization (batch 1, 32K): 0.985 (14.34 ms, HiFi3)

# Muse-Glimmer-1.5-30B on QB2 (1×4 Blackhole)
Work in progress; the gates table goes here.

## Served builds
| build | commit | API tests | GPQA-10 | SWE-bench Pro short | 128/128, 1 user | note |
|---|---|---|---|---|---|---|
| b1 | 629671f6e64 | 22/22 | see its scan | not run | - | the pass of `presence_penalty` on `repeat_trap` hung on one near-tie, see below |
| b2 | 1827db0b410 | **21/22** | 8/10 [49.0, 94.3] | 2/2 raw, not valid (harness fault) | 70.2 tok/s, first token 45 ms | |

**API test that failed on b2:** `test_penalties[presence_penalty-1.2-repeat_trap]`, "no effect: every seed's output is identical". The reply
is one sentence repeated ("The cat sat on the mat."). On b1 3 of 5 seeds left it, all at character 2935, the other 2 did not.
Class: open until the fp32 check (reference/penalty_check.py) says what a correct penalty should do there. Counted as failed.

## Faults found in the setup
- Harbor's network sidecar replayed a connection's earlier requests when a reply took over 15 s, so agents continued from an old,
  shorter history (26 of 130 requests of b2's SWE-bench Pro short). It would have hit all of DeepSWE. Fixed and shown fixed on a slow
  mock server (evals/EVALS.md). That b2 result is void and is measured again on the next build.
- A host-side check of a subagent imported ttnn for about 30 s (2026-12-26 03:01:30Z) while b2 served the API tests. No error in the server log.
- A subagent's `pkill` by pattern was denied and not retried.
