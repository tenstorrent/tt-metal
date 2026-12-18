# Recurrent state paired with vLLM automatic prefix caching

Off by default. Use `--prefix-slots 16` in the logged launcher or evaluator
after checking that the selected KV layout passes the served probes.
A checkpoint saves 32 layers × 6 heads × (2112 BF16 + 8192 FP32) per rank.
A single data movement program handles a save or restore across 96 cores
with two heads per worker. The per-chip transfer floor at 512 GB/s is
2 × 7,102,464 B / 512 GB/s = 27.744 µs. The 32-slot limit requires
216.75 MiB per chip. No separate KV copy is needed.

## Scheduler contract

The single-process TT executor and scheduler share EngineCore. The pinned
plugin clips the scheduler's computed blocks through `prefix_hit_clip`.
The callback compares the full token bytes including the last reusable
32-token block. It never extends vLLM's KV hit. It leaves at least one
prompt token for logits generation. A match is pinned by request object
identity via the weak-referenceable vLLM token list, even if the request
waits for KV capacity. Cancellation releases that pin with the request.
Without a stable owner, the callback returns zero. Duplicate requests
have independent pins. An evicted entry is a scheduler miss. If every
slot is pinned, skip saving and preserve all outstanding matches.

All hits restore on CQ0 before any new saves. The last complete page in a
ragged chunk gets its own snapshot before processing the suffix, at most
31 extra prompt tokens to process next turn. Splitting can cost a prefill
launch. Replacement prefers the current lane's last unpinned snapshot
during prompt chunking. Releasing a physical lane leaves its latest
snapshot available to the next turn on any lane. A reset of vLLM's pages
removes the KV hit prerequisite, so no model snapshot alone yields a hit.
There are no per-decode saves. Generated tool actions and observations
between turns still need prefill as part of the next prompt.

## Per-chip KV pressure

The allocator and launcher use the same threshold in `tt/cache_size.py`.
Requested capacity rounds up to pages, plus one 32-token guard per user.
Through 589,824 physical tokens, eight attention layers use 10,240 B/token
including the BF16 indexer. Above that the BFP8_B KV and BF16 indexer use
6,400 B/token, a 37.5% reduction. The full BF16 capacities after guards
are 147,424 tokens each at four users and 73,696 at eight. The snapshot
admission budget allows 5 GiB of rounded requested KV plus the guards.
These figures omit weights, trace storage, live recurrent state, scratch
and allocator overhead. They predict sizing only.

| Users | Tokens per user | KV layout | Requested KV GiB | Prefix budget |
| ---: | ---: | --- | ---: | --- |
| 4 | 131072 | BF16 | 5.000 | yes |
| 8 | 102400 | BFP8_B | 4.883 | yes |
| 4 | 163840 | BFP8_B | 3.906 | yes |
| 5 | 163840 | BFP8_B | 4.883 | yes |
| 6 | 163840 | BFP8_B | 5.859 | no |
| 8 | 163840 | BFP8_B | 7.813 | no |

Eight-worker sharing at `--context 163840 --kv-tokens 819200` allows a
102,400-token mean live history at full occupancy. Check actual preemption,
accuracy and long-context stability before using this layout for scoring.
Start the short SWE tasks at four users with 524,288 total BF16 tokens.

## Validation

The CPU tests cover clipping, weak owner release, delayed requests,
duplicate pins, evictions, remaps and ragged continuation. A separate
host-only probe against the pinned vLLM ConstantList and plugin callback
clipped a 224-token hit to a 128-token checkpoint. The initial device
fixtures at 7c82de9349 and 4dfed3107f failed before the copy probe, first
with a tensor passed where a sequence was expected and then with a missing
cache argument. Both test setup bugs were corrected.

For device validation queue `tt.prefix.check` followed by
`serving.check_prefix GOLDENS --cache PACKED --users 4 --context 4096
--chunk 128 --length 399 --kv-tokens 524288` and repeat at 655360 tokens.
The second case selects compact KV. Confirm the reported physical layout.
Check the restore count against HTTP cached usage, cold and repeated token
identity, changed inputs, and concurrent seeded generations. Repeat with a
longer ragged prompt before relying on session reuse.

Estimated 0.25 agent h for the store, scheduler and probes and 0.10 h for
memory budgeting. Actual about 0.18 and 0.07 agent h through CPU checks.

At bf823b16bb the device copy check verified both distinct snapshots bit
for bit on all four chips across every history and recurrent state tensor.
Traced save took 55.155 µs and restore 55.720 µs, respectively 50.30% and
49.79% of the 512 GB/s bound. The complete job took 9 s. This test
exercises the state buffers independently of scheduler clipping.
