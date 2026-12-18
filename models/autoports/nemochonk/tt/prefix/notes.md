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
By default, generated tool actions and observations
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

## Opt-in long and generated prefix checkpoints

At 8676e9f323, --prefix-tail moves the last prompt snapshot to the
preceding page when a prompt of 32,768 tokens or longer ends exactly at
a page boundary. vLLM requires the last token for next-token logits.
Without a checkpoint before that token, identical repeats of a 32,768
token prompt can miss every snapshot. The opt-in restores 32,736 tokens
in the CPU test. The tradeoff is up to 32 extra tokens of recomputation
on a true extension plus a short final prompt bucket on an aligned input.

--prefix-generated snapshots device state after each complete page of
consumed generated inputs. On a reload the supplied input ID is
authoritative. On a resident step the exact preceding sampler output
is needed. A private cell per sample receives the ordinary asynchronous
host readback. No callback uses the current lane mapping. The model
thread publishes a candidate only after every consumed input is known.
An incomplete or cancelled snapshot remains invisible and releases its
slot on retirement. A delayed callback can only update its old cell.
The generated key never includes an unconsumed final token. Matching
still requires vLLM's full KV hit, including its page checks.

A lane normally retains the original prompt and a rolling generated state.
A replacement reuses its unpinned prior slot. After CQ0 has enqueued a
restore, a single scheduled reader can drop its pin under the synchronous
UniProc executor. Shared readers retain their pins independently. When
generated snapshots are enabled, eviction first considers superseded
prompt anchors, then the lane's own prompt, then unpinned LRU entries. When every slot is pinned or waiting on
an ID, saving is skipped. No default flags changed. The CPU coverage
includes delayed completion after preemption, host-forced overrides, lane
remapping, full pin pressure, rolling eviction, aligned tails, last-page
bounds and exact teacher comparisons. Estimated 0.25 agent hours, actual
0.15 through CPU tests and pressure analysis.

### Measured input overlap and simulated pressure

The unmodified SWE easy job 1797567445-59d6729848 used 15 turns and
480,282 prompt tokens. It restored 430,944 and computed 49,338 with
prompt snapshots. Every next prompt retained the preceding consumed
output exactly. Including generated pages could recover 16,928 more,
leaving 32,410 computed prompt tokens, a 34.31% reduction in remaining
prompt work. The 541 generated page copies at the isolated 55.155 µs
save time would add 29.84 ms before host and scheduling overhead.
The gain in wall-clock time must be measured separately.

Run from the checkout with the job directory as the first argument to
`python -B -m models.autoports.nemochonk.serving.prefix_sizing`.
The CPU replay duplicates the exact turn schedule across simulated users,
changing just the first token by lane to obtain independent prefixes.
All requests arrive together and readbacks lag by two steps. It assumes
the corresponding KV pages remain available. The table shows mean
restored tokens per user across all turns. This is a slot-pressure
simulation, independent of the device memory and timing measurements.

| Users | Slots | MiB per chip | Prompt only | With generated pages | Skipped saves with generated pages |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 108.375 | 430,944 | 447,872 | 0 |
| 4 | 16 | 108.375 | 430,944 | 447,872 | 0 |
| 8 | 16 | 108.375 | 430,944 | 447,872 | 0 |
| 12 | 16 | 108.375 | 154,400 | 447,872 | 0 |
| 16 | 16 | 108.375 | 16,128 | 447,872 | 0 |
| 16 | 32 | 216.750 | 430,944 | 447,872 | 0 |

Before retiring unique readers and adapting anchor eviction, 16 slots
restored only 161,835 tokens per user at B12 and 18,816 at B16 in the
generated case. After this change, one slot per user suffices for this
trace, saving 108.375 MiB per chip at B16 over the prior 32-slot layout.
The CPU suite also covers reversed arrivals, duplicate pins and anchor
eviction. Estimated 0.1 agent hours, actual 0.06. The 5 GiB KV pressure gate
still applies independently. A 16-user server at 819,200 compact slots
offers a 51,200-token mean live history before preemptions. A 4-user
server at 524,288 BF16 slots offers 131,072 tokens per user. Check the
actual distribution, since shared pool pressure can evict needed KV
blocks even when recurrent states fit.

## Device replay of generated pages

Job 1797568899-7636433f2b used --prefix-generated and --prefix-tail with
four lanes, 524,288 BF16 KV tokens and 2,048-token prompt chunks. The
first three exact recorded requests of psf__requests-1142 were replayed
with 128 greedy output tokens each. A separate continuation appended
the last replay's actual sampled tokens. Each cold control followed an
explicit vLLM prefix reset.

| Case | Prompt | Restored | Tokens matching cold | Reuse elapsed s | Cold elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turn 1 | 1,167 | 0 | 128/128 | 1.874 | 1.843 |
| Turn 2 | 4,103 | 1,152 | 128/128 | 2.923 | 3.444 |
| Turn 3 | 14,261 | 4,096 | 128/128 | 7.026 | 9.117 |
| Generated continuation | 14,389 | 14,368 | 8/8 | 0.187 | 8.046 |

All 19,616 restored prompt tokens were consistent between scheduler
usage and model counters. The trace issued 776 decode steps, including
768 resident steps, with no host sampling. The cache saved 20 generated
pages with no dropped or skipped snapshots. These sequential checks
reached one active user. They establish greedy token agreement on the
listed cases, leaving distribution and concurrent checks separate.

Job 1797569521-012c28aa3b repeated a 32,768-token prompt with both
options and BF16 KV. The 32,729-token prime generated the next seven
recorded IDs, so the first extension restored 32,736 tokens. A cold
control, same-prompt hit, changed first token, seeded cold call and
four concurrent seeded hits all passed their cache and token checks.
Six hits of 32,736 matched both counters at 196,416 total tokens.
The maximum difference in the extension and cold token log probabilities
was 0.0406294. The logits need separate distribution checks even when
all generated IDs match. Host sampling accounted for 115 of 161 decode
steps in this explicit logprob probe. No save was skipped.

The 25-turn xarray job 1797570113-f7decc1889 restored 740,704 of
801,229 prompt tokens with 16 prompt-only slots. A CPU replay of its
exact token IDs reproduced that count. Enabling generated pages in
the replay produced 605 generated saves and restored 759,904 tokens
with no skipped or dropped saves. That would leave 41,325 prompt rows
instead of 60,525, a reduction of 31.72% under the same KV availability.

## Replay provenance and projected benefit

Job 1797572743-7b49aa3a34 isolates the source of drift on SWE easy turn
two. Cuts at 1024, 1152 and 1280 using pure prompt arithmetic gave
bitwise identical GDP state at 4096 and logits at 4103. Every poisoned
restore reproduced all 64 tensors over four TP replicas. Replacing the
last of 16 prompt rows after 1152 by one B1 decode step changed layer
zero immediately, including nine convolution values and 195,753 state
values. All 262,144 logits changed, with maximum absolute difference
0.215656. Extending this route to 1280, then finishing the turn with
prefill, produced a terminal maximum of 0.957600. The first generated
token was already sufficient to reproduce the state mismatch.

Using the 4K extension times from 1797572579-1d2ad334ef for 128,
512 and 2048 physical rows, serving.prefix_projection replays exact
request IDs and the model's slot logic for each serial job at 16 slots.
The projection assumes sufficient KV, 2048-token scheduling, pure
prefill tails and the same physical buckets as the three measurements.
Each launch is costed at the measured 4K prefix until additional prefix
timings are supplied. The numbers exclude the overhead of extra saves
and model shorter and longer prefixes only approximately.

| Job | Turns | Prompt-only restored | With generated | Prompt-only projected s | With generated s | Saving / observed task wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1797567445-59d6729848 | 15 | 430,944 | 447,872 | 16.38 | 11.71 | 1.63% |
| 1797570113-f7decc1889 | 25 | 740,704 | 759,904 | 22.55 | 17.13 | 1.52% |

The restored prompt-only counts match the measured jobs. Generated
reuse adds 541 and 605 saves and increases the hit on every subsequent
turn. The tail flag adds no hit in either recording. Keep both off
because the small projected wall saving comes with measured drift.

## Prompt KV publication experiment

At 08:36 UTC the estimate was 0.30 agent h plus two isolated HTTP
checks. In the pinned vLLM, KVCacheManager.allocate_slots publishes
through request.num_tokens, which includes consumed decode positions.
BlockHashToBlockMap.get_one_block selects the first physical block
for a hash when duplicates exist. An earlier request can therefore
supply decode KV to a later request that restores recurrent state
from pure prefill. Token prefix equality alone cannot distinguish
the arithmetic used to produce those blocks.

The opt-in `--prefix-prompt-only` flag requires snapshots. In this
model's UniProc worker it caps cache publication at the prompt end.
No scheduler counters, active decode pages, token positions, tests
or sampling policies change. Unrelated clip owners use the original
method. This flag excludes `--prefix-generated`. The CPU duplicate
hash test models a full and a partially generated page becoming
visible to a third request under the original policy. It verifies
that the new policy retains the recomputed prompt pages instead.

Run `serving.check_prompt_kv --load-log <SWE job> --cache <weights>`
twice, first with `--negative-control` to observe prior behavior,
then without that option to check the gate. The first prompt and tool
observations are from the selected SWE job. The actions between them
are this run's exact greedy outputs. Add `--recorded` for the unchanged
original inputs. Each run audits page IDs and owners, hashes the full
final logit vector, and compares all greedy IDs with cold controls.
At 08:40 UTC initial implementation and 36 CPU tests used 0.07 agent h.

## Default prompt publication

Estimate 0.10 agent h at 08:52 UTC for resolving the default and
auditing existing pin, cancellation and preemption handling.

The 1797583808 control at 07b51a73df used the first three turns and recorded
tool observations from 1797567445 with 256 actual greedy outputs per
turn. Neither generated snapshots nor the earlier tail option was on.
The cache published eight pages containing decode rows on every call,
including the three cold controls. The 32 reused decode pages below
all came from physical blocks observed in that request stream.

| Request | Prompt | Cached | Decode pages reused | Cold logit hash matched | First differing greedy index |
| --- | ---: | ---: | ---: | --- | ---: |
| First | 1,167 | 0 | 0 | yes | — |
| Second | 4,171 | 1,152 | 0 | yes | — |
| Repeat second | 4,171 | 4,160 | 8 | no | 125 |
| Third | 14,320 | 4,160 | 8 | no | 115 |
| Repeat third | 14,320 | 14,304 | 16 | no | 97 |

The control demonstrated that disabling generated recurrent snapshots
alone does not prevent later use of decode KV. An explicit
`--negative-control` requests the old behavior from the diagnostic
server. The diagnostic opt-out requires development mode and the
page audit. Generated snapshots remain an explicit experiment that
also allows generated KV. Ordinary launchers with snapshots select
prompt-only publication. Without snapshots there is no cross-request
cache. Active decode still writes every page needed for generation.

Job 1797584368 at 2bdaa9aaf2 used the same request construction and
prompt lengths. Cached counts remained 0, 1,152, 4,160, 4,160 and
14,304. It published and reused zero generated pages. Each of five
full-vocabulary logit hashes and all five 256-token greedy outputs
matched that job's cold controls. Compare within each job because the
builds differed. EngineCore closed all devices before the API client's
shutdown-side EngineDeadError and the server reported exit status 0.
The resolution changes and 36 CPU checks took 0.05 active agent h.

### Single-reader retirement under concurrent prompt pressure

Estimated 0.15 agent h at 09:02 UTC for opt-in bookkeeping and CPU
pressure tests. At 16 users with 16 slots, scheduled hits can leave
no unpinned slot for a newer prompt until a request exits. Retirement
on the host adds no TT programs, buffers or copies. The possible saving
is the cost of refilling prompt prefixes displaced by skipped saves.

The optional `--prefix-retire` setting requires 12–16 users and
prompt-only KV. It keeps a unique request's slot pinned until the
restore copy returns successfully. CQ0 orders all restores before
saves, including between consecutive batches. The cache then prefers
that lane's own slot when saving a longer prompt. Multiple distinct
owners prevent early release for the entire lifetime of those pins,
even if cancellation leaves only one reader. A new first reader resets
this guard. Invalid keys, non-weakref owners, failed copies and
simultaneous duplicates are covered by CPU checks. The launcher rejects
combining retirement with generated state or the unsafe page control.

Replayed the 15 psf__requests-1142 turns from job 1797567445 using
`serving.prefix_sizing <job> --retire`. Active time 0.08 agent h,
40 CPU tests passed. The pressure model uses synchronous arrivals,
distinct first tokens across lanes, whole 2,048-token chunks, zero
generated snapshots, ordinary tails and sufficient KV. All figures are
modeled tokens restored per user across 15 turns. A shared 524,288-token
pool has only 32,768 tokens per user at 16 users, so real long sessions
can have lower hit rates and preemptions.

| Users | Slots | Retain pins | Retire one reader | Released pins |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 16 | 430,944 | 430,944 | 56 |
| 8 | 16 | 430,944 | 430,944 | 112 |
| 12 | 16 | 154,400 | 430,944 | 168 |
| 16 | 16 | 16,128 | 430,944 | 224 |
| 16 | 32 | 430,944 | 430,944 | 224 |

The CPU model includes smaller capacities as controls. At B16 with 16
slots all 3,712 skipped saves disappeared. At B12, baseline saves
evicted older unpinned states of other lanes. With retirement the lane
overwrites its own snapshot. The served policy remains opt-in pending
hardware checks of actual cache pressure and exact cold comparisons.

### Paired publication control

Job 1797584694 at f869095f26 ran `check_prompt_kv --paired` with the
same code, inputs and device parameters in two server launches. The
negative flag allowed 64 generated pages into APC across all requests.
The default published zero. Prompt cache counts were identical, so
the improvement comes from page identity. Each row compares a
256-token greedy completion and the full terminal logit hash against
the matching cold prompt. Offsets below are zero based.

| Request | Tokens cached | Stale pages in control | First greedy mismatch in control | Default |
| --- | ---: | ---: | ---: | --- |
| turn0 | 0 | 0 | exact | exact |
| turn1 | 1,152 | 0 | exact | exact |
| turn1_repeat | 4,160 | 8 | 80 | exact |
| turn2 | 4,160 | 8 | 87 | exact |
| turn2_repeat | 14,304 | 16 | 87 | exact |

Only the three stale control requests had different terminal logits.
Both server exits and the enclosing job reported status 0.

On 1797585159 at 8c1e4d53b1 the B16 server with early retirement
logged one retired pin at each of the four hits (1,152, 4,160, 4,160
and 14,304 tokens). All five 256-token greedy outputs and terminal
logit hashes matched the cold controls with no generated pages
published or reused. This sequential test exercises the B16 server's
cache behavior on one trajectory. It does not measure concurrent
pressure or disambiguation of duplicate requests.
