# T4096 expert pipeline trials

All variants start with `all_late2`, a local three-lane plan, two expert
phases, BF16 shared weights, packed shared outputs and a 128-row tail.
They change one fused program. No extra dispatch or tensor is needed.
Smaller buckets and T8192 keep their existing schedules.

## Budget

The 28-layer `all_late2` comparison in job 1797636349 took 255.751 ms,
or 9.13 ms per MoE layer. Profiles of earlier schedules showed two
independent limits. A lane takes about 12.7 µs per group. Meanwhile
the TP exchange must wait for both its routed sum and its quarter of
the shared down projection.

Using all 28 FP32 router lists, model each successive 128-row receive
as the later of the preceding receive plus 122 µs or the last required
group plus 180 µs for sum and receive. Include 110 µs to finish
combining and a measured residual of about 295 µs. With a first routed
group near 1.99 ms and shared release near 4.97 ms this predicts about
9.28 ms. Moving the shared release to 3.9 ms and routed cadence to
11–11.5 µs predicts 8.23–8.44 ms. If the receive interval rises to
128 µs and shared release slips to 4.2 ms the estimate is 8.70 ms.
These are estimates for selecting trials. Only a paired full-stack
measurement can establish a gain.

## Independent changes

* `split` runs shared W2 on the 16 tilers after all shared W1
  stores have drained. The original workers can start the latent
  expansion as soon as its first normalized panel arrives. Each W1
  reader acknowledges a 256-row input panel after its writes complete.
  Together the final acknowledgments protect the CB24/CB27 alias.
  Shared W1 keeps four pieces and the two projections keep packed
  triples, W2 prefetch and quarter release. A separate CB30 holds six
  pages on the tilers.
* `tilize` gathers each 192-byte latent stripe into W2 CB25, retiring
  the projection first. This removes six 32-byte local reads per live
  row. The W2 compute kernel tilizes three pages and publishes them
  in CB16. Its first eight groups prime W1. Gathering W1 group g and
  latent group g+8 shares one read barrier. Tiling g+8 precedes W2
  GEMM g. The W1 and latent rings hold 24 and 32 groups, respectively.
  Before writing g+8, each W2 worker has read g from all eight W1
  peers, so every W1 peer has finished reading latent g. The fourth
  CB25 page is padding for a four-page stride in the 64-page ring.
* `reuse` builds identical permutations privately on the 16 workers
  in each lane. The 96-record lookahead prefers the expert already
  resident in the same parity slot. It contracts near the last 64
  groups. Each worker updates its local deadlines to cover all groups
  in the original panel prefix. Both weight planes still reserve and
  publish both slots. A hit skips only their DMA. Mean predicted
  reuse on the FP32 lists is 358.54 groups, about 0.49 GB of avoided
  reads per chip, with 8 KiB of extra scratch per worker.

## Checks

Run `python3 -B -S tt/moe/prompt/verify_pipeline.py` from the model
directory. It compiles the actual local ordering code with ASan and
UBSan and compares all panel deadlines and offsets with an independent
search. The standalone device check below also verifies DMA hits on
all 48 weight workers on every rank against the device-selected IDs.
It retains the inherited four-phase control, FP32, rank equality,
inactive rows, eager/traced and snapshot checks. Route this through
the device job wrapper with M set to the model directory.

```sh
tt.audit --layouts tt.moe.prompt.check "$M/reference/_local/fp4096" \
  --cache "$M/.work/cache" --rows 4096 --layers 5 27 --profile --stalls \
  --dual --fast-dual 1 --phases 2 --balance 0 --expert-vc one --tail-plan 0 \
  --expert-pipeline all_late2 split reuse tilize both all-three all-three-pack
```

`both` combines split and tilization. `all-three` adds reuse. The
`-pack` variants move the W1 activation to PACK. `all-three-half`
releases the first 64 normalized rows early. Class attributes
`Prompt.packed_split`, `Prompt.tilize_latent`, and `Prompt.lane_reuse`
or the same keys in `Prompt.local_reads` select these options.

## T4096 local reads and assignment

In job 1797637516 the fourteen paired snapshots were identical.
Across all 28 layers in job 1797638583, the compact layout with
all three changes took 245.481 ms and adding PACK took 247.820 ms.
Compact reuses the three FP32 pages of CB11 for the six BF16 pages
of CB30 after the shortcut drains. This reduces the high water by 12,288 B
to 747,648 B. The larger layout had exceeded the available space
by 5,248 B at program 480 in job 1797638121.

* `norm24` retains normalized rows on the 16 helpers and fetches
  stripes from their CB15 as each 128-row panel becomes ready. The
  last read in a panel acknowledges that its pages can be reused.
  This removes 17 DRAM transfers of 4096 × 1024 BF16 values per chip,
  142.6 MB or 279 µs at 512 GB/s. Only the first 768 values per
  row are read and tiled. `norm32` includes the unused padding.
  In job 1797638964 layers 5 and 27 fell from
  8.83 and 8.76 ms with `compact` to 8.47 and 8.36 ms. Both paired
  snapshots were identical.
* `p1536` lets each of 16 W1 workers tile its own stripe of the first
  1,536 input rows while the shortcut runs. An earlier W1 finish of
  up to 700 µs could advance TP release. In the same job W1 did finish
  about 600 µs earlier on layer 5, but the planner finished about
  680 µs later. This trial stays off.
* `prefer4` extends `norm24`. Each full expert group retains its last
  record offset in the planner's table. The next group prefers that
  lane, provided it has space and adding the group leaves the difference
  between the shortest and longest lists at most four. Counts and
  deadlines now use local group units throughout. Predicted mean reuse
  on the 28 FP32 lists rises from 359 to 520 groups. At 1,376,256 B
  per group this would remove about 222 MB of DRAM reads per chip,
  434 µs at 512 GB/s. The planner cost and the TP gate can hide some
  of the gain.

Use the same paired check with
`--expert-pipeline all_late2 compact norm24 norm24-pack prefer2 prefer4 prefer8 prefer4-pack`.
The host verifier covers all three imbalance limits and still checks
the full range of fixed lane schedules.

## Short prompts and split transfers

At 128 rows, jobs 1797608368 and 1797635011 showed a 244 µs planning
path and about 12.4–13.0 µs per group on each lane. For each iteration
of the three lanes the DRAM floor is 3 × 1,376,256 B / 512 GB/s, or
8.06 µs. The first 128 rows of the 28 FP32 lists average 76.5 iterations
on the longest lane. Reducing the cadence to 10.8 µs would save about
122–168 µs. Starting 30–60 µs earlier would bring the modeled saving
to 152–228 µs per layer. This bound assumes no change to the TP tail.

The `--short-pipeline` cases compare against three lanes, inherited VC
and the original four-phase snapshot. `planner` uses the five-ID batch
planner. `front` also runs the old residual on the 16 spare workers and
prefetches the next input. `lag` overlaps each W1 and W2 gather with
the preceding GEMM. `full` combines front, lag and queue. `full-pack`
also moves W1 activation to PACK. Set `Prompt.short_reads` to a schedule
dictionary from `pipeline_cases.short_schedules()` to test integrated
timing. The setting applies only to 128 rows.

Three split-weight variants use identical weight and activation layouts.
Their `plane_issue` codes are also accepted in T4096 `Prompt.local_reads`.

* `packet` (1) issues four 13,824-byte reads and two 15,360-byte reads
  in place of the 24 smaller transfers. All offsets preserve alignment.
* `queue` (2) assigns transaction IDs 1 and 2 to CB1 and CB2. After
  issuing high g it publishes low g−1. After issuing low g it publishes
  high g. The final low plane drains at the ordinary read barrier and
  the read transaction ID returns to zero. A reuse hit still reserves
  and publishes both slots in order.
* `queue-large` (3) combines the preceding changes.

Run `python3 -B -S tt/moe/prompt/verify_planes.py` to check traffic,
both CB credits and transaction fences under ASan and UBSan for lengths
0 through 592 and four reuse patterns. A paired device job can use
the following payload.

```sh
tt.audit --layouts tt.moe.prompt.check "$M/reference/_local/fp4096" \
  --cache "$M/.work/cache" --rows 128 --layers 5 27 --profile --stalls \
  --dual --fast-dual 1 --phases 2 --balance 0 \
  --short-pipeline planner front lag front-lag packet queue queue-large full full-pack full-large
```

## Overlapping the shared projections

Affinity saved 1.96 ms over 28 layers in job 1797639717, from 234.971 ms
with `norm24` to 233.015 ms at a skew of four. Increasing the limit to
eight raised modeled hits by only ten groups. Removing the limit gave
fifteen additional hits and much less predictable lane lengths.

In job 1797639567 `prefer4-pack` finished scattering by 7.29 and 6.83 ms
at layers 5 and 27. First TP receipts came at 4.23 and 4.26 ms and the
last at 8.12 and 8.04 ms. Replaying the measured intervals, with a
3.50 ms first TP receipt and each receipt at least 150 µs after its
corresponding sum, projects savings up to 470 and 762 µs respectively.
The 128-row W1 cadence of about 65 µs leaves about 22 µs for staging
beside a 43 µs W2. The actual gain depends on simultaneous NoC traffic.

`hidden4-pack` uses `prefer4-pack` plus `hidden_l1=True`. Sixteen W1
workers pack two hidden tiles apiece into CB28. The 16 tilers can now
read the hidden tiles directly into W2's CB27. This eliminates the
intermediate write, 16 DRAM reads, and the second tilization. CB25
holds two eight-page tiler inputs, CB24 holds two 24-page tiled panels,
and CB27 holds two 32-page W2 operands. CB24 and CB27 are disjoint.
CB30 reuses CB11 only after the shortcut drains. The total static
high water stays at 747,648 B with counters enabled.

The tilers first publish input panels 0 and 1. When all W1 workers
have finished panel p, each tiler can reuse the input slot to stage
p+2 before computing W2 on p. This protects two rings. W1 has finished
every read of input p before its slot is reused. W1 cannot start panel
p+3 until every tiler has published that input, which each does only
after completing W2 reads of hidden panel p. Three panels in CB28 thus
suffice even with a slow W2 receiver. Expansion writes CB30, leaving
the final hidden panels in CB28 until every W2 reader finishes.

Run `python3 -I -B -S tt/moe/prompt/verify_hidden.py` for the host
ordering test with each of the 32 participants as the slow reader and
two induced overwrite cases. Use the T4096 job above with
`--expert-pipeline all_late2 norm24 prefer4 prefer4-pack hidden hidden-pack hidden4 hidden4-pack`.

Job 1797640844 reproduced all 16 snapshots, including identical routing
and weight reuse counters between `prefer4-pack` and `hidden4-pack`.
The latter reduced L5 and L27 from 8.510 and 8.495 ms to 8.161 and
8.038 ms. The last TP receipts moved earlier by 495 and 505 µs.
Shared W1 took 304 and 220 µs longer to finish, part of which delayed
the first expansion.

`reader4-pack` adds `hidden_reader=True` to `hidden4-pack`. On W2
the weight reader can start loading CB26 during the shortcut. It then
takes over all 16 × 128 × 16 reads of 4,096 B into CB27, moving
134.2 MB per chip to the other NoC. The writer is free to stage W1.
Recovering the W1 delay would advance W1 by up to 220–304 µs. No CB
is resized. The reader receives the same ordered 16 peer addresses
as the writer and observes the same ready counter without resetting it.
CB30's final W2 output depends on every CB27 read in that panel,
so the writer cannot signal reuse before the reader has drained.
The host test exercises each reader as an independent slow participant.
Use the T4096 payload with
`--expert-pipeline all_late2 hidden4 hidden4-pack reader4 reader4-pack hidden-pack reader-pack`.

## Direct expansion and residual gains

In job 1797640844 the final TP receipts for `hidden4-pack` trailed the
final sums by 425 and 526 µs. Each 128-row window spent another
20–29 µs on normalization, about 55–72 µs on expansion and 24–43 µs
finishing the residual. Direct delivery removes two transfers of
4,096 × 6,144 B per chip. The DRAM floor falls by 98.304 µs at
512 GB/s. Combined with 5–10 µs per panel from faster residual
processing, the target is 120–300 µs per layer before the last
sums become limiting.

* `hidden4-direct` adds `expanded_l1` to `hidden4-pack`. The 16 W1
  workers write two 192-byte stripes per row into the helper's CB14.
  The first helper publishes the common base through semaphore 7.
  Each half retains its 16-producer completion fence. No producer
  can overwrite a row before all helpers consume both halves and
  publish the next normalized panel through semaphore 6. CB14 grows
  from six to 24 pages. Only separate weighted-sum workers still
  allocate CB18 and CB19. Helpers now use 737,280 B before profiling,
  below the unchanged 747,648 B profiled maximum.
* `hidden4-gains` enables the existing GDP pairwise FP32 sum and
  residual gain functions. They retain the order of additions and
  separate multiplication roundings. `hidden4-both` also enables
  direct expansion. The same suffixes apply to `reader4`, `reader`
  and `hidden`.

## Shorter routing panels

In job 1797640329 the T128 planner finished at 226 µs on layer 5,
including about 80 µs from the final gate scores to complete routes.
The target is to advance the first expert work by 75–105 µs.
`lag-pack` keeps the three-stage reader and uses planner 4 and PACK
activation. `panel32` and `panel64` release tiled shortcuts in smaller
chunks, keeping the existing reader acknowledgements. `gate` divides
the routes into 56, 56 and 16 rows. After the second gate tile, all
56 selectors can begin their first row. The fourth tile releases
the remaining two groups, and all selectors still contribute to
every planner fence. `gate32` and `gate64` include the smaller
shortcut chunks. `full64` adds both changes to `full-pack`.

Run `python3 -I -B -S tt/moe/prompt/verify_panels.py` for delayed
producer and consumer checks, including an induced overwrite.
Use the paired jobs above with the following schedule arguments.

```sh
--expert-pipeline all_late2 hidden4-pack hidden4-direct hidden4-gains hidden4-both
--short-pipeline lag-pack panel32 panel64 gate gate32 gate64 full-pack full64
```

### T128 response channels

The 28-layer replay in job 1797641621 took 39.085 ms with `lag`,
41.484 ms with `pack` and 45.556 ms with `full`. Fitting layer
duration to the longest lane in the FP32 routing records gives
10.27, 12.03 and 13.55 µs per group, respectively. The isolated
`full-pack` trial took about 9.8 µs per group with all incoming
channels set to one. T128 normally inherits the channels left by
preceding programs. Closing this entire difference on 76 groups
would save about 285 µs over `full` or 36 µs over `lag` per layer.

`Prompt.short_reads` accepts `channel="one"` or `channel="late2"`.
The 48 active weight readers save their incoming control words,
install the selected channels and restore those words after the
final read barrier. Gate-only readers leave the channel alone.
The T128 trial names `lag`, `lag-gate32`, `lag-gate64`, `gate64`
and `full64` accept the suffix `-one` or `-late2`. The two
`lag-gate` variants include planner 4 and omit PACK activation.
Use `--profile --stalls` to check the programmed channels and
restoration on each rank. Compare full-model traces to determine
the effect of inherited state.

## T4096 gate and latent projection reads

At layer 5 in job 1797642414, `reader4-both` completed both
normalizations at 1.41–1.44 ms. The last sampled projection workers
finished at 1.71–1.72 ms, the planner at 1.755 ms and the first
expert W2 group started by 1.856 ms. The program finished at
7.821/7.609 ms on layers 5/27. All 14 snapshots matched. For
`expanded_l1`, the checked launch writes out the actual CB14 input
to preserve the routed-output comparison. A separate launch omits
the copy, checks the final output again and supplies all timings.

Each of 16 gate and 24 latent workers reads 25,165,824 B from 16
tilers. At 32 B/cycle and 1.35 GHz, the latent traffic alone needs
at least 874 µs per tiler. The four K pieces currently serialize
four barriers on each of 128 blocks per worker. Saving 2–3 µs per
block would recover 256–384 µs. Earlier input normalization is also
needed to reach the upper part of this range. Job 1797607945 saved
about 280 µs on the exact rounded mixes but delayed the planner
by 160 µs. Job 1797623013 overlapped projection blocks while
retaining the four barriers inside each. The present trial targets
the barriers inside one block. Joint target 120–250 µs per layer.
Engineering estimate 0.14 h, host implementation and checks 0.06 h,
device comparison estimate 0.03 h.

Set `tagged_input` in `Prompt.local_reads` to 1 for gate, 2 for
latent or 3 for both. One 96-tile turn of CB27 holds four 24-tile
pieces, each with its own transaction ID. The same worker publishes
them in K order, restores read ID zero and drains all reads before
acknowledging the tiler. Consuming all four pieces is a dependency
of that block's output. CB16 remains untouched until the expert
phase. No new bytes are reserved. Profiled peak stays 747,648 B.
Optional `input_mix` values 2, 3 and 4 select the rounded SFPU
sequence on both inputs, the shortcut alone or shared input alone.
All use independent product roundings and the existing reduction.

Run `python3 -I -B -S tt/moe/prompt/verify_tagged.py` for all 24
completion orders over 128 blocks on 40 workers. The scratch host
build also exercised eight real projection loops with mocked NoC
and CB calls under ASan and UBSan. All 190 prior descriptor cases
were unchanged. Use the T4096 payload above with
`--expert-pipeline all_late2 reader4-both tag1 tag2 tag3 tag0-mix tag3-mix tag3-shortcut tag3-shared`.
For 28-layer comparisons add the same flags to
`hidden4_reader_both_pack` with `local_pack=True`.

## Starting W1 expansion after 32 or 64 normalized rows

In job 1797643266, the last TP receipt on `reader4-both` trailed the
last weighted sum by 537 µs on L5 and 592 µs on L27. Normalization
typically took 20–29 µs per panel and expansion took 55–65 µs.
Starting one 32-row expansion block early could hide about 14–16 µs
per 128 rows. Replay the 16 measured receipt intervals, subtract
the hidden time on 31 panels and keep each receipt at least 125 µs
after its measured sum. At 14 µs this projects savings of 412 and
434 µs. Allowing 175 µs after the sum lowers those to 362 and
417 µs. A target of 4–8 µs saved per panel gives 124–248 µs
per layer. DRAM traffic and arithmetic stay constant.

Both `prefix32` and `prefix64` keep all the `reader4-both` settings.
Each helper publishes two or four local CB15 pages through W1
semaphore 5 and all eight pages through semaphore 6. Semaphore 7
continues to hold the direct CB14 address. W1 consumes the prefix
before waiting for the remaining pages. No helper can advance to
the next panel until all 16 workers return both expansion halves.
That dependency also protects CB15 and prevents a future prefix
from satisfying a late worker's current wait. The older
`all-three-half` uses semaphore 7 for full readiness and lacks
direct expansion. Use `prefix64` as the matched half-panel trial.

Run `python3 -I -B -S tt/moe/prompt/verify_panels.py`. The host
simulation delayed each of the 16 helpers and 16 consumers in
turn and caught removal of either wait. A scratch ASan and UBSan
build also exercised both sets of I/O loops and their compute
partners with mocked CB and NoC calls. All 220 prior descriptor
cases were unchanged. The profiled peak remains 747,648 B.
Engineering estimate 0.10 h, host implementation and checks
0.08 h, device estimate 0.03 h. Use the T4096 payload above with
`--expert-pipeline all_late2 reader4-both prefix32 prefix64`.
For paired 28-layer trials add `norm_prefix=32` or `norm_prefix=64`
to `hidden4_reader_both_pack` in `Prompt.local_reads`.

## Splitting expansion across the shared workers

Job 1797643955 measured 1.722 s for 8 × 28 expert layers on a 32K
prompt. A gain of 350 µs per layer would recover 78.4 ms. In job
1797643266 the two shared projections finished by 3.67 ms on both
layers. The second set of 16 workers then sat idle for about 3.7 ms.
They can run one of the two 32-row blocks in each 64-row expansion
delivery. Each block needs 144 × 64 cycles per worker at HiFi4,
about 6.83 µs at 1.35 GHz. Reading the same BF16 expansion weights
once on each additional worker costs 4,718,592 B per chip or 9.22 µs
at 512 GB/s. Input and output bytes per panel stay constant.

Account for overlap with the two halves of the residual combine.
For a measured 128-row expansion duration E and last combine time C,
estimate the interval after normalization as
`max(E, E/2 + C) + C`. Splitting both deliveries changes it to
`max(2B, B + C) + C`, with B estimated as E/4 plus contention.
Replay the measured pairs of panels as in the preceding trial, allow
1 µs per panel for the extra signals and hold the first two panels
on W1. With 7 µs of contention per block and 125 µs from final sum
to receipt, L5/L27 project savings of 362/357 µs before any benefit
from early normalization. At 10 µs those savings fall to 222/219 µs.
If 64-row readiness hides a further 8 µs, the projections at 10 µs
rise to 412/459 µs. The last receipt limits the combined gain to
412/467 µs under these assumptions. These gains include any effect
of early normalization and cannot be added to the prefix trial.

* `join` and `join64` add W2 to the expansion immediately. W2
  issues the new weight reads only after publishing its final
  hidden input. Waiting for CB26 sooner would block the reader
  that supplies those inputs. Both teams preserve every K index,
  the HiFi4 FP32 accumulation and both packed 96-channel writes.
* `join-late` and `join64-late` leave the first 256 rows on W1.
  In both pairs the name with 64 uses the early half-panel fence.
  Once W2 joins, W1 takes the first 32 rows and W2 the last 32 of
  each half. Helpers wait for all 32 completions before consuming
  that half. The two counters remain independent. No helper can
  publish a new prefix until it has consumed both halves.
* W2 uses CB31 for its normalized inputs. Its 48 pages alias CB24
  with independent cursors. All readers of the last CB24 panel must
  finish before the final W1 hidden output. W2 consumes that output
  and drains the last W2 result before reusing the memory for CB31.
  Profiled peak remains 747,648 B. Only checked launches mirror CB14.

Run `python3 -I -B -S tt/moe/prompt/verify_expand.py` for C++ block
ownership and 192 slow-worker checks. The scratch host test built
88 ASan and UBSan cases with mocked CB and NoC operations, replayed
32 schedules of the actual I/O and projection streams and checked
all 224 earlier descriptor cases. Device trials use the T4096
payload above with
`--expert-pipeline all_late2 reader4-both prefix64 join join64 join-late join64-late`.
For 28-layer comparisons set `split_expand=1` for immediate or
`split_expand=2` for delayed participation on top of the direct
reader schedule, optionally adding `norm_prefix=64`.
Engineering estimate 0.24–0.35 h, host implementation and checks
0.14 h, device estimate 0.03 h.

## T128 releases and compact plane queues

Job 1797643178 measured 35.599 ms on 28 expert layers at 149 KiB
with `full64_late2`. It beat `full64_one` by 10.2 µs per layer and
`gate64_late2` by 17.7 µs. Keep both input mixes in parallel,
64-row input panels, 56/56/16 gate releases, planner 4, lagged W1
gathers, PACK activation and explicit late2 with restoration.

In job 1797642538, L5/L27 finished the last scatter at 1437/813 µs
and the final residual at 1590/960 µs. The last weighted sum followed
scatter by 35 µs. The first 64-row TP receipt followed its sum by
55–58 µs. Across 28 sets of first-128 FP32 router IDs, the last 32
rows require 4–11 additional groups per lane, mean 6.75 groups,
or about 65 µs at the observed 9.7 µs/group. The last 16 rows
require 3.5 extra groups on average.

Replay each scatter at the group watermark times 9.7 µs, allowing
1 µs per additional release. The sum, TP and final stages start
after their input and the prior release have finished. Model their
durations as `3 + 0.5 × rows`, `4 + 0.8125 × rows` and
`7 + 0.825 × rows` µs. At 64 rows they sum to 150.8 µs. The replay
projects 39 µs for 32-row sums, 65 µs for 32-row sums and receives,
and 82 µs for 16-row sums with 32-row receives. A 75 µs gain per
layer would save 2.1 ms on a 128-row prompt.

Each expert group reads 16 × 96 × 896 B across eight banks. The
228.68 groups per layer cost 614.7 µs at 512 GB/s. Measured cadence
times 76.5 groups on the longest lane gives 742 µs. Closing 20%
of that difference would save another 25 µs per layer. All settings
retain the 24 or 32 K tiles in order and the high plane before the low.

* `sum32` sets `tail=1` for four sums. `quarter` sets `tail=2`
  for four independent TP arrivals too. Each helper receives two
  consecutive local rows, covering 32 across 16 workers. Counters
  0–3 each cover a single generation and all four rank payloads.
* `quarter-pack` sets `tail=3` to pack shared results into triplets
  and use the existing pairwise sum and residual gain functions.
  `tail16` sets `tail=4` to start each link after just 16 summed
  rows, exactly eight on each link. The eight nibbles of semaphore
  0 on each pull worker count eight sum workers apiece. The helper
  release still covers a complete 32-row expansion.
* `third` sets `dma=1` to fit three 96-tile weights per plane.
  CB26 and CB3 use their own cursors for a single 72- and 30-page
  projection in 81 and 45 pages. `deep` sets `dma=2` and issues the
  next read on each plane before publishing the previous one.
  A cumulative reservation protects both unpublished slots, even
  at wrap. The third slot can always drain because it has already
  been published. Four alternating transaction IDs separate both
  planes of both groups. The profiled peak is 691,072 B.

Run `python3 -I -B -S tt/moe/prompt/verify_short.py` for both DMA
loops under ASan and UBSan, all lane lengths 0–179, credit fields,
route watermarks and shuffled TP arrivals. Scratch tests ran the C++
planner on all 28 FP32 route sets with mocked NoC, checked both
pull loops and counted every high and low dot on 179 groups. The
232 earlier descriptor cases were unchanged. Engineering estimate
0.20–0.30 h, host implementation and checks 0.18 h, device estimate
0.03 h. Use the T128 payload above with
`--short-pipeline full64-late2 sum32 quarter quarter-pack tail16 third deep quarter-third quarter-deep packed-third packed-deep tail16-third tail16-deep`.
For paired full-model comparisons add the same `tail` and `dma`
options to `full64_late2` in `Prompt.short_reads`.

## Move the local payload write to the DRAM reader

T4096 at 16 receivers and two senders uses 8192-byte rows with
a 128-row receive window. In 1797654917 the 64 rows on each link
account for 524288 B of local copies per panel, alongside the two
directions of fabric output. Moving those copies to the opposite
NoC takes at least 12.14 µs per panel there at 43.2 GB/s. The
publisher previously spent 75–78 µs on the combined writes excluding
barriers, credits, heartbeat and waiting for input data. The expected
net gain after dependencies is 4–8 ms on the sum of 28 layers.

In the delivery trials the publisher grants permission via its
one-page CB30 after each original 32-link-row heartbeat. Static
base and 16 destination coordinates stay valid across all grants.
The reader may prefetch DRAM into CB15 but must acquire permission
before issuing any local writes for this burst. It acknowledges them
in groups of eight with a NoC write barrier before publishing the
corresponding CB15 pages, releasing CB30 after four such groups.
The publisher still issues all original per-row signals and remote
writes. No burst, CB15 reserve or receive window crosses a grant.
The next grant only follows publication of the final batch of the
previous burst, hence the reader has already released the grant slot.

The host simulator executed both C++ loops in separate threads under
address and undefined behavior sanitizers. It verified all four ranks,
both links, the two header lifetimes, normal and early-odd publication,
2048/4096/6144-byte packet limits and either processor yielding first.
All 192 streams reached 2048 rows with all acknowledgments, local
addresses, original credit thresholds and fabric headers checked.
A separate compile built 24 synthetic Blackhole data mover objects.
Static CB usage peaked at 747648 bytes with profiling on 12 layouts.

## T128 preview of route IDs and partial groups

Use the initial four rows to feed expert weights before all 128
routes are known. In four rows an expert can be selected at most
four times, so no 32-row group can be split. The first occurrences
are a stable prefix of the final lane list. Keep them in order and
check the prefix counts in the profiled comparison. The normal
payload comparison includes the ten Q25 mixture weights per token.

The options for extra depth repurpose the unused upper projection
panel after checking its live range. Test the three, four and five
slot queues with verify_short.py. For sparse gathers fetch only the
active rows. The PACK message may also describe group occupancy to
the activation kernel. Across a layer the nominal 29271 SFPU
vectors become 15874 if activation rounds up to 16-row faces or
7443 at 4/8/16/32 rows. At 40 cycles per vector this removes at most
132 or 216 µs per lane, before overlap. Do not change the MATH
order or the active arguments of SiLU. The DRAM limit at 475 GB/s
caps the estimated net gain from sparse work near 90 µs/layer.
Measure against tail16-third and active-list using the same weights.
