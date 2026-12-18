# Split routed weights in prompt MoE

Only `--dual` in `tt.moe.prompt.check` selects this layout locally. The
model-wide switch is `MoE.dual`. It implies the original 32-input MXFP4
groups, M32 routed tiles, a transposed second matmul input, and separate
high and low streams. Keep the usual packed BFP8_B path as the control.

## Estimate before implementation

Each chip processes the same selected rows and owns one quarter of the
channels. An M32 group reads 96 tiles on each of eight banks in **each**
of W1 and W2. The complete expert set shrinks by
`28 × 512 × 2 × 8 × 96 × (1088 - 896) = 4,227,858,432` bytes per chip
(3.9375 GiB), before allocator overhead.

Per group at 512 GB/s the weight floor falls from 3.264 to 2.688 µs. Three
workers per bank handle each stage. With distinct W1 and W2 workers and
full overlap, the HiFi4 math floor at 1.35 GHz goes from
`96 × 64 / (3 × 1350) = 1.517` to 3.034 µs. These bounds cover routed
weights and products only. Projection, dispatch, activation, output and
cross-chip reductions also contribute to the full elapsed time.

Counts below use the 4096 genuine teacher rows in `reference/_local/fp4096`,
summing the ceiling of each expert count divided by 32. The actual TT
routes can differ at top-10 ties. The check prints their group count.

| Layer | Groups | BFP8 weight ms | Split weight ms | Split math ms, even lanes | Split math ms, busiest lane |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 1515 | 4.945 | 4.072 | 4.597 | 5.170 |
| 27 | 1542 | 5.033 | 4.145 | 4.678 | 5.261 |

The production assignment at 4096 rows gives lane zero 6 of every 16
groups (568 and 578 here). Job 1797602934 took 10.20–10.69 ms for
the full 4096-row program across the shared-expert variants. Estimated
split time is 10–12 ms. The shorter DRAM transfers can overlap the second
dot, though source reconfiguration and unpack cost are uncertain. The
small dot in 1797604258 took 47.07 µs with two operands vs 53.10 µs with
one. Its 1,587 BF16 differences illustrate that lossless weight recovery
does not guarantee identical accumulation.

## Storage and checks

The two weight buffers take exactly the existing 208,896 bytes per
worker. During BF16 projection CB26 covers the first 72 tiles and CB3
holds the final 24 followed by six unused tiles. The projection consumes
four ordered 24-tile stripes in one FP32 destination. Once routing
finishes, CB1 holds two 128-tile BFP4_B slots, each with 96 live tiles.
CB2 holds two 96-tile BFP2_B slots. No padding crosses the DRAM link.
The high and low products accumulate into the same FP32 registers before
the existing nonlinear activation or output packing. The kernel supports
the production four-stripe projection, ordinary packet reads and HiFi4.
Other experimental pipeline variants have guards.

CPU validation covered descriptor sizes and a host simulation of the
reader source with both projection roles, 34- and 48-word record strides,
all banks, all three lanes and 1,542 groups. Packet offsets, alignment,
bounds and both ring wraps passed. Cached streams for layers 5 and 27,
both matrices, experts 0, 63, 64 and 511, reconstructed exactly across
four chips against the original MXFP4 checkpoint.

Run through the device job wrapper, using the same command without
`--dual` for the BFP8 control.

```sh
python -m models.autoports.nemochonk.tt.audit tt.moe.prompt.check \
  "$M/reference/_local/fp4096" --cache "$M/.work/cache" \
  --rows 128 512 1024 2048 4096 --layers 5 27 --profile --dual
```

The standard FP32 comparisons, router checks, rank equality and
eager/traced equality stay enabled. End-to-end KL and served-path
checks are still needed before using this mode by default.

Estimated 0.20–0.30 agent hours. Implementation, static checks and CPU
validation took 0.15 agent hours, excluding queued device validation.

## Source-only format switch

The prompt check accepts `--dual --fast-dual 0 1` for a paired
comparison. Mode zero retains both format updates and matmul init calls.
Mode one only refreshes the transposed weights on srcA. Blackhole
`llk_unpack_reconfig_data_format_srca` obtains the new FIFO page size
from the CB. Both operands map four full 16×16 faces to the same
exponent family with no transition to integer data. W1 retains its
post-activation matmul initialization. W2 only changes the source.

A reduction of 200 cycles per format transition would save at most
0.171 ms across the busiest lane over 578 groups before overlap.
The CPU compute mock checked 513 groups and 128 projection panels
per role in both modes, including accumulation order and activation
placement. CLI checks covered default, paired and invalid options.
Estimated 0.05 agent h, actual 0.03 through CPU checks.

## Full prompt measurements and reduced phase probes

Job 1797606350 passed the FP32, route and traced replay checks at
all five sizes. Measured elapsed times below are µs per fused program.

| Layer | 128 | 512 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 2630.027 | 3750.134 | 4552.879 | 7168.867 | 12319.600 |
| 27 | 1526.414 | 3094.639 | 4295.574 | 7172.095 | 12596.953 |

Actual group counts at 4096 were 1517 and 1542. Final output relative
error was 0.00234 and 0.00578. The elapsed increase relative to the
fastest prior 1797602934 schedules averaged 2.21 ms, projecting to
about 0.49 s per 32768 tokens at 28 MoEs. For layer 27 the planner
finished in 1.790 ms compared to 1.796, while W1 finished in 11.865 ms
compared to 9.636.

The matmul consumes weights on SrcA and activations on SrcB. Only the
upper SrcA portion is significant. Straight HiFi2 uses phases 0 and 1,
losing the last activation bit. In a CPU product test across all 16 E2M1
codes and 256 signed normalized BF16 significands, 1792 of 4096 products
changed. For 128 teacher shortcuts projected to BF16, masking this bit
changed 49094 and 49107 of 98304 activations at layers 5 and 27. The
first 1024 outputs of W1 for first-token experts 220 and 289 showed
relative errors of 0.00408 and 0.00387 in FP32 matrix products.

HiFi3 takes phases 0, 1, 2. The custom two-pass mode uses phases 0 and 2
by setting the fidelity increment in ADDR_MOD_5 to two. Both preserve
all 4096 products in that CPU test. The measured busiest lane at layer
27 has a math floor of 5.26 ms with four passes, 3.95 with three, and
2.63 with two. Both reduced floors fall below 4.15 ms of weight DRAM.
The custom mode keeps the ordinary Blackhole non-row matmul resets
from `llk_math_matmul.h`. The phase changes leave projection, activation
and packing untouched.

Use `--dual --phases 4 3 2` with the full check above. Four must run
first to supply the control snapshots. Repeating this comparison with
`--fast-dual 1` tests the same passes with source-only switching. The
CPU mocks checked both combinations, each routed matrix and 513 groups
per role. Estimated 0.07 agent h, actual 0.06 through CPU checks.

### Phase validation on hardware

Job 1797607496 passed all sixteen comparisons with the split HiFi4
control. Timings in µs include the unchanged routing and projections.

| Layer | Rows | Four passes | Three passes | Phases 0 and 2 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 128 | 2633.823 | 2347.213 | 2048.622 |
| 5 | 512 | 3743.805 | 3359.436 | 2954.456 |
| 5 | 2048 | 7173.174 | 6442.283 | 5712.167 |
| 5 | 4096 | 12311.429 | 11110.017 | 9972.049 |
| 27 | 128 | 1527.329 | 1386.954 | 1245.259 |
| 27 | 512 | 3086.872 | 2766.607 | 2433.305 |
| 27 | 2048 | 7178.248 | 6446.670 | 5716.221 |
| 27 | 4096 | 12466.629 | 11243.227 | 10060.523 |

The 4096-row average saving of 2.373 ms projects to 0.53 s per 32768
tokens across all 28 layers. The two-pass variant was also about
235 µs faster than the best historical BFP8_B configuration at T4096.
Use a matched BFP8_B control before attributing that smaller difference.

### BFP8_B input group control

The `--input-groups --phases 4 2` option in the full prompt check
reuses the same two-pass schedule without splitting the weights. Each
BFP8_B face row fits inside one 32-element MXFP4 scale group. The range
0.5 through 6 fits exactly within four aligned magnitude bits. Even after
normalization no weight has more than one nonzero fraction bit. A CPU
check enumerated all code pairs sharing a face, all signed BF16
significands and 50,331,648 actual weights in the original input layout
of layers 5 and 27, experts 0, 63, 64, 511. All were exact.

At 1542 groups the BFP8_B weight floor of 5.03 ms exceeds both the
2.63 ms four-pass and 1.32 ms two-pass busiest-lane compute floors.
Estimate 0–0.30 ms saving per layer depending on overlap. The default
layout and default four passes are unchanged. Use distinct version-two
stream caches for this control. Lower-pass partition checks on this
layout now use the same 0,2 stride as split operands. The CPU mock
checked ordinary contiguous projection access and 513 expert groups
per role. Estimated 0.04 agent h, actual 0.03 through CPU checks.

## Paired controls and occupancy

1797607845 compared complete reinitialization against source-only
switches at four phases. All 10 L5/27 snapshots matched. At 4096 rows
the two layers took 12327.7→12316.8 and 12480.5→12575.1 µs respectively.
1797608368 compared both source schedules at four and two phases on
128, 2048 and 4096 rows, again with every snapshot equal. With two phases
the source-only switch gave 9970.0→9943.0 and 10086.9→10052.2 µs at 4096,
roughly 7 ms projected at 32K. Keep full initialization as control.

1797608546 used the original input groups with a single BFP8_B stream.
All eight two-phase checks matched four-phase snapshots exactly.

| Rows | L5 four → two, µs | L27 four → two, µs |
| --- | --- | --- |
| 128 | 2046.9 → 2016.9 | 1266.9 → 1259.4 |
| 512 | 2976.0 → 2966.7 | 2519.3 → 2476.4 |
| 2048 | 5821.6 → 5790.3 | 5823.8 → 5761.4 |
| 4096 | 10197.0 → 10151.3 | 10289.8 → 10218.8 |

At 4096 the 24 W1 workers process ~1542 groups over three independent
lanes, one worker per bank on each lane. W2 mirrors that distribution.
HiFi4 gives a 2.63 ms FPU floor on the heaviest of the three streams,
also 2.63 ms for two phases of each split operand. Physical DRAM floors
for both matrices together are 5.03 ms for BFP8_B or 4.14 ms split.
1797605650 on BFP8_B measured 14.35 µs/group on primary W1 including
3.12 µs gathering, 10.04 µs waiting for the result, 1.16 µs sending.
Primary W2 overlapped 6.73 µs of input reordering with math but also
needed 4.36 µs gathering and 2.08 µs sending. Removing arithmetic alone
has little impact while the other path sets the group interval.

In 1797607945 BFP8_B, W2 lanes finished at 9574 / 9570 / 9723 µs on L5
with six groups on lane zero per five on each other lane. The same
distribution for two-phase split operands in 1797608368 finished at
9288 / 8336 / 8489 µs on L5 and 9445 / 8396 / 8599 µs on L27. Accounting
for planner release around 1790 µs, equal-duration lanes would need only
6–7% extra work on lane zero. Test balance 9, 16 and 0 against 5.
Independent lane slopes predict 500–600 µs of removable skew. Later
readout work and additional bank contention reduce the expected gain
to 100–300 µs/layer or 22–67 ms per 32K. This estimate excludes loading.
Paired timing review and lane analysis estimated 0.06 agent h, actual 0.06.

## Shared projection lookahead

1797608368 L5 with split operands and two phases finished shared W1,
W2 and expansion at 3440, 5371 and 9687 µs. The 1835.7 µs from W2
entry to exit exceeds its 1165 µs FPU floor. Each of 16 workers loads
32×2048 bytes per stripe, at least 1.52 µs on the 43.2 GB/s worker port
or 2.05 µs per stripe on the 512 GB/s DRAM bus at simultaneous demand.
There are 127 W2 stripe transitions and 96 expansion transitions within
128-row panels. Up to ~260 and ~197 µs of peak-bandwidth transfers
respectively can overlap the preceding stripe's math or output.
Additional contention and final expert stalls limit the net saving,
estimated 50–150 µs/layer if the lanes are sufficiently balanced.

The optional `--shared-ahead 0 1 2 3` control in tt.moe.prompt.check
compares the original schedule against W2 only, expansion only and
both, respectively, using 2048 or 4096 rows, staged W1 and packed
shared outputs. CB25 can be reused after tilize pops its 32 tiles.
CB30 can hold both packed triplets while the next read is pending.
W2 only starts after all W1 inputs are ready. Expansion never crosses
a normalization panel before that panel's semaphore. The CPU check
compiled the transfer loop against mock NoC and CB functions for
24 size, schedule and window combinations, checking every row was
read exactly once in order, within the release boundary and at most
one stripe ahead. No additional CB storage. Estimated 0.13 agent h,
actual 0.06 through CPU validation and publication. Hardware replay
and timing remain prerequisites to enabling this path.

1797609772 passed the complete paired lookahead matrix on L5/27 with
single-stream BFP8_B. At 4096 rows shared W2 fell from 1813 to 1351 µs
and 1813 to 1350 µs respectively. Total layer times moved only from
10189 to 10187 and 10306 to 10294 µs, since late routed groups still
controlled readout. Keep off unless a faster routed schedule changes this.

## Dedicated read virtual channels

Investigation and implementation estimated 0.20 agent h, actual 0.20
including allocation analysis, CPU map checks and mock kernel checks.

Jobs 1797607711 and 1797608622 shared the same E code. Inspector logs
listed 54 MoE prompt kernel variants with identical paths and counts,
and all 11 saved logit and suffix tensor files matched byte for byte.
The second run used exactly 147456 more DRAM bytes per chip. Its 4096-row
GDP no longer reused the 2048-row program. Reconstructing the four
additional chip programs from ELF load spans and 2048-byte RISC page
rounding yields 69 pages per chip. Nine pages on each of eight banks
explain all 147456 B. Program binaries allocate from the top of DRAM
(program.cpp, allocate_kernel_bin_buf_on_device). Tensor buffers use
the opposite default direction (buffer.cpp). The inspector files did
not record absolute tensor addresses.

1797609844 then kept identical buffers and E programs in one process.
For that run the selected routes, scores, latent values and expert
product workspaces started at 0xb231f680, 0xf7d45680, 0xf7e45680 and
0xf7f05680 respectively. GDP modes 2899390185467 and 5658840892669947
took 137.43 and 128.83 ms for GDP, 322.89 and 344.08 ms for the 28 E
layers. Even consecutive replays of each E retained the slowdown.

The Blackhole dedicated reader reuses the read command buffer control
field. In noc_nonblocking_api.h, ncrisc_noc_fast_read updates it only
for dynamic NoC. In contrast, ncrisc_noc_read_set_state with use_vc
sets a static virtual channel in both modes. brisc.cc calls noc_init
on NoC mode transitions while noc_local_state_init updates counters.
The GDP block reader selects a per-worker VC and resets its transaction
ID at exit. The ordinary expert reader can therefore inherit different
channels from the four-reader and five-reader GDP layouts.

The optional expert VC selector is restricted to routed weight reads
with at least 512 prompt rows. It runs after gate and latent projection
and route planning. It preserves ordinary address and size setup and
restores the previous control word after the final read barrier. The
previous --read-mode experiment changes both stateful packet handling
and channel and is intentionally separate. The selector works with both
split and single-stream expert payloads. No new CB storage.

* `inherit` is the unchanged default.
* `gdp4` and `gdp5` reconstruct worker assignment and VC selection
  for standard pipelined dense, GDP and DSA, in last-writer order.
  The two 4096-row layouts cover all 48 readers, differing on four W1
  and three W2 cores after GDP. A later DSA projection supersedes the
  GDP assignment on overlapping cores. The mapping assumes the normal
  NoC0 placement and the standard sequence of preceding operators.
* `one` assigns VC1 to all. `bank` assigns (bank + lane) modulo four
  to both matrices. `split` and `rotate` offset W2 by two or one.

CPU extraction of the actual stream placement reproduced the two
assignment maps using the recorded grid and W1/W2 core lists. Four
mock C++ runs checked selection and restoration for each role and
weight layout. Validate by running `tt.moe.prompt.check` with
`--rows 4096 --layers 5 27 --profile --stalls --expert-vc inherit
gdp4 gdp5 one bank split rotate`. Each active setting checks all
channel and restoration words as well as snapshots against the first
configuration. Compare the winning control with paired GDP modes via
`tt.moe.trial --expert-vc gdp4 tt.bench_prompt`. The measured 21.2 ms
difference per 4096 rows bounds the loss recoverable by returning to
the original E schedule, about 170 ms at 32K before any further gains.

### Paired readback

Estimate 0.07 agent-hours, actual 0.05 including CPU mocks. The
diagnostic `tt.bench_prompt --parts --paired-mode ... --vc-readback`
records each expert worker's read command at kernel entry, after the
projection and route setup, at the end of the expert payload and after
restoration. It checks all 48 markers on every rank, clears the 1536 B
page per rank after reading, and verifies assignment and full register
restoration when `--expert-vc` is active. Each field in `expert channels`
is 24 W1 digits then 24 W2 digits in bank-major, lane-minor order.
Identical ranks share one string. The first and final isolated replay
are logged separately. Use an uninstrumented run for timing. CPU
mocks passed W1/W2 with BFP8 and split payloads and checked inherited
and explicit maps plus missing-write, assignment and restoration errors.

Readback 1797611446 matched all four predicted combinations of GDP
mode and preceding mixer on every rank, all 48 workers and both first
and repeated E replays. All four register checkpoints agreed without
an override. The eight E layers after DSA took 11549 and 12275 µs for
the four- and five-reader modes. The twenty after GDP took 11586 and
12308 µs. Paired and historical logits were identical. Uninstrumented
1797610963 measured a 749 µs E difference after reversing mode order,
748 µs on isolated repeats. Standalone 1797611085 reproduced the
difference with explicit channels on layers 5 and 27 (746 and 753 µs).
Mean E times in µs were 10241 inherit (all VC1), 11295 gdp4, 12044
gdp5, 10244 one, 10621 bank, 12463 split and 10776 rotate. Layer 5
latest W2 arrivals per lane were 11297/9596/9941 µs on gdp5 versus
9600/9557/9668 µs with VC1. This predicts a 50 ms saving per 4096 rows
relative to the five-reader mode, before accounting for any effects
on other programs in the same trace.
