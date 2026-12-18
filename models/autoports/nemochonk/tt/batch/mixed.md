# B16 GDP projection and residual trials

## Bounds and controls

At 23:39 UTC on December 18, 2026 the starting point was job
1797636818, unpack3_network14_deep, sampled at context 32768. Across
24 steps and four ranks the 31 mixed GDP layers averaged 107.01 µs.
The leader finished its normalized input at 8.60 µs, received W1 at 64.42,
both GDP readouts at 81.19, and the first TP result at 91.49. The
remaining BF16 layer took 115.86 µs with W1 at 73.93. The projection
trials affect only mixed layers.

Job 1797632502 had an average 22.9 µs to the complete W1 input and
6.8 µs for the last column. That test used four BF16 credits. The
served path has ten, plus six BFP8_B credits on each of three readers.
Each bank delivers 40 × (24576 + 3 × 13056) = 2549760 B for W1.
If all 480768 B of initial credits arrive before the activation, the
remaining DRAM floor on a 64 GB/s bank is 32.33 µs. One core has 960
HiFi4 products with eight rows, 11.38 µs at peak.

A host queue model starts at 22.7 µs with full credits, two tagged
reads per worker, FIFO service at 55 GB/s per bank, a 43.2 GB/s
receiver limit and 1.45 µs for final delivery. At 6.8 µs/column it gives
64.24 µs to W1 for depth six, then 62.54, 60.84 and 59.88 at depths
8, 10 and 12. With 59 GB/s and a hypothetical 4.5 µs/column after
stripe unpacking the depth-12 projection would finish at 56.82 µs.
The corresponding step savings are 0.05–0.24 ms before interaction
with the recurrent traffic. Bank zero also serves 6144 B per row of
gamma, state, history, parameters and lane metadata. Those reads plus
all startup credits would take at least 20.79 µs there at depth 12.
A late state arrival can erase the gain, as seen for BF16 at depths
8–12 in 1797612816. Check the reader and per-column timestamps.

The independent B16 retention mask on the boundary selects the
configured single-row modes for non-expert layers (1), expert layers
(2), or both (3). Under overlapped decoding these are modes 6 and 5.
They use 36 KiB extra in CB18 on each residual core. Prior B1 tail
measurements gave 7.19 → 4.288 µs on ordinary layers and 3.38 µs
saved per expert layer across two tests (1797603972 and 1797616250).
Full transfer would save about 0.22 ms per step.

## Exactness

Each bank keeps the value weights in BF16 and their CB19 ring at ten
credits. Forty chunks wrap this ring exactly before W2. The three
other workers retain their BFP8_B weights. Row placement uses the
existing stream policy after excluding all 16 boundary workers. Both
near and row move the value reader to the first physical core and
keep each physical core's channel. The peer table remains indexed by
logical stripe for the five rounds of XOR exchange and twelve W2
collectors.

Only the unpacker uses the custom MM instruction sequence. For each
group of eight users it takes 12 contiguous activation and weight tiles.
The existing HiFi4 math MOP accumulates those same 12 tiles in K order
into the same destination. The consumer releases the weight chunk
after both groups. W2 uses the same procedure with one chunk per
column. Model defaults, weight packing and state updates are unchanged.

At 23:50 UTC, 512 host residual descriptor checks and 504 projection
descriptor checks passed with mocked device types. The largest modeled
projection allocation with markers was 529408 B. C++ host mocks of
project.cpp compared the sequence of CB operations, destinations and
19872 input pairs with and without stripe unpacking under ASan and
UBSan. These checks do not exercise hardware arithmetic or timing.
Initial study and host validation took 0.19 agent h including 0.017 h
on retention and 0.07 h on the mixed projection implementation.
Estimates were 0.25–0.45 h for the study, 0.06 h and 0.20 h for the
two implementations. Allow about 0.05 h for the first device tests.

## Device tests

From the repository root, use a committed snapshot and the normal
device queue. The isolated check compares all ranks' normalized inputs,
updates, residuals, histories and state with the control, including
inactive lanes. The paired replay checks routes, tokens and final logits.

```bash
M="$PWD/models/autoports/nemochonk"
python "$M/job.py" tt.audit tt.gdp.precision --shadow-v --first 1 \
  tt.batch.check_mixer "$M/reference/_local/short" --layers 70 36 7 \
  --batches 16 --profile --control --gather 5 --gdp-readout 1 \
  --schedule 97 --depth 6 --state-vc 5 --mixed-w1 control depth8 \
  depth10 depth12 near row row8 row10 row12 stripe depth10_stripe \
  row8_stripe row10_stripe row12_stripe

python "$M/job.py" serving.offline decode --users 16 --context 32896 \
  --chunk 4096 --prefill-4096 --dual --shadow-v --shared-w1 0 \
  --stripe-decode --overlap-decode --batch-unpack --batch-route both14 \
  --deep-experts --cache "$M/.work/cache" -- "$M/reference/_local/short" \
  --profile 24 --trials 3 --steps 8 --contexts 32768 --compare-schedules mixed
```

Use `--compare-schedules batch_residual` for the independent retention
comparison. Timings with the CB audit are diagnostic.
