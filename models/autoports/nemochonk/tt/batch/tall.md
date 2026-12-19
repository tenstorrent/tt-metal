# B16 paired GDP projection experiment

The 19 December 2026 baseline 1797642676, sampled feedback at 32768, had
8.52 µs to leader X, 61.60 to the W1 join, 78.37 to recurrence, 89.50
to the first TP result and 122.73 to program end in split_4. The log's
resolved command says 117 KiB. Use 149 KiB on the new release and repeat
row12 as a concurrent control. In isolated 1797638784 L70 the rank 0
projection reached X at 25.1, five columns at 32.0/38.8/45.7/53.5/60.4,
W1 at 61.5 and W2 at 85.3. Program duration 108.012 µs.

A single 16×32 tile keeps per-user K order with 480 W1 and 36 W2
matmul calls per worker. It halves both call counts and reduces XOR
sends from 320 to 160 before packet splitting. The paired solve and
early gate release stay fixed. 1797583076 used this tile in all-BF16
without distributed state VCs. It passed exact comparisons and took
~3.45 µs per column in the final unstalled stretch. It lost time waiting
for input traffic, with 76.1 µs to the last state on rank 0. Compare
the same markers with distributed state VCs and mixed weights.

Per bank W1 reads 2,549,760 bytes. Row12 initially holds 715,776
bytes. The optional ring increases that to 1,671,168 bytes. The FIFO
model in tall_model.py predicts only 828,672 bytes by X at 25 µs on
the busiest bank at 59 GB/s, allowing 599,000 bytes for state, history,
parameters, metadata and gamma plus 0.5 µs startup. The prior 50 µs
rough DRAM estimate assumed no imbalance. Estimated W1 arrival by mode

| mode | 55 GB/s | 59 GB/s | 63 GB/s |
| --- | ---: | ---: | ---: |
| row12 | 61.95 | 60.40 | 60.40 |
| row12_ring | 60.40 | 60.40 | 60.40 |
| row12_tall | 60.81 | 58.61 | 56.69 |
| row12_tall_ring | 59.53 | 55.66 | 52.29 |

W2 currently spends 3.8 µs after gather. The same rate reduction
could save another 1.3 µs. Aim for 0.2–0.3 ms across the 31 mixed
layers, subject to state interference and full-model retest. Existing
row12_stripe unpack was neutral on replay. Prefix and direct broadcast
trials regressed. Neither is enabled here.

In the ring trials mutually exclusive W1 CB1 and CB19 share 417792 B,
32 and 17 slots of 12 tiles. Read tags wrap at 12 and 10. Each tag
retires before reuse. Only two are outstanding. CB3 separately holds
the whole 73728 B W2 even when the compute thread is still on W1.
The static projection peak with markers rises from 529408 to 618496 B.
The existing W1 → W2 pacing semaphore and CB57 output collector remain.

Apply tall.patch for the four source files. Optional tall_compare.patch
adds a focused paired replay and regression test in tt/compare_schedules.py
and tt/test_compare_schedules.py. The patches use repository-root paths.

From models/autoports/nemochonk in the original workspace, host tests are

```bash
python -B .work/batch_gdp/tall_host.py
(cd .work/batch_gdp && bash tall_tests.sh)
python -B .work/batch_gdp/tall_model.py
```

612 descriptor cases and the isolated row_tall schedule test passed.
ASan and UBSan checked 1280 reader/compute routes and 10567680 ordered
per-row K products. The network checks matched the 3072 gathered faces,
all 12288 W2 input faces and all 4704 and 3072 final W1 and W2 faces
for both heights. These mocks check addresses and ordering. Actual NoC
progress, timing, hardware arithmetic and full-model logits require the
unchanged device controls.

Proposed isolated test from repository root after publication

```bash
M="$PWD/models/autoports/nemochonk"
python "$M/job.py" tt.audit tt.gdp.precision --shadow-v --first 1 \
  tt.batch.check_mixer "$M/reference/_local/short" --layers 70 36 7 \
  --batches 16 --profile --control --gather 5 --gdp-readout 1 \
  --schedule 97 --depth 6 --state-vc 5 --mixed-w1 \
  row12 row12_ring row12_tall row12_tall_ring
```

If exact and faster, on the same 149 KiB server profile as the paired
replay job use the current short fixture and

```bash
--profile 24 --trials 3 --steps 8 --contexts 32768 --compare-schedules row_tall
```

The control runs first.
Use --batch-projection row12 on the server side. The schedule overrides
only Boundary.mixed_w1. The experiment leaves the launch defaults unchanged.

Time from 01:26:28 UTC to ~01:36:30 UTC was 0.17 agent h vs 0.20 h
study and 0.35 h implementation allowance. Device estimate 0.01 h
isolated and 0.03 h paired, managed by the lead.
