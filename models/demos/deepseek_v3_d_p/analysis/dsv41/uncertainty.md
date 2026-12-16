# How robust is the layout ranking?

**Benchmark TP1 and TP2 together.** On the resumed request, one-stage TP2 saves
1.56 ms at nominal rates but costs 1.24 ms more than TP1 with half the fabric
bandwidth. L10 TP1 leads on sustained interval in every resumed scenario
tested. Its first completion costs nearly twice the best one-stage time at
nominal rates. On deep packed work even the best cut changes.

## Reproduce

From the repository root with DJ's survey snapshot available, run

```bash
r=models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results
git show 554541d6bae:$r/RA.1_rows_wd4.json |
  python -m models.demos.deepseek_v3_d_p.analysis.dsv41.uncertainty \
    <(git show 554541d6bae:$r/RA.3_rows_wd4.json) > uncertainty.jsonl
```

[The script](uncertainty.py) evaluates [all 17 placements](layouts.md) per
case. TP is null for DJ. Each four-lane case rejects the three pipeline
TP8 placements once. The remaining 59 case/placement pairs each yield
seven records. Within one case and mode, `margin_first_ms` and
`margin_interval_ms` give fastest *other* time minus this time. A positive
margin is the extra cost that would erase a win if competitors held steady.
`stage_ms` lists stages per chunk. `handoff_ms` sums transfers blocking both
meshes. First service adds every stage and transfer. With independent
chunks, interval adds the slower stage and transfer, recomputed per mode.
Assume balanced routing and sufficient capacity throughout.

- **Resumed** uses 5,120 rows after 131,072 prior tokens, two slots.
- **Packed** uses 4 × 2,048 after 131,072 per lane, eight slots.
  **Packed deep** increases history to 1,024,000 per lane.
- **Mixed** runs both chunks from [the request example](requests.md)
  at their deepest segment starts. The four-lane proxy includes padding and
  replay. A request continues across the boundary, so interval here means
  serial repetition of the entire pair with no concurrent batch.

## Partial device service in ms

Each TP column gives one-stage time (first equals interval). L10 is
**first / interval** at TP1. The last column gives the fastest interval
among all admitted placements, including L8 and L14, as cut and TP.
T alone means one stage.

- `serial` uses the [reference](reference.md) call maxima and 50 B/ns cut.
  `prefetch` spends only spare DRAM and fabric on the next old table under
  the existing deadlines. No extra cold-start credit on idle stage two.
- `contended` assumes half the cut service for all transfers including
  handoff. Doubling fabric demand in time units preserves FPU and DRAM,
  then each call takes the maximum again. `contended_prefetch` also
  recomputes prefetch under that budget. This stress tests effective
  bandwidth loss, without implying sequential calls contend with each other.
- `balanced_head` halves only MoE head fabric demand, assuming equal
  concurrent traffic on two independent opposite cuts. This tests the
  [historical mismatch](residuals.md) of 6.291 modeled vs 5.603 measured
  ms on packed DJ. Recomputing the maximum leaves DRAM and FPU intact.
  Actual routing and concurrent progress remain unknown.

| Case | Mode | DJ | TP1 | TP2 | TP4 | L10 TP1 | Best interval |
|---|---|---:|---:|---:|---:|---:|---|
| resumed | serial | 30.04 | 27.13 | 25.57 | 29.21 | 47.32 / 24.71 | L10 T1 24.71 |
| resumed | prefetch | 30.04 | 27.13 | 25.57 | 28.84 | 47.32 / 24.71 | L10 T1 24.71 |
| resumed | contended | 41.10 | 33.27 | 34.51 | 42.75 | 59.19 / 31.55 | L10 T1 31.55 |
| resumed | contended_prefetch | 41.10 | 33.27 | 34.51 | 42.23 | 59.19 / 31.55 | L10 T1 31.55 |
| resumed | balanced_head | 28.07 | 27.13 | 25.26 | 27.24 | 47.32 / 24.71 | L10 T1 24.71 |
| packed | serial | 38.50 | 32.87 | 32.95 | 39.95 | 60.52 / 32.41 | L10 T1 32.41 |
| packed | prefetch | 38.50 | 32.87 | 32.40 | 39.00 | 59.79 / 31.99 | L10 T1 31.99 |
| packed | contended | 57.15 | 43.66 | 48.21 | 62.58 | 82.94 / 45.53 | T1 43.66 |
| packed | contended_prefetch | 57.15 | 43.66 | 47.36 | 60.86 | 81.65 / 44.77 | T1 43.66 |
| packed | balanced_head | 35.35 | 32.87 | 31.97 | 36.80 | 60.52 / 32.41 | T2 31.97 |
| packed_deep | serial | 53.74 | 48.12 | 48.19 | 55.20 | 90.09 / 53.74 | T1 48.12 |
| packed_deep | prefetch | 53.74 | 48.12 | 47.64 | 53.01 | 88.97 / 53.03 | T2 47.64 |
| packed_deep | contended | 83.09 | 69.59 | 74.14 | 88.51 | 132.96 / 82.11 | L8 T1 67.69 |
| packed_deep | contended_prefetch | 83.09 | 69.59 | 73.30 | 86.09 | 131.51 / 81.19 | L8 T1 66.90 |
| packed_deep | balanced_head | 50.60 | 48.12 | 47.22 | 52.05 | 90.09 / 53.74 | T2 47.22 |
| mixed | serial | 77.08 | 65.82 | 65.98 | 79.98 | 121.21 / 121.21 | T1 65.82 |
| mixed | prefetch | 77.08 | 65.82 | 64.88 | 78.07 | 119.72 / 119.72 | T2 64.88 |
| mixed | contended | 114.44 | 87.46 | 96.55 | 125.29 | 166.16 / 166.16 | T1 87.46 |
| mixed | contended_prefetch | 114.44 | 87.46 | 94.87 | 121.81 | 163.55 / 163.55 | T1 87.46 |
| mixed | balanced_head | 70.79 | 65.82 | 64.02 | 73.69 | 121.21 / 121.21 | T2 64.02 |

## Historical sensitivities in ms

For each run independently, [fit matched WD.4 keys](residuals.md) at
131,072, or 1,024,000 for packed deep. Apply the corresponding ratio of
sums to each same-key serial call. Unmatched calls and handoff retain
modeled service. Missing terms stay unknown. No added contention or
overlap, since the ratios may already absorb such effects. RA.1 and RA.3
are separate in-sample fits here. Only DJ packed has matching workload
geometry. Applying these factors to other layouts, changed projections,
routes, resumed and mixed work is an extrapolation. These sums include
unfitted service and cannot reproduce full trace time.

| Case | Fit | DJ | TP1 | TP2 | TP4 | L10 TP1 | Best interval |
|---|---|---:|---:|---:|---:|---:|---|
| resumed | ra1 | 50.87 | 47.83 | 45.21 | 48.43 | 84.82 / 43.86 | L10 T1 43.86 |
| resumed | ra3 | 51.08 | 48.10 | 45.40 | 48.55 | 85.22 / 44.06 | L10 T1 44.06 |
| packed | ra1 | 64.20 | 58.48 | 57.71 | 64.74 | 108.57 / 57.05 | L10 T1 57.05 |
| packed | ra3 | 64.44 | 58.80 | 57.94 | 64.89 | 109.10 / 57.32 | L10 T1 57.32 |
| packed_deep | ra1 | 85.79 | 80.11 | 79.33 | 86.28 | 150.99 / 87.81 | T2 79.33 |
| packed_deep | ra3 | 85.30 | 79.62 | 78.85 | 85.83 | 150.07 / 87.27 | T2 78.85 |
| mixed | ra1 | 128.55 | 117.10 | 115.56 | 129.64 | 217.44 / 217.44 | T2 115.56 |
| mixed | ra3 | 129.03 | 117.76 | 116.04 | 129.94 | 218.50 / 218.50 | T2 116.04 |

## Switch points

Paired interval differences in ms, minimum to maximum across the five
analytical modes or the two fits separately. Subtract within each mode
before taking extrema. Positive favors the right operand. Single means
the faster of TP1 and TP2 on one stage. These discrete scenarios give
neither statistical confidence intervals nor guarantees on real runtimes.

| Case | Set | DJ − TP1 | TP1 − TP2 | TP4 − TP2 | Single − L10 TP1 | L10 TP2 − L10 TP1 |
|---|---|---:|---:|---:|---:|---:|
| resumed | analytical | 0.943…7.824 | −1.237…1.864 | 1.978…8.241 | 0.556…1.727 | 0.067…3.575 |
| resumed | fits | 2.986…3.037 | 2.620…2.696 | 3.146…3.221 | 1.340…1.355 | 0.363…0.414 |
| packed | analytical | 2.482…13.492 | −4.548…0.901 | 4.836…14.370 | −1.874…0.461 | 1.704…7.317 |
| packed | fits | 5.635…5.726 | 0.768…0.860 | 6.950…7.038 | 0.620…0.655 | 2.811…2.862 |
| packed_deep | analytical | 2.482…13.492 | −4.548…0.901 | 4.836…14.370 | −12.520…−5.385 | 1.420…7.317 |
| packed_deep | fits | 5.672…5.682 | 0.763…0.786 | 6.950…6.973 | −8.480…−8.410 | 2.838…2.839 |
| mixed | analytical | 4.964…26.984 | −9.096…1.801 | 9.673…28.741 | −78.704…−54.846 | 6.616…28.857 |
| mixed | fits | 11.270…11.452 | 1.537…1.719 | 13.900…14.075 | −102.457…−101.876 | 11.095…11.300 |

- Resumed L10 TP1 serial stages cost 22.993 and 22.615 ms. Holding all
  stages fixed, increasing only the pipeline boundary from 1.714 to
  2.578 ms ties one-stage TP2. Doubling that transfer gives 26.422 ms
  interval. A penalty specific to L10 TP1 alone loses to L10 TP2 even
  earlier, at +0.723 ms nominal or +0.067 ms with balanced heads.
- Packed TP2 needs just 0.078 ms more savings than TP1 to tie on first
  service. Prefetch saves 0.550 ms for TP2 and zero for TP1. The mixed
  pair similarly needs 0.156 ms. Validate old-table deadlines and buffer
  residency before counting this benefit.
- Deep packed L10 TP1 transfers 12.692 ms nominal including forwarded
  history. L8 TP1 needs 2.101 ms and trails the best serial one-stage
  interval by 0.256 ms. Under contention L8 TP1 wins by 1.904 ms but
  takes 106.85 ms for first service. Measure boundary waits and warm
  retire periods inside complete runs before choosing a cut.

All rankings omit unresolved kernel, storage, numerical, host and protocol
costs described in [the comparison](README.md). No alternative has a
measured speedup here.
