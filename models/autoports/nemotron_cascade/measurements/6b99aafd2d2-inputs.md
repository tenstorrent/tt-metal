# Inherited error in the first 19 layers

Diagnostic 96374c524e8, runtime programs unchanged from 6b99aafd2d2, snapshot 20261228-090849. Every prefix contains 1,047,552 rows of the original million-token input. Repeat the network from the saved FP32 output of the layer indicated, retaining the full inputs on every row. Recompute all subsequent layers through 18 on the board. The control starts from the original token IDs. All nine convolution histories and recurrent states in this control equal those captured by the full serving adapter at position 1,047,552, down to the last bit.

The first table measures the error of every residual row on this prefix, compared to the same FP32 row. Relative L2 uses the norm over all rows. Median and p95 are over individual row ratios. The energy fraction is the squared error on all rows above 1% relative L2, divided by the total squared error. Peak row is zero-based. The second table compares the resulting convolution and recurrent carry's effect on the scored rows. State errors compare the recurrent tensor itself. Residual errors use the candidate state and convolution history with the exact incoming activation in a fresh FP32 computation of the last 1024 rows. Both columns are in parts per million. The final table uses successive blocks of 131,072 tokens, the last with 130,048. It reports residual error in parts per million using the norm over each block.

| FP32 through | Layer | Relative L2 ppm | Median ppm | p95 ppm | Rows above 1% | Squared error on those rows | Peak row | Peak relative L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 4 | 1183.01 | 40.75 | 196.78 | 806 | 94.36% | 229966 | 0.527497 |
| None | 5 | 1036.13 | 64.27 | 203.55 | 644 | 93.07% | 229966 | 0.516396 |
| None | 11 | 3110.09 | 191.49 | 1627.52 | 8860 | 92.29% | 42310 | 0.820453 |
| None | 12 | 3675.86 | 1056.95 | 4370.23 | 8798 | 65.18% | 42310 | 1.217937 |
| None | 18 | 12699.49 | 2348.88 | 17104.78 | 61473 | 94.84% | 42310 | 0.760951 |
| 0 | 4 | 1265.62 | 38.05 | 169.90 | 708 | 95.61% | 229966 | 0.527496 |
| 0 | 5 | 1124.05 | 61.27 | 182.52 | 558 | 94.82% | 624850 | 0.519018 |
| 0 | 11 | 2995.64 | 186.45 | 1533.94 | 8447 | 92.13% | 28755 | 0.558448 |
| 0 | 12 | 3929.19 | 1228.08 | 5703.38 | 8440 | 50.79% | 28755 | 0.542315 |
| 0 | 18 | 13700.72 | 2783.52 | 25061.01 | 70679 | 93.85% | 28755 | 0.634640 |
| 4 | 5 | 37.24 | 35.29 | 53.35 | 0 | 0.00% | 21 | 0.000119 |
| 4 | 11 | 1920.88 | 120.18 | 716.98 | 3855 | 91.73% | 460793 | 0.263171 |
| 4 | 12 | 1906.82 | 256.28 | 948.75 | 3749 | 88.17% | 460793 | 0.245943 |
| 4 | 18 | 7236.09 | 611.22 | 3237.61 | 20902 | 96.91% | 73753 | 0.297039 |
| 5 | 11 | 1665.43 | 99.48 | 519.96 | 2867 | 91.97% | 460793 | 0.263147 |
| 5 | 12 | 1702.61 | 357.99 | 1146.73 | 2778 | 83.23% | 460793 | 0.245916 |
| 5 | 18 | 7570.34 | 739.14 | 3363.76 | 22374 | 96.84% | 128233 | 0.293201 |
| 11 | 12 | 82.91 | 70.21 | 129.63 | 0 | 0.00% | 19878 | 0.000779 |
| 11 | 18 | 3355.42 | 157.04 | 885.07 | 4536 | 97.52% | 904500 | 0.221975 |

| Earlier state | L14 state | L14 residual | L16 state | L16 residual | L18 state | L18 residual |
|---|---:|---:|---:|---:|---:|---:|
| shipped | 6453.316 | 1436.269 | 4293.684 | 859.229 | 371.860 | 495.288 |
| after0 | 8842.275 | 1894.824 | 5678.563 | 1153.537 | 405.993 | 628.846 |
| after4 | 1192.930 | 260.397 | 3679.897 | 198.083 | 139.392 | 109.833 |
| after5 | 1718.376 | 361.062 | 3785.593 | 277.844 | 161.829 | 143.952 |
| after11 | 168.616 | 39.690 | 182.091 | 73.903 | 29.992 | 27.495 |
| fp32 | 0.000 | 0.001 | 0.000 | 0.002 | 0.000 | 0.001 |

| FP32 through | Layer | 0–131K | 131K–262K | 262K–393K | 393K–524K | 524K–655K | 655K–786K | 786K–918K | 918K–end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 4 | 1283.0 | 1710.7 | 970.3 | 1000.9 | 1127.8 | 1624.8 | 735.8 | 796.7 |
| None | 5 | 901.3 | 1516.9 | 808.0 | 877.1 | 964.3 | 1485.6 | 654.0 | 720.3 |
| None | 11 | 4671.0 | 2825.7 | 2370.6 | 2816.6 | 3312.9 | 2870.2 | 2641.7 | 3065.8 |
| None | 12 | 5292.5 | 3100.3 | 2525.9 | 2903.7 | 3543.6 | 3672.4 | 3876.8 | 3889.0 |
| None | 18 | 12259.9 | 10492.4 | 8962.1 | 9339.2 | 11328.6 | 13258.0 | 15847.7 | 16399.6 |
| 0 | 4 | 1111.3 | 1678.7 | 1194.2 | 745.8 | 1813.3 | 1605.1 | 657.3 | 751.4 |
| 0 | 5 | 777.6 | 1488.1 | 1009.7 | 655.1 | 1688.2 | 1471.5 | 591.9 | 678.2 |
| 0 | 11 | 3935.4 | 2642.8 | 2326.5 | 2710.4 | 3620.7 | 2801.2 | 2579.5 | 3100.4 |
| 0 | 12 | 4168.9 | 2920.2 | 2550.1 | 2938.7 | 4072.5 | 4262.9 | 4669.8 | 4543.1 |
| 0 | 18 | 11178.6 | 10137.6 | 9111.4 | 9664.1 | 12419.9 | 14801.6 | 17852.5 | 18480.5 |
| 4 | 5 | 36.0 | 36.9 | 36.9 | 37.0 | 37.4 | 37.6 | 37.9 | 38.1 |
| 4 | 11 | 2160.4 | 1798.4 | 1656.1 | 1959.8 | 1675.4 | 1743.7 | 2065.9 | 2199.3 |
| 4 | 12 | 2352.2 | 1957.4 | 1699.6 | 1902.3 | 1590.0 | 1670.4 | 1979.8 | 2069.5 |
| 4 | 18 | 7291.1 | 7355.0 | 6503.3 | 6161.0 | 6110.7 | 6980.2 | 8203.9 | 8617.2 |
| 5 | 11 | 1929.5 | 1514.4 | 1346.3 | 1820.5 | 1279.0 | 1458.5 | 1586.7 | 2157.4 |
| 5 | 12 | 2100.8 | 1670.8 | 1407.3 | 1787.0 | 1261.3 | 1471.8 | 1641.7 | 2092.2 |
| 5 | 18 | 7352.2 | 7506.7 | 6439.9 | 6455.1 | 5920.5 | 7285.0 | 8657.0 | 9742.4 |
| 11 | 12 | 97.9 | 83.4 | 72.9 | 65.0 | 67.9 | 82.6 | 96.2 | 89.6 |
| 11 | 18 | 3449.5 | 3874.9 | 2959.7 | 2702.0 | 2901.5 | 3297.7 | 3616.1 | 3826.4 |

Layer 12 in isolation produces 82.91 ppm error and zero rows above 1%, compared with 3,675.86 ppm and 8,798 rows in the unmodified path. Its attention arithmetic alone is insufficient to account for the later divergence. Replacing through 11 reduces the isolated layer 14 carry effect by 97.24%. Replacing through layer 5 reduces it by 74.86%. An exact layer 0 alone worsens it by 31.92%. Small upstream changes can alter a different set of expert choices on later rows.

## Reproduction

Use the original snapshot directory W for weights, D for the original FP32 output directory, P for the verified history directory and Y for the 6b99aafd2d2 suffix capture. From the checkout root run the following command on a free mesh.

```bash
M=models/autoports/nemotron_cascade
R=models.autoports.nemotron_cascade.reference
TT_METAL_TRACE_ALLOC_TRACKING=1 PYTHONFAULTHANDLER=1 python "$M/job.py" --rev 96374c524e8 --timeout 4050 --idle 440 -- python -u -m "$R.max_paths" "$W" "$D" "$P" "$Y"
```

The job emits trajectory and local statistics and saves the two squared row norms in `error-{cut}-{layer}.pt`, with −1 denoting the full control. Divide sums in the first column by sums in the second and take square roots for the interval results. The four branches start from already saved activations. They require no changes to serving defaults and do not constitute alternate accuracy scores.
