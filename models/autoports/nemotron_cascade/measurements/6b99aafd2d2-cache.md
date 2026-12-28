# Earlier attention history at each position

CPU study with the original 6b99aafd2d2 cache. Use the original teacher queries, weights and activations at each scored position in a window. Keep the FP32 teacher's new keys and values from the last complete 1024-token boundary strictly before the window, matching the progressive diagnostic. At earlier positions use the device's logical K, V or both after summing the two physical planes. Compare the resulting projected residual with the all-FP32 residual at the same layer. The first three attention layers have complete incoming residuals on disk. Validate the all-FP32 residual against the original teacher wherever the full output is retained, at layers 5 and 12 throughout and at 19 in the last window.

Values are relative L2 in parts per million. K and V p95 takes the 95th percentile of row ratios. Peak head is the head with largest relative error in the attention mixture before projection. The final column replaces the first 32,768 rows of both histories with the teacher's K and V. The remaining earlier keys and values are from the device. At the first window there are fewer than 32,768 preceding rows, so this column is omitted. The second table compares the stored K or V directly against the corresponding full FP32 projection for each of the six attention layers in consecutive 131,072-token intervals. The last interval ends after position 1,047,551.

| Layer | Prior tokens | Rows | K only | V only | K and V | K and V p95 | Peak head | After 32K |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 32768 | 358 | 43.40 | 74.63 | 84.38 | 146.28 | 12 | — |
| 5 | 65536 | 349 | 22.91 | 26.75 | 34.47 | 59.52 | 28 | 22.64 |
| 5 | 131072 | 367 | 36.84 | 43.17 | 54.77 | 60.29 | 28 | 51.70 |
| 5 | 262144 | 368 | 19.78 | 22.84 | 30.11 | 42.18 | 28 | 25.75 |
| 5 | 393216 | 351 | 13.44 | 19.23 | 22.93 | 32.21 | 28 | 14.63 |
| 5 | 524288 | 351 | 13.66 | 18.74 | 22.32 | 31.92 | 28 | 12.58 |
| 5 | 655360 | 356 | 13.13 | 18.11 | 21.42 | 30.81 | 28 | 11.36 |
| 5 | 786432 | 354 | 12.38 | 17.93 | 20.72 | 30.25 | 28 | 10.90 |
| 5 | 917504 | 349 | 12.66 | 17.60 | 20.61 | 30.02 | 28 | 9.65 |
| 5 | 1048192 | 351 | 12.30 | 17.04 | 19.99 | 29.43 | 28 | 9.65 |
| 12 | 32768 | 358 | 674.02 | 342.34 | 732.60 | 1436.89 | 17 | — |
| 12 | 65536 | 349 | 633.92 | 350.08 | 702.96 | 1263.63 | 2 | 213.33 |
| 12 | 131072 | 367 | 443.87 | 145.19 | 475.43 | 639.75 | 23 | 207.64 |
| 12 | 262144 | 368 | 665.52 | 99.72 | 674.57 | 1425.59 | 17 | 155.09 |
| 12 | 393216 | 351 | 811.32 | 69.26 | 816.30 | 1763.24 | 17 | 118.96 |
| 12 | 524288 | 351 | 1058.35 | 65.26 | 1063.09 | 2154.20 | 17 | 172.70 |
| 12 | 655360 | 356 | 1935.79 | 78.87 | 1934.15 | 3422.86 | 17 | 193.16 |
| 12 | 786432 | 354 | 2772.73 | 77.83 | 2764.01 | 4691.04 | 22 | 180.02 |
| 12 | 917504 | 349 | 3006.60 | 84.94 | 2992.57 | 4787.20 | 22 | 166.76 |
| 12 | 1048192 | 351 | 2418.28 | 86.02 | 2405.04 | 4114.57 | 22 | 146.65 |
| 19 | 32768 | 358 | 1325.95 | 1038.97 | 1650.01 | 2727.43 | 22 | — |
| 19 | 65536 | 349 | 1559.77 | 961.25 | 1772.93 | 3359.39 | 25 | 931.32 |
| 19 | 131072 | 367 | 2180.76 | 1339.88 | 2441.65 | 4387.98 | 16 | 1023.83 |
| 19 | 262144 | 368 | 2275.93 | 777.49 | 2301.03 | 4511.97 | 31 | 1345.39 |
| 19 | 393216 | 351 | 1538.69 | 573.79 | 1576.79 | 2236.70 | 31 | 1337.36 |
| 19 | 524288 | 351 | 1459.33 | 503.62 | 1491.14 | 2149.86 | 31 | 1233.22 |
| 19 | 655360 | 356 | 1330.79 | 581.67 | 1413.79 | 2132.19 | 31 | 1228.68 |
| 19 | 786432 | 354 | 1119.24 | 720.62 | 1248.39 | 1636.43 | 31 | 1130.48 |
| 19 | 917504 | 349 | 1183.81 | 755.34 | 1311.95 | 1725.42 | 10 | 1206.72 |
| 19 | 1048192 | 351 | 1107.03 | 886.32 | 1275.62 | 1729.12 | 0 | 1201.87 |

| Layer | Stored | 0–131K | 131K–262K | 262K–393K | 393K–524K | 524K–655K | 655K–786K | 786K–918K | 918K–end |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | K | 396.4 | 362.7 | 175.1 | 200.3 | 197.1 | 330.8 | 146.4 | 174.4 |
| 5 | V | 1370.4 | 1977.6 | 1017.6 | 1229.7 | 1185.0 | 1950.7 | 855.6 | 973.2 |
| 12 | K | 318.7 | 236.2 | 203.9 | 253.5 | 310.4 | 279.2 | 251.2 | 283.4 |
| 12 | V | 4091.4 | 2738.1 | 2177.6 | 2559.0 | 3010.6 | 2715.5 | 2574.2 | 3081.9 |
| 19 | K | 1695.5 | 1529.6 | 1313.2 | 1402.0 | 1737.9 | 2059.1 | 2419.8 | 2487.7 |
| 19 | V | 17580.8 | 15074.1 | 12761.3 | 13544.6 | 16693.8 | 19820.2 | 23887.4 | 25074.1 |
| 26 | K | 5648.1 | 5116.8 | 7593.9 | 8719.6 | 10266.6 | 11803.3 | 13743.4 | 13992.3 |
| 26 | V | 39428.9 | 34333.2 | 32406.2 | 32439.0 | 37519.6 | 43626.2 | 48490.8 | 49531.6 |
| 33 | K | 3024.4 | 2283.9 | 2737.4 | 4003.2 | 5842.3 | 6618.4 | 7419.9 | 5533.1 |
| 33 | V | 42867.9 | 35615.9 | 38427.3 | 44840.0 | 57187.1 | 62547.7 | 66263.9 | 57598.5 |
| 42 | K | 7270.8 | 5655.7 | 6580.9 | 10377.2 | 11262.7 | 9931.3 | 9840.3 | 7772.0 |
| 42 | V | 54496.5 | 43222.1 | 44450.8 | 50110.5 | 61291.9 | 66210.9 | 69844.2 | 60532.2 |

The mean magnitude of the errors in K is much smaller than in V. At layer 12 in the 786,432 window the *effect* of K errors alone on the residual is 2,773 ppm vs 78 ppm for V. The first 32K keys matter especially at 12. Restoring the first 32K of both histories reduced the residual error 2,764→180 ppm at 12 and only 1,248→1,130 ppm at 19. Key storage error did not jump at the half-million boundary. Unlike layer 12, the relative error of later K and V grows substantially as the prompt progresses. These effects are conditional on a fixed query. They do not predict the full logit distribution by themselves.

Run from the checkout root with W for weights, D for the original FP32 directory, P for the verified boundary directory, Y for the 6b99aafd2d2 suffix snapshot and X for the intermediate teacher windows.

```bash
python -m models.autoports.nemotron_cascade.reference.max_cache_grid "$W" "$D" "$P" "$Y" "$X" --threads 4
```
