# trid_double_issue — WH B0 n150 sweep

box=bgd-lab-22-special-adamjanovic-for-reservation-180289  arch=WH_B0  grid=8x8  date=2026-12-01  sha=f9224c41177
Interleaved-DRAM bf16 identity copy, [512, 512] (256 tiles), cb_blocks=6, kernel-iters=1, 5 warmup + 10 averaged launches per point.

## 1 Tensix core (`python -m ttnn.operations.examples.trid_double_issue`)

```
    block  method            slots  in-flight       ns/op     GB/s   vs naive  vs best base
        1  base ahead=1          1          1    122881.8      8.5      1.00x         0.46x
        1  base ahead=2          2          2     76612.2     13.7      1.60x         0.74x
        1  base ahead=3          3          3     56553.7     18.5      2.17x         1.00x  <- best base
        1  base ahead=4          4          4     63206.6     16.6      1.94x         0.89x
        1  trid x2               2          2     62853.4     16.7      1.96x         0.90x  = iso-L1 vs base
        1  trid x3               3          3     45964.6     22.8      2.67x         1.23x  = iso-L1 vs base
        1  trid x4               4          4     43772.4     24.0      2.81x         1.29x  = iso-L1 vs base
        2  base ahead=1          1          2     70156.3     14.9      1.00x         0.53x
        2  base ahead=2          2          4     46190.5     22.7      1.52x         0.81x
        2  base ahead=3          3          6     37433.8     28.0      1.87x         1.00x  <- best base
        2  base ahead=4          4          8     45264.7     23.2      1.55x         0.83x
        2  trid x2               2          4     40570.2     25.8      1.73x         0.92x  = iso-L1 vs base
        2  trid x3               3          6     31675.8     33.1      2.21x         1.18x  = iso-L1 vs base
        2  trid x4               4          8     31418.8     33.4      2.23x         1.19x  = iso-L1 vs base
        4  base ahead=1          1          4     42256.2     24.8      1.00x         0.68x
        4  base ahead=2          2          8     32259.2     32.5      1.31x         0.89x
        4  base ahead=3          3         12     28635.9     36.6      1.48x         1.00x  <- best base
        4  base ahead=4          4         16     36625.8     28.6      1.15x         0.78x
        4  trid x2               2          8     26310.5     39.9      1.61x         1.09x  = iso-L1 vs base
        4  trid x3               3         12     26235.9     40.0      1.61x         1.09x  = iso-L1 vs base
        4  trid x4               4         16     26302.4     39.9      1.61x         1.09x  = iso-L1 vs base
        8  base ahead=1          1          8     31164.8     33.6      1.00x         0.80x
        8  base ahead=2          2         16     26252.8     39.9      1.19x         0.95x
        8  base ahead=3          3         24     24988.5     42.0      1.25x         1.00x  <- best base
        8  base ahead=4          4         32     32660.8     32.1      0.95x         0.77x
        8  trid x2               2         16     23760.1     44.1      1.31x         1.05x  = iso-L1 vs base
        8  trid x3               3         24     23894.9     43.9      1.30x         1.05x  = iso-L1 vs base
        8  trid x4               4         32     24168.0     43.4      1.29x         1.03x  = iso-L1 vs base
       16  base ahead=1          1         16     25583.6     41.0      1.00x         0.95x
       16  base ahead=2          2         32     24180.9     43.4      1.06x         1.00x  <- best base
       16  base ahead=3          3         48     24835.1     42.2      1.03x         0.97x
       16  base ahead=4          4         64     31612.0     33.2      0.81x         0.76x
       16  trid x2               2         32     23471.9     44.7      1.09x         1.03x  = iso-L1 vs base
       16  trid x3               3         48     23797.1     44.1      1.08x         1.02x  = iso-L1 vs base
       16  trid x4               4         64     24553.0     42.7      1.04x         0.98x  = iso-L1 vs base
```

## 6 Tensix cores, each its own copy (`--cores 6 --blocks 1,4,16 --trids 2,4`)

```
    block  method            slots  in-flight       ns/op     GB/s   vs naive  vs best base
        1  base ahead=1          1          1     22511.8     46.6      1.00x         0.50x
        1  base ahead=2          2          2     14742.6     71.1      1.53x         0.76x
        1  base ahead=3          3          3     11168.5     93.9      2.02x         1.00x  <- best base
        1  base ahead=4          4          4     12092.8     86.7      1.86x         0.92x
        1  trid x2               2          2     12524.6     83.7      1.80x         0.89x  = iso-L1 vs base
        1  trid x4               4          4      8617.6    121.7      2.61x         1.30x  = iso-L1 vs base
        4  base ahead=1          1          4      9409.6    111.4      1.00x         0.80x
        4  base ahead=2          2          8      7815.4    134.2      1.20x         0.96x
        4  base ahead=3          3         12      7531.0    139.2      1.25x         1.00x  <- best base
        4  base ahead=4          4         16      8334.6    125.8      1.13x         0.90x
        4  trid x2               2          8      6881.1    152.4      1.37x         1.09x  = iso-L1 vs base
        4  trid x4               4         16      6518.4    160.9      1.44x         1.16x  = iso-L1 vs base
       16  base ahead=1          1         16      7732.8    135.6      1.00x         1.00x  <- best base
       16  base ahead=2          2         32      8087.6    129.7      0.96x         0.96x
       16  base ahead=3          3         48      9459.0    110.9      0.82x         0.82x
       16  base ahead=4          4         64      9465.6    110.8      0.82x         0.82x
       16  trid x2               2         32      8146.9    128.7      0.95x         0.95x  = iso-L1 vs base
       16  trid x4               4         64      8454.6    124.0      0.91x         0.91x  = iso-L1 vs base
```
