# width_split — Layout::ROW_MAJOR → TILE conversion, no combine: k column groups per tile-row

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10  clock=1350 MHz  N=3 (median)  kernel-iters=1 (per-launch latency)

Interleaved DRAM ROW_MAJOR bf16 [32 R_t, W] in, interleaved DRAM TILE out. k = 1: whole tile-rows per Tensix core; k > 1: each tile-row split into k column groups (pieces of 2W/k bytes per stick). ns per k (helper defaults); best = fastest k and its speedup over k = 1. trim = the tilize helper with NoReconfigure + InitOnly (no reconfig after compute_kernel_hw_startup, no trailing uninit), re-measured interleaved against the default at k = 1 and at the best k.

| R_t | W | stick B | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 | best k | trim at k=1: default -> trimmed ns | trim at best k | k=1 default -> best k trimmed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| 1 | 64 | 128 | 1816 | 1740 |  |  |  |  |  | k=2 (1.04x, 64 B pieces, 2 Tensix cores) | 1813 -> 1800 (1.01x) | 1746 -> 1716 (1.02x) | 1.06x |
| 1 | 128 | 256 | 1934 | 1813 | 1769 |  |  |  |  | k=4 (1.09x, 64 B pieces, 4 Tensix cores) | 1919 -> 1941 (0.99x) | 1765 -> 1757 (1.00x) | 1.09x |
| 1 | 256 | 512 | 2176 | 1948 | 1883 | 1811 |  |  |  | k=8 (1.20x, 64 B pieces, 8 Tensix cores) | 2128 -> 2132 (1.00x) | 1786 -> 1807 (0.99x) | 1.18x |
| 1 | 512 | 1024 | 2550 | 2167 | 1967 | 1902 | 1915 |  |  | k=8 (1.34x, 128 B pieces, 8 Tensix cores) | 2558 -> 2603 (0.98x) | 1892 -> 1899 (1.00x) | 1.35x |
| 1 | 2048 | 4096 | 4727 | 3463 | 2643 | 2350 | 2224 | 2753 | 4379 | k=16 (2.13x, 256 B pieces, 16 Tensix cores) | 4700 -> 4733 (0.99x) | 2237 -> 2256 (0.99x) | 2.08x |
| 1 | 8192 | 16384 | 12209 | 7271 | 4824 | 4677 | 4165 | 4604 | 5278 | k=16 (2.93x, 1024 B pieces, 16 Tensix cores) | 12250 -> 12157 (1.01x) | 4236 -> 4150 (1.02x) | 2.95x |
| 2 | 64 | 128 | 1822 | 1776 |  |  |  |  |  | k=2 (1.03x, 64 B pieces, 4 Tensix cores) | 1827 -> 1836 (1.00x) | 1781 -> 1773 (1.00x) | 1.03x |
| 2 | 128 | 256 | 1926 | 1877 | 1836 |  |  |  |  | k=4 (1.05x, 64 B pieces, 8 Tensix cores) | 1961 -> 1947 (1.01x) | 1830 -> 1777 (1.03x) | 1.10x |
| 2 | 256 | 512 | 2164 | 2011 | 1903 | 1954 |  |  |  | k=4 (1.14x, 128 B pieces, 8 Tensix cores) | 2167 -> 2172 (1.00x) | 1919 -> 1920 (1.00x) | 1.13x |
| 2 | 1024 | 2048 | 3447 | 2635 | 2356 | 2296 | 2711 | 4309 |  | k=8 (1.50x, 256 B pieces, 16 Tensix cores) | 3441 -> 3434 (1.00x) | 2256 -> 2296 (0.98x) | 1.50x |
| 4 | 64 | 128 | 1853 | 1817 |  |  |  |  |  | k=2 (1.02x, 64 B pieces, 8 Tensix cores) | 1825 -> 1846 (0.99x) | 1795 -> 1791 (1.00x) | 1.02x |
| 4 | 256 | 512 | 2248 | 2116 | 2039 | 2634 |  |  |  | k=4 (1.10x, 128 B pieces, 16 Tensix cores) | 2201 -> 2195 (1.00x) | 2024 -> 2012 (1.01x) | 1.09x |
| 4 | 2048 | 4096 | 4805 | 4741 | 4197 | 4523 | 5352 |  |  | k=4 (1.14x, 1024 B pieces, 16 Tensix cores) | 4830 -> 4793 (1.01x) | 4170 -> 4134 (1.01x) | 1.17x |
| 16 | 128 | 256 | 2225 | 2736 | 4430 |  |  |  |  | k=1 (1.00x, 256 B pieces, 16 Tensix cores) | 2264 -> 2244 (1.01x) | 2270 -> 2273 (1.00x) | 1.00x |
| 16 | 512 | 1024 | 4210 | 4583 | 5219 |  |  |  |  | k=1 (1.00x, 1024 B pieces, 16 Tensix cores) | 4150 -> 4093 (1.01x) | 4167 -> 4199 (0.99x) | 0.99x |
| 16 | 2048 | 4096 | 11880 | 12233 | 11015 |  |  |  |  | k=4 (1.08x, 1024 B pieces, 64 Tensix cores) | 11624 -> 11612 (1.00x) | 10842 -> 10987 (0.99x) | 1.06x |
| 47 | 256 | 512 | 5445 | 7336 |  |  |  |  |  | k=1 (1.00x, 512 B pieces, 47 Tensix cores) | 5479 -> 5437 (1.01x) | 5313 -> 5461 (0.97x) | 1.00x |
| 64 | 256 | 512 | 6862 |  |  |  |  |  |  | k=1 (1.00x, 512 B pieces, 64 Tensix cores) | 7205 -> 6930 (1.04x) | 7143 -> 6930 (1.03x) | 1.04x |
| 64 | 2048 | 4096 | 40933 |  |  |  |  |  |  | k=1 (1.00x, 4096 B pieces, 64 Tensix cores) | 41369 -> 41016 (1.01x) | 41303 -> 40979 (1.01x) | 1.01x |
