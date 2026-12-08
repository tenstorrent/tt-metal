read_coalescing   box=bgd-lab-22-special-adamjanovic-for-reservation-180289  arch=WORMHOLE_B0  grid=8x8  dram_banks=12  N=7 trials x 10 launches (median)  kernel-iters=1
  timing = max within-timer-cluster kernel span; multi-base programs observed=0
  op = copy bf16, ROW_MAJOR DRAM (ws = width-sharded, one shard per bank) -> ROW_MAJOR interleaved DRAM; placement = row-major grid; blk = blocks per core

         shape src chunk read B nt_h  n_w cores blk  variant        ns  spread  vs none
   1920x768     ws    64    128   60   12    60  12  none        69142    3.4%    base
   1920x768     ws    64    128   60   12    60  12  coalesce     62588    1.3%  1.105x
   1920x768     ws    64    128   60   12    60  12  affinity     47601    5.8%  1.453x
   1920x768     ws    64    128   60   12    60  12  both        42754    1.8%  1.617x
    coalescing added to affinity: 1.113x
    affinity added to coalescing: 1.464x

   3840x768     ws    64    128  120   12    60  24  none       139195    2.9%    base
   3840x768     ws    64    128  120   12    60  24  coalesce    116409    5.7%  1.196x
   3840x768     ws    64    128  120   12    60  24  affinity    101321    5.5%  1.374x
   3840x768     ws    64    128  120   12    60  24  both        91170    1.1%  1.527x
    coalescing added to affinity: 1.111x
    affinity added to coalescing: 1.277x

   1920x1536    ws   128    256   60   12    60  12  none       109309    2.2%    base
   1920x1536    ws   128    256   60   12    60  12  coalesce    108060    1.4%  1.012x
   1920x1536    ws   128    256   60   12    60  12  affinity     71539    1.6%  1.528x
   1920x1536    ws   128    256   60   12    60  12  both        67454    0.5%  1.621x
    coalescing added to affinity: 1.061x
    affinity added to coalescing: 1.602x

   3840x1536    ws   128    256  120   12    60  24  none       212917    2.5%    base
   3840x1536    ws   128    256  120   12    60  24  coalesce    179790    1.7%  1.184x
   3840x1536    ws   128    256  120   12    60  24  affinity    145522    0.9%  1.463x
   3840x1536    ws   128    256  120   12    60  24  both       148240    1.3%  1.436x
    coalescing added to affinity: 0.982x
    affinity added to coalescing: 1.213x

   1920x6144    ws   512   1024   60   12    60  12  none       394392    1.4%    base
   1920x6144    ws   512   1024   60   12    60  12  coalesce    326427    3.7%  1.208x
   1920x6144    ws   512   1024   60   12    60  12  affinity    284568    0.7%  1.386x
   1920x6144    ws   512   1024   60   12    60  12  both       244390    0.8%  1.614x
    coalescing added to affinity: 1.164x
    affinity added to coalescing: 1.336x

   3840x6144    ws   512   1024  120   12    60  24  none       745949    1.7%    base
   3840x6144    ws   512   1024  120   12    60  24  coalesce    610363    1.3%  1.222x
   3840x6144    ws   512   1024  120   12    60  24  affinity    571132    0.7%  1.306x
   3840x6144    ws   512   1024  120   12    60  24  both       484900    0.5%  1.538x
    coalescing added to affinity: 1.178x
    affinity added to coalescing: 1.259x
