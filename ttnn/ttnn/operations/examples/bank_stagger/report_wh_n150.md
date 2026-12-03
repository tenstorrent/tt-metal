bank_stagger   box=bgd-lab-22-special-adamjanovic-for-reservation-180289  arch=WORMHOLE_B0  grid=8x8  dram_banks=12  N=5 trials x 10 launches (median)  kernel-iters=1
  op = tilize bf16, ROW_MAJOR DRAM (ws = width-sharded, one shard per bank; il = interleaved) -> TILE interleaved DRAM; placement = row-major grid; blk = blocks per core

         shape src chunk read B nt_h  n_w cores blk  variant        ns  spread  vs none
   2048x1536    ws     4    256   64   12    64  12  none       104876    1.3%    base
   2048x1536    ws     4    256   64   12    64  12  stagger     81242    3.0%  1.291x
   2048x1536    ws     4    256   64   12    64  12  rows       106250    1.9%  0.987x

   4096x1536    ws     4    256  128   12    64  24  none       202630    3.1%    base
   4096x1536    ws     4    256  128   12    64  24  stagger    172244    2.3%  1.176x
   4096x1536    ws     4    256  128   12    64  24  rows       205608    2.4%  0.986x

   2048x6144    ws    16   1024   64   12    64  12  none       409364    1.1%    base
   2048x6144    ws    16   1024   64   12    64  12  stagger    350791    2.6%  1.167x
   2048x6144    ws    16   1024   64   12    64  12  rows       406643    1.0%  1.007x

   4096x6144    ws    16   1024  128   12    64  24  none       766042    1.6%    base
   4096x6144    ws    16   1024  128   12    64  24  stagger    685434    2.1%  1.118x
   4096x6144    ws    16   1024  128   12    64  24  rows       767757    2.2%  0.998x

     32x4096    il     2    128    1   64    64   1  none         5050    2.4%    base
     32x4096    il     2    128    1   64    64   1  stagger      5028    0.8%  1.004x
     32x4096    il     2    128    1   64    64   1  rows         5034    1.1%  1.003x

     32x32768   il    16   1024    1   64    64   1  none        25436    2.3%    base
     32x32768   il    16   1024    1   64    64   1  stagger     25383    1.2%  1.002x
     32x32768   il    16   1024    1   64    64   1  rows        24800    1.1%  1.026x

   2048x512     il    16   1024   64    1    64   1  none        24504    1.4%    base
   2048x512     il    16   1024   64    1    64   1  stagger     24369    2.4%  1.006x
   2048x512     il    16   1024   64    1    64   1  rows        24334    1.2%  1.007x
