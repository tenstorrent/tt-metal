# t820: L1 budget of sparse_ring_sdpa's resident slots at the 10 s shape (Sq_chunk_t 2, Sk_chunk_t 8, DHt 4, bfp8 K/V,
# Float32 state), from lay_out_cbs (factory 1083-1125) and the Blackhole L1 map. CPU only, no device.
MaxDM = 2
end = (((((((((((((((((((96 + 13696) + 31) & ~31) + 512) + 1024) + 32) + (6 * 1024 + 3072)) + 2560) + 2560) + 2560) + 2560) + (5 * 2 * 2 * 4)) + (3 * 2 * 4 + 8)) + 144) + 516) + 1160) + 1024 + 4) + 656) + (144 * (6 * 2 * MaxDM)))
L1 = 1536 * 1024
base = ((end + 69 * 1024 - 1) | 63) + 1  # bh_hal_tensix.cpp DEFAULT_UNRESERVED
# out 8 tiles, plan 2 pages, pooled bias 1 row, key bias 8 tiles, 3 identity tiles, recip, counts page, balance table
misc = 16384 + 2 * (48 * 4 + 4800) + 16384 + 16384 + 3 * 2048 + 2048 + 1300 + 2048
print(f"MEM_MAP_END {end}  CB base {base}  misc fixed {misc}")
for l1s in (65536, 0):
    usable = L1 - base - l1s - 4096  # kL1Headroom
    print(f"l1_small {l1s}: usable {usable}")
    for name, slot in (("today 69,632", 69632), ("alpha + stats copy shared 61,440", 61440)):
        for pages, g, pairs in ((4, 4, 1), (3, 4, 0), (2, 2, 0), (2, 1, 0), (1, 1, 0)):
            # a shared copy of the per-step scratch (g x Sq_chunk_t tiles) joins the fixed part once it leaves the slot
            fixed = pages * 69632 + g * 32768 * (2 if pairs else 1) + misc + (g * 4096 if slot == 61440 else 0)
            print(f"  slot {name}: {pages} K/V pages, group {g}{' pair steps' if pairs else ''}: fixed {fixed}, slots that fit "
                  f"{(usable - fixed) // slot}, short for 20 by {max(0, 20 * slot + fixed - usable)} B, for 19 by {max(0, 19 * slot + fixed - usable)} B")
    print(f"  whole grid: state of 2100 units {2100 * 61440 / 1e6:.1f} MB against {110 * usable / 1e6:.1f} MB of L1 on 110 cores "
          f"-> at most {(110 * usable - 2100 * 61440) // 110} B per core left for K/V, work and misc buffers")
# The tightest state one can write down (no kernel does this): only Q and the Float32 output per unit, with every unit's
# row sums and row maxima packed as columns into 4 shared Float32 tiles. Pair steps keep their doubled work buffers.
usable, slot, shared = L1 - base - 65536 - 4096, 16384 + 32768, 4 * 4096
for pages, g in ((4, 4), (3, 4), (2, 4), (2, 2)):
    fixed = pages * 69632 + g * 32768 * 2 + misc + shared + g * 4096
    print(f"packed state 49,152 + {shared} shared, pair steps, {pages} K/V pages, group {g}: needs {20 * slot + fixed}, "
          f"usable {usable}, {'fits with ' + str(usable - 20 * slot - fixed) + ' B spare' if 20 * slot + fixed <= usable else 'short by ' + str(20 * slot + fixed - usable) + ' B'}")
# Not identical output: bfloat16 running state (Q 16,384 + output 16,384 + row sum 4,096 + row max 4,096), pair steps, group 4.
for l1s in (65536, 0):
    usable, slot = L1 - base - l1s - 4096, 40960
    for pages in (4, 3):
        need = 20 * slot + pages * 69632 + 4 * 32768 * 2 + misc + 4 * 4096
        print(f"bfloat16 state 40,960, pair steps, {pages} K/V pages, l1_small {l1s}: needs {need}, usable {usable}, "
              f"{'fits with ' + str(usable - need) + ' B spare' if need <= usable else 'short by ' + str(need - usable) + ' B'}")
