# t820: L1 budget of sparse_ring_sdpa's resident slots at the 10 s shape (Sq_chunk_t 2, Sk_chunk_t 8, DHt 4, bfp8 K/V,
# Float32 state), from lay_out_cbs (factory 1083-1125) and the Blackhole L1 map. CPU only, no device.
MaxDM = 2
end = (((((((((((((((((((96 + 13696) + 31) & ~31) + 512) + 1024) + 32) + (6 * 1024 + 3072)) + 2560) + 2560) + 2560) + 2560) + (5 * 2 * 2 * 4)) + (3 * 2 * 4 + 8)) + 144) + 516) + 1160) + 1024 + 4) + 656) + (144 * (6 * 2 * MaxDM)))
L1 = 1536 * 1024
base = ((end + 69 * 1024 - 1) | 63) + 1  # bh_hal_tensix.cpp DEFAULT_UNRESERVED
# out 8 tiles, plan 2 pages, pooled bias 1 row, key bias 8 tiles, 3 identity tiles, recip, counts page, balance table
misc = 16384 + 2 * (48 * 4 + 4800) + 16384 + 16384 + 3 * 2048 + 2048 + 1300 + 2048
print(f"MEM_MAP_END {end}  CB base {base}  misc fixed {misc}")
SCR = 2 * 2 * 2048  # cb_max_scratch + cb_exp_max_diff, Sq_chunk_t tiles each per member of a step, both alive from S2b to S4
def row(label, usable, slot, pages, g, pairs, more=0):
    """One layout: the units that fit and what 20 are short by, with the step scratch outside the slot sized (a) for
    the most members res_run_groups packs today (until kQkCap = g x 16 x pieces tiles are full; the narrowest member is
    one K block, Sq_chunk_t x 2 = 4 tiles) and (b) for g members, which needs the kernel to cap a step at g members."""
    fixed = pages * 69632 + g * 32768 * (2 if pairs else 1) + misc + more
    out = f"  {label}: {pages} K/V pages, group {g}{' pair steps' if pairs else ''}: fixed {fixed} + scratch;"
    for name, most in (("as packed today", g * 4 * (2 if pairs else 1)), ("steps capped at g members", g)):
        scr = lambda n: 0 if slot == 69632 else min(n, most) * SCR  # today's slot holds its own scratch
        fit = max(n for n in range(40) if n * slot + fixed + scr(n) <= usable)
        gap = 20 * slot + fixed + scr(20) - usable
        out += f" {name}: scratch {scr(20)}, {fit} fit, 20 {'short by ' + str(gap) if gap > 0 else 'fit with ' + str(-gap) + ' spare'};"
        if slot == 69632: break
    print(out)
for l1s in (65536, 0):
    usable = L1 - base - l1s - 4096  # kL1Headroom
    print(f"l1_small {l1s}: usable {usable}")
    for pages, g, pairs in ((4, 4, 1), (2, 2, 0)):
        row("slot today 69,632", usable, 69632, pages, g, pairs)
    for pages, g, pairs in ((4, 4, 1), (3, 4, 0), (2, 2, 0), (2, 1, 0), (1, 1, 0)):
        row("slot 61,440 (step scratch shared)", usable, 61440, pages, g, pairs)
    # The tightest state one can write down (no kernel does this): only Q and the Float32 output per unit, with every
    # unit's row sums and row maxima packed as columns into 4 shared Float32 tiles.
    for pages, g in ((4, 4), (3, 4), (2, 4), (2, 2)):
        row("packed state 49,152 + 16,384 shared", usable, 49152, pages, g, 1, 4 * 4096)
    # Not identical output: bfloat16 running state (Q 16,384 + output 16,384 + row sum 4,096 + row max 4,096).
    for pages, g in ((4, 4), (3, 4), (2, 4)):
        row("bfloat16 state 40,960", usable, 40960, pages, g, 1)
    print(f"  whole grid: state of 2100 units {2100 * 61440 / 1e6:.1f} MB against {110 * usable / 1e6:.1f} MB of L1 on 110 cores "
          f"-> at most {(110 * usable - 2100 * 61440) // 110} B per core left for K/V, work, scratch and misc buffers")
