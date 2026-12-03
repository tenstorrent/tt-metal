"""Two P slot classes (pfrate 12-01): the build-time rules of the small class, checked BEFORE any device allocation, and the small-slot state setup in one testable function.
Every rule below is one device failure on .45 (12-01, slots2 runs 1-4), so a wrong configuration fails in milliseconds on the host, not after a 7-minute P load:
  R1 run 1: P_SMALL_SEQ % chunk == 0 (the engine caches: max_seq % chunk_size; 262144 failed)
  R2 run 4: the ratio-2 compressed rows of a slot are whole tiles: (max_seq / chunk) x stripe / ratio % 32 == 0 for ratios 1 and 2 (sparse_attention P.77; 51 chunks = 4080 rows failed) -> an even number of chunks
  R3 run 2: a small slot's DS41DeviceState must be built with ITS max_seq (runtime.state() uses the runtime's 1M: the compressor's slab-row assert, 4080 vs 16320) -> setup_small_slots builds and caches them
  R4 run 3: DRAM: each slot state owns a window ring + a pin ring per layer (40 x 2 x 192 x 512 bf16 = ~1.97 MiB/bank), on top of the slab; 208 small states OOMed -> fits_dram() with the measured costs"""

RING_ROWS, WIDTH, LAYERS, BANKS = 192, 512, 40, 8
STATE_MIB_PER_BANK = 3.0  # [M .45: run 4 (24 + 128 small at 261120, slabs + states) 3812 MiB/bank vs run 2 (slabs only, 208 small) 4.99/slot -> (3812-2789)/128 - 4.99 = 3.0 MiB/bank per state: window + pin rings (40 x 2 x 196,608 B = 1.97) + the rest]
SMALL_SLAB_MIB_PER_BANK_PER_1M = 4.99 / (261120 / 1044480)  # [M .45 run 2]: a 261120-position slab = 4.99 MiB/bank -> scales with positions
BIG_SLOT_MIB_PER_BANK = 18.0  # [M P logs 64 vs 76 slots]: a 1M slot's slabs (its state is lazy: + STATE_MIB_PER_BANK when used)
BASE_MIB_PER_BANK = 2789 - 24 * BIG_SLOT_MIB_PER_BANK  # [M .45: 24 big slots after build = 2789 MiB/bank]
BANK_MIB = 4074
WORKSET_MIB_PER_BANK = 80  # [M B=16 76 slots: min free 120 MiB/bank incl. the lazy states (76 x 1.97 = 150) over the 346 after build -> ~76 for exports etc.]


def check_rules(small_seq, chunk, max_seq, stripe=160, ratios=(1, 2)):
    """-> list of violated rules (empty: OK). stripe = tokens per chip per chunk block of a KV source (8x4: 160)"""
    bad = []
    if small_seq % chunk:
        bad.append(f"R1: P_SMALL_SEQ {small_seq} is not a multiple of the chunk {chunk}")
    elif any(((small_seq // chunk) * stripe // r) % 32 for r in ratios):
        bad.append(f"R2: P_SMALL_SEQ {small_seq} = {small_seq // chunk} chunks: compressed rows {[(small_seq // chunk) * stripe // r for r in ratios]} not whole tiles (use an even number of chunks)")
    if small_seq >= max_seq:
        bad.append(f"P_SMALL_SEQ {small_seq} must be below P_MAXSEQ {max_seq}")
    return bad


def dram_estimate(nbig, nsmall, small_seq, max_seq=1044480):
    """-> (allocated after build incl. the small states, free at full occupancy incl. the big slots' lazy states, min free in serving) MiB/bank [E from the measured costs]"""
    big = nbig * BIG_SLOT_MIB_PER_BANK * max_seq / 1044480
    small = nsmall * (SMALL_SLAB_MIB_PER_BANK_PER_1M * small_seq / 1044480 + STATE_MIB_PER_BANK)
    alloc = BASE_MIB_PER_BANK + big + small
    full = BANK_MIB - alloc - nbig * STATE_MIB_PER_BANK
    return alloc, full, full - WORKSET_MIB_PER_BANK


def fits_dram(nbig, nsmall, small_seq, min_free=40, **kw):
    return dram_estimate(nbig, nsmall, small_seq, **kw)[2] >= min_free


def setup_small_slots(runtime, build_kv, mesh, nsmall, small_seq, chunk, max_seq, nbig=0, log=print):
    """R1-R4 checked, then the small class's engine caches + one DS41DeviceState per small slot built with small_seq and cached where runtime.state() looks (key (id(kv), slot)) -> kv_small"""
    bad = check_rules(small_seq, chunk, max_seq)
    assert not bad, bad
    a, full, mn = dram_estimate(nbig, nsmall, small_seq, max_seq)
    assert mn >= 40, f"R4: {nbig} big + {nsmall} small slots at {small_seq}: ~{mn:.0f} MiB/bank left in serving [E] (< 40): fewer small slots"
    log(f"PQ SLOTS2 {nbig} x {max_seq} + {nsmall} x {small_seq}: DRAM [E] after build {a:.0f} MiB/bank, free at full occupancy {full:.0f}, min in serving ~{mn:.0f}")
    kv_small = build_kv(mesh, nsmall, small_seq, chunk)
    assert hasattr(runtime, "_states") and hasattr(runtime.model, "new_state"), "P_SLOTS_SMALL needs the adapter's state cache (runners/adapter.py state())"
    for j in range(nsmall):
        runtime._states[(id(kv_small), j)] = runtime.model.new_state(small_seq, slabs=kv_small.contract.slabs(j), keep_history=False)
    return kv_small
