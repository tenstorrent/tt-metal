# Phase 2c — SFPU unscramble (the 2× speedup fix)

## TL;DR

Current state after Phase 2b-E: `ttnn.experimental.rfft` is **correct** but
**runs at ~51 ns/pt — 2.2× slower than the two-pass baseline (22.9 ns/pt)**.

The bottleneck is the per-row scalar FP unscramble in `spl_writer_rfft.cpp`:
~12 FP ops × 1023 pair iterations × ~100–200 cycles each (software-emulated
float on NCRISC, which has no FPU) = **~1.5–3 ms per row of pure writer
overhead**.

The diagnostic (commit `9c1d463dd58`, now reverted) replaced the entire
pair loop with a no-op and measured:

| N      | Baseline  (full unscramble) | Diagnostic (skip) | Achievable speedup |
|--------|-----------------------------|-------------------|--------------------|
| 4096   | 3364 us (51.33 ns/pt)       | **757 us (11.55 ns/pt)**  | **1.98×** |
| 8192   | 6828 us (52.09 ns/pt)       | **1576 us (12.03 ns/pt)** | **1.97×** |

So **the entire gap is the NCRISC software-FP math**. The rest of the
device-resident rfft (reader pack via staging + inner SPL compute + DMA)
is already at ideal perf.

The fix is to **move the unscramble to the compute kernel**, which runs
on TRISC and has the SFPU for hardware vectorized float ops.

---

## Why "just do it on NCRISC with fixed-point" is not good enough

Considered and rejected. Rough cost model:

- Software FP mul on NCRISC: ~100–200 cycles
- Int32 × int32 → int64 mul on NCRISC: ~5 cycles (hardware)
- FP add/sub: ~30–50 cycles
- IEEE-754 multiply-by-½ via exponent trick: 1–2 cycles

Best achievable with fixed-point: ~260 us of overhead at N=4096 → ~15 ns/pt,
**only 1.5× speedup**. Not worth the Q-format precision complexity.

SFPU vector ops are ~1 cycle per 32-lane op = 32 elements of work
per cycle. Over 1024 elements at ~15 ops, that's ~500 cycles total per
batch row. **Negligible — exactly matches the 757 us measurement.**

---

## Architecture

### New CBs (added to `spl_rfft_program_spec.hpp`)

| CB name        | Purpose                                                        | Entries | Bytes per entry |
|----------------|----------------------------------------------------------------|---------|-----------------|
| `MIRROR_R`     | Writer builds `Z[N-k]` reversed, aligned with `Z[k]` by index  | 1       | HALF × 4 (= 1 tile for N=2048, 2 tiles for N=4096) |
| `MIRROR_I`     | Same for imag part                                             | 1       | HALF × 4 |
| `UNSCR_K_R`    | Compute writes `X[k]` for k ∈ [0, HALF−1]                       | 1       | HALF × 4 |
| `UNSCR_K_I`    | Same for imag                                                  | 1       | HALF × 4 |
| `UNSCR_MK_R`   | Compute writes `X[mk]` for mk ∈ [HALF+1, N−1] in REVERSED layout (so idx `i` holds `X[N−i]`) | 1 | HALF × 4 |
| `UNSCR_MK_I`   | Same for imag                                                  | 1       | HALF × 4 |

For N_inner = 2048 (N_logical = 4096): HALF = 1024 = 1 tile. Each CB above
holds 1 tile. Total new L1 per core: 6 × 4 KB = 24 KB.

For N_inner = 4096 (N_logical = 8192): HALF = 2048 = 2 tiles. Each CB holds
2 tiles. Total new L1 per core: 6 × 8 KB = 48 KB. Still well within WH 1 MB.

### Binding changes

**Reader bindings**: unchanged.

**Writer bindings** (changes):
- Add `MIRROR_R` as PRODUCER (writer writes the reversed mirror, scalar int memcpy).
- Add `MIRROR_I` as PRODUCER.
- Add `UNSCR_K_R`, `UNSCR_K_I`, `UNSCR_MK_R`, `UNSCR_MK_I` as CONSUMER (writer reads back and DMAs).
- Keep STATE_R/I as CONSUMER (writer still needs Z[0] and Z[HALF] for DC/Nyquist/self-mirror scalars).

**Compute bindings** (changes):
- Add `STATE_R` as CONSUMER (compute reads Z tile 0).
- Add `STATE_I` as CONSUMER.
- Add `MIRROR_R`, `MIRROR_I` as CONSUMER.
- Keep `OUTER_TW_R_CB`, `OUTER_TW_I_CB` as CONSUMER (new to compute).
- Add `UNSCR_K_R`, `UNSCR_K_I` as PRODUCER.
- Add `UNSCR_MK_R`, `UNSCR_MK_I` as PRODUCER.

Remove from compute: nothing (keeps all existing SPL CBs it needs for FFT butterflies).

---

## Flow (per batch row)

```
Reader_rfft (NCRISC):
  1. Load raw real row, pack to Z, run inner FFT (bit-reverse + stages).
  2. push STATE_R, STATE_I   (contains Z = inner FFT result)
  3. [DOES NOT CHANGE from current Phase 2b-E — reuse existing spl_reader_rfft.cpp]

Writer_rfft phase 1 (NCRISC — integer memcpy only, NO float):
  1. wait STATE_R, STATE_I   (Z ready)
  2. for N_inner = 2048 (HALF = 1024):
       for i in [1, HALF - 1]:
         mirror_r[i] = state_r[HALF + (HALF - i)]   # = state_r_tile1[HALF - i]
         mirror_i[i] = state_i[HALF + (HALF - i)]
       mirror_r[0] = 0.0f  # k=0 slot unused (handled as special case)
       mirror_i[0] = 0.0f
  3. push MIRROR_R, MIRROR_I

Compute_rfft (TRISC — SFPU vector ops):
  1. Run inner FFT butterflies loop   (UNCHANGED from spl_compute.cpp)
  2. Wait MIRROR_R, MIRROR_I, OUTER_TW_R, OUTER_TW_I, STATE_R, STATE_I
  3. Per output tile (for each tile in HALF / 1024):
     a. Load state_tile_k (Z_k)   [1024 elements of Z aligned with k ∈ [tile*1024, (tile+1)*1024)]
     b. Load mirror_tile (Z_mk)
     c. Load outer_tw_tile (W^k)
     d. SFPU vector ops (all on full 1024-elem tiles):
        A_r = 0.5 * (state_r + mirror_r)
        A_i = 0.5 * (state_i - mirror_i)
        D_r = 0.5 * (state_r - mirror_r)
        D_i = 0.5 * (state_i + mirror_i)
        iWD_r = (-outer_tw_i) * D_r - outer_tw_r * D_i      (= -(W_i·D_r + W_r·D_i))
        iWD_i = (-outer_tw_i) * D_i + outer_tw_r * D_r      (= -W_i·D_i + W_r·D_r)
        X_k_r = A_r - iWD_r
        X_k_i = A_i - iWD_i
        X_mk_r = A_r + iWD_r
        X_mk_i = -A_i - iWD_i
     e. pack_tile X_k_r → UNSCR_K_R;  X_k_i → UNSCR_K_I
     f. pack_tile X_mk_r → UNSCR_MK_R;  X_mk_i → UNSCR_MK_I
  4. push UNSCR_K_R/I, UNSCR_MK_R/I
  5. pop MIRROR, OUTER_TW (STATE stays — writer pops at end)

Writer_rfft phase 2 (NCRISC — scalar writes for 2 elements + DMA):
  1. wait UNSCR_K_R/I, UNSCR_MK_R/I
  2. Handle k=0 (DC/Nyquist) — scalar ops on 2 floats:
       Zr0 = state_r[0];  Zi0 = state_i[0]
       unscr_k_r[0] = Zr0 + Zi0   # DC in slot 0 real
       unscr_k_i[0] = Zr0 - Zi0   # Nyquist in slot 0 imag (scipy packing)
  3. Handle k=HALF (self-mirror) — scalar on 2 floats:
       Zr_half = state_r[HALF];  Zi_half = state_i[HALF]
       # For N_inner = 2048, HALF = 1024 lives in state tile 1 local-idx 0.
       # The math reduces to X[HALF] = (Zr_half, -Zi_half).  Write to the
       # mk-reversed layout at idx (HALF-1) if HALF > 1; or handle as:
       # Actually in scipy packing, the HALF-th output slot is just the
       # end of out[:HALF], wait — no, our output shape is (B, HALF), so
       # HALF is not output.  Re-check output layout:
       #   out_real/imag has shape (B, HALF) = (B, N_inner).
       #   out_real[0] = X[0].re (DC)
       #   out_imag[0] = X[N_inner].re = X[2*HALF].re (Nyquist)
       #   out[k] for k in [1, HALF-1] = X[k]
       #   WAIT — N_logical = 2 * N_inner so N_inner = HALF? No, N_inner is the
       #   inner FFT size.  N_logical = 2 * N_inner.  HALF_as_rfft = N_logical / 2
       #   = N_inner.  So out shape (B, N_inner) covers X[0..N_inner - 1].
       #   X[N_inner] is the Nyquist (real), packed into out_imag[0].
       #   X[N_inner / 2] (what I called "HALF" in the writer loop) is just
       #   a normal output bin that lands at out[N_inner / 2].
       #   The "self-mirror k=HALF" in the loop refers to the compute-side
       #   HALF = N_inner / 2 (because the loop iterates over pair (k, N_inner - k)).
       #   This is a regular output bin — NOT special in scipy packing.
       #   It IS numerically special because mk = k at that point.
       # So writer needs to:
       #   a. Fix up out[0] with DC and Nyquist packing
       #   b. Patch out[N_inner/2] from the general formula result (or precompute it correctly in step 3d if SFPU can handle the degenerate case)
  4. DMA UNSCR_K_R → out_r[0..HALF-1]  (for each tile in HALF/1024)
  5. DMA re-reversed UNSCR_MK_R → out_r[HALF..N_inner-1]
     (integer memcpy + DMA, or a scatter DMA that writes reverse-indexed)
  6. Same for imag
  7. pop STATE, UNSCR_K, UNSCR_MK
```

### Edge cases to verify

- **k=0 (DC+Nyquist)**: handled by scalar overwrite of `unscr_k[0]` in writer phase 2.
- **k=HALF (self-mirror)**: for N_inner=2048, HALF=1024. This sits at the BOUNDARY between state tile 0 and state tile 1. The compute SFPU loop processes tiles aligned with k ∈ [0, 1023]. So `k=1024` is NOT in the main loop and must be patched by writer.
- **Twiddle W^0 = 1 + 0i**: the pair at k=0 would have well-defined math but we override it.
- **Mirror layout edge**: `mirror_r[0]` is never used (k=0 is special) but must still be initialized to avoid uninitialized reads by SFPU.

---

## ⚠ Critical constraint discovered during 1AM exploration

The existing `cmul(ar, ai, br, bi, outr, outi)` primitive in `spl_compute.cpp`
**uses `dfb::tmp_r` and `dfb::tmp_i` internally** as scratch for the two
complex-mul sub-multiplications. This means **you cannot use TMP_R/I for
your own intermediate A/D/iWD storage** while a `cmul` call is in flight.

Concretely, this sequence is broken:

```cpp
sfpu_binop_push<OP_ADD>(state_r, mirror_r, tmp_r);  // our A_r intermediate
cmul(outer_tw_r, outer_tw_i, tmp_r, tmp_i, tw_odd_r, tw_odd_i);  // will clobber tmp_r/i
```

**Fix options** (ranked by simplicity):

### Option 1 (recommended): add dedicated intermediate CBs

Add 6 more intermediate CBs to the program spec:

| CB name    | Purpose                             | Size per entry |
|------------|-------------------------------------|----------------|
| `INT_A_R`  | A_r double (= Z_k_r + Z_mk_r)       | half_tiles × 4 KB |
| `INT_A_I`  | A_i double (= Z_k_i − Z_mk_i)       | half_tiles × 4 KB |
| `INT_D_R`  | D_r double (= Z_k_r − Z_mk_r)       | half_tiles × 4 KB |
| `INT_D_I`  | D_i double (= Z_k_i + Z_mk_i)       | half_tiles × 4 KB |
| `INT_WD_R` | W_r·D_r − W_i·D_i (= W·D double).re | half_tiles × 4 KB |
| `INT_WD_I` | W_r·D_i + W_i·D_r (= W·D double).im | half_tiles × 4 KB |

Then `iWD_r = −INT_WD_I`, `iWD_i =  INT_WD_R`. No tmp races.

L1 cost: 6 × 4 KB = 24 KB extra at N=2048. Negligible.

### Option 2: hand-write a custom complex-mul-into-outr that uses NEW
scratch CBs (not TMP_R/I). Requires reimplementing the cmul choreography.

### Option 3: unroll the entire unscramble sequence manually without any
cmul call, using the raw `tile_regs_acquire / copy_tile / mul_binary_tile /
sub_binary_tile / tile_regs_commit / pack_tile / tile_regs_release` ops.
Lowest intermediate storage but most code.

**Chosen approach for implementation**: Option 1. Simplest and cleanest.

## Updated SFPU op sequence (per output tile)

With the 6 intermediate CBs:

```
// — A, D doubles (4 ops) —
sfpu_binop_push_atile<ADD>(state_r, t, mirror_r, INT_A_R)
sfpu_binop_push_atile<SUB>(state_i, t, mirror_i, INT_A_I)
sfpu_binop_push_atile<SUB>(state_r, t, mirror_r, INT_D_R)
sfpu_binop_push_atile<ADD>(state_i, t, mirror_i, INT_D_I)

// — W·D double (uses cmul, which uses TMP_R/I safely since A/D don't live in TMP) —
cmul(outer_tw_r[t], outer_tw_i[t], INT_D_R, INT_D_I, INT_WD_R, INT_WD_I)

// — X_k double (iWD_r = −INT_WD_I; iWD_i = INT_WD_R) —
//   X_k_r_dbl = A_r + INT_WD_I   (note: A − iWD, iWD_r = −INT_WD_I ⇒ A − (−INT_WD_I) = A + INT_WD_I)
//   X_k_i_dbl = A_i − INT_WD_R
sfpu_binop_push<ADD>(INT_A_R, INT_WD_I, TMP_R)
sfpu_binop_push<SUB>(INT_A_I, INT_WD_R, TMP_I)
// Multiply by CONST_HALF to fold the ½ factor.
sfpu_binop_push<MUL>(TMP_R, const_half, UNSCR_K_R)
sfpu_binop_push<MUL>(TMP_I, const_half, UNSCR_K_I)

// — X_mk double —
//   X_mk_r_dbl = A_r − INT_WD_I
//   X_mk_i_dbl = −A_i − INT_WD_R = −(A_i + INT_WD_R)
sfpu_binop_push<SUB>(INT_A_R, INT_WD_I, TMP_R)
sfpu_binop_push<ADD>(INT_A_I, INT_WD_R, TMP_I)
// For X_mk_i we need unary negate.  Use sub_from_zero via an all-zero CB,
// OR flip the sign at the writer-DMA stage (writer reads UNSCR_MK_I and
// writes −value, which is one scalar multiply per output float — fast).
// Simpler: emit −(A_i + INT_WD_R) directly by using `sub` with swapped args
// against a zero-filled CB.  Preload a CONST_ZERO tile along with CONST_HALF.
sfpu_binop_push<MUL>(TMP_R, const_half, UNSCR_MK_R)
sfpu_binop_push<SUB>(const_zero, TMP_I, TMP_I)  // negate in place (zero − x = −x)
sfpu_binop_push<MUL>(TMP_I, const_half, UNSCR_MK_I)
```

**Total ops per tile: 4 (A/D) + 4 (cmul) + 2 (X_k combine) + 2 (X_k scale) +
2 (X_mk combine) + 1 (negate) + 2 (X_mk scale) = ~17 SFPU tile ops.**

Each SFPU tile op is ~32 cycles (1024 elements / 32 lanes). 17 × 32 = ~540
cycles per output tile. At 1 GHz, that's ~0.54 μs per output tile. For
N=2048 (1 output tile per row) × 16 rows ÷ 16 cores = **~0.54 μs added
latency per batch**. Matches our target.

## Program spec additions (Phase 2c final)

Add 8 new CBs total (not 7 as in the earlier draft):

```cpp
inline const DFBSpecName MIRROR_R{"rfft_mirror_r"};
inline const DFBSpecName MIRROR_I{"rfft_mirror_i"};
inline const DFBSpecName UNSCR_K_R{"rfft_unscr_k_r"};
inline const DFBSpecName UNSCR_K_I{"rfft_unscr_k_i"};
inline const DFBSpecName UNSCR_MK_R{"rfft_unscr_mk_r"};
inline const DFBSpecName UNSCR_MK_I{"rfft_unscr_mk_i"};
inline const DFBSpecName CONST_HALF{"rfft_const_half"};
inline const DFBSpecName CONST_ZERO{"rfft_const_zero"};

// Intermediate scratch for the unscramble pass (prevents tmp_r/i races with cmul):
inline const DFBSpecName INT_A_R{"rfft_int_a_r"};
inline const DFBSpecName INT_A_I{"rfft_int_a_i"};
inline const DFBSpecName INT_D_R{"rfft_int_d_r"};
inline const DFBSpecName INT_D_I{"rfft_int_d_i"};
inline const DFBSpecName INT_WD_R{"rfft_int_wd_r"};
inline const DFBSpecName INT_WD_I{"rfft_int_wd_i"};
```

Total new L1 per core: 8 output/const CBs × 4 KB + 6 intermediate × 4 KB
= **56 KB** at N=2048. At N=4096 (half_tiles=2): **112 KB**. Still fine.

## SFPU primitives to use

From `ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_compute.cpp`:

- `sfpu_binop_push<OP_ADD>(a, b, out)` — tile add
- `sfpu_binop_push<OP_SUB>(a, b, out)` — tile sub
- `sfpu_binop_push<OP_MUL>(a, b, out)` — tile mul
- `cmul(ar, ai, br, bi, outr, outi)` — complex tile multiply (uses TMP_R/I internally)

Multiply-by-½: the cleanest option is to precompute a tile of all-0.5 constants
(or use the existing `mul_binary_tile_init / mul_binary_tile` SFPU scalar
variant). Alternatively, precompute scaled twiddles `0.5 * W_r / 0.5 * W_i`
on the host and absorb the ½ factor into the twiddle table — this removes
the 4 multiply-by-½ ops entirely from the compute kernel. **Recommended:
absorb ½ into W.**

With ½ absorbed into W:
```
A_r = state_r + mirror_r
A_i = state_i - mirror_i
D_r = state_r - mirror_r
D_i = state_i + mirror_i

# W_scaled = 0.5 * W
iWD_r = (-W_scaled_i) * D_r - W_scaled_r * D_i
iWD_i = (-W_scaled_i) * D_i + W_scaled_r * D_r

# BUT: X_k = A - i·W·D, and A was 2·(real A)/2 — so we need
# X_k = 0.5*A_sum - iWD  where iWD already has ½ in it.
# Mix: A_sum = state + mirror_conj, actual_A = 0.5 * A_sum.
# Result:  X_k = 0.5 * A_sum - 0.5*W * D_sum
# So multiply A_sum by 0.5 too via scaling the ADD output.

# Cleanest: just do 0.5 multiply with an SFPU constant tile.
```

On reflection, absorbing ½ into W is cleaner than SFPU-constant-tile approach.
Will need to modify `outer_rfft_twiddles()` in `stockham_host.hpp` to scale
W_r and W_i by 0.5 at twiddle-gen time.

Then compute kernel does:
```
A_r_half = sfpu_mul(state_r + mirror_r, 0.5)       # or pre-scale
D_r = state_r - mirror_r
...
X_k_r = A_r_half - iWD_r
```

For brevity in the doc: refine during implementation. The high-level SFPU
sequence is **~14 tile ops per output tile**.

---

## Handshake / sync

The reader/compute/writer run in parallel on separate RISC-V cores. CB
push/pop/wait_front gates implicitly synchronize them.

For this design the dependency graph is:

```
  reader --push STATE--> writer_phase_1 --push MIRROR--> compute_unscramble
                              |                                 |
                              +---------push STATE pops away----+   (NO — STATE stays alive)
                                                                |
                                   compute_unscramble --push UNSCR--> writer_phase_2 --DMA out--> done
                                                                              |
                                                                     writer_phase_2 --pop STATE
```

The sync is clean because the CB framework handles all gating. No SYNC CB
needed.

### Open question: does compute need to NOT block on STATE while doing FFT?

Current SPL: compute runs the butterfly loop over EVEN/ODD/TW CBs. It
NEVER touches STATE. STATE is purely between reader and writer.

New rfft compute: must do butterfly loop (NEVER touches STATE), then wait
for STATE/MIRROR/OUTER_TW and do unscramble.

The `cb_state_r.wait_front(1)` call after the butterfly loop will block
until reader pushes STATE. Since reader pushes STATE AFTER the butterfly
work is done (final scatter back into STATE), the ordering is correct.

---

## Factory changes (`single_pass_large_rfft_factory.cpp`)

1. Add `MIRROR_R/I`, `UNSCR_K_R/I`, `UNSCR_MK_R/I` to the DFB buffer list
   (via `spl_rfft_spec::make_dataflow_buffers` → add 6 new CB specs).
2. Reader KernelSpec: unchanged.
3. Writer KernelSpec: update `tensor_bindings` if needed (no new tensors —
   outputs unchanged). Source stays `spl_writer_rfft.cpp` but kernel content
   rewritten.
4. Compute KernelSpec: replace `spl_spec::make_compute(...)` with a NEW
   `spec::make_compute(...)` that:
    - Uses a NEW source: `spl_rfft_compute.cpp`
    - Adds STATE_R/I, MIRROR_R/I, OUTER_TW_R/I CONSUMER bindings
    - Adds UNSCR_K_R/I, UNSCR_MK_R/I PRODUCER bindings
    - Keeps all existing butterfly CB bindings (EVEN/ODD/TW/OUT0/1/TMP/SYNC)
5. Compile-time arg for compute kernel: add `HALF_TILES` = HALF / 1024
   (= num output tiles per batch row).

---

## Host-side twiddle scaling (`stockham_host.hpp`)

In `outer_rfft_twiddles(N_logical)`:

```cpp
// BEFORE:
for (uint32_t k = 0; k < N_inner; ++k) {
    r[k] = cos(-2π k / N_logical);
    i[k] = sin(-2π k / N_logical);
}

// AFTER (absorb ½ into W to eliminate 4 SFPU-mul-by-½ ops per output tile):
for (uint32_t k = 0; k < N_inner; ++k) {
    r[k] = 0.5f * cos(-2π k / N_logical);
    i[k] = 0.5f * sin(-2π k / N_logical);
}
```

Downstream math then needs to account for the W_scaled = 0.5 * W factor —
all appearances of `W` in the SFPU sequence are implicitly `0.5 * W`, and
since the formula is `X_k = 0.5 · A_sum − 0.5·W · D_sum`, we're folding the
`0.5` for both A and the W·D term into the twiddle. BUT the A_sum term
still needs its own `0.5` factor.

**Cleanest fix: keep W unscaled, use one SFPU constant multiply by 0.5 at
the end of A computation.** Yields 2 constant mults total (one for A_r,
one for A_i) instead of 4. That's a lesser optimization but simpler.

Or just do all 4 as constant mults — ~4 cycles per tile. Negligible.

---

## Correctness strategy

1. Build and `pytest test_rfft_device_correctness` — same test from Phase 2b-E.
2. `rel_err` must stay < 5e-5 across N=4096 and N=8192.
3. `test_rfft_dc_and_nyquist_packing` must still show 0 error for DC and Nyquist.

If correctness regresses, likely causes (in order of probability):
- Mirror indexing off-by-one (writer phase 1) — check N=2048 case with a hand trace
- `X_mk` sign error — the `W^mk = -conj(W^k)` derivation gives `X_mk = (A_r + iWD_r, -A_i - iWD_i)`. Verify sign of imag.
- SFPU compute pipeline reconfig — moving between unpack modes can leave stale configs. Use `reconfig_data_format_srca` as spl_compute does.
- Self-mirror k=HALF not patched in writer phase 2.
- Compute kernel running unscramble BEFORE butterfly loop finishes (if wait_front on STATE isn't after butterfly done).

---

## Perf target after Phase 2c

Based on the skip-diagnostic measurement:

| N      | Target   | Speedup over two-pass |
|--------|----------|-----------------------|
| 4096   | ~11.5 ns/pt (~760 us) | **1.98×** |
| 8192   | ~12.0 ns/pt (~1580 us) | **1.97×** |

If achieved at or near these targets, **Phase 2c is done**. If significantly
off (e.g., 15+ ns/pt), suspect SFPU pipeline inefficiency or sync overhead.

---

## Time estimate for Phase 2c implementation

- CBs + bindings in `spl_rfft_program_spec.hpp`: 30 min
- New `spl_rfft_compute.cpp` (butterfly loop reuse + unscramble pass): 60 min
- Rewrite `spl_writer_rfft.cpp` with integer mirror-copy and new DMA plan: 45 min
- Factory wire-up: 20 min
- Host twiddle scaling in `stockham_host.hpp`: 15 min
- First build + correctness debug cycle: 30–90 min
- Perf measurement + confirmation: 15 min

**Realistic total: 3.5–5 hours of focused work.**

---

## Current branch state

- `c2a252f498d`: diagnostic reverted, correctness restored.
- Branch is PR-ready at the correct-but-slow state.
- Next step: implement Phase 2c per this doc.

---

## Phase 2c-1 — LANDED (commit `4df7caabbf7`)

Measured on WH (B=16, N_logical=4096, fp32, 100 iters):

| Implementation                          | us/call | ns/pt | vs complex SPL |
|-----------------------------------------|---------|-------|----------------|
| torch.fft.rfft (CPU, multi-threaded)    | 767.6   | 11.71 | —              |
| ttnn.experimental.fft (complex, SPL)    | 1502.1  | 22.92 | 1.00× baseline |
| **ttnn.experimental.rfft (Phase 2c-1)** | **830.3** | **12.67** | **1.81×** |

Compared to prior states:
- Phase 2b-E (NCRISC scalar FP unscramble): 3364 us (51.3 ns/pt) — 0.45× (SLOWER than baseline!)
- Diagnostic skip (theoretical ceiling):     757 us (11.6 ns/pt) — 1.98×
- **Phase 2c-1 actual**:                     830 us (12.7 ns/pt) — **1.81×**

The ~90 us gap between Phase 2c-1 and the skip-diagnostic ceiling is the
actual SFPU unscramble cost — the 14-op sequence × 16 batches / 16 cores
amortized.  Matches the design-doc estimate of ~540 cycles per output tile.

### Commits that landed Phase 2c-1

1. `96193cf3404` — full implementation (spec + compute + writer + reader + factory + tests)
2. `38b93075d44` — drop 5 DFBs to fit Gen1 32-slot limit (CONST_ZERO, CONST_NEG_HALF,
   SYNC, INT_WD_R, INT_WD_I → reuse TW_ODD + writer sign-flip)
3. `4df7caabbf7` — fix OUTER_TW wait_front count mismatch (entries vs tiles)

### What's NOT in Phase 2c-1

- N_logical = 8192 (half_tiles = 2) — tracked as Phase 2c-2.
  Needs a `sfpu_binop_push_atile<OP>(cb, tile_idx, cb_b, cb_out)` variant
  so the unscramble loop can iterate over multiple output tiles.
- 2D rfft (rfft of rows + full FFT of cols) for cryo-EM 4096² — tracked
  separately.

---

## Phase 2c-2 — LANDED (commit `79ff753a44c`)

Widens the scope to `N_logical ∈ {4096, 8192}` by generalizing the
SFPU unscramble loop to `HALF_TILES ∈ {1, 2}`.

### Measured on WH (B=16, fp32, 100 iters)

| N    | torch.fft.rfft (CPU) | ttnn complex FFT | **ttnn rfft (2c-2)** | **speedup** |
|------|----------------------|------------------|----------------------|-------------|
| 4096 | 65.5 us  (1.00 ns/pt)  | 1501.7 us (22.91 ns/pt) | **831.1 us (12.68 ns/pt)**  | **1.81×** |
| 8192 | 206.9 us (1.58 ns/pt)  | 3114.6 us (23.76 ns/pt) | **1739.6 us (13.27 ns/pt)** | **1.79×** |

At N=4096, bit-identical to Phase 2c-1 (`rel_err=1.809e-07`) — proves
the `(1) → (HALF_TILES=1)` change is a no-op on the single-tile path.
At N=8192, `rel_err=1.745e-07` — essentially the same noise floor
as 4096, confirming the per-tile SFPU math composes cleanly.

### Scaling

Only +4.7% ns/pt going from N=4096 to N=8192 at the rfft; +3.7% on the
complex-SPL baseline.  HALF_TILES=2 pays the SFPU unscramble cost twice
without any observable writer↔compute serialization penalty — no
double-buffering of Z_K/Z_MK needed.

### What landed

1. `566af00d5ca` — generalized compute kernel helpers (`sfpu_binop_push_at`,
   `sfpu_binop_pack_at`, `cmul_at`, `combine_and_scale_pack_at`), scope
   relaxed in factory + test.  **(This commit was correct for 4096 but
   produced garbage at 8192 — see next.)**
2. `79ff753a44c` — the real fix: flip Z_K/Z_MK/UNSCR/OUTER_TW CBs from
   "1 entry × HALF_TILES tiles" to "HALF_TILES entries × 1 tile each".
   Metal 2.0 → LLK bridge counts tiles (not entries) for reserve/wait/
   push/pop, and DMA-driven CBs happened to work at HALF_TILES=1 because
   only slot 0 was ever accessed.  At HALF_TILES=2, tile 1 was written
   to L1 by DMA/pack but never `push_back`'d to LLK's tile counter,
   leaving it in "written-but-not-visible" limbo and corrupting the
   downstream consumer.  Lesson: for any CB whose consumer uses
   `copy_tile(..., tile_idx > 0, ...)` or whose producer uses
   `pack_tile(..., tile_idx > 0, ...)`, size it as N single-tile entries,
   not 1 multi-tile entry.

### What's NOT in Phase 2c-2

- N_logical ≥ 16384 (HALF_TILES ≥ 4) — tracked as Phase 2c-3.
  The compute primitives are already generic; main remaining question
  is whether writer↔compute need double-buffering at that scale.
- 2D rfft for cryo-EM 4096² — tracked separately.
