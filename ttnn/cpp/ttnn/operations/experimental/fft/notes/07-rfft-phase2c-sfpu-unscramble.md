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
