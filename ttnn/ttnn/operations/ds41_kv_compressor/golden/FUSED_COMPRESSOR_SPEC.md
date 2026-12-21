# Fused KV compressor kernel: design spec (DeepSeek-V4.1-Flash prefill, Blackhole Galaxy 8x4)

Status: decisions D1-D5 made (owner, 2026-12-18); contracts §6 for owner approval. Code base: `dnijemcevic/model_bringup` @ `554541d6bae`.
Scope: one DeepSeek-specific fused op (`ttnn.bringup.ds41.*`), not a general op. Paths are relative to
`models/demos/deepseek_v41_flash_d_p/` unless they start with `ttnn/`.

Claim labels: **Observed** (with a repository reference), **Inferred**, **Proposed**, **Assumed**, **Unknown**.

---

## 1. Problem

- The compressed-KV branch of the KV compressor runs as separate ops that write each intermediate to DRAM and read it
  back: pair pool (fp32) -> RMSNorm -> RoPE -> all-gather -> untilize -> server-order gather -> re-tilize -> 4-bit
  encode (Observed, §2).
- Decode and d-gen are adopting the 320-byte `bfloat4_b` row record as the served compressed-KV format (owner).
  Prefill should produce that record directly from the compressor instead of a bf16 row that is encoded later.
- Rule for every step (owner): **do the arithmetic the way DeepSeek's released code does it.** Where DeepSeek holds a
  value in bf16, the kernel rounds to bf16 at the same point; fp32 DEST is allowed to avoid accumulation error; FPU
  fidelity HiFi2 where a matmul-like FPU step exists.

Goals
- G1: one kernel from the compressor projection output to (a) the bf16 latent and (b) the 320 B 4-bit records of the
  compressed KV, with no fp32 / bf16 intermediate written to DRAM in between.
- G2: arithmetic matches DeepSeek's at every rounding point (table §4), with bf16 rounding selectable (§6, D1).
- G3: bit-identical repeat runs (determinism is the top priority).
- G4: faster than the ops it replaces at the shapes in §5 (measured, §8).

Non-goals
- The projection matmuls (`[wkv | wgate]`, `wk`), the TP / SP all-gathers, the server-order gather and the served
  cache write (`update_padded_kv_cache`) stay separate ops (they may be fused later; not here).
- The index-key branch (`wk` -> `k_norm` -> RoPE -> fp8 rows) is unchanged except that it reads the kernel's bf16
  latent (it already reads a bf16 latent today, §2).
- No general-purpose op: other head dims, ratios, ranks or dtypes are out of scope.

---

## 2. Current system (Observed)

Model facts (Observed: `reference/ds41_ref.py:30-50`, `tt/compressor.py:1-37`, `bringup/spec.yaml:123,131`):
- KV source layers 2, 8, 14 (ratio 2) and 20 (ratio 1). Hidden H = 5120, head dim D = 512, RoPE on the last 64 values
  (`rope_head_dim`), index dim 128, norm eps = config `norm_eps` (`cfg.eps`).
- Mesh 8x4: SP = 8 (axis 0), TP = 4 (axis 1).

Device path today, compressed-KV branch (per chip, model built with `full_rows=True`, `tt/model.py:552`):

| # | Step | Op | Output dtype / where | Ref |
|---|---|---|---|---|
| 1 | `x [S/(SP·TP), 5120] @ [wkv | wgate]^T` (replicated bf16 weights) | `mm.linear`, `ATTN_FIDELITY` = **HiFi2**, fp32 DEST | fp32 `[S/(SP·TP), 1024 | 512]`, DRAM | `tt/compressor.py:1217-1236, 1248-1249, 1297-1303`; `tt/settings.py:91-93` |
| 2 | all-gather over TP | `ccl.all_gather` | fp32 `[S/SP, 1024 | 512]`, DRAM | `compressor.py:1299-1303` |
| 3 | ratio 2: pair pool (2-way softmax per channel, weighted sum) | fork `ttnn.bringup.ds41.pair_pool` | **fp32** `[S/(2·SP), 512]`, DRAM | `compressor.py:1251-1257`; `ttnn/ttnn/bringup/ds41/pair_pool/` |
| 4 | `compressor.norm` (RMSNorm, reads **fp32**) | `TtDistributedRmsNorm(dtype=bf16)` | **bf16** latent, DRAM | `compressor.py:1240` |
| 5 | `cast(latent, bf16)` | no-op (already bf16) | — | `compressor.py:1327` |
| 6 | RoPE (last 64) | stock `rotary_embedding_indexed` on bf16 | bf16 `ckv`, DRAM | `compressor.py:1324-1338`; `tt/rope.py:66-80` |
| 7 | all-gather over SP + zero rows >= valid | `ccl.all_gather`, iota mask | bf16 `[S/r, 512]`, DRAM | `compressor.py:1352-1393` |
| 8 | untilize -> server-order row gather | `to_rm`, fork `embedding` | bf16 rows, DRAM | `compressor.py:801-813` |
| 9 | (`COMPRESS_KV_SERVED=bfp4_rows`) re-tilize -> 4-bit | `to_tile` + `ckv_bfp4` | uint8 `[.., 320]` records | `compressor.py:198-213, 675-679` |
| 10 | write into the served slab | fork `update_padded_kv_cache` | served cache | `compressor.py:766-792` |

Notes (Observed):
- The norm already writes bf16 (`dtype=ttnn.bfloat16`, P.20, `compressor.py:1238-1240`), so the latent is bf16 and the
  index-key `wk` matmul already reads a bf16 latent. The comments at `compressor.py:21` ("HiFi4"), `:1327` and
  `:1330` ("wk reads the fp32 latent") are stale.
- The 4-bit encoder `ckv_bfp4` rounds bf16 to the bfloat4_b grid with round-to-nearest-even (SFPU), then the packer
  writes the records; it already takes a bf16 TILE input (`ttnn/ttnn/bringup/ds41/ckv_bfp4_rows/README.md`,
  `ttnn/ttnn/bringup/ds41/common/kernels/ckv_round_bfp4.hpp:35-56`).

---

## 3. Reference math (Torch)

DeepSeek's arithmetic, as ported in `reference/ds41_ref.py:939-977` (`_compressor`), `:322-326` (`rms_norm`), `:462-470`
(`rope`), `:383-395` (`bfp_round`). `bf16(t)` = `t.to(torch.bfloat16).float()` (round to nearest even).

```python
# Inputs per chip (after the TP all-gather), rows = S/SP tokens of one SP row, natural order:
#   p   : fp32 [rows, 1024]  = [kv | gate] per token (ratio 2)      kv, gate: x @ wkv^T, x @ wgate^T in fp32
#         fp32 [rows, 512]   = kv per token (ratio 1)                DeepSeek: a bf16 GEMM -> rounded to bf16 (see S1)
#   w_n : [512] compressor.norm weight (bf16-exact values)
#   cos, sin : [rows / r, 32] (one angle per pair of the last 64 values), at each group's FIRST token position
#              (the kernel takes today's bf16 pair tables [rows / r, 64], each angle twice: tt/rope.py:pair_table)
#   valid : number of complete groups among this chip's rows (rows >= valid are written as zeros)

def compress_kv(p, w_n, cos, sin, eps, ratio, valid):
    if ratio == 2:
        kv, g = p[:, :512], p[:, 512:]                       # fp32
        kv = kv.view(-1, 2, 512); g = g.view(-1, 2, 512)     # pairs of adjacent tokens (2j, 2j + 1)
        w = torch.softmax(g, dim=1)                          # fp32, per channel over the 2 tokens
        pooled = (kv * w).sum(dim=1)                         # fp32 [rows/2, 512]
    else:
        pooled = p                                           # [rows, 512]
    x = bf16(pooled)                                         # S1: DeepSeek norm(kv.to(dtype)); ratio 1: the bf16 GEMM output
    y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)   # fp32 math on the bf16 values
    latent = bf16(w_n * y)                                   # S2: RMSNorm output in bf16          -> OUTPUT 1
    head, tail = latent[:, :448], latent[:, 448:]
    c = torch.view_as_complex(tail.unflatten(-1, (-1, 2)))   # adjacent pairs (2i, 2i+1)
    rot = torch.complex(cos, sin)                            # cos, sin: [rows/r, 32] per pair (DeepSeek: fp32
                                                             # table; device today: bf16 pair tables, see D2)
    tail = torch.view_as_real(c * rot).flatten(-2)           # fp32 math
    ckv = torch.cat([head, bf16(tail)], -1)                  # S3: RoPE output in bf16
    ckv[valid:] = 0
    return latent, bfp4_records(ckv)                         # S4: 4-bit, OUTPUT 2

def bfp4_records(ckv):                                       # [n, 512] bf16 -> [n, 320] uint8
    # per 16-value group: E = largest biased fp32 exponent of the group; q = round_half_even(v / 2^(E-127) * 4),
    # clamped to |q| <= 7; nibble = sign << 3 | |q| (sign 0 when q == 0). Record: 32 exponents | the same 32 |
    # 256 bytes of nibbles, value 2i in the low nibble of byte i. == ckv_bfp4 (bit-exact host rule).
```

Precision ladder per step (DeepSeek official at bf16; Observed `ds41_ref.py:99-117, 946-974`):

| Step | DeepSeek | Note |
|---|---|---|
| `kv`, `gate` (ratio 2) | fp32 GEMM of bf16 x, bf16 W | stays outside the kernel (non-goal) |
| `wkv` (ratio 1) | bf16 GEMM: fp32 accumulate, **output rounded to bf16** | the kernel applies this rounding (S1) |
| pool | fp32 | |
| S1: before the norm | **bf16** | today the device norm reads fp32 (the change) |
| norm math | fp32 on bf16 inputs | |
| S2: norm output | **bf16** | today: packer bf16 |
| RoPE math | fp32 | |
| S3: RoPE output | **bf16** | today: stock op, packer bf16 |
| S4: 4-bit | fp4 e2m1 / e4m3 per 16 | device: bfloat4_b RNE (format fixed by hardware; Observed `ds41_ref.py:968-974`) |

---

## 4. Proposed design

```
 DRAM fp32 p [rows, 1024|512]                 cos/sin bf16 [rows/r, 64]   w_n [512]
        │                                               │                    │
        ▼                                               ▼                    ▼
 ┌────────────────────────────────────────────────── fused kernel ──────────────────────────────────────────────┐
 │ p (fp32) ─────────────► pool (ratio 2, SFPU fp32) ─► S1 round bf16 ─► sum x² (fp32) ─► rsqrt ─► ·w ─► S2 bf16 │
 │                                                                         │                                    │
 │                                                                         ├──► pack OUTPUT 1: latent bf16 TILE │
 │                                                                         ▼                                    │
 │                                   RoPE on cols 448..511 (as today, D2) ─► S3 bf16 ─► zero rows >= valid       │
 │                                                                         ▼                                    │
 │                                   bfp4 RNE round (ckv_round_bfp4) ─► pack 320 B records (as ckv_bfp4)        │
 └───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
        │ OUTPUT 1: latent bf16 TILE [rows/r, 512] (DRAM)       │ OUTPUT 2: records uint8 ROW_MAJOR [rows/r, 320] (DRAM)
        ▼                                                       ▼
   wk matmul (index key branch, unchanged)              all-gather over SP (320 B rows instead of 1024 B)
                                                        -> server-order row gather -> served slab write (§7)
```

Proposed:
- **Pool:** per element, fp32 SFPU: `m = max(g0, g1)`, `e_i = exp(g_i - m)` (precise exp, not approximate),
  `pooled = kv0·e0/(e0+e1) + kv1·e1/(e0+e1)`, the same evaluation order as torch's softmax (max-subtract, exp, sum,
  divide). (Today's `pair_pool` computes the same, `ttnn/ttnn/bringup/ds41/pair_pool/`.)
- **Norm:** sum of squares over the row's 512 values in fp32 (an FPU reduce reads fp32 operands at ~TF32, K-30, so
  it does not meet this), `rsqrt` precise, then `* w_n`.
- **RoPE:** owner decision "stay as is" (D2): the kernel reproduces today's stock `rotary_embedding_indexed`
  arithmetic on the bf16 latent bit for bit (bf16 cos / sin pair tables, the trans-mat formulation at the stock op's
  default HiFi4 / fp32 DEST, `tt/rope.py:66-80`); decided (D2).
- **bf16 rounding at S1-S3:** a compile-time choice (D1): `rne` = SFPU `float32_to_bf16_rne` inline
  (`lsb = (bits >> 16) & 1; bits += 0x7fff + lsb; bits &= 0xffff0000`, constants in LREGs;
  `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_conversions.h:28-50`), or `packer` = ties
  away from zero (DS41-103). Decided: `rne` (D1); switching to `packer` is a rebuild, no code change.
- **4-bit:** the existing SFPU RNE onto the bfloat4_b grid (`ckv_round_bfp4.hpp`) then the two-stream packer record
  write of `ckv_bfp4` (exponents at +0 and +32, nibbles at +64): the same bytes as `ckv_bfp4` (contract §6).
- **Implementation:** work split, core grid, L1 use and data movement are the implementer's, within the contracts
  (§6) and the Galaxy's 110-core cap (`max_grid`, FIX.15).

---

## 5. Shapes it must support (per chip, 8x4 mesh)

S = tokens in the chunk (all requests of a packed chunk together); rows = S / SP; output rows = rows / r.

| Chunk S | Used by | p rows (ratio 2 / 1) | p width (r2 / r1) | output rows (r2 / r1) |
|---|---|---|---|---|
| **5120** | serving default (`serving.max_chunk`) | 640 | 1024 / 512 | 320 / 640 |
| **8192** | ladders, single 1x8k, packed 4x2k and 8x1k, test rungs | 1024 | 1024 / 512 | 512 / 1024 |
| 4096 | smoke / test rungs | 512 | 1024 / 512 | 256 / 512 |
| 2048 | `s*_c2048` golden rungs (single request) | 256 | 1024 / 512 | 128 / 256 |

Fixed: D = 512 (16 tiles), rope tail 64 (cols 448-511), ratio in {1, 2}, rows % 64 == 0 (Observed: `pair_pool`'s
precondition, `compressor.py:1254`; groups never straddle chips, `compressor.py:14-16`). Performance targets: 5120
and 8192. Packed chunks need nothing special: RoPE positions come per row in cos / sin (the caller slices them per
lane, `GluedStarts`, `compressor.py:1319-1321`), `valid` per call.

---

## 6. Contracts

**Inputs**
- `p`: fp32 TILE `[1, 1, rows, 1024]` (ratio 2, `[kv | gate]` per token) or `[1, 1, rows, 512]` (ratio 1), DRAM,
  this SP row's tokens in natural order, replicated over TP.
- `norm_w`: `[1, 1, 1, 512]` (bf16-exact values; storage dtype the implementer's choice), load time.
- `cos`, `sin`: bf16 TILE `[1, 1, rows / r, 64]` pair tables (`tt/rope.py:pair_table`, as today), RoPE positions =
  each group's first token.
- `trans`: today's RoPE trans-mat (if D2 = bit-identical in-kernel RoPE).
- runtime: `valid` (complete groups among this chip's output rows), `eps`, ratio (compile time), rounding mode
  (compile time: `rne` | `packer`).

**Outputs**
- OUTPUT 1 `latent`: bf16 TILE `[1, 1, rows / r, 512]`, DRAM: S2 values (rows >= valid: the computed values or
  zeros, implementer's choice; the index-key branch masks later as today).
- OUTPUT 2 `records`: uint8 ROW_MAJOR `[1, 1, rows / r, 320]`, DRAM interleaved, one record per page (or written in
  place into a caller's table at `row0`, as `ckv_bfp4`): the `bfp4_records` of S3 values, rows >= valid all zero.

**Guarantees**
- Deterministic: two runs with the same inputs give identical bytes in both outputs.
- Does not consume its inputs.
- OUTPUT 2 equals `ckv_bfp4` applied to the kernel's own S3 bf16 values, byte for byte.
- With rounding `rne`, S1-S3 equal torch's `.to(bfloat16)` of the same fp32 values; with `packer`, ties round away.

**Failure semantics**
- Refuse (host assert) shapes outside §5's form: width != 512 / 1024, rows % 64 != 0, ratio not in {1, 2}.
- Rows >= valid: OUTPUT 2 holds the record `ckv_bfp4` writes for an all-zero row (A5).

---

## 7. Downstream (outside the kernel; listed so the boundary is explicit)

- The SP all-gather moves OUTPUT 2 (320 B rows) instead of bf16 rows (1024 B); the iota mask step disappears (the
  kernel zeros rows >= valid).
- Integration (after the op exists, not an input to it): the server-order row gather (`embedding`, called on bf16
  rows today, `compressor.py:801-808`) moves 320 B uint8 rows; the served-slab write already writes records under
  `bfp4_rows` (`compressor.py:675-679`).
- `COMPRESS_KV_SERVED=bfp4_rows` becomes the only served format; the bf16 served path and the per-chunk packs go
  (separate change, see the native 4-bit plan).

---

## 8. Invariants and acceptance criteria

| # | Criterion | How |
|---|---|---|
| A1 | Determinism: bit-identical outputs on repeat runs | unit test, 2 runs, every shape in §5; model gate's determinism unit |
| A2 | OUTPUT 2 == `ckv_bfp4(S3 values)` byte for byte | unit test: the kernel's records vs `ckv_bfp4` on the kernel's own bf16 output |
| A3 | `rne`: S1, S2, S3 vs a torch reference on the **same fp32 input p**: pool within the exp / divide error, then each rounding RNE | unit test vs §3 in fp32 (pool) and exact bf16 rounding checks where the input to the rounding is known |
| A4 | RoPE (D2 = in-kernel): S3 == stock `rotary_embedding_indexed` on OUTPUT 1, byte for byte | unit test |
| A5 | Zero rows: rows >= valid give the record `ckv_bfp4` writes for a zero row | unit test, valid in {0, 1, rows/r - 1, rows/r} |
| A6 | Model accuracy: every golden gate passes (compressed-KV state, layer outputs, top-k ids) within calib x drift | the bringup gate (the 512k / packed long goldens included) |
| A7 | Faster than steps 3-9 today at S = 5120 and 8192 | profile both, same build, median of repeats (clean wall rule) |

Expected change vs today (Inferred): outputs are **not** byte-identical to today, because S1 moves the norm input from
fp32 to bf16 (toward DeepSeek) and `rne` changes ties at S2 / S3. The gate is A1 + A6, not a byte match.

---

## 9. Decisions

| # | Decision | Options | Proposal |
|---|---|---|---|
| D1 | bf16 rounding at S1-S3 | `rne` (DeepSeek's rule, ~5 SFPU ops per row per cast, ~160 cycles per tile, unmeasured) / `packer` (ties away, ~8e-6 of values per cast 1 ulp off, DS41-103) | **decided (owner 2026-12-18): `rne`**, kept as a compile-time switch |
| D2 | RoPE | (a) in the kernel, bit-identical to today's stock op / (b) stock op stays separate (then OUTPUT 1 -> stock RoPE -> a second small kernel for S4) | **decided (owner 2026-12-18): (a)**, RoPE in the fused kernel, arithmetic as today's stock op |
| D3 | Projection fidelity | HiFi2 (today, `ATTN_FIDELITY`) | owner: stay at HiFi2 (decided) |
| D4 | Norm input | bf16 (DeepSeek) / fp32 (today) | owner: bf16 (decided) |
| D5 | Ratio-1 projection rounding | kernel rounds the fp32 projection output to bf16 at S1 (== DeepSeek's bf16 GEMM output) / the matmul writes bf16 (packer rounding) | **decided (owner 2026-12-18): kernel S1** (the matmul stays separate and writes fp32) |

---

## 10. Blast radius

- `tt/compressor.py`: `TtCompressor.__call__` / `_rope_stock` / `write` call the new op; `pair_pool`, the norm call,
  the iota mask, `to_rm`, the re-tilize and `ckv_records` drop out of the compressed-KV branch.
- `ttnn/ttnn/bringup/ds41/`: the new op (its README, CHANGELOG, tests).
- Reference: `reference/ds41_ref.py` device-mode sites gain the S1 / rounding choices so the CPU reference mirrors the
  kernel (`ds41_ref.py:340-370` per-site switch).
- Decode: none (the record format is unchanged; ask decode whether they encode records themselves and compare bytes,
  in which case the S1-S3 rounding must match on both sides).
- Goldens: no regeneration (the native golden is fp32 and unquantized; limits come from the official golden).

---

## 11. Risks, assumptions, unknowns

- Unknown: the cost of `rne` (unmeasured); profile with both modes.
- Risk: exp / rsqrt / divide on the SFPU differ from torch by an ulp; A3 must state tolerances for the pool and the
  norm rather than byte equality (byte equality holds only for the rounding steps given their inputs).

---

## 12. Evidence

- Compressor today: `tt/compressor.py:1-37` (header), `:1214-1249` (init, weights, norm dtype), `:1251-1290` (pool),
  `:1291-1338` (forward, RoPE), `:1340-1440` (gather, mask, write), `:186-227` (records, decode), `:536-591`,
  `:670-680` (served records), `:766-842` (slab writes).
- Settings: `tt/settings.py:91-93` (`ATTN_FIDELITY` HiFi2), `:195-207` (`COMPRESS_KV_SERVED`), `:208` (`HISTORY_FORMAT`
  bfp4), `:566` (`CKV_FORMAT` bf16).
- Reference: `reference/ds41_ref.py:30-50, 84-117, 322-326, 383-395, 462-470, 748-763, 939-977`.
- Fidelity rule K-30 and packer ties DS41-103: `models/demos/common/bringup/knowledge/known_issues.md:51, 56`.
- 4-bit record and encoder: `ttnn/ttnn/bringup/ds41/ckv_bfp4_rows/README.md`,
  `ttnn/ttnn/bringup/ds41/common/kernels/ckv_round_bfp4.hpp:35-56`; format page
  https://claude.ai/artifact/Egi6v1myQkWQvFWvQRtJ3k.
- RNE primitive: `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_conversions.h:28-50`; used in
  `ttnn/ttnn/bringup/sdpa/device/kernels/compute/sparse_sdpa_compute.cpp:43-58`.

## Approval gate

D1-D5 decided (owner 2026-12-18). Remaining: owner approval of the contracts in §6.
