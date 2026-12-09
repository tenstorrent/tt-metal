# LLK 2.0 Compute API contract — Phase 1 freeze (ops ranked 1–23)

Run `llk2-regen-20261209T082027Z`, frozen 2026-12-09 by the independent test author. Base: tt-metal `main`
`2899d236`. This file is the API the implementation must provide and the tests in `llk2/tests/` check. It is
written from the normative inputs (requirements digest R-xxx, open questions OQ-xx, Phase 0 mapping
`api_mapping.json` usage contracts) with the reference PR #66965 (`pr-66965-sdpa-llk2@1727ad4d`) as illustration.
Where this contract and the reference differ, the difference is listed in §4 (deviation register) with its reason.

Conventions: "header" paths are relative to `tt_metal/tt-llk/llk2/`. Every name below is in namespace `llk`
(R-010) unless a sub-namespace is written. "Sentence" is the exact `static_assert` message text a refused call
prints; host must-not-compile tests match it as a substring, so it is part of the contract.

---------------------------------------------------------------------------------------------------------------

## 1. Global rules (every op)

| # | Rule | Source |
|---|---|---|
| G-1 | Namespace `llk`; sub-namespaces `llk::detail`, `llk::llk_lib`, `llk::platform`, `llk::wrapper`. No `llk2::` anywhere. Do not define `llk::Stream`, `llk::san`, `llk::perf` (existing names on main). | R-010, OQ-01 |
| G-2 | Directory stays `tt_metal/tt-llk/llk2/`; macros keep the `LLK2_` prefix: `LLK2_DEST_FP32`, `LLK2_MATH_FIDELITY`, `LLK2_DEST_SECTIONS`, `LLK2_CB_FORMAT`. | R-011, OQ-01 |
| G-3 | Include roots: `inc/common` and `inc/blackhole` only (arch files by bare path). Kernels and test sources include `compute_api/*.h`, `tensor/tensor.h`, `kernel_settings.h`, `resolver/*.h` (compile-time queries only) and nothing below (no `llk_lib/*`, no `hal/*`). | R-001, R-006, R-080 |
| G-4 | No init / uninit / reconfig / hw_configure function exists at any layer. Each llk-lib `configure` programs everything its unit needs on every call. Only per-launch exceptions: semaphore lazy setup, Dest-zero-at-start for the ring. | R-050 |
| G-5 | Generic APIs: one Compute API function per op (per family member); broadcast / transpose / accumulate / relu / l1_acc / untilize / region / thread are modifier fields. No `*_fast`, `*_bcast_*`, `*_fused`, `*_init_short` entry points. | R-051, OQ-03 |
| G-6 | One body, three threads: every TRISC compiles and runs the same calls; no `TRISC_*`/`LLK_TRISC_*` conditionals, `MATH(...)`, `tile_regs_*`, `cb_*` in kernels or LLK2 test bodies. | R-002, R-004 |
| G-7 | Every op takes its modifier struct as the FIRST template argument (defaults to `{}`), the Tensors as function arguments: inputs, then the tensor written, then run-time arguments. Returns the written tensor re-owned by the op's (thread, unit). | R-052, R-054 |
| G-8 | Every refused call fails the build at the Compute API line with the sentence of the first `Accepts` part that is false (parts checked in order storage, tiles, shapes, layout, formats, modifiers, dest_mode, runtime). | R-021 |
| G-9 | Tiles: every op accepts only 32×32 tiles (`tiles` part refuses anything else). Tensor describes tiny tiles. | R-031, OQ-11 |
| G-10 | Dest mode is per kernel (`LLK2_DEST_FP32`); one Dest ring per kernel (`LLK2_DEST_SECTIONS` = 2 default). Block size per call ≤ one section: 8 tiles (16-bit Dest) / 4 tiles (32-bit Dest) with 2 sections, double with 1. | R-028, R-056, OQ-10 |
| G-11 | Device dialect: `-std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit -fno-exceptions -fno-rtti`, SFPI 8.5.0 (correctness gate). No C++20 library headers. Host-only tests build with the device compiler `-fsyntax-only` (Thread::None) or host g++ `-std=c++20`. | R-070, R-071, OQ-06 |
| G-12 | No Resolver code in the ELF; Plans are class-type NTTPs; llk-lib sees only `plan.h`/`work_counts.h`/`vec_function.h`/`reduce_function.h` types. | R-003, R-023, R-024 |
| G-13 | Non-finite values: an op's NaN / ±inf output equals LLK 1.0's for the same case (run.yaml `sfpu` rule), not an IEEE golden. Recorded LLK 1.0 behaviour the tests pin (strict xfail vs golden, bitwise vs LLK1): Float16_b NaN through a 16-bit Dest is not preserved (→ -inf after `where`, non-NaN after `transpose_dest`); `exp_tile` maps NaN to +inf (16-bit Dest) or 0 (Float16_b in a 32-bit Dest); Float32/Int32/UInt32 in a 32-bit Dest are exact. Subnormal FPU results are flushed to zero; Float32 → Float16_b unpack truncates. "Exact (bitwise)" in §3 means bitwise for finite values and LLK1-identical for non-finite ones. | run.yaml, LLK1 measurements (phase1 tests) |

### 1.1 Test-source contract (what every LLK2 test source does)

```cpp
#include "llk1_ref.h"               // tests/helpers: includes the harness params.h (formats, is_fp32_dest_acc_en, ...)
#if LLK2_TEST_IMPL != 0             // 0 = LLK1 only, 1 = hybrid, 2 = LLK2 only
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY static_cast<std::uint32_t>(MATH_FIDELITY)   // or 0
#include "compute_api/<op>.h"
// static_assert the Resolver's register / pack formats equal the harness's UNPACK_A_OUT / PACK_IN (R-082)
#endif
```

### 1.2 Hybrid interop (what an LLK2 op must tolerate when its neighbours are LLK 1.0)

A hybrid test variant runs only the op under test on LLK 2.0. The boundary rules the implementation must honour:

* An LLK2 FPU/SFPU op handed `llk::Tensor<dst_spec<...>>(row)` (owner `Thread::None`, `NoRelease`) writes Dest
  rows `row ..` as absolute rows (R-047) — LLK1's half-sync section `n` starts at row `(n % 2) * 512` (16-bit Dest)
  or `(n % 2) * 256` (32-bit). It emits no acquire for an unowned tensor (T#owner table: None → nothing).
* A Dest operand of a Dest-reading op (dest reuse, Dest transpose, vec) in a hybrid is
  `llk::as_owned<Thread::Math, Exu::Fpu>(llk::Tensor<dst_spec<...>>(row))` (LLK1 math wrote it); the op must accept it
  and emit no Dest acquire for it (same thread as the writer: T#owner gives nothing to wait for).
* An LLK2 op assumes nothing about config left by LLK1 (G-4) and LLK1 code after it re-programs what it needs
  (LLK1 inits run before each LLK1 op in the hybrid sources).
* `llk::pack` handed an unowned Dest tensor reads it after LLK1's `tile_regs_wait` (`_llk_packer_wait_for_math_done_`);
  it does not release the section (LLK1's `tile_regs_release` does).
* Infra hybrids (`dataflow`, `read_value`): LLK2 tensors' `address` fields feed LLK1 calls (L1 byte address of
  datum 0, R-047).

---------------------------------------------------------------------------------------------------------------

## 2. Shared types (ops 1–3)

### OP-INFRA-SETTINGS (rank 1) — `inc/common/kernel_settings.h`, `inc/common/wrapper/wrapper.h`

```cpp
// set before any LLK 2.0 header; read once
#define LLK2_DEST_FP32      0|1      // default 0
#define LLK2_MATH_FIDELITY  0|2|3|4  // default 0 (LoFi); ckernel::MathFidelity value
#define LLK2_DEST_SECTIONS  2|1      // default 2
namespace llk {
struct KernelSettings { bool dest_fp32; std::uint32_t math_fidelity; };
inline constexpr KernelSettings kernel_settings;            // {LLK2_DEST_FP32 != 0, LLK2_MATH_FIDELITY}
inline constexpr std::uint32_t math_fidelity_lofi = 0;
constexpr DataFormat dest_format_for(const KernelSettings&); // Float32 if dest_fp32 else Float16_b
constexpr bool fits_dest_mode(DataFormat, bool dest_fp32);  // 32-bit: Float32, Int32, UInt32 (D-04); 16-bit: Float16_b, Float16, UInt16
inline constexpr DataFormat kernel_dest_format;
inline constexpr std::uint32_t kernel_dest_sections;        // LLK2_DEST_SECTIONS
namespace wrapper {
template <auto V> struct ct;   // empty; value in the type (std::is_empty_v<ct<3u>>)
template <class T> struct rt;  // holds a T
}
using wrapper::ct; using wrapper::rt;
}
```
Rejected values fail to compile naming the define:
* `"LLK2_MATH_FIDELITY is 0 (LoFi), 2, 3 or 4 (HiFi2, HiFi3, HiFi4)"`
* `"LLK2_DEST_SECTIONS is 1 or 2"`
* `"LLK2_DEST_FP32 is 0 or 1"` (new: the reference accepts any value as `!= 0`; D-05)

LLK1 usage reproduced: `compute_kernel_hw_startup` (absorbed: no call), `enable/disable/set/restore_fp32_dest_acc`
(one Dest mode per kernel; mid-kernel change not supported, OQ-10).

### OP-INFRA-TENSOR (rank 2) — `inc/common/tensor/tensor.h`

Frozen as the reference (T#types, T#shape, T#build, T#views, T#runtime, T#owner, T#release, T#helpers) with `llk::`:

```cpp
enum Dim : std::size_t { TileY, TileX, FaceY, FaceX, DatumY, DatumX };  inline constexpr std::size_t tensor_rank = 6;
inline constexpr Dim Rows = TileY, Cols = TileX;
enum class Storage : std::uint8_t { L1, Dest };
enum class Thread  : std::uint8_t { None, Unpack, Math, Pack };
enum class Exu     : std::uint8_t { None, Unpacker, Fpu, Sfpu, Packer };
template <std::size_t Rank> struct TensorShape { Dims sizes, strides; std::uint32_t offset; Dims runtime; };
template <std::size_t Rank> struct TensorSpec  { Shape shape; DataFormat format; Storage storage; Thread thread; Exu exu; };
using Shape = TensorShape<tensor_rank>; using Spec = TensorSpec<tensor_rank>;
template <std::uint32_t H, std::uint32_t W, DataFormat F, std::uint32_t TH = min(H,32), std::uint32_t TW = min(W,32)>
inline constexpr Spec l1_spec, dst_spec;                       // via make_spec + spec_object (one object per value)
template <std::uint32_t H, std::uint32_t W, DataFormat F>
inline constexpr Spec l1_row_major_spec;                       // NEW (D-01): rows of W datums, row-major strides
template <const auto& S, class R = NoRelease> struct Tensor;   // : R, RuntimeCount<has_runtime_size(S)>; uint32_t address
// sizeof(Tensor<S>) == 4 when S has no run-time size and R is NoRelease
l1_tensor<H,W,F>(addr), dst_tensor<H,W,F>(row);                 // NoRelease, owner None (tests, hybrid interop)
owned_by<S,T,E>, as_owned<T,E>(t), runtime_rows<S>, runtime_cols<S>, with_count<D>(t,n),
narrow<D,N[,Start]>(t[,start]), narrow_up_to<D,B>(t,start,n), select<D>(t,i), row, rows<N>, rows_up_to<B>,
cols<N>, cols_up_to<B>, tile, narrowed_spec<S,D,N>;
tile_bytes(F, datums), tile_bytes(spec), datum_bits(F), is_bfp(F), is_32bit_format(F), tile_count(shape),
is_contiguous, has_dense_tile_rows, tile_row_step, is_runtime_size, has_runtime_size, same_runtime_size,
dense_strides, dest_strides, is_row_major (NEW, D-01), dest_rows(spec);
struct NoRelease; release(t);
```
Normative numbers checked by host tests: `tile_bytes` Float32 4096, Float16_b 2048, Bfp8_b 1088, Bfp4_b 576,
Bfp2_b 320; 64×96 Float16_b dense strides `{3072, 1024, 512, 256, 16, 1}`; `make_spec` refuses an invalid tile
(`"a tile is 1, 2, 4, 8 or a multiple of 16 rows high and a multiple of 16 datums wide"`) and a non-multiple shape
(`"the tensor is not a whole number of tiles: pad it first"`); views of Dest refuse (`"views are of L1 tensors"`);
views of a run-time-sized tensor refuse (`"no view of a tensor with a run-time size"`). Derived specs are one type
(`std::is_same_v<decltype(as_owned<T,E>(as_owned<T,E>(t))), decltype(as_owned<T,E>(t))>`).

LLK1 usage reproduced: `get_tile_l1_byte_address`/`get_tile_address` (a Tensor's `address`, a `tile` view);
`reconfig_tile_shape*` (tile shape is in the spec: absorbed); `matmul_set_in1_column_stride` (a `cols<N>` view of a
wider in1, accepted by `has_dense_tile_rows`).

### OP-INFRA-RESOLVER (rank 3) — `inc/common/resolver/{plan,resolver,modifiers,work_counts}.h`, `inc/blackhole/resolver/formats.h`, `inc/common/compute_api/{counts,modifiers}.h`

```cpp
struct Accepts { bool storage, tiles, shapes, layout, formats, modifiers, dest_mode, runtime; constexpr bool all() const; };
template <class Mods> struct OpApi {
  Accepts  (*accepts)(const Spec&, const Spec&, const Mods&, const KernelSettings&);
  OpConfig (*options)(const Spec&, const Spec&, const Mods&, const KernelSettings&);
  Work     (*work)(const Spec&, const Spec&, const OpConfig&);
  Plan     (*plan)(const Spec&, const Spec&, const Mods&, const OpConfig&, const Work&); };
struct Resolved { OpConfig config; Work work; Plan plan; };
template <const auto& Api, const Spec& A, const Spec& B, auto Mods> inline constexpr Accepts  accepted_parts;
template <...> inline constexpr bool     accepted;   // accepted_parts<...>.all()
template <...> inline constexpr Resolved resolved;
enum class Where { None, SrcA, SrcB, Dest };  enum class Broadcast { None, Row, Col, Scalar };
enum class Toggle { Off, On, Runtime };       enum class Layout { Tilized, RowMajor };
enum class CountSource { Fixed, In0TileY, In0TileX, In1TileY, In1TileX };
struct OperandRep; struct OpConfig { OperandRep in0, in1; std::uint32_t math_fidelity; Spec result; };
struct Work { tile_rows, tile_cols, k_tiles, face_r_dim, num_faces; CountSource rows_from, cols_from, k_from; };
struct Plan { UnpackPlan in0, in1; UnpackWalk walk; MathPlan math; PackPlan pack; Work work; };  // no op field
// fields the host tests read (frozen; more fields may be added):
struct UnpackPlan { Where to; DataFormat reads, writes; std::uint32_t face_r_dim, num_faces, tile_bytes; Layout layout;
                    Broadcast broadcast; bool transpose_faces; std::uint32_t per_tile, per_run, per_step; };
struct UnpackWalk { std::uint32_t steps, runs, tiles_per_run; Where held; /* + WorkCount steps_of, runs_of, tiles_of */ };
struct MathPlan   { std::uint32_t math_fidelity; bool dest_fp32; DataFormat format; bool transpose_faces; BinaryFunction binary;
                    VecFunction vec; VecForm vec_form; VecRegion vec_region; std::uint32_t scale; ReduceKind reduce; bool accumulate; };
struct PackPlan   { DataFormat writes; std::uint32_t face_r_dim, num_faces, tile_bytes; bool relu; Toggle l1_acc; bool untilize;
                    DataFormat in_format; bool dest_fp32; bool sum_tiles; };
enum class BinaryFunction : std::uint32_t { None, Add, Sub, Mul };  inline constexpr std::uint32_t vec_fp32_one = 0x3f800000u;
constexpr DataFormat src_register_format(DataFormat l1, bool dest_fp32);           // R#formats
constexpr DataFormat pack_in_format(DataFormat dest, DataFormat out, bool dest_fp32);
inline constexpr OpApi<matmul_modifiers> matmul_op;  add_op, sub_op, mul_op (eltwise_binary_modifiers),
  reduce_op, copy_op, pack_op, vec_op (OpApi<vec_call>);
template <class T> constexpr Accepts read_value_accepts(const Spec&);
```
Every per-op Blackhole Resolver file has the form of `resolver/resolver.h` (R-013, R-020). Per-op Resolver headers (each defines its `<op>_op`): `inc/blackhole/resolver/{copy,eltwise_binary,matmul,pack,reduce,vec}.h`; `read_value_accepts` in `inc/common/resolver/read_value.h`. Every `compute_api/<op>.h` includes its Resolver header, so including the Compute API header is enough for the host tests. The two Spec slots `(A, B)` each `OpApi` is queried with (host tests use the same): `matmul_op`/`add_op`/`sub_op`/`mul_op` `(in0, in1)`; `reduce_op` `(in, scaler)`; `copy_op` `(src, acc)` (CHANGED from the reference's `(src, src)`: `.bcast` and Dest transpose need acc); `pack_op` `(src, dst)`; `vec_op` `(acc, acc)` for one operand, `(acc, other)` for two (D-09). Format rules match the
harness's format inference exactly for every (in, out, dest mode) the tests use: each device test source
`static_assert`s `resolved<...>.plan.in0.writes == UNPACK_A_OUT` (and `in1` / `UNPACK_B_OUT`) and
`resolved<pack_op,...>.plan.pack.in_format == PACK_IN` (exception, as reference: block-float input in a 16-bit Dest,
where pack starts from the Dest format). Unpack walk per R-025 (normative table), routing / fidelity / result specs
per R-026. `Toggle::Runtime` is accepted only where `On` is (R-030).

---------------------------------------------------------------------------------------------------------------

## 3. Ops

Each op lists: header and signature; semantics and the LLK 1.0 usage it must reproduce; `accepts` (part → what is
accepted → sentence when refused); formats / shapes; result and owner; tests.

### OP-SYNC (rank 4) — `inc/common/compute_api/sync.h`

```cpp
template <Thread T, const auto& S, class R> void complete(const Tensor<S, R>& t);  // T waits until S's owner unit is done (WAR)
template <Exu E, Thread From, Thread To>    void migrate();                         // hand the unit E's state from From to To
```
Implicit in every op: `llk_lib::acquire<T, E, S>()` per operand (T#owner table). Semaphores (R-057): S0
`pack_math_sync`, S1 `math_pack_sync`, S2 `unpack_to_dest_sync`, S4 `dest_ring_sync` (PACK_DONE), S5 `unpack_sync`,
S7 `math_done_sync`. Cross-thread pairs: only math→pack and pack→math. Sentences:
* `"complete names the thread that waits"` (`T == Thread::None`)
* `"this hand-off has no semaphore yet: only math -> pack and pack -> math"` (e.g. a packed tensor read by unpack)

LLK1 reproduced: `tile_regs_commit` / `tile_regs_wait` (math→pack RAW, emitted by pack's acquire of a Math-owned
Dest tensor), `tile_regs_borrow/return`, `dummy_pack`, `dummy_unpack`, `topk_xl_split_wait_start` (all: no call).
Tests: `test_llk2_sync.py` (copy → SFPU-free pack chain with math→pack hand-off over many blocks, pack-thread
round trip via `complete<Thread::Math>`), host must-not-compile cases SYNC-1/2.

### OP-DATAFLOW (rank 5) — `inc/common/compute_api/dataflow.h`, `kernels/kernel_args.h`

```cpp
template <const Spec& S, class Buffer> auto wait_front(Buffer&);                     // Tensor<S, BufferPop<Buffer,pages>>
template <const Spec& S, class Buffer> auto wait_front(Buffer&, bool when);          // BufferPopIf (absent when !when)
template <const Spec& S, class Buffer, class Count> auto wait_front(Buffer&, Count n); // S marks a run-time size
template <const Spec& S, class Buffer> auto peek_front(Buffer&, bool when = true);   // NoRelease
template <const Spec& S, std::uint32_t N, class Buffer> auto peek_front_rows(Buffer&, std::uint32_t r0, bool when = true);
template <const Spec& S, class Buffer> void pop_front(Buffer&);
template <const Spec& S, class Buffer> auto reserve_back(Buffer&[, bool when | Count n]); // BufferPush*
template <class Buffer, bool Has> using buffer_if;  struct AbsentBuffer;  absent_front<S>(), absent_back<S>();
template <std::uint32_t N, DataFormat F> inline constexpr Spec words_spec;
template <const Spec& S> inline constexpr std::uint16_t buffer_pages;              // tile_count(S.shape)
```
`Buffer` is a template parameter with `get_read_ptr()`, `get_write_ptr()` (16-byte words), `wait_front(n)`,
`pop_front(n)`, `reserve_back(n)`, `push_back(n)` (tt-metal `DataflowBuffer`). The Compute API names no tt-metal
symbol. Sentences: `"a buffer's pages are in L1"`, `"wait_front<S>(buffer): S marks a run-time size: pass the
count, wait_front<S>(buffer, count)"`, `"pop_front<S>: S holds a bound, not the pages a tensor of it has: release()
the tensor wait_front(buffer, count) returned"`, `"wait_front(buffer, count): the count is an integer (a bool is
`when`)"`. Run-time count outside `1..bound`: `LLK_ASSERT`. `#define LLK2_CB_FORMAT(name)
static_cast<DataFormat>(get_named_compile_time_arg_val(name "_format"))` (OP-KERNEL-ARGS).

LLK1 reproduced: `cb_wait_front` + `cb_pop_front` (Tensor + `release`), `cb_reserve_back` + `cb_push_back`.
Tests: `test_llk2_dfb.py` with `tests/helpers/api/dataflow/dataflow_buffer.h` (test-only stand-in).

### OP-DEST-RING (rank 6) — `inc/common/compute_api/dest.h`

```cpp
template <const Spec& S> struct DestRing { static constexpr const Spec& spec = S; static constexpr llk_lib::ring_params params; };
template <class Ring> auto reserve_back();          // Tensor<owned_by<S, Math, Fpu>, DestRingRelease<Ring>> at the section's first row; section zeroed
inline constexpr std::uint32_t dest_section_tiles;  // 8 / 4 with 2 sections (16/32-bit Dest), 16 / 8 with 1
```
n-th reserve takes section `n mod LLK2_DEST_SECTIONS` on every thread; at most `Sections` tensors held; release in
reserve order (`LLK_ASSERT "Dest ring: release in reserve order"`). Sentences: `"a Dest ring holds Dest tensors:
use a dst_spec"`, `"the Dest tensor's format must be one of the kernel's Dest mode (LLK2_DEST_FP32): Float32, Int32
or UInt32 with a 32-bit Dest, else Float16_b, Float16 or UInt16"` (D-04 adds UInt32), `"the tensor does not fit one
Dest section"` (compile-time fit via `dest_rows`, e.g. 384 rows fit a 512-row 16-bit section, not a 256-row
32-bit one). LLK1 reproduced: `acquire_dst`/`tile_regs_acquire` (reserve), `release_dst`/`tile_regs_release`
(release), `topk_xl_split_begin/end`. Tests: `test_llk2_dest.py` (blocks > sections, both Dest modes, 1 and 2
sections; Dest-zero-at-reserve: a block of all-zero input must pack zeros after a non-zero block).

### OP-KERNEL-ARGS (rank 7) — `kernels/kernel_args.h` (kernel layer, not Compute API)

`LLK2_CB_FORMAT(name)` as above; kernels keep tt-metal's `get_arg_val`, `get_common_arg_val`, named CT args, core
coordinates. Never reaches the Compute API (`grep get_named_compile_time_arg_val inc/` → none). Tests: host
`kernel_args_test.cpp` (format read from a stand-in named-arg table; same on all threads), static grep test.

### OP-READ-VALUE (rank 8) — `inc/common/compute_api/sync.h`, `inc/common/resolver/read_value.h`

```cpp
template <class T = std::uint32_t, const auto& S, class R> T read_value(const Tensor<S, R>& t, std::uint32_t index);
```
Unpack loads word `index` (of `sizeof(T)` bytes) of tensor `t`'s first tile and sends it through the thread
mailboxes; the n-th call returns the same value on unpack, math and pack. `accepts`: storage = an L1 tensor owned
by (Unpack, Unpacker) (from `wait_front`/`peek_front`); formats = `T` unsigned of 1, 2, 4 bytes. Sentences:
`"read_value reads an L1 tensor at a buffer's front (from wait_front or a peek). Not ported: a tensor this kernel
wrote"`, `"read_value<T>: T is an unsigned integer of 1, 2 or 4 bytes"`; `LLK_ASSERT "read_value: the word is
outside the tensor's first tile"`. LLK1 reproduced: `read_tile_value(cb, tile, element_offset)` (uint32 word,
unpack reads, mailboxes to math and pack). Tests: `test_llk2_read_value.py` (value drives a run-time count and a
branch on all threads; uint16 and uint32 words).

### OP-UNPACK (rank 9) — `inc/blackhole/llk_lib/unpack.h` (no Compute API function; reached through copy, add/sub/mul, reduce, matmul)

Normative walk (R-025): `for step<steps: for run<runs: base = first + step*per_step + run*per_run; if held: unpack
held once; repeat tiles_per_run: unpack streamed; address += per_tile`. Unpacker 0 takes the operand bound for
SrcA or Dest, unpacker 1 the SrcB one (R-029). Must reproduce the LLK 1.0 unpack behaviour of `llk_unpack_A`
(incl. unpack-to-Dest for 32-bit data in a 32-bit Dest), `llk_unpack_AB`, `llk_unpack_AB_matmul`, `llk_unpack_reduce`
for: Float16_b, Float16, Float32 (TF32 in Src when not to Dest), Bfp8_b, Bfp4_b, Int32/UInt32 (to Dest),
UInt16; views/windows (`cols<N>` of a wider grid through add/sub/mul and matmul — copy refuses windows; `rows<N>`, `tile` through copy), each broadcast's stride (None/Row/Col/Scalar),
matmul reuse in both directions. LLK1 `reconfig_data_format*`, `reconfig_full_operand*`, `*_skip_int8` are
absorbed (no call). Tests: `test_llk2_unpack.py` (windows through add, strides through copy and add, boundary formats,
each format pair the harness infers the same register format for).

### OP-PACK (rank 10) — `inc/common/compute_api/pack.h`

```cpp
struct pack_modifiers { bool relu = false; Toggle l1_acc = Toggle::Off; bool untilize = false; bool sum_tiles = false; };
template <pack_modifiers Mods = {}, const auto& D, class RD, const auto& O, class RO>
auto pack(const Tensor<D, RD>& src, const Tensor<O, RO>& dst);                   // Mods.l1_acc != Runtime
template <pack_modifiers Mods, const auto& D, class RD, const auto& O, class RO>
auto pack(const Tensor<D, RD>& src, const Tensor<O, RO>& dst, bool accumulate);  // Mods.l1_acc == Runtime
// returns as_owned<Thread::Pack, Exu::Packer>(dst)
```

| part | accepts | sentence |
|---|---|---|
| storage | src Dest, dst L1 | `pack reads Dest and writes L1` |
| tiles | 32×32 | `pack takes 32x32 tiles. Not ported: other tile sizes` |
| shapes | same shape; `sum_tiles`: dst one tile | `pack takes src and dst of the same shape; with sum_tiles dst is one tile` |
| layout | whole Dest tensor, dense L1 dst (row-major dst only with `.untilize`, OP-PACK-UNTILIZE) | `pack takes a whole Dest tensor and a dense L1 tensor. Not ported: a window of a wider tensor as dst` |
| formats | Dest format of the kernel's mode → an L1 format the packer converts it to | `pack takes a Dest format of the kernel's Dest mode (Float32, Int32 or UInt32 with a 32-bit Dest, else Float16_b, Float16 or UInt16) and an L1 format the packer can convert it to` |
| modifiers | `sum_tiles`: every Dest tile goes into the one dst tile, the first as `l1_acc` says (Off: overwrite), the rest added; `l1_acc` On/Runtime or `sum_tiles` only for Float32/Float16_b/Float16 dst; `.relu` float only | `pack adds into L1 (l1_acc On or Runtime, or sum_tiles) only in Float32, Float16_b or Float16` |
| runtime | tile rows or tile columns of one tile row | (reference sentence) |

Formats: Dest Float16_b → Float16_b, Bfp8_b, Bfp4_b, Float32, Float16; Dest Float32 → Float32, Float16_b, Bfp8_b,
Bfp4_b; Dest Int32 → Int32; Dest UInt32 → UInt32; Dest UInt16 → UInt16 (integer packs: D-03). LLK1 reproduced:
`pack_tile`/`pack_block` (+ `out_of_order_output` → a `tile` view of dst), `pack_reconfig_data_format`
(absorbed), `pack_reconfig_l1_acc` (→ `.l1_acc`), `pack_relu_config(ZERO_RELU)` (→ `.relu = true`; threshold ReLU
modes not ported), `pack_init` (absorbed). Tests: `test_llk2_pack.py`.

### OP-COPY (rank 11) — `inc/common/compute_api/copy.h`

```cpp
struct copy_modifiers { bool transpose = false; Broadcast bcast = Broadcast::None; };  // bcast: OP-COPY-BCAST
template <copy_modifiers Mods = {}, const auto& A, class RA, const auto& D, class RD>
auto copy(const Tensor<A, RA>& src, const Tensor<D, RD>& acc);   // returns result_of<Math, Fpu>(acc)
```

| part | accepts | sentence |
|---|---|---|
| storage | src L1 (row-major src: OP-UNPACK-TILIZE; Dest src with `.transpose`: OP-COPY-DEST-TRANSPOSE) | `copy reads src from L1` |
| tiles | 32×32 | `copy takes 32x32 tiles. Not ported: other tile sizes` |
| layout | contiguous src | `copy takes a contiguous tensor. Not ported: a window of a wider tensor` |
| formats | Float16_b, Float16, Float32, Bfp8_b, Bfp4_b; Int32, UInt32 (32-bit Dest), UInt16 (16-bit Dest) (D-03) | `copy takes a format the unpacker can write to Src or Dest: a float format, or Int32 / UInt32 with a 32-bit Dest, or UInt16 with a 16-bit Dest` |
| runtime | none | `copy takes no run-time size (not ported)` |

Result check: `"acc must have src's shape and the format copy writes to Dest (FP32 with a 32-bit Dest, else BF16 or
FP16; an integer format stays itself)"`. Routing: straight to Dest iff 32-bit format && 32-bit Dest; with
`.transpose` and 32-bit data in a 32-bit Dest the result must be EXACT (LLK1's unpack-to-Dest + `transpose_dest`;
no TF32 round trip through SrcA — D-06). LLK1 reproduced: `copy_init`/`copy_tile`/`copy_block` (A2D;
`UnpackToDestEn` for 32-bit), `transpose_init`/`transpose_tile`/`transpose_block` (`transpose_wh`),
`topk_xl_copy_tile*`. Exactness: copy is bitwise exact for every lossless in→out pair (test `exact` rule).
Edge samples: Int32 −2³¹ is excluded (Dest holds Int32 as sign-magnitude; LLK1 does not round-trip it either).
Tests: `test_llk2_copy.py`.

### OP-MATH-ELTWISE-BINARY (rank 12) — `inc/common/compute_api/eltwise_binary.h`

```cpp
struct eltwise_binary_modifiers { Broadcast bcast = Broadcast::None; bool accumulate = false; };
using add_modifiers = sub_modifiers = mul_modifiers = eltwise_binary_modifiers;
template <add_modifiers Mods = {}, const auto& A, class RA, const auto& B, class RB, const auto& D, class RD>
auto add(const Tensor<A, RA>& in0, const Tensor<B, RB>& in1, const Tensor<D, RD>& acc);  // also sub, mul; body detail::eltwise_binary
```
Semantics: `acc = in0 ∘ in1` (`acc += in0 * in1` for mul `.accumulate`); `.bcast` spreads in1: Row = in1 one tile
row of in0's width, datum row 0 of each tile down every row; Col = in1 one tile column of in0's height, datum
column 0 across; Scalar = in1 one tile, datum (0,0) everywhere. Routing in0→SrcA, in1→SrcB; fidelity LoFi for
add/sub, kernel fidelity for mul.

| part | sentence |
|---|---|
| storage | `add, sub and mul read in0 and in1 from L1` (a Dest operand: OP-MATH-ELTWISE-BINARY-DEST-REUSE) |
| tiles | `add, sub and mul take 32x32 tiles. Not ported: other tile sizes` |
| shapes | `in1 has in0's shape, or with Broadcast::Row one tile row of in0's width, with Broadcast::Col one tile column of in0's height, with Broadcast::Scalar one tile` |
| layout | `add, sub and mul take in0 and in1 contiguous, or as windows of a wider tile grid` |
| formats | `add, sub and mul take float formats the unpacker can write to Src, with the same exponent width. Not ported: integer formats` |
| modifiers | `.accumulate is mul's. Not ported: .accumulate for add and sub` |
| runtime | `add, sub and mul take a run-time size as in0's tile rows, or as the tile columns of one tile row; in1 marks the same size, and none where the broadcast leaves it one tile row or column there` |

Result check: `"acc must have in0's shape and the kernel's Dest format"`. Formats: Float16_b, Float32, Bfp8_b,
Float16 (same exponent width per call). LLK1 reproduced: `add/sub/mul_tiles` (+ `binary_tiles_init`, `*_init`
absorbed), `add/sub/mul_tiles_bcast_{rows,cols,scalar}`, `any_tiles_bcast`, `sub_tiles_bcast_cols_custom`
(SDPA: same data movement, Resolver holds in1), `mul_tiles` with `acc_to_dest`. Not ported (refused): integer
FPU eltwise (Qwen int adds go through SFPU, OP-SFPU-ADD). Tests: `test_llk2_eltwise_binary.py`.

### OP-MATH-REDUCE (rank 13) — `inc/common/compute_api/reduce.h`

```cpp
enum class ReduceKind : std::uint8_t { Max, Sum };  enum class ReduceDim : std::uint8_t { Row, Col, Scalar };  // inc/common/resolver/reduce_function.h
struct reduce_modifiers { ReduceKind kind = ReduceKind::Max; ReduceDim dim = ReduceDim::Row; bool accumulate = false; };
template <reduce_modifiers Mods = {}, ...> auto reduce(const Tensor<A,RA>& in, const Tensor<B,RB>& scaler, const Tensor<D,RD>& acc);
template <reduce_modifiers Mods = {}, ...> auto reduce(in, scaler, const Tensor<C,RC>& seed, acc); // copy seed, then fold
```
Semantics (LLK1 `reduce_tile<PoolType, REDUCE_ROW>`): acc[r, 0] of each output tile = max_c(in[r, c]) (Max; the
scaler multiplies too, LLK1 semantics) or Σ_c in[r, c] · scaler (Sum; AVG = Sum with a 1/N scaler). Output: one
tile per tile row of in ([32 R, 32]), column 0 meaningful; columns 1..31 of each output tile are 0 (normative: LLK1 leaves them zero in a fresh
section, and the tests check it). `.accumulate`/seeded form folds into the seed. Sentences: storage `reduce reads in and the scaler from
L1`; tiles; shapes `reduce's scaler is one tile`; layout; formats `reduce takes in and the scaler in an
8-bit-exponent float format (BF16, BFP8_b, ...). Not ported: 5-bit-exponent formats`; modifiers `reduce reduces
rows, to their max or their sum. Not ported: column and scalar reduce`; runtime `reduce takes a run-time size as
in's tile columns (the row length), and none on the scaler`. Result: `"acc must be one tile per tile row of in
([32 R, 32]) in the kernel's Dest format"`. Formats: Float16_b, Bfp8_b, Float32. LLK1 reproduced: `reduce_init`,
`reduce_tile`, `reduce_block`, `reduce_uninit` (absorbed), `reduce_block_max_row*` (block = in's columns, row
start = `row` view, run-time = `runtime_cols`). REDUCE_COL / REDUCE_SCALAR: refused here (OP-MATH-REDUCE-COL-SCALAR,
later rank). Tests: `test_llk2_reduce.py`.

### OP-MATH-MATMUL (rank 14) — `inc/common/compute_api/matmul.h`

```cpp
struct matmul_modifiers { bool transpose_in1 = false; bool accumulate = true; };
template <matmul_modifiers Mods = {}, ...> auto matmul(const Tensor<A,RA>& in0, const Tensor<B,RB>& in1, const Tensor<D,RD>& acc);
```
Semantics: `acc[M,N] += in0[M,K] · in1[K,N]` (in1 tiles each transposed with `.transpose_in1`, grid unchanged),
kernel fidelity. Sentences (reference, verbatim): storage `matmul reads in0 and in1 from L1`; tiles; shapes
`matmul takes in0 [M, K] and in1 [K, N]: in0's tile columns are in1's tile rows`; layout; formats `matmul takes
formats the unpacker can write to Src, both float or both integer`; modifiers `matmul adds into acc. Not ported:
.accumulate = false, a matmul that overwrites acc`; dest_mode `matmul of integers needs a 32-bit Dest
(LLK2_DEST_FP32)`; runtime (reference). Result: `"acc must have matmul's output shape [M, N] and the kernel's Dest
format"`. Formats: Float16_b, Float32, Bfp8_b, Bfp4_b (in1), Int8/UInt8 (32-bit Dest). LLK1 reproduced:
`matmul_tiles`, `matmul_block` (rt×ct×kt = tensor shapes; `transpose` → `.transpose_in1`), `matmul_block_no_mop`,
`matmul_block_math_dynamic_throttle` (throttle dropped), `mm_*init*` (absorbed). Tests: `test_llk2_matmul.py`.

### OP-PACK-UNTILIZE (rank 15) — `pack<pack_modifiers{.untilize = true}>(src, row_major_dst)` — RECORDED DEVIATION D-02

R-031 lists pack untilize as "not ported". Qwen needs it (7 kernels: untilize, paged cache, topk, rotary, bmm
row-major out). Usage-scoped contract:
* dst is `l1_row_major_spec<H, W, F>` (or a `rows<N>` view of one), H = 32·R, W = 32·C, src a Dest tensor
  `[H, W]`, C ≤ dest section width (≤ 8 tiles 16-bit / 4 tiles 32-bit per call); a wider row is several calls on
  `cols` blocks of the destination: block_ct_dim/full_ct_dim → dst view geometry (`narrow<Cols, C>(dst_wide, c0)`
  of a row-major tensor: rows keep the full width's stride). `narrow<Rows|Cols, N>` / `rows<N>` / `cols<N>` count
  tiles (32 rows / 32 datums) on a row-major tensor too.
* `.untilize` must equal `is_row_major(dst)`. Sentence (modifiers): `pack .untilize = true writes a row-major dst
  (l1_row_major_spec), a tiled dst takes .untilize = false`.
* formats: Dest Float16_b → Float16_b; Float32 → Float32 or Float16_b; Int32 → Int32; UInt32 → UInt32; UInt16 →
  UInt16. Block floats refused (no row-major BFP): `pack untilize writes Float16_b, Float32, Float16 or an integer
  format: a block-float row has no shared exponent`.
* `.l1_acc`, `.sum_tiles` with `.untilize` refused: `pack untilize does not add into L1 (not ported)`.
* Result bitwise equal to LLK1 `pack_untilize_block<block_ct_dim, full_ct_dim>` / `pack_untilize_dest` and to
  `untilize(golden tiles)`.
LLK1 reproduced: `pack_untilize_init*`, `pack_untilize_block`, `pack_untilize_dest`, `pack_untilize_uninit`,
`fast_untilize_*` (one generic untilize, R-051). Tests: `test_llk2_pack_untilize.py`.
Dest layout: an LLK2-only kernel gets `untilize(golden)` whatever Dest layout its producers write; if the packer
needs a Dest remap, the Resolver plans it for every op of the kernel (implementation's choice, no Compute API
change). Hybrid: the LLK1 producer sets LLK1's untilize Dest remap as LLK1 does; LLK2 `pack<.untilize>` must give
the same result from that Dest.

### OP-UNPACK-TILIZE (rank 16) — `copy<>(row_major_src, acc)` — RECORDED DEVIATION D-01

R-031 lists tilize (RowMajor) as unplanned. Qwen needs it (4 kernels). Usage-scoped contract:
* src is `l1_row_major_spec<32·R, 32·C, F>` (or a `rows<N>`/`narrow<Cols,..>` view of a wider row-major tensor:
  block of C tiles of a wider row, as LLK1 `tilize_block(icb, block, ocb)` with the row stride of the full width);
  `copy` plans `Layout::RowMajor` from the strides (no new modifier); acc is the tiled Dest tensor `[32R, 32C]`.
* formats: Float16_b, Float32 (32-bit Dest: unpack to Dest), Int32/UInt32 (32-bit Dest), UInt16. Block floats
  refused: `copy of a row-major src takes Float16_b, Float32, Float16 or an integer format: a block-float row has
  no shared exponent`.
* `.transpose` with a row-major src refused: `copy of a row-major src does not transpose (not ported)`.
* Result bitwise equal to LLK1 `tilize_block`/`fast_tilize_block`/`unpack_tilizeA_B_block` (A part) and to
  `tilize(golden)`.
* The Dest tensor it writes is in the ordinary tiled Dest layout (any LLK2 op or default-mode pack reads it), unlike
  LLK1's Tilize math/pack mode; a hybrid packs it with LLK1's default-mode pack.
LLK1 reproduced: `tilize_init*`, `tilize_block`, `tilize_uninit`, `fast_tilize_*`, `unpack_tilizeA_B_block` (the
tilize of in0; the B operand reduce is a later op). Tests: `test_llk2_unpack_tilize.py`.

### OP-COPY-BCAST (rank 17) — `copy<copy_modifiers{.bcast}>(src, acc)` (extension: new modifier field)

Semantics = LLK1 `unary_bcast<BroadcastType>(icb, in_tile, dst_tile)`: Row: src `[32, W]`, datum row 0 of each tile
down all 32 rows, the tile row repeated over acc's tile rows; Col: src `[H, 32]`, datum column 0 of each tile across
all 32 columns, repeated over acc's tile columns; Scalar: src one tile, datum (0,0) everywhere. acc `[H, W]`.
Sentences: shapes `copy with Broadcast::Row takes src one tile row of acc's width, with Broadcast::Col one tile
column of acc's height, with Broadcast::Scalar one tile`; modifiers `copy broadcasts or transposes, not both (not
ported)`. Formats: Float16_b, Bfp8_b, Float32 (32-bit Dest: from Dest/unpack-to-Dest as LLK1), Int32/UInt32 (32-bit
Dest). LLK1 knobs `exact_col_bcast` / `keep_zero_sign`: not modifiers; the default LLK1 behaviour is reproduced
(D-07). LLK1 reproduced: `unary_bcast_init`, `unary_bcast`, `unary_bcast_uninit`. Tests: `test_llk2_copy_bcast.py`.

### OP-MATH-ELTWISE-BINARY-DEST-REUSE (rank 18) — `add/sub/mul(dest_t, l1_t, acc)` / `(l1_t, dest_t, acc)` (extension of `storage`)

Semantics = LLK1 `binary_dest_reuse_tiles<ELW*, DEST_TO_SRCA|DEST_TO_SRCB>(in_cb, in_tile, dst_tile)`: one operand
is a Dest tensor already written by this kernel (owned by Math·Fpu or Math·Sfpu); slot order keeps meaning: Dest in
in0 = DEST_TO_SRCA (`acc = dest ∘ l1`), Dest in in1 = DEST_TO_SRCB (`acc = l1 ∘ dest`). acc must be the Dest operand
itself (same spec except owner, same address: `LLK_ASSERT "the Dest operand is written in place: acc is it"`).
No broadcast with a Dest operand. Sentences: storage `add, sub and mul read in0 and in1 from L1, or one of them from
Dest (written in place: acc is that operand)`; modifiers `a Dest operand takes no broadcast and no .accumulate`.
Formats: Dest operand in the kernel's Dest format; L1 operand Float16_b / Bfp8_b / Float32. LLK1 reproduced:
`add/sub/mul_reuse_dest_init` (absorbed), `binary_dest_reuse_tiles`. Tests:
`test_llk2_eltwise_binary_dest_reuse.py`.

### OP-COPY-DEST-TRANSPOSE (rank 19) — `copy<copy_modifiers{.transpose = true}>(dest_t, dest_t)` (extension of `storage`)

Semantics = LLK1 `transpose_dest<is_32bit, transpose_of_faces=true>(idst)`: each 32×32 tile of a Dest tensor
transposed in place (src and acc the same tensor; `LLK_ASSERT` on address). Formats: Float16_b, UInt16 (16-bit
Dest), Float32, Int32, UInt32 (32-bit Dest, exact: `is_32bit`). Sentences: storage `copy reads src from L1, or
transposes a Dest tensor in place (.transpose, acc is src)`. Exact (bitwise). LLK1 reproduced:
`transpose_dest_init` (absorbed), `transpose_dest`. Tests: `test_llk2_copy_dest_transpose.py`.

### OP-VEC-CORE (rank 20) — `inc/common/compute_api/vec.h`, `inc/common/resolver/vec_function.h`

```cpp
enum class VecForm   : std::uint32_t { Exact };                                     // D-08: Exact only (OQ-03)
enum class VecRegion : std::uint32_t { All, TopFaces, LeftFaces, LeftFacesEvenColumns }; // TopFaces NEW (VectorMode::R)
struct vec_modifiers { VecForm form = VecForm::Exact; VecRegion region = VecRegion::All;
                       Thread thread = Thread::Math; std::uint32_t input_scale = vec_fp32_one; };
struct vec_call { VecFunction function; vec_modifiers mods; };
enum class VecFunction : std::uint32_t { None, Exp, Add, Sub, Mul, Where, /* + one member per later SFPU op */ };
// frozen member names used by Phase 1 tests: None, Exp, Add, Mul, Where (vec_<fn> = vec_<lowercase(member)>)
template <vec_call Call, const auto& D, class RD, class... Scalars> auto detail::vec(const Tensor<D, RD>& acc, Scalars...); // family body
template <vec_modifiers Mods = {}, const auto& D, class RD> auto vec_<fn>(const Tensor<D, RD>& acc[, std::uint32_t scalars...]);
// returns as_owned<Mods.thread, Exu::Sfpu>(acc)
```
In place on a Dest tensor (one tile or a block), driven from the math or pack thread; region = LLK1 VectorMode (RC
→ All, R → TopFaces (faces 0,1), C → LeftFaces (faces 0,2)); LeftFacesEvenColumns is exp's (SDPA). Scalars are FP32
or integer bit patterns as `std::uint32_t` run-time arguments. Sentences: storage `the SFPU functions (the vec_
calls) take a Dest tensor and write it`; tiles; formats `the SFPU functions (the vec_ calls) take a Dest tensor in
Float16_b, or in Float32 with a 32-bit Dest` (+ integers: OP-VEC-FORMATS); modifiers `the SFPU functions (the vec_
calls) are driven from the math or the pack thread, in the Exact form, on a region the function runs on (All,
TopFaces, LeftFaces; LeftFacesEvenColumns: exp), with .input_scale for exp only`; runtime `the SFPU functions (the
vec_ calls) take a run-time size as tile rows, or as the tile columns of one tile row`. No `form = Fast`,
`Polynomial`, no `clamp_input` (D-08). SFPU bodies are plain `sfpi::` C++ (no SFPLOADMACRO in Phase 1, OQ-05), so
they run on ttsim unchanged. LLK1 reproduced: the `<fn>_tile_init` + `<fn>_tile(idst, VectorMode)` pattern inside
tile_regs_acquire..commit; `*_pack` variants → `.thread = Thread::Pack`. Core tests run through `vec_exp`
(reference-implemented function, OP-SFPU-EXP) — `test_llk2_vec_core.py` (regions, threads, block sizes, both Dest
modes).

### OP-VEC-FORMATS (rank 21) — extension of `vec_op` accepts.formats

Dest tensors in Int32, UInt32 (32-bit Dest) and UInt16 (16-bit Dest) accepted for the functions that have an
integer body (per function table in `resolver/vec.h`); SFPLOAD/SFPSTORE instruction modifier per format.
Sentence (formats): `the SFPU functions (the vec_ calls) take a Dest tensor in Float16_b, or in Float32 with a
32-bit Dest, or in an integer format the function has a body for (Int32, UInt32 with a 32-bit Dest; UInt16)`.
Tests via `vec_add` on Int32/UInt32/UInt16 (LLK1 `add_int_tile<DataFormat>`): `test_llk2_vec_formats.py`.

### OP-VEC-BINARY-CORE (rank 22) — `vec_<fn>(acc, other)` — RECORDED DEVIATION D-09 (two Dest operands)

```cpp
template <vec_modifiers Mods = {}, const auto& D, class RD, const auto& E, class RE>
auto vec_add(const Tensor<D, RD>& acc, const Tensor<E, RE>& other);   // acc = acc + other (sub, mul, max, ... same form)
```
Both operands are Dest tensors of the same shape and format (the Resolver's in0 = acc, in1 = other: R-022's two
slots used for two Dest tensors, the only change); `other` is acquired like acc; result in place in acc
(LLK1 `odst == idst0`; out-of-place `odst` is a `copy`-free alias the kernel writes as acc). Sentence (shapes):
`a two-operand vec_ call takes other of acc's shape and format, in Dest`. LLK1 reproduced: `add_binary_tile(idst0,
idst1, odst)` family, `sfpu_bcast_scalar_load` (adapter). Tests via `vec_add`, `vec_mul` (OP-SFPU-ADD / -MUL):
`test_llk2_vec_binary_core.py`.

### OP-VEC-TERNARY-CORE (rank 23) — `vec_<fn>(acc, a, b)` — RECORDED DEVIATION D-10 (three Dest operands)

```cpp
template <vec_modifiers Mods = {}, ...> auto vec_where(const Tensor<D,RD>& acc /*condition, overwritten*/,
                                                      const Tensor<E,RE>& on_true, const Tensor<G,RG>& on_false);
```
acc = cond ? on_true : on_false (LLK1 `where_tile<fmt>(idst0, idst1, idst2, odst=idst0)`). The Resolver keeps two
slots (acc, on_true); the third operand is checked by the Compute API with `static_assert(same_except_owner(...))`:
sentence `a three-operand vec_ call takes its other operands of acc's shape and format, in Dest`, and acquired like
the others. Tests via `vec_where` (Float16_b, Float32, Int32): `test_llk2_vec_ternary_core.py`.

---------------------------------------------------------------------------------------------------------------

## 4. Deviation register (from the reference PR / the spec's "not ported" list)

| id | Deviation | Why | Op |
|---|---|---|---|
| D-01 | `l1_row_major_spec<H,W,F>` and `is_row_major(shape)` added to tensor.h; `copy` from a row-major src plans `Layout::RowMajor` (tilize). Spec R-031: "tilize (RowMajor) unplanned". | Qwen to_layout / rotary / paged cache / sdpa_decode use tilize (4 kernels, 8 call sites). Row-major is expressed with strides (no new spec field), so every other rule holds. Usage-scoped (formats, shapes above). | OP-UNPACK-TILIZE |
| D-02 | `pack<.untilize = true>` accepted for a row-major dst. Spec R-031: "pack untilize not ported". | Qwen untilize / paged cache / topk / bmm row-major outputs (7 kernels). Usage-scoped. | OP-PACK-UNTILIZE |
| D-03 | copy / pack accept Int32, UInt32 (32-bit Dest) and UInt16 (16-bit Dest). Reference refuses integer copy. | Qwen typecast, topk, eq_int copy integer tiles. | OP-COPY, OP-PACK |
| D-04 | `fits_dest_mode` adds UInt32 for a 32-bit Dest. | UInt32 index tiles (topk) live in Dest as such in LLK1. | OP-INFRA-SETTINGS, OP-DEST-RING |
| D-05 | `LLK2_DEST_FP32` other than 0/1 fails to compile (reference: any non-zero is 1). | R-028: "any other value fails to compile naming the define". | OP-INFRA-SETTINGS |
| D-06 | copy `.transpose` of 32-bit data in a 32-bit Dest must be exact (reference routes it through SrcA, TF32). | Reproduce LLK1 `transpose_wh_tile` (unpack-to-Dest + transpose_dest). | OP-COPY |
| D-07 | `copy_modifiers.bcast` added; LLK1 `exact_col_bcast`, `keep_zero_sign` knobs not exposed. | Generic API (R-051); defaults reproduce LLK1's default. | OP-COPY-BCAST |
| D-08 | `VecForm` has only `Exact`; `clamp_input` removed; no `vec/fast_exp.h`. Region gains `TopFaces`. | OQ-03/OQ-05 (no fast variants, no SFPLOADMACRO in Phase 1); LLK1 VectorMode::R is used by Qwen. | OP-VEC-CORE |
| D-09 | Two-Dest-operand vec calls (`vec_add(acc, other)`). | R-022 describes one-tensor vec; LLK1 binary SFPU (idst0, idst1) is Qwen-critical (add/sub/mul/max/compare/topk). Uses the existing two slots. | OP-VEC-BINARY-CORE |
| D-10 | Three-Dest-operand vec calls; third operand checked outside the Resolver. | R-022 has two slots; `where` (fill_pad) needs three. Smallest change: Compute API check. | OP-VEC-TERNARY-CORE |
| D-11 | Dest operand for add/sub/mul (dest reuse) and Dest src for copy `.transpose`. | Qwen minimal_matmul (reuse dest) and topk_large_indices (transpose_dest). | OP-..-DEST-REUSE, OP-COPY-DEST-TRANSPOSE |
| D-12 | Host accept/must-not-compile drivers live in `llk2/tests/python_tests/test_llk2_host.py`, not in `tt-llk/tests/hardware_free/kernels/` (reference). | Test author owns only `llk2/tests/**`; the harness tree stays unmodified (R-080). | tests |

## 5. Not in this freeze

SFPU function bodies (ranks 24+) except as the vehicles named above; REDUCE_COL/SCALAR; integer FPU eltwise; tiny
tiles; mid-kernel Dest-mode change; kernels (`kernels/*.cpp`) and the TTNN switch.

---------------------------------------------------------------------------------------------------------------
## 6. SFPU functions, ops ranked 24–52 (appended freeze; supersedes §5 "SFPU function bodies (ranks 24+)" for these ops)
Ops: OP-SFPU-MUL, RSQRT, EXP, SIGMOID, RECIP, ADD, SILU, FILL, SUB, MAX, COMPARE, TOPK-LOCAL-SORT, TOPK-MERGE,
TOPK-REBUILD, SOFTPLUS, ROUND, SQUARE, NEGATIVE, ABS, MIN, WHERE, REDUCE, TYPECAST, RAND, TOPK-ADD-LSB-INDICES,
TOPK-SEPARATE-INDICES, TOPK-CANONICALIZE-NEGZERO-VALUES, TOPK-MARK-NEGINF-INDICES, TRIANGLE-SOLVE. Sections 1–5 are
unchanged; every rule of OP-VEC-CORE / OP-VEC-FORMATS / D-08..D-10 holds unless a deviation below says otherwise.
Paths in 6.3: H = tt_metal/hw/inc/api/compute, K = tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu, Q =
ttnn/cpp/ttnn/operations.
### 6.0 Shared rules for ops 24–52 (extension of OP-VEC-CORE / OP-VEC-FORMATS / D-09 / D-10)

```cpp
enum class CompareOp : std::uint8_t { None, Eq, Ne, Lt, Gt, Le, Ge };                 // NEW
enum class RoundMode : std::uint8_t { None, Floor, Ceil, Trunc, Nearest };            // NEW
struct vec_modifiers { VecForm form = VecForm::Exact; VecRegion region = VecRegion::All;
                       Thread thread = Thread::Math; std::uint32_t input_scale = vec_fp32_one;
                       CompareOp compare = CompareOp::None;                          // NEW: vec_compare only
                       RoundMode round = RoundMode::None;                            // NEW: vec_round only
                       TopkOrder topk_order = TopkOrder::None; bool topk_stable = false;
                       std::uint32_t topk_k = 0;                                     // NEW: topk (6.2)
                       DataFormat to = DataFormat::Invalid; ReduceKind reduce_kind = ReduceKind::None;
                       ReduceDim reduce_dim = ReduceDim::None; bool l_negated = false; };   // NEW: 6.3
enum class VecFunction : std::uint32_t { None, Exp, Add, Sub, Mul, Where,             // frozen (OP-VEC-CORE)
    Rsqrt, Sigmoid, Recip, Silu, Fill, Max, Min, Compare, Softplus, Round, Square, Negative, Abs,   // 6.1
    TopkLocalSort, TopkMerge, TopkRebuild, TopkCanonicalizeNegzeroValues,
    TopkAddLsbIndices, TopkSeparateIndices, TopkMarkNeginfIndices,                                  // 6.2
    Typecast, Rand, Reduce, TriangleSolve };                                                        // 6.3
template <auto V> struct ct;   // compile-time scalar: llk::ct<0x3F800000u>{}
```
- Field order is the declaration order above (designated initializers). Each added field has an "unused" default.
  `accepts.modifiers` refuses a non-default field on a function that does not own it. It also refuses
  `.input_scale` on anything but exp and `LeftFacesEvenColumns` on anything but exp, both as today.
- The refusal uses the OP-VEC-CORE modifiers sentence. Its tail becomes `..., with .input_scale for exp only,
  .compare for vec_compare, .round for vec_round, .topk_order / .topk_stable for the bitonic topk calls, .topk_k for
  the TopK-XL calls, .to for vec_typecast, .reduce_kind / .reduce_dim for vec_reduce, .l_negated for
  vec_triangle_solve`. The tests match only its frozen head, `the SFPU functions (the vec_ calls)
  are driven from the math or the pack thread`.
- One function per op. Form is Exact only (D-08); there are no `_fast`, `_approx`, `_int32` or `_pack` variants. The
  format comes from acc's spec (D-14), and the thread from `.thread`.
- **Scalars** (D-13): each scalar is a `std::uint32_t` run-time bit pattern (FP32 bits for a float Dest tensor; the
  integer for Int32 / UInt32 / UInt16) or a compile-time `llk::ct<V>`.
  - Anything else (a `float`, a missing or extra scalar) is refused (runtime part) with the new sentence `the SFPU
    functions (the vec_ calls) take the scalars of their signature, as std::uint32_t bit patterns or llk::ct<V>`.
- **Scalar and Dest forms** (D-13): `vec_mul / vec_add / vec_sub / vec_max / vec_min (acc, x)` dispatch on x. A
  `Tensor` x is the D-09 two-Dest-operand form, refused when x is not acc's shape and format in Dest (sentence `a
  two-operand vec_ call takes other of acc's shape and format, in Dest`). A scalar x is LLK1's `*_unary_tile(idst,
  bits)`.
- Every function returns `as_owned<Mods.thread, Exu::Sfpu>(acc)` and works in place. Formats are checked
  per function from the `resolver/vec.h` table below, with the OP-VEC-FORMATS sentence (`the SFPU functions (the
  vec_ calls) take a Dest tensor in Float16_b, or in Float32 with a 32-bit Dest, or in an integer format the
  function has a body for (Int32, UInt32 with a 32-bit Dest; UInt16)`).
- **Numerics:** ULP is measured against a torch fp32 golden of the function's definition on the input as the
  format holds it (subnormals flushed), rounded to the output format.
  - The declared bound is per op × format (column "ULP"; 0 = the exact rule). The global PCC floor applies too.
  - G-13: for non-finite inputs and -0.0, LLK2 must equal LLK1. Where LLK1 differs from IEEE, the test is a
    strict xfail that names the LLK1 finding (table "LLK1 findings", below).
- LLK1 reproduced: `<fn>_tile_init()` + `<fn>_tile(idst[, scalars])` inside `tile_regs_acquire..commit`, with
  APPROX = false and DST_ACCUM_MODE taken from the Dest mode. The helper is
  `llk2/tests/helpers/llk1_ref_sfpu_ops.h` (the `SFPU_UNARY_CALL` / `SFPU_BINARY_CALL` entry points of
  tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu).
- Tests: one `test_llk2_sfpu_<op>.py` per op, generated from a UnarySpec / BinarySpec by `llk2_sfpu_common.py`.
  - Sources: `llk2_sfpu_unary_test.cpp`, `llk2_sfpu_binary_test.cpp`, and `llk2_sfpu_where_test.cpp` (the
    fill_pad chain).
  - Variants: llk1 / hybrid / llk2, with the variant in the test id.
  - Test kinds: positive (shapes `tiles x blocks`), region (All / TopFaces / LeftFaces), pack thread, ct scalar,
    nonfinite.
  - Negative controls: `negctl_not_applied` (golden = input), `negctl_one_datum` (one datum of the golden moved by
    the bound + 1), and `negctl_swapped` (binary: operands swapped).
  - Host must-not-compile: `test_llk2_host_sfpu.py` / `host/must_not_compile_sfpu.cpp`, 20 cases + a positive
    control in both Dest modes.

### 6.1 Element-wise functions (ranks 24–34, 38–44)

| op (rank) | LLK 2.0 signature (`Mods` = `vec_modifiers`, default `{}`) | formats (Dest) | ULP bf16 / bf16-in-32 / fp32 / int | LLK 1.0 reproduced (Qwen call sites) |
|---|---|---|---|---|
| OP-SFPU-MUL (24) | `vec_mul<Mods>(acc, other)`; `vec_mul<Mods>(acc, s)` | Float16_b, Float32. **Integer not in this freeze** (D-16) | Dest form: 0 / 1 / 0; scalar: 1 / 1 / 0 | `mul_binary_tile(i0, i1, i0)` (chunk_gdn_prep, sdpa_flash_decode, eltwise_binary_sfpu_no_bcast); `mul_unary_tile(idst, bits(1/W))` (layernorm*, reduce.cpp post-mul, eltwise_binary_sfpu_scalar) |
| OP-SFPU-RSQRT (25) | `vec_rsqrt<Mods>(acc)` | Float16_b, Float32 | 1 / 1 / 2 | `rsqrt_tile_init(); rsqrt_tile(idst)`. layernorm_sharded uses `VectorMode::C` → `.region = LeftFaces`. Also layernorm*, sigmoid_gated_rms_norm, chunk_gdn_prep (ckl `Rsqrt<Approx::Exact>`) |
| OP-SFPU-EXP (26) | `vec_exp<Mods>(acc)`; `.input_scale` = FP32 bits of the scale | Float16_b, Float32 | 1 / 1 / 2 | `exp_tile_init<false>(); exp_tile<false>(idst)`. Qwen sampling `exp_tile<true>` and sdpa `exp_tile<true,false,InputClamping::None>` with the scale passed in the init (LLK1 takes the scale as bf16, `p0 >> 16`) → Exact (D-08, D-17). `exp_packthread_tile` → `.thread = Pack` |
| OP-SFPU-SIGMOID (27) | `vec_sigmoid<Mods>(acc)` | Float16_b, Float32 | 1 / 1 / 4 | `sigmoid_tile<VectorMode::RC, false>` (eltwise_sfpu_metal2, sigmoid_gated_rms_norm); `sigmoid_tile_pack` → `.thread = Pack` |
| OP-SFPU-RECIP (28) | `vec_recip<Mods>(acc)` | Float16_b, Float32 | 1 / 1 / 2 | `recip_tile_init(); recip_tile(idst)` with defaults (sampling, sdpa, sdpa_flash_decode) |
| OP-SFPU-ADD (29) | `vec_add<Mods>(acc, other)`; `vec_add<Mods>(acc, s)` | Float16_b, Float32, Int32, UInt32, UInt16 (Dest form); Float16_b, Float32 (scalar) | 1 / 1 / 0 / 0 | `add_binary_tile` (chunk_gdn_prep, sdpa_flash_decode); `add_int_tile<fmt>` (eltwise_binary_sfpu_no_bcast); `add_unary_tile(idst, bits)` (chunk_gdn) |
| OP-SFPU-SILU (30) | `vec_silu<Mods>(acc)` | Float16_b, Float32 | 1 / 1 / 4 | `silu_tile_init(); silu_tile(idst)`; qkv_causal_conv1d_silu `silu_tile_pack<false>` → `.thread = Pack` |
| OP-SFPU-FILL (31) | `vec_fill<Mods>(acc, value)`; value = acc format's bit pattern (D-15) | Float16_b, Float32, Int32, UInt32, UInt16 | 0 (exact) | `fill_tile_bitcast(idst, fp32 bits)` (float), `fill_tile_int<fmt>(idst, v)` (int) (fill_pad_compute, eltwise_sfpu_metal2) |
| OP-SFPU-SUB (32) | `vec_sub<Mods>(acc, other)`; `vec_sub<Mods>(acc, s)` | Float16_b, Float32, Int32 (Dest form); Float16_b, Float32 (scalar) | 1 / 1 / 0 / 0 | `sub_binary_tile` (chunk_gdn_prep, sdpa_flash_decode); `sub_int_tile`; `sub_unary_tile` |
| OP-SFPU-MAX (33) | `vec_max<Mods>(acc, other)`; `vec_max<Mods>(acc, s)` | Float16_b, Float32, Int32, UInt32 (Dest form); Float16_b, Float32, Int32 (scalar) | 0 (exact) | `binary_max_tile` (sdpa via ckl reduce helpers), `binary_max_int32_tile`; `unary_max_tile(j, CLAMP_BITS)` (topk_route_prep_untilize_clamp) |
| OP-SFPU-COMPARE (34) | `vec_compare<Mods>(acc, other)`, with `.compare` required. acc := 1 where true, else 0 (in acc's format) | Float16_b, Float32, Int32, UInt16 | 0 (exact) | `eq_int_tile<Int32>` (eltwise_binary_sfpu); `eq_binary_tile`, `lt_binary_tile` (eltwise_binary_sfpu_col_bcast); `{eq,ne,lt,gt,le,ge}_{binary,int}_tile` |
| OP-SFPU-SOFTPLUS (38) | `vec_softplus<Mods>(acc, beta, beta_reciprocal, threshold)` (FP32 bits) | Float16_b, Float32 | 2 / 2 / 4096 | `softplus_tile(idst, beta, beta_recip, threshold)` (eltwise_binary_sfpu_no_bcast); LLK1 fp32 error measured at ≤ 2294 ULP, bound declared at 4096 (D-18) |
| OP-SFPU-ROUND (39) | `vec_round<Mods>(acc)`; `vec_round<Mods>(acc, decimals)` (Nearest only); `.round` required | Float16_b, Float32 | Floor / Ceil / Trunc 0; Nearest 1 | `floor_tile` after `rand_tile` (sampling); `ceil_tile`, `trunc_tile`, `round_tile(idst, decimals)` |
| OP-SFPU-SQUARE (40) | `vec_square<Mods>(acc)` | Float16_b, Float32 | 1 / 1 / 1 | `square_tile` (layernorm_large_tensor via ckl) |
| OP-SFPU-NEGATIVE (41) | `vec_negative<Mods>(acc)` | Float16_b, Float32, Int32 | 0 (exact; -0.0 kept) | `negative_tile`, `negative_tile_int32` (chunk_gdn_prep) |
| OP-SFPU-ABS (42) | `vec_abs<Mods>(acc)` | Float16_b, Float32, Int32 | 0 (exact) | `abs_tile`, `abs_tile_int32` (eltwise_sfpu_metal2) |
| OP-SFPU-MIN (43) | `vec_min<Mods>(acc, other)`; `vec_min<Mods>(acc, s)` | Float16_b, Float32, Int32, UInt32 (Dest form); Float16_b, Float32 (scalar) | 0 (exact) | `binary_min_int32_tile` (reduce.cpp), `binary_min_tile`; `unary_min_tile` |
| OP-SFPU-WHERE (44) | `vec_where<Mods>(cond, on_true, on_false)` (D-10). Result in place of cond, with cond != 0 → on_true | Float16_b, Float32, Int32, UInt32 | 0 (exact) | fill_pad_compute: `copy_tile` data→0, mask→2, `fill_tile_bitcast`/`fill_tile_int<fmt>`(1, pad), `where_tile<FILL_PAD_DATA_FMT>(2, 1, 0, 2)`; the corner tile adds `where_tile<fmt>(3, 1, 2, 3)` |

Sentences added by 6.1 (`accepts` part in brackets; parts are checked in G-8 order):
- [modifiers] `vec_compare takes .compare = CompareOp::Eq, Ne, Lt, Gt, Le or Ge`
- [modifiers] `vec_round takes .round = RoundMode::Floor, Ceil, Trunc or Nearest`
- [runtime] `vec_round takes decimals with RoundMode::Nearest only`
- [runtime] `the SFPU functions (the vec_ calls) take the scalars of their signature, as std::uint32_t bit patterns
  or llk::ct<V>`

Every other refusal reuses an OP-VEC-* sentence:
- storage: `... take a Dest tensor and write it`;
- formats: OP-VEC-FORMATS;
- modifiers: OP-VEC-CORE;
- two-operand / three-operand: D-09 / D-10.

The host cases are listed in `test_llk2_host_sfpu.py::MUST_NOT_COMPILE`:
- 1: integer `vec_mul`;
- 2 and 3: `exp` / `rsqrt` on an integer format;
- 4–6: `.compare`, `.round`, `.input_scale` set on the wrong function;
- 7 and 8: `.compare` / `.round` missing;
- 9: decimals with Floor;
- 10 and 11: other of the wrong shape, other in L1;
- 12: `where` with on_false in another format;
- 13–15 and 19: a float scalar, a missing scalar, an extra scalar;
- 16: `LeftFacesEvenColumns` on sigmoid;
- 17: abs on an L1 tensor;
- 18: softplus on UInt16;
- 20: `.compare` on negative.

Usage-scoped semantics, where LLK1 and IEEE differ (G-13; LLK2 must equal LLK1; recorded as strict xfails):

| finding | ops / formats |
|---|---|
| A Float16_b NaN does not come out NaN after SFPU arithmetic: it becomes ±inf, 0, or the other operand. `where` passes a bf16 NaN through unchanged, so the copy is lossless and the change happens in the arithmetic path | rsqrt, exp, sigmoid, recip, silu, softplus, round, square, negative, abs, mul, add, sub, max, min (bf16, 16- and 32-bit Dest) |
| `exp_tile(NaN)` = +inf (bf16, 16-bit Dest) / 0 (bf16, 32-bit Dest) | exp |
| `sigmoid_tile(NaN)` is not NaN (fp32) | sigmoid |
| `recip_tile(NaN)` = 0 (fp32). `recip(-0.0)` = +inf in a 16-bit Dest and -inf in fp32 (and likewise rsqrt(-0.0)) | recip, rsqrt |
| `silu_tile(-inf)` = +inf, and `silu(x ≤ -88)` underflows to 0 (fp32) | silu |
| `binary_min_tile(NaN, y)` / `(x, NaN)` and `unary_min_tile(NaN, s)` return the non-NaN operand (fp32) | min |
| `where_tile<Float16_b>` on a 32-bit Dest reads garbage. LLK1 callers must pass Dest's format (Qwen fill_pad never runs bf16 with a 32-bit Dest). LLK2 takes the format from acc's spec, so this misuse cannot be written (D-14) | where |

Tests and LLK1 results are in `evidence/phase1/tests/ops-24-52.md`.

### 6.2 Topk family (ranks 35–37, 48–51)

#### Shared topk types — extension of `vec_modifiers` / `VecFunction` (`inc/common/resolver/vec_function.h`, `compute_api/vec.h`)

```cpp
enum class TopkOrder : std::uint8_t { None, Descending, Ascending };     // NEW
struct vec_modifiers { VecForm form = VecForm::Exact; VecRegion region = VecRegion::All;
                       Thread thread = Thread::Math; std::uint32_t input_scale = vec_fp32_one;
                       TopkOrder topk_order = TopkOrder::None;          // NEW: bitonic family only; "unused" = None
                       bool topk_stable = false;                        // NEW: bitonic family only; "unused" = false
                       std::uint32_t topk_k = 0; };                     // NEW: TopK-XL family only; "unused" = 0
enum class VecFunction : std::uint32_t { ..., TopkLocalSort, TopkMerge, TopkRebuild, TopkCanonicalizeNegzeroValues,
                                         TopkAddLsbIndices, TopkSeparateIndices, TopkMarkNeginfIndices };
template <class V, class I> struct TopkTensors { V values; I indices; };   // NEW (D-23)
template <const auto& Part, const auto& G, class RG>
auto dest_part(const Tensor<G, RG>& group, std::uint32_t first_tile);       // NEW (D-20)
```
Field order is the declaration order above (designated initializers). `accepts.modifiers` refuses a non-default
`.topk_order` / `.topk_stable` on any function but TopkLocalSort / TopkMerge / TopkRebuild, and a non-default
`.topk_k` on any function but TopkAddLsbIndices / TopkSeparateIndices / TopkMarkNeginfIndices, with the OP-VEC-CORE
modifiers sentence (`the SFPU functions (the vec_ calls) are driven from the math or the pack thread, ...`; its
tail gains `, with .topk_order / .topk_stable for the bitonic topk calls, .topk_k for the TopK-XL calls`).
TopkCanonicalizeNegzeroValues owns no topk field. Every topk function is in the Exact form, region All, from the
math or the pack thread. The Resolver is queried `(values, values)` (one-operand slot); the second Dest operand
(`indices`) is checked by the Compute API, as D-10's third operand. Each scalar is `std::uint32_t` (rt) or
`llk::ct<V>` (ct). Every topk function returns `TopkTensors{as_owned<Mods.thread, Exu::Sfpu>(values),
as_owned<Mods.thread, Exu::Sfpu>(indices)}` (D-23) except canonicalize and add_lsb_indices (one operand: the
re-owned acc, as OP-VEC-CORE) and mark_neginf_indices (returns the TopkTensors pair too: values re-owned, untouched).

`dest_part<Part>(group, first_tile)` (D-20): a Dest tensor of spec `Part` at `group.address + first_tile * dest
rows per tile` (64 in both Dest modes as LLK1 counts Dest tiles), owned like `group`; refuses (`dest_part takes a
part that fits in the group: first_tile plus the part's tiles is at most the group's tiles, same Dest format class`)
when it does not fit. Used to put values and indices into one Dest-ring group (the LLK1 [v0, v1, i0, i1] layout).

#### OP-SFPU-TOPK-LOCAL-SORT (rank 35), OP-SFPU-TOPK-MERGE (rank 36), OP-SFPU-TOPK-REBUILD (rank 37) — bitonic topk

```cpp
template <vec_modifiers Mods, ...> auto vec_topk_local_sort(const Tensor<V,RV>& values, const Tensor<I,RI>& indices, K k);
template <vec_modifiers Mods, ...> auto vec_topk_merge     (values, indices, M m_iter, K k);
template <vec_modifiers Mods, ...> auto vec_topk_rebuild   (values, indices, M m_iter, K k, S skip_second);
// K, M, S: std::uint32_t or llk::ct<V>; Mods.topk_order = Descending required
```
Operands: `values` `[32, 64]` Float16_b and `indices` `[32, 64]` UInt16, both in a 16-bit Dest, indices 128 Dest
rows after values (`LLK_ASSERT "vec_topk_* take indices 128 Dest rows after values (the LLK1 [v0, v1, i0, i1] group)"`).
In Dest coordinates every Dest column c holds a 64-long sequence j = t * 32 + r (tile t = 0, 1 of values; the
index at the same place of indices). Rank: larger value in sign-magnitude order first (+0/-0 one class), on equal
values lower index first when `.topk_stable` (else ties in any order, values and (value, index) pairing exact).
- local_sort(k), k in {2, 4, ..., 64} (LLK1 `topk_local_sort(idst, idir = 0, i_end_phase = log2(k) - 1)`): each run
  of k is sorted; even runs best first, odd runs worst first (bitonic alternation).
- merge(m_iter, k) (LLK1 `topk_merge(idst, m_iter, k)`), k = 32: position r keeps the better of sequence[r],
  sequence[r + 32] in tile 0 and the other in tile 1 (half-cleaner), m_iter 0 and 1 alike on one group.
- rebuild(m_iter, k, skip_second) (LLK1 `topk_rebuild(idst, idir = false, m_iter, k, log2(k), skip_second)`),
  k = 32: run 0..31 sorted best first; without skip_second run 32..63 sorted worst first.
Qwen iteration (sampling.cpp): canonicalize, local_sort(32), merge(0, 32), rebuild(0, 32, 1): tile 0 = the 32 best
of 64, best first (torch.topk stable semantics). Index tracking and the replay state are set per call (D-22): no
init function. Sentences: order `vec_topk_local_sort, vec_topk_merge and vec_topk_rebuild take .topk_order =
TopkOrder::Descending. Not ported: Ascending`; operands `vec_topk_local_sort, vec_topk_merge and vec_topk_rebuild take
values [32, 64] and UInt16 indices [32, 64] in Dest`; formats: OP-VEC-FORMATS (the function table lists Float16_b
values only, 16-bit Dest); storage: OP-VEC-CORE. Usage scope D-24. LLK1 reproduced: `topk_tile_init`, `topk_local_sort`,
`topk_merge`, `topk_rebuild` (<stable_sort, DST_ACCUM_MODE, fused = false, rank_stamped = false,
TopkTieOrder::Descending>). Tests: `test_llk2_sfpu_topk_{local_sort,merge,rebuild}.py` (source
`llk2_sfpu_topk_test.cpp`). LLK1 finding (G-13): a Float16_b NaN reaches the 16-bit Dest as -inf through the copy and
sorts last (strict xfail `test_llk2_sfpu_topk_local_sort_nan`).

#### OP-SFPU-TOPK-CANONICALIZE-NEGZERO-VALUES (rank 50)

```cpp
template <vec_modifiers Mods = {}, ...> auto vec_topk_canonicalize_negzero_values(const Tensor<V,RV>& values);
```
Every -0.0 of `values` becomes +0.0, every other datum bit-exact. Formats: Float16_b (16-bit Dest; the copy already
canonicalises: a no-op there), Float32 (32-bit Dest). Shape: any whole number of tiles (Qwen: [32, 64]). LLK1
reproduced: `topk_canonicalize_negzero_values(idst)` (values tiles only; RC_custom over 2 tiles = the tensor's tiles).
Tests: `test_llk2_sfpu_topk_canonicalize_negzero_values.py` (Float32 / 32-bit Dest: the tiles past the values keep
their -0.0).

#### OP-SFPU-TOPK-ADD-LSB-INDICES (rank 48), OP-SFPU-TOPK-SEPARATE-INDICES (rank 49), OP-SFPU-TOPK-MARK-NEGINF-INDICES (rank 51) — TopK-XL epilogue / stamp

```cpp
template <vec_modifiers Mods, ...> auto vec_topk_add_lsb_indices   (const Tensor<W,RW>& keys, C chunk_id);          // C: ct<V> or uint32_t
template <vec_modifiers Mods, ...> auto vec_topk_separate_indices  (keys, const Tensor<I,RI>& indices, std::uint32_t chunk_base);
template <vec_modifiers Mods, ...> auto vec_topk_mark_neginf_indices(const Tensor<W,RW>& values, indices);
// Mods.topk_k in {512, 1024, 2048}
```
Words: Float32 or UInt32 (32-bit Dest), handled bitwise (D-25). Shape: `[32, 32]` (K = 512, 1024) or `[32, 64]`
(K = 2048) for keys / values / indices; indices `topk_tiles(K) * 64` Dest rows after keys (LLK_ASSERT). The sequence
covers rows 0..15 of tile 0 (K = 512), tile 0 (1024), tiles 0, 1 (2048); words outside it are untouched.
- add_lsb_indices: word |= (chunk_id << 11) | (col * 64 + tile * 32 + row) (column-major stamp). chunk_id < 32
  (ct: refused; rt: `LLK_ASSERT "vec_topk_add_lsb_indices takes a chunk id below 32"`; LLK1 masks to 5 bits).
- separate_indices: key word &= 0xFFFF0000; index word at the same place = chunk_base | decode(raw), raw = the key's
  low 16 bits, decode = col_lo4 | row_lo4 << 4 | col_hi << 8 | row_hi << 9 | (K = 2048: tile << 10) (bits 15:11
  dropped). chunk_base explicit (D-21; LLK1: LREG12 state, init_static<0,0> + advance_chunk_base<K> per chunk).
- mark_neginf_indices: index word = 0xFFFFFFFF where the value word is exactly 0xFF800000 (bitwise: not +inf, NaN,
  -FLT_MAX, -0.0).
Sentences: `vec_topk_add_lsb_indices, vec_topk_separate_indices and vec_topk_mark_neginf_indices take .topk_k = 512,
1024 or 2048`; `vec_topk_add_lsb_indices, vec_topk_separate_indices and vec_topk_mark_neginf_indices take Dest
tensors of [32, 32] (K = 512, 1024) or [32, 64] (K = 2048)`; `vec_topk_add_lsb_indices takes a chunk id below 32`;
`vec_topk_separate_indices takes chunk_base as a std::uint32_t`; formats: OP-VEC-FORMATS (table: Float32, UInt32).
LLK1 reproduced: `topk_xl_add_lsb_indices_init`, `topk_xl_add_lsb_indices<K, core_id>`,
`topk_xl_add_lsb_indices_rt<K>`, `topk_xl_separate_indices_row_major_{init_static, reinit, advance_chunk_base}`,
`topk_xl_separate_indices_row_major<K>`, `topk_large_indices_mark_neginf_indices{_init,}<K>` (Qwen
topk_large_indices compute.cpp; ckernel_sfpu_topk_xl.h:3006-3240, 3331-3447, 3852-3877). Tests:
`test_llk2_sfpu_topk_{add_lsb_indices,separate_indices,mark_neginf_indices}.py` (source `llk2_sfpu_topk_xl_test.cpp`,
UInt32 transport), host `test_llk2_host_topk.py` / `host/must_not_compile_topk.cpp`.

### 6.3 Typecast, rand, reduce, triangle solve (ranks 45–47, 52)

#### Shared special-function types — extension of `vec_modifiers` / `VecFunction` (`inc/common/resolver/vec_function.h`, `compute_api/vec.h`)

```cpp
enum class ReduceKind : std::uint8_t { None, Sum, Max, Min };   // Min APPENDED if ReduceKind already exists (D-33)
enum class ReduceDim  : std::uint8_t { None, Row, Col };        // reuse the FPU reduce enum if it has Row / Col
struct vec_modifiers { /* ... existing fields, then: */
    DataFormat to          = DataFormat::Invalid;   // NEW: Typecast only; "unused" = Invalid
    ReduceKind reduce_kind = ReduceKind::None;      // NEW: Reduce only;   "unused" = None
    ReduceDim  reduce_dim  = ReduceDim::None;       // NEW: Reduce only;   "unused" = None
    bool       l_negated   = false;                 // NEW: TriangleSolve only; "unused" = false
};
enum class VecFunction : std::uint32_t { ..., Typecast, Rand, Reduce, TriangleSolve };
```
Fields are appended in the order above (designated initializers keep declaration order). `accepts.modifiers` refuses
a non-default `.to` on any function but Typecast, `.reduce_kind` / `.reduce_dim` on any function but Reduce, and
`.l_negated` on any function but TriangleSolve, with the OP-VEC-CORE modifiers sentence (`the SFPU functions (the
vec_ calls) are driven from the math or the pack thread, ...`; its tail gains `, with .to for vec_typecast,
.reduce_kind / .reduce_dim for vec_reduce, .l_negated for vec_triangle_solve`). Rand owns no field. All four are
Exact form, region All, math or pack thread.

#### OP-SFPU-TYPECAST — `vec_typecast<vec_modifiers{.to = F}>(acc)`

```cpp
template <vec_modifiers Mods, const auto& D, class RD> auto vec_typecast(const Tensor<D, RD>& acc);
// returns as_owned<Mods.thread, Exu::Sfpu>(Tensor<D', RD>(acc.address)), D' = D with format Mods.to (Float32 when
// .to = Float16_b in a 32-bit Dest: see D-30)
```
Semantics: converts every datum of the Dest tensor in place, from D's format to `.to`.
- float → Int32 / UInt32: truncate toward zero, saturate to the target range. float → UInt16: round half up
  (floor(x + 0.5)), saturate to [0, 65535].
- Int32 / UInt32 / UInt16 → Float16_b: round to nearest, ties away from zero (measured: 257 → 258, 6608 → 6624).
- → Float32: RNE. Float32 → Float16_b: RNE.
- UInt32 → UInt16: saturate. UInt16 → Int32 / UInt32: zero-extend.
- NaN and ±inf are LLK1's (G-13; measured on ttsim): bf16→fp32 NaN → -inf, fp32→bf16 NaN → +inf,
  bf16/fp32→Int32 NaN → INT32_MIN / INT32_MAX. These are reproduced, not IEEE.

LLK1 / Qwen usage: `typecast_tile_init<IN, OUT>()` + `typecast_tile<IN, OUT>(idst)` (H/eltwise_unary/typecast.h:123-456,
479-538), reached from Qwen through the unary-op typecast (Q/eltwise/unary/common/unary_op_utils.cpp:707) with
`(IN, OUT)` among the pairs below. A 16-bit Dest UInt16 ↔ Float16_b run needs `pack_src = OUT` and
`is_int_fpu_en = false` on the copy (tt-llk test_eltwise_unary_typecast.py).

| accepts part | refused when | sentence |
|---|---|---|
| storage | acc not in Dest | OP-VEC-CORE storage sentence |
| formats | D's format has no body | OP-VEC-FORMATS sentence |
| modifiers | `.to` is Invalid, a block float (Bfp*), equal to D's format, or a pair with no LLK1 conversion (Int32 ↔ UInt32) | `vec_typecast takes .to = Float16_b, Float32, Int32, UInt32 or UInt16, a format it has a conversion to from the tensor's format` |
| modifiers | `.to` on another function | OP-VEC-CORE modifiers sentence |

Formats (pairs accepted): Float16_b ↔ Float32, Float16_b ↔ Int32, Float32 ↔ Int32, Float16_b ↔ UInt32, Float32 ↔ UInt32,
UInt32 → UInt16, UInt16 → Int32 / UInt32 (32-bit Dest); Float16_b ↔ UInt16 (both Dest modes). Int32 in Dest and L1
is two's complement.

#### OP-SFPU-RAND — `vec_rand(acc, seed, from, scale)` — STATEFUL (D-31)

```cpp
template <vec_modifiers Mods = {}, const auto& D, class RD, class S0, class S1, class S2>
auto vec_rand(const Tensor<D, RD>& acc, S0 seed, S1 from, S2 scale);   // S*: std::uint32_t or llk::ct<V>
// returns as_owned<Mods.thread, Exu::Sfpu>(acc)
```
Semantics: overwrites acc with uniform draws `from + scale * u`, `u` in [0, 1], `from` and `scale` FP32 bit
patterns. The draw stream is the SFPU PRNG, which is hardware state:
- **Stateful contract.** `seed != 0` reseeds the PRNG first (LLK1 `rand_tile_init(seed)`, K/ckernel_sfpu_rand.h:26).
  `seed == 0` continues the stream left by the previous vec_rand of this kernel launch. Nothing else in LLK 2.0 may
  touch the PRNG. A block call equals per-tile calls in tile order. Same seed, same calls → same bits
  (bitwise-reproducible against LLK1; deterministic on ttsim).
- In a 16-bit Dest only datum rows 0..7 of each face are draws; rows 8..15 keep the earlier Dest contents (D-32).

LLK1 / Qwen usage: Qwen sampling (Q/reduction/sampling/device/kernels/compute/sampling.cpp:40-60):
`if (seed != 0) rand_tile_init(seed); rand_tile(0, /*from=*/0, /*scale=*/0x437FFFFF); rounding_op_tile_init();
floor_tile(0);`. In LLK 2.0: `vec_round<vec_modifiers{.round = RoundMode::Floor}>(vec_rand(acc, seed, 0u, 0x437FFFFFu))`.

| accepts part | refused when | sentence |
|---|---|---|
| storage | acc not in Dest | OP-VEC-CORE storage sentence |
| formats | acc not Float16_b / Float32 | OP-VEC-FORMATS sentence |
| runtime | seed, from or scale not `std::uint32_t` / `llk::ct` | `vec_rand takes seed, from and scale as std::uint32_t bit patterns or llk::ct values` |
| modifiers | any special field set | OP-VEC-CORE modifiers sentence |

#### OP-SFPU-REDUCE — `vec_reduce<vec_modifiers{.reduce_kind, .reduce_dim}>(acc)` (D-33)

```cpp
template <vec_modifiers Mods, const auto& D, class RD> auto vec_reduce(const Tensor<D, RD>& acc);  // one 32x32 tile
// returns as_owned<Mods.thread, Exu::Sfpu>(acc)
```
Semantics: reduces the tile in place. Col: column c's result in datum (0, c). Row: row r's result in datum (r, 0).
Every other datum is unspecified. Sum of Int32 wraps modulo 2^32 (two's complement); UInt32 sum wraps.
Max / Min are exact. Float32 sum is in the SFPU's add order: within (n-1)·2^-24·Σ|x| of the exact sum (n = 32).

LLK1 / Qwen usage: `sfpu_reduce_init<pool, fmt>()` + `sfpu_reduce<pool, fmt, dim>(idst, /*ct_dim=*/1, /*rt_dim=*/1)`
(K/ckernel_sfpu_reduce.h; formats K/ckernel_sfpu_reduce.h:1339). Reached from Qwen's generic reduce
(is_sfpu_reduce_path: Int32 / UInt32 Sum / Max / Min, Float16_b Min, accurate Float32), and from SDPA
`sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(max_dst_idx)`
(Q/transformer/sdpa/device/kernels/compute/compute_common.hpp:340).
Not covered: `sfpu_sum_int_col/row` (H/eltwise_unary/sfpu_int_sum.h:14-20) is used only by moreh_sum
(Q/moreh/moreh_sum/.../moreh_int_sum_h.cpp:47), not by Qwen. AVG is not ported.

| accepts part | refused when | sentence |
|---|---|---|
| storage | acc not in Dest | OP-VEC-CORE storage sentence |
| formats | not Float32 / Int32 / UInt32 (32-bit Dest), UInt16, Float16_b | OP-VEC-FORMATS sentence |
| modifiers / tiles | `.reduce_kind` or `.reduce_dim` None, or acc not one 32x32 tile | `vec_reduce takes .reduce_kind (Sum, Max, Min) and .reduce_dim (Row, Col) on one 32x32 tile` |
| modifiers | the fields on another function | OP-VEC-CORE modifiers sentence |

#### OP-SFPU-TRIANGLE-SOLVE — `vec_triangle_solve<vec_modifiers{.l_negated}>(l, rhs, x)` (D-34)

```cpp
template <vec_modifiers Mods = {}, const auto& LS, class RL, const auto& D, class RD, const auto& X, class RX>
auto vec_triangle_solve(const Tensor<LS, RL>& l, const Tensor<D, RD>& rhs, const Tensor<X, RX>& x);
// l: one 32x32 tile in L1, owned by Unpack (a buffer front); rhs, x: different Dest tiles
// returns as_owned<Mods.thread, Exu::Sfpu>(x)
```
Semantics: solves L X = RHS by forward substitution: `X[r] = RHS[r] - Σ_{c<r} L[r][c]·X[c]`, per column.
- L is unit lower-triangular. The tile's diagonal and upper part are never read.
- `.l_negated`: the tile holds -L below the diagonal.
- The math RISC reads L in place from L1. Unpack waits on the MATH → UNPACK release mailbox before the tile may be
  popped or overwritten.
- Error ≤ γ32·|L⁻¹||L||X| componentwise, plus the pack rounding.

LLK1 / Qwen usage: chunked delta-rule
`triangle_solve_tile<DataFormat::Float32, true /*L_NEGATED*/>(negN, 0, DST_RHS, DST_X)`
(Q/transformer/chunk_gated_delta_rule/device/kernels/compute/chunk_gdn_math.hpp:722), after `triangle_solve_tile_init()`,
with fp32_dest_acc_en (H/triangle_solve.h static_assert).

| accepts part | refused when | sentence |
|---|---|---|
| storage / formats / tiles | 16-bit Dest; l not one 32x32 L1 tile in Float32 / Float16_b; rhs or x not a 32x32 Float32 Dest tile; rhs == x | `vec_triangle_solve takes L as one 32x32 tile in L1 in Float32 or Float16_b, and rhs and x as different 32x32 Dest tiles in Float32 with a 32-bit Dest` |
| modifiers | `.l_negated` on another function | OP-VEC-CORE modifiers sentence |

### 6.4 Deviation register, continued (D-13..D-35; same columns as §4)

| id | Deviation | Why | Op |
|---|---|---|---|
| D-13 | SFPU scalars are `std::uint32_t` bit patterns (rt) or `llk::ct<V>` (ct). `vec_mul/add/sub/max/min(acc, x)` choose between the scalar form and the Dest (D-09) form from x's type. | One function per op (no `*_unary_tile` / `*_binary_tile` pairs). The value is passed as LLK1 passes it, so results match bit for bit. ct lets the compiler fold constants such as 1/W. | MUL, ADD, SUB, MAX, MIN, FILL, SOFTPLUS, ROUND |
| D-14 | One function per op: no `_int32`, `_pack`, `<DataFormat>` or `<approx>` variants. The format comes from acc's spec and the thread from `.thread`. | The generic API (R-051). LLK1's `where_tile<Float16_b>` on a 32-bit Dest is a silent misuse (finding); deriving the format makes it impossible to write. | all of 6.1 |
| D-15 | `vec_fill(acc, value)` takes value as the bit pattern of acc's format. LLK1's `fill_tile(float)` form is not ported. | It unifies `fill_tile_bitcast` and `fill_tile_int<fmt>`, which are Qwen's two forms (fill_pad). | FILL |
| D-16 | Integer `vec_mul` (`mul_int_tile`, `mul_int32_tile`) is not in this freeze and is refused by OP-VEC-FORMATS. | No Qwen kernel binds the integer multiply on its decode/prefill paths. It needs its own exactness rules (wrap, 16x16 partial products). | MUL |
| D-17 | `vec_exp` is Exact only. Qwen's `exp_tile<true>` (sampling) and the sdpa `exp_tile<true, false, InputClamping::None>` become Exact. `.input_scale` is FP32 bits, where LLK1 takes the scale as bf16 (`p0 >> 16`); Qwen's scales are bf16-exact, so nothing changes for them. | D-08 (no fast variants). The approx envelope is kept as an LLK1-only reference test (`test_llk2_sfpu_exp_qwen_approx_envelope`, PCC ≥ 0.999). | EXP |
| D-18 | The ULP bounds are declared per op and format in §6.1. The softplus fp32 bound (4096) reflects LLK1's measured error (≤ 2294 ULP): its polynomial is not fp32-accurate. | run.yaml's ULP rule needs a bound per op. LLK2 must not be less accurate than LLK1 on Qwen's path. | all of 6.1 |
| D-19 | Comparison and rounding mode are `vec_modifiers` fields (`.compare`, `.round`; required on their function, refused elsewhere). `vec_compare` writes 1 / 0 in acc's format. LLK1 has a separate function per mode (`eq_binary_tile`, `floor_tile`, ...). | One function per op, with the mode as a modifier (G-7). | COMPARE, ROUND |
| D-20 | `dest_part<Part>(group, first_tile)`: a typed Dest sub-tensor of one Dest-ring group (views of Dest stay refused). | topk works on one group holding two operands of different formats ([v0, v1, i0, i1]); a ring of one spec cannot express it. | OP-DEST-RING, topk |
| D-21 | `vec_topk_separate_indices` takes `chunk_base` as an explicit rt argument; no LREG12 chunk-base state, no `advance_chunk_base` / `init_static` / `init_upper`. | Hidden SFPU state across calls breaks the stateless vec_ form; compute.cpp's base is b * K, computable by the caller. | OP-SFPU-TOPK-SEPARATE-INDICES |
| D-22 | No topk init / reinit functions: each call sets index tracking (SFPU_CONTROL_REG), replay and ADDR_MODs it needs. | Init/execute pairing is absorbed by the generic vec_ form (R-022); LLK1 `topk_tile_init` state is global. | all 7 |
| D-23 | Two-operand topk calls return `TopkTensors{values, indices}` (both re-owned). | Both operands are written; the D-09 form returns acc only. | bitonic, separate, mark_neginf |
| D-24 | Bitonic usage scope: Float16_b values + UInt16 indices in a 16-bit Dest, k = 32 (merge / rebuild), Descending tie order; direction = `.topk_order` per call (LLK1 idir always 0). Not ported: fused, rank_stamped, Ascending, row-major / remove_msb / global separate, fp32 bitonic. | Qwen sampling.cpp binds exactly this; the rest has no Qwen caller. | bitonic |
| D-25 | TopK-XL words accepted as Float32 or UInt32 (bitwise), keys / values / indices alike. | compute.cpp's survivor is Float32 values + UInt32 (or raw Float32) indices; the ops are bitwise. | XL |
| D-26..D-29 | reserved (unused) | numbering blocks per group | — |

D-30..D-35 (6.3):

- **D-30 (typecast targets).** vec_typecast converts only between Dest formats. A block-float target (Bfp8_b,
  Bfp4_b) is the packer's conversion (TB-TYPECAST-PACK-ONLY): pack the Float16_b tensor to a Bfp L1 tensor. In a
  32-bit Dest, `.to = Float16_b` leaves the result spec Float32 holding values on the bf16 grid (RNE), as LLK1 leaves
  Dest. Int32 ↔ UInt32 is refused: LLK1's typecast has no such branch (H/eltwise_unary/typecast.h:123-456).
- **D-31 (rand state).** The PRNG is hardware state kept between vec_rand calls of one kernel launch. This is an
  exception to R-060 (no saved state between ops): `seed != 0` reseeds, `seed == 0` continues.
  The signature is `vec_rand(acc, seed, from, scale)`; LLK1 had rand_tile_init(seed) and rand_tile separate.
- **D-32 (rand in a 16-bit Dest).** LLK1 rand stores FP32: store row r lands at 16-bit row 2·(r & ~7) + (r & 7), so
  only rows 0..7 of each face are draws and rows 8..15 keep stale Dest. Reproduced and specified as
  "unspecified" (ttsim and silicon agree; tt-llk test_sfpu_rand_stale_addrmod.py). Finding: Qwen's sampling rand
  tile (16-bit Dest) is half stale Dest, recorded as strict xfail test_llk2_sfpu_rand_dest16_full_tile.
- **D-33 (sfpu reduce).** `ReduceKind::Min` appended, plus the `.reduce_kind` / `.reduce_dim` fields. One tile per
  call (LLK1 ct_dim = rt_dim = 1 at Qwen's call sites). Datums other than the result row/column are unspecified.
  AVG and sfpu_sum_int_* are not ported (not on a Qwen path).
- **D-34 (triangle solve operands).** An L1 operand to a vec_ call, read by the math RISC. Unpack keeps the tile
  until the release mailbox. 32-bit Dest only. L Float32 (Qwen) or Float16_b.
- **D-35 (LLK1 reference for the triangle solve).** llk_math_triangle_solve_sfpu_entry.h pulls tt-metal firmware
  headers (internal/tt-1xx/risc_common.h → noc_overlay_parameters.h, sanitizer/api.h) that the LLK test build lacks.
  llk1_ref::triangle_solve expands the entry verbatim from the headers it uses: L_CACHED = true toggles the L1 data
  cache CSR 0x7c0 as risc_common.h:149-178 does, and SAN_HOOK is dropped.
