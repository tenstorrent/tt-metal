# TTNN IsIn

## Overview

The TTNN IsIn operation, `ttnn.experimental.isin`, checks, for every value of an `elements` tensor, whether the same value appears anywhere in a `test_elements` tensor.

Both tensors are flattened: isin treats each of them as one 1-D list of values instead of processing rows independently.

## Brief Functional Description

The operation returns a mask with one value for each value of `elements`: True if the value is in `test_elements`, False otherwise, or the opposite with `invert=True`. The mask is a `uint32` tensor (`0xFFFFFFFF` for True, `0` for False) with the shape and layout of `elements`, in the memory configuration of `elements` or the one given as `memory_config` (unless `out` is given). The shape of `test_elements` does not matter; all of its values are used.

```
elements      = [[1, 2, 3],
                 [4, 5, 6]]
test_elements = [2, 5, 9]

isin(elements, test_elements)              -> [[F, T, F],
                                               [F, T, F]]
isin(elements, test_elements, invert=True) -> [[T, F, T],
                                               [T, F, T]]
```

### Arguments

- **elements** (Tensor): The values to look up.
- **test_elements** (Tensor): The values to look for. It must have the same dtype as `elements`.
- **assume_unique** (bool, optional, keyword-only): Accepted, but it has no effect. Defaults to False.
- **invert** (bool, optional, keyword-only): If True, marks the values that are **not** in `test_elements`. Defaults to False.
- **out** (Tensor, optional, keyword-only): Preallocated `uint32` tensor for the result; see [Preallocated output](#preallocated-output-out). Defaults to None.
- **memory_config** (MemoryConfig, optional, keyword-only): Memory configuration of the result, interleaved or sharded, in DRAM or L1. Ignored when `out` is given. Defaults to None, which uses the memory configuration of `elements`.

### Usage

#### TTNN

See `test_isin` in [`tests/ttnn/docs_examples/test_data_movement_examples.py`](../../../../../../../tests/ttnn/docs_examples/test_data_movement_examples.py).

#### Metalium

```cpp
#include "ttnn/operations/experimental/isin/isin.hpp"

// Input tensors, on the device and with the same dtype
const ttnn::Tensor elements = ...;
const ttnn::Tensor test_elements = ...;

// Optional parameters
const bool assume_unique = false;  // has no effect
const bool invert = false;
const std::optional<ttnn::Tensor> optional_output_tensor = std::nullopt;
const std::optional<ttnn::MemoryConfig> memory_config = std::nullopt;  // the memory configuration of elements

ttnn::Tensor mask = ttnn::experimental::isin(
    elements, test_elements, assume_unique, invert, optional_output_tensor, memory_config);
```

### Universal Input/Output Support

The table below lists the tensor formats isin accepts for its inputs and can produce for its output. Dtypes are listed separately in [Supported dtypes](#supported-dtypes).

| Format | isin | Notes |
| --- | --- | --- |
| Interleaved DRAM inputs | ✓ | |
| Interleaved L1 inputs | ✓ | A 1-D row-major input is used in place. A tiled input or one with more than one dimension is first copied to interleaved DRAM. See [Pre-IsIn Transformations](#pre-isin-transformations) and the L1 limit in [Usage Limitations](#usage-limitations). |
| Sharded inputs (height, width, block or ND; L1 or DRAM) | ✓ | Copied to interleaved DRAM first, which costs one extra copy of the input. |
| `ROW_MAJOR` and `TILE` inputs | ✓ | `TILE` inputs are converted to row-major internally. |
| Two inputs with different layouts or memories | ✓ | |
| Output memory configuration chosen by the user | ✓ | `memory_config`, interleaved or sharded, in DRAM or L1. Without it, the output follows `elements`. |
| Sharded output | ✓ | Through `memory_config`, or a sharded `out`. An ND-sharded `memory_config` that is also a valid block-sharded layout (for example a 2-D tensor in 2x2 shards on a 2x2 core grid) is reported as `BLOCK_SHARDED` on the result, with the same shards; `ttnn.to_memory_config` reports any tensor this way. |
| Output layout different from `elements` | ✓ | Through an `out` in that layout; there is no layout argument. |
| Preallocated output (`out=`) | ✓ | Any layout and memory configuration; see [Preallocated output](#preallocated-output-out). |

#### Supported dtypes

Both inputs must have the same dtype. The output is always `uint32`.

| Dtype | Supported | Notes |
| --- | --- | --- |
| `int32`, `uint32` | ✓ | |
| `uint16` | Partly | An input with more than one row is flattened with `ttnn.reshape`, which for `uint16` needs Wormhole B0 or Blackhole and enough free L1 for its reshape program; see the `ttnn.reshape` documentation. |
| `uint8` | ✓ | |
| `bfloat16` | ✓ | `-0.0`, `0.0` and `NaN` depend on the path (see [Strategy Selection](#strategy-selection)). The multi-core compare compares bit patterns: `-0.0` does not match `0.0`, and `NaN` matches a `NaN` with the same bits. The SFPU and lookup paths compare as torch does: `-0.0` matches `0.0`, and `NaN` never matches. |
| `float32` | ✓ | Compared as floating-point values: `-0.0` matches `0.0`, and `NaN` never matches. |
| `bfloat8_b`, `bfloat4_b` | ✗ | Rejected; see [Usage Limitations](#usage-limitations). |

#### Supported tensor shapes

- Any rank, including rank 0 (a single value). The two shapes are independent and need not be multiples of the tile size.
- `test_elements` may be empty. Every result is then False, or True with `invert=True`.
- `elements` may be empty. Nothing then runs on the device: the result is an empty `uint32` tensor with the shape and layout of `elements`, in the memory configuration of `elements` or `memory_config`, or `out` if it is given (see [Preallocated output](#preallocated-output-out)).

#### Preallocated output (`out`)

- `out` must be a `uint32` tensor on the device of `elements`. It must not share storage with `test_elements`. Two forms are accepted:
  - **The shape of `elements`**, in any layout and memory configuration, interleaved or sharded. The mask is computed in a separate tensor, converted to the layout and memory configuration of `out`, and copied into it. The returned tensor is `out`.
  - **1-D, row-major and interleaved, with one value per value of `elements`**, in DRAM or L1. The device operation writes the flat mask into `out` directly. If `elements` is 1-D and row-major, the returned tensor is `out` itself. Otherwise `out` holds the flat mask, and the returned tensor is `out` reshaped to the shape of `elements` (and converted to `TILE` if `elements` is tiled).
- Any other shape is rejected with `Preallocated output must have the shape of elements (...) or be a 1-D row-major interleaved tensor of ... values, got shape ...`.
- When `out` is given, `memory_config` is ignored.
- If `elements` is empty, `out` must be an empty `uint32` tensor. It is returned as it is, without being reshaped.

### Usage Limitations

| Input | What happens | What to do instead |
| --- | --- | --- |
| Inputs with different dtypes | `elements.dtype: ..., test_elements.dtype: ..., they must be equal` | Convert one input with `ttnn.typecast`, if its values fit in the other dtype. |
| A `bfloat8_b` or `bfloat4_b` input | `elements.dtype: BFLOAT8_B is not supported, supported dtypes are BFLOAT16, FLOAT32, INT32, UINT32, UINT16 and UINT8` (`BFLOAT4_B` for `bfloat4_b`) | Convert both inputs to `bfloat16` with `ttnn.typecast`. |
| A host or deallocated input | `Elements tensor is not on a device` or `Elements tensor's buffer is null`. For `test_elements`, the same messages start with `Test elements`. | Move it to the device with `ttnn.to_device`, and keep it allocated. |
| A Python number, list or `torch` tensor as an input, or an optional argument passed by position | `TypeError: ... incompatible function arguments` | Use `ttnn.from_torch(..., device=device)`, and pass `assume_unique`, `invert` and `out` by keyword. |
| An `out` that is not `uint32` | `Preallocated output should be of uint32 dtype` | See [Preallocated output](#preallocated-output-out). |
| An `out` whose shape is neither the shape of `elements` nor 1-D with one value per value of `elements` | `Preallocated output must have the shape of elements (...) or be a 1-D row-major interleaved tensor of ... values, got shape ...` | See [Preallocated output](#preallocated-output-out). |
| An empty `elements` with an `out` that is not empty | `Preallocated output should be empty when elements is empty, got shape ...` | Pass an empty `uint32` `out`, or no `out`. |
| Tensors in L1 that leave little free L1 on each core | `Statically allocated dataflow buffers in program ... clash with L1 buffers` | Keep the inputs and other large tensors in DRAM. Inputs copied to DRAM first (see [Pre-IsIn Transformations](#pre-isin-transformations)) can still pick the SFPU or lookup path, which need more L1 than the multi-core compare (see [Strategy Selection](#strategy-selection)). |
| A very large `elements` | `Out of Memory: ... DRAM buffer ... where each bank needs to store ...` | Call isin on smaller parts of `elements`. |
| `bfloat16` values `-0.0`, `0.0` or `NaN` | No error, but the result depends on the path. The multi-core compare compares bit patterns, so `-0.0` does not match `0.0`, and `NaN` matches a `NaN` with the same bits; the SFPU and lookup paths match `-0.0` with `0.0` and never match `NaN`. | If `-0.0` must match `0.0` and `NaN` must never match on every path, create the tensors as `float32`. Converting `bfloat16` tensors with `ttnn.typecast` is not enough: on a Wormhole N150 it makes `-0.0` match `0.0`, but turns `NaN` into `inf`. |

Why the memory limits exist:
- **L1**: on every core it uses, isin reserves L1 for one chunk of each of its buffers (see [Work Distribution](#work-distribution)). Small inputs need little; the reservation grows with the sizes of the inputs, up to about 80% of L1. All L1 tensors that exist during the call must fit in the rest. A 1-D row-major input in L1 and its mask are single pages, and a single page takes its whole size in every bank. Other L1 inputs are flattened in DRAM (see [Pre-IsIn Transformations](#pre-isin-transformations)). For example, a 1-D `int32` `elements` of 171,000 values in L1 works, and 172,000 values fail.
- **DRAM**: for the same reason, the flattened inputs and the mask together must fit in one DRAM bank (about 1 GB on a Wormhole N150).

## Tensor Transformations

The host-side wrapper (`validate_inputs()`, `preprocess_isin_inputs()` and `process_isin_output()` in `isin.cpp`) checks and prepares the inputs before the device operation and restores the output afterwards. These steps are transparent to the user.

### Pre-IsIn Transformations

1. **Input checks**: both inputs must be device tensors with an allocated buffer, have the same dtype, and have a supported dtype (see [Usage Limitations](#usage-limitations)).
2. **Empty `elements`**: if `elements` has no values, the wrapper returns at once, and nothing runs on the device (see [Supported tensor shapes](#supported-tensor-shapes)).
3. **`out` check**: see [Preallocated output](#preallocated-output-out).
4. **Copy to DRAM**: a sharded input, and an L1 input that is tiled or has rank > 1, is copied to interleaved DRAM with `ttnn.to_memory_config`, so the next two steps run in DRAM. Untilizing or flattening it in L1 would make one page as large as the whole input, held in every bank.
5. **Chunk limit**: the largest chunk that fits in L1 (see [Work Distribution](#work-distribution)).
6. **Layout normalization**: each `TILE` input is converted to `ROW_MAJOR`, with one untilize operation per tiled input.
7. **Flattening**: each input with rank > 1 is reshaped to 1-D. For an input with a single row (for example `[1, 1, N]`) only the metadata changes. With more rows, a reshape operation copies the data.

### Post-IsIn Transformations

1. **Shape restoration**: unless `elements` is 1-D, the flat mask is reshaped to the shape of `elements`.
2. **Layout restoration**: the mask is converted to the layout of `out` if `out` has the shape of `elements`, otherwise to the layout of `elements`, with one tilize operation if that layout is `TILE`.
3. **Memory configuration**: the mask is moved with `ttnn.to_memory_config` to the memory configuration of an `out` with the shape of `elements`, otherwise to `memory_config` or that of `elements`, if it is not already there.
4. **Copy into `out`**: if `out` has the shape of `elements`, the mask is copied into it with `ttnn.copy`.

So a call with a non-empty `elements` runs between 0 and 10 helper operations around the IsIn device operation.

### Example Transformation Flow

For `elements` of shape `[2, 95]` and `test_elements` of shape `[2, 3]`, both in `TILE` layout:

**Pre-IsIn:**
1. Untilize both inputs: `[2, 95]` and `[2, 3]` in `ROW_MAJOR`
2. Flatten both inputs: `[2, 95]` → `[190]` and `[2, 3]` → `[6]`

**IsIn device operation**: `[190]` and `[6]` → a `[190]` `uint32` mask, on 3 cores (chunks of 64, 64 and 62 values)

**Post-IsIn:**
1. Reshape the mask: `[190]` → `[2, 95]`
2. Tilize the mask: `ROW_MAJOR` → `TILE`

## Strategy Implementation Details

### Strategy Selection

isin has three program factories. `select_program_factory` in `isin_device_operation.cpp` picks one from the number of values in each input, the dtype and where the tensors are:

| Factory | How it finds the values | Picked when |
| --- | --- | --- |
| `IsInProgramFactory` (multi-core compare) | Compares each value with the test values one by one on a data-movement core; the rest of this section and [Core IsIn Algorithm](#core-isin-algorithm) describe it. | A tensor is in L1; or M = 1 and the dtype is not `float32`; or per_core × M ≤ 1,024 (256 for `float32`) |
| `IsInSfpuProgramFactory` (SFPU) | Compares 1,024 values at a time with each test value on the SFPU, the vector unit of the compute core; see [SFPU Path](#sfpu-path). | per_core ≥ 512 and per_core ≥ 16 × M, and M ≤ 256 for 4-byte dtypes or M ≤ 128 for the others |
| `IsInMapProgramFactory` (lookup) | Builds a table of the test values and looks every value up in it; see [Lookup Path](#lookup-path). | Otherwise |

N and M are the numbers of values in `elements` and `test_elements`, and per_core = min(N, ceil(N / cores) rounded up to a multiple of 64) is the number of values of `elements` the busiest core gets in the multi-core compare. The thresholds come from timing all three paths on 1,530 cases on a Wormhole N150:

- The multi-core compare stops at the first match and needs no compute kernel, so it is fastest for a single test value and for very little work.
- The SFPU path costs the same for every pair of value and test value, but compares 1,024 pairs at once, so it is fastest for few test values and many values per core.
- The lookup path's work grows with per_core + M instead of per_core × M, so it is fastest for more test values.
- Tensors in L1 can leave little L1 for the program. The buffers of the multi-core compare shrink with each core's share of `elements`, but the SFPU path needs 25 to 28 KB per core whatever the sizes, and the lookup path adds its table, so either could fail where the multi-core compare fits. With a tensor in L1, isin therefore always uses the multi-core compare. This applies to the tensors the device operation receives: an input copied to interleaved DRAM first (see [Pre-IsIn Transformations](#pre-isin-transformations)) picks its path by size, even though the original input stays in L1.

### Work Distribution

```
limit      = floor(0.8 × L1_size_per_core / (elements_bytes + test_elements_bytes + 4)), rounded down to a multiple of 64
rounds     = ceil(N / (cores × limit))       where N = number of values in elements, cores = cores in the compute grid
chunk      = ceil(N / (cores × rounds)), rounded up to a multiple of 64
chunks     = ceil(N / chunk)
test chunk = M rounded up to a multiple of 64 (at least 64), at most what fits in the rest of the L1 budget
                                             where M = number of values in test_elements
```

- `elements` is spread evenly over all cores of the compute grid (64 on a Wormhole N150). Most inputs need one round, so each core gets at most one chunk.
- A chunk is a multiple of 64 values, which keeps the byte offsets of every dtype aligned for the NoC. So an input of up to 64 values runs on one core, and a larger input uses up to one core per 64 values.
- A core holds one chunk of `elements`, one test chunk of `test_elements` and one chunk of the `uint32` output (4 bytes per value) in L1 at the same time. Together they take at most about 80% of L1, the budget the limit is computed from. On a Wormhole N150, the limit is 99,904 values for 4-byte dtypes, 149,888 for 2-byte dtypes and 199,872 for `uint8`.
- The test chunk takes the L1 the chunk leaves free, so `test_elements` usually fits in one test chunk, which a core reads once per chunk of `elements`.
- `split_work_to_cores` assigns whole chunks to cores, and cores are filled column by column, starting at core (0, 0).
- The number of cores depends only on the size of `elements`.

### Core Utilization Pattern

```
N = 250,000 int32 values, 64 cores (Wormhole N150) -> rounds = 1, chunk = 3,968 -> 64 chunks -> 64 cores

├── Core (0,0): chunk 0  -> elements[0       : 3,968  ]
├── Core (0,1): chunk 1  -> elements[3,968   : 7,936  ]
├── ...
├── Core (7,6): chunk 62 -> elements[246,016 : 249,984]
└── Core (7,7): chunk 63 -> elements[249,984 : 250,000]   (16 values)
```

## Core IsIn Algorithm

This section and [Kernel Architecture](#kernel-architecture) describe the multi-core compare. The other two paths are described in [SFPU Path](#sfpu-path) and [Lookup Path](#lookup-path).

### Compare Loop

The comparison is a double loop in the reader kernel (`isin_reader.cpp`, simplified):

```cpp
// The output chunk is prefilled with 0 (or with 0xFFFFFFFF when invert is set).
for (uint32_t i = 0; i < elements_chunk_size; ++i) {
    for (uint32_t j = 0; j < test_elements_chunk_size; ++j) {
        if (elements[i] == test_elements[j]) {
            output[i] = invert ? 0x00000000 : 0xFFFFFFFF;
            break;  // stop at the first match
        }
    }
}
```

- The search for a value stops at its first match. A value that is never found costs one comparison per test value.
- When `test_elements` is longer than one test chunk, the loop runs once per test chunk, and the early stop applies within each test chunk.

### How Values Are Compared

The kernel compares values as the C++ type that matches the dtype (`df_to_std` in `device/kernels/dataflow/isin_common.hpp`):

| Dtype | C++ type | Effect |
| --- | --- | --- |
| `int32`, `uint32` | `uint32_t` | Exact 32-bit equality. |
| `uint16`, `bfloat16` | `uint16_t` | Exact 16-bit equality. For `bfloat16` this compares bit patterns. |
| `uint8` | `uint8_t` | Exact 8-bit equality. |
| `float32` | `float` | Floating-point equality. Each comparison compiles to a call to a software routine (`__eqsf2`). |

## Kernel Architecture

### Reader-Writer Split Architecture

Each core runs two data-movement kernels and no compute kernel. They pass data through three dataflow buffers (DFBs), the Metal 2.0 replacement for circular buffers:

```
DRAM or L1                                one core
elements (flat)       --- chunk --->   elements DFB:      elements chunk        reader (NCRISC): reads,
test_elements (flat)  --- chunk --->   test_elements DFB: test_elements chunk   compares, fills the output DFB
output mask (flat)    <--- chunk ---   output DFB:        output chunk          writer (BRISC): writes it back
```

#### Reader Kernel Responsibilities

`isin_reader.cpp` runs on RISCV_1 (NCRISC). For each chunk of `elements` assigned to the core, it reads the chunk into the `elements` DFB, prefills the output chunk in the `output` DFB, reads `test_elements` chunk by chunk into the `test_elements` DFB and runs the compare loop on each, then hands the output chunk to the writer.

#### Writer Kernel Responsibilities

`isin_writer.cpp` runs on RISCV_0 (BRISC). It waits for each output chunk in the `output` DFB and writes it to the output tensor at the matching offset.

### Dataflow Buffer Management

| DFB | Holds | Size (one entry) |
| --- | --- | --- |
| `elements` | one chunk of `elements` | `chunk × elements_bytes` |
| `test_elements` | one test chunk of `test_elements` | `test chunk × test_elements_bytes` |
| `output` | one chunk of the `uint32` output | `chunk × 4` |

Each DFB has a single entry that holds one chunk, so there is no double buffering. The reader is both the producer and the consumer of the `elements` and `test_elements` DFBs; the `output` DFB passes each finished chunk from the reader to the writer. The sizes follow the chunk and test chunk lengths, which grow with the sizes of the inputs: small inputs use little L1, and together the DFBs take at most about 80% of L1.

### Program Caching

A call adds a new entry to the program cache when the size or dtype of an input changes, when `out` is passed, when the memory configuration of an input or of `out` changes, or when `invert` or `assume_unique` changes. The entry depends on the number of values, not on the shape: `[4, 25]` and `[100]` share it, although the helper operations of the 2-D call add entries of their own. The sizes of both inputs, the chunk and test chunk lengths and `invert` are compile-time kernel arguments, so new values of these also compile new kernels. The SFPU compute kernel is the exception: it takes the sizes at run time, so one compute binary serves every size. The tensors are bound to the kernels at each launch, so later calls with new data of the same sizes reuse the cached program. On a given device, the path depends only on the sizes, the dtype and the memory configurations, so a cache entry always uses the same path.

## SFPU Path

`IsInSfpuProgramFactory` (`isin_sfpu_program_factory.cpp`) runs three kernels on each core:

- **Reader** (`isin_sfpu_reader.cpp`, NCRISC): reads `elements` one tile of 1,024 values at a time, turns each value into a 32-bit key and writes the tile of keys to the `keys` DFB. For each tile it then reads all of `test_elements`, as keys, in pages of 1,024 into the `test_keys` DFB.
- **Compute** (`isin_sfpu_compute.cpp`): unpacks a tile of keys to the Dest registers. For every test key, the SFPU compares it with all 1,024 keys and sets a flag on each match. The flags then become the `0xFFFFFFFF` / `0` mask (the other way round with `invert`), which is packed to the `output` DFB.
- **Writer** (`isin_writer.cpp`, BRISC): writes each tile of the mask to the output tensor.

The tiles of `elements` are split evenly over the cores with `split_work_to_cores`. The `keys`, `test_keys` and `output` DFBs each have two entries of 4 KB (1,024 32-bit values), and a scratchpad of 1,024 values holds the raw values while they become keys, so the path needs 25 to 28 KB of L1 per core whatever the input sizes. A key is the value's bit pattern, widened to 32 bits; for `float32` and `bfloat16`, `-0.0` gets the key of `0.0`, and `NaN` gets a key that no test key has, so it never matches.

## Lookup Path

`IsInMapProgramFactory` (`isin_map_program_factory.cpp`) splits `elements` into chunks as the multi-core compare does (see [Work Distribution](#work-distribution)) and runs two kernels on each core:

- **Reader** (`isin_map_reader.cpp`, NCRISC): builds a table of the test values in a scratchpad, reading `test_elements` through a second scratchpad of up to 4,096 values. It then reads each chunk of `elements` into the `elements` DFB, looks up every value and fills the `output` DFB.
- **Writer** (`isin_writer.cpp`, BRISC): as in the multi-core compare.

| Dtypes | Table | Size |
| --- | --- | --- |
| `uint8` | Bitmap over all 256 values | 64 bytes |
| `uint16`, `bfloat16` | Bitmap over all 65,536 values | 8 KB |
| `int32`, `uint32`, `float32` | Hash set, at most half full | 2 × M slots of 4 bytes, rounded up to a power of 2 (at least 64), at most what the L1 budget leaves |

When the hash set cannot hold all of `test_elements`, it is built and searched one piece of `test_elements` at a time, for every chunk of `elements`. A value is looked up by its bit pattern, except that for `float32` and `bfloat16`, `-0.0` is looked up as `0.0` and `NaN` is never in the table, so it never matches.

## Performance Characteristics

- **The path sets the cost** (see [Strategy Selection](#strategy-selection)). On the multi-core compare, the work on a core grows with its share of `elements` × `M` (the number of values in `test_elements`). On the SFPU path it grows the same way but 1,024 values are compared at once. On the lookup path it grows with its share of `elements` + `M`.
- **On the multi-core compare, the data matters.** A value that is found early in `test_elements` is cheap; a value that is not found costs `M` comparisons. The SFPU and lookup paths do not stop early, so where the matches are does not matter there.
- **Every core gets an equal share.** `elements` is spread over all cores, at least 64 values per core on the multi-core compare and the lookup path, so the time follows the chunk of the busiest core. Inputs of up to 64 values run on a single core.
- **`float32` is several times slower on the multi-core compare** than the other dtypes. Its comparisons call a software routine instead of a single integer compare. The SFPU and lookup paths compare keys, so `float32` costs about as much as `int32` there.
- **Shape and layout affect transformation costs; memory placement affects transfers.** For the same flattened values, shape and layout do not change the comparison work, but tiled and multi-row inputs can require data-moving helper operations. DRAM versus L1 placement affects the kernel's input reads and output writes.
- **The first call with new sizes** compiles new kernels; see [Program Caching](#program-caching).

---

© Tenstorrent AI ULC 2026
