# TTNN IsIn

## Overview

The TTNN IsIn operation, `ttnn.experimental.isin`, checks, for every value of an `elements` tensor, whether the same value appears anywhere in a `test_elements` tensor.

Both tensors are flattened: isin treats each of them as one 1-D list of values instead of processing rows independently.

## Brief Functional Description

The operation returns a mask with one value for each value of `elements`: True if the value is in `test_elements`, False otherwise, or the opposite with `invert=True`. The mask is a `uint32` tensor (`0xFFFFFFFF` for True, `0` for False) with the shape, layout and memory configuration of `elements` (unless `out` is given). The shape of `test_elements` does not matter; all of its values are used.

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

ttnn::Tensor mask =
    ttnn::experimental::isin(elements, test_elements, assume_unique, invert, optional_output_tensor);
```

### Universal Input/Output Support

The table below lists the tensor formats isin accepts for its inputs and can produce for its output. Dtypes are listed separately in [Supported dtypes](#supported-dtypes).

| Format | isin | Notes |
| --- | --- | --- |
| Interleaved DRAM inputs | ✓ | |
| Interleaved L1 inputs | Partly | Small tensors only; see [Usage Limitations](#usage-limitations). |
| Sharded inputs (height, width, block or ND; L1 or DRAM) | ✗ | Rejected; see [Usage Limitations](#usage-limitations). |
| `ROW_MAJOR` and `TILE` inputs | ✓ | `TILE` inputs are converted to row-major internally. |
| Two inputs with different layouts or memories | ✓ | |
| Output memory configuration chosen by the user | Partly | There is no `memory_config` argument. The output follows `elements`, unless a preallocated `out` is given; the result then uses the memory of `out`. |
| Sharded output | ✗ | |
| Output layout different from `elements` | ✗ | The returned tensor always has the layout of `elements`. |
| Preallocated output (`out=`) | Partly | Only a `uint32`, row-major, 1-D, interleaved tensor; see [Preallocated output](#preallocated-output-out). |

#### Supported dtypes

Both inputs must have the same dtype. The output is always `uint32`.

| Dtype | Supported | Notes |
| --- | --- | --- |
| `int32`, `uint32` | ✓ | |
| `uint16` | Partly | An input with more than one row is flattened with `ttnn.reshape`, which for `uint16` needs Wormhole B0 or Blackhole and enough free L1 for its reshape program; see the `ttnn.reshape` documentation. |
| `uint8` | ✓ | |
| `bfloat16` | ✓ | Compared by bit pattern: `-0.0` does not match `0.0`, and `NaN` matches a `NaN` with the same bits. |
| `float32` | ✓ | Compared as floating-point values: `-0.0` matches `0.0`, and `NaN` never matches. |
| `bfloat8_b`, `bfloat4_b` | ✗ | Rejected; see [Usage Limitations](#usage-limitations). |

#### Supported tensor shapes

- Any rank, including rank 0 (a single value). The two shapes are independent and need not be multiples of the tile size.
- `test_elements` may be empty. Every result is then False, or True with `invert=True`.
- `elements` may be empty. Nothing then runs on the device: the result is an empty `uint32` tensor with the shape, layout and memory configuration of `elements`, or `out` if it is given (see [Preallocated output](#preallocated-output-out)).

#### Preallocated output (`out`)

- `out` must be a `uint32`, row-major, 1-D, interleaved tensor with one value per value of `elements`, in DRAM or L1. It must not share storage with `test_elements`.
- For a non-empty `elements`, only the dtype of `out` is checked. With another shape or layout, `out` gets wrong values, and the write can overwrite memory past the end of `out`.
- If `elements` is 1-D and row-major, the returned tensor is `out` itself. Otherwise `out` holds the flat mask, and the returned tensor is `out` reshaped to the shape of `elements` (and converted to `TILE` if `elements` is tiled).
- If `elements` is empty, `out` must be an empty `uint32` tensor. It is returned as it is, without being reshaped.

### Usage Limitations

| Input | What happens | What to do instead |
| --- | --- | --- |
| Inputs with different dtypes | `elements.dtype: ..., test_elements.dtype: ..., they must be equal` | Convert one input with `ttnn.typecast`, if its values fit in the other dtype. |
| A sharded input | `Elements tensor is sharded` or `Test elements tensor is sharded`. DRAM-sharded inputs fail earlier, with `Input tensor must be in L1`. | Convert it to interleaved, for example with `ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)`. |
| A `bfloat8_b` or `bfloat4_b` input | `elements.dtype: BFLOAT8_B is not supported, supported dtypes are BFLOAT16, FLOAT32, INT32, UINT32, UINT16 and UINT8` (`BFLOAT4_B` for `bfloat4_b`) | Convert both inputs to `bfloat16` with `ttnn.typecast`. |
| A host or deallocated input | `Elements tensor is not on a device` or `Elements tensor's buffer is null`. For `test_elements`, the same messages start with `Test elements`. | Move it to the device with `ttnn.to_device`, and keep it allocated. |
| A Python number, list or `torch` tensor as an input, or an optional argument passed by position | `TypeError: ... incompatible function arguments` | Use `ttnn.from_torch(..., device=device)`, and pass `assume_unique`, `invert` and `out` by keyword. |
| An `out` that is not `uint32` | `Preallocated output should be of uint32 dtype` | See [Preallocated output](#preallocated-output-out). |
| An `out` with another shape or layout | No error: wrong values, and memory past `out` can be overwritten. | Use a 1-D row-major `out`. |
| An empty `elements` with an `out` that is not empty | `Preallocated output should be empty when elements is empty, got shape ...` | Pass an empty `uint32` `out`, or no `out`. |
| Inputs in L1 that are not small, or large tensors already in L1 | `Statically allocated dataflow buffers in program ... clash with L1 buffers` | Keep the inputs and other large tensors in DRAM. |
| A very large `elements` | `Out of Memory: ... DRAM buffer ... where each bank needs to store ...` | Call isin on smaller parts of `elements`. |
| `bfloat16` values `-0.0`, `0.0` or `NaN` | No error; they are compared by bit pattern, so `-0.0` does not match `0.0`, and `NaN` matches a `NaN` with the same bits. | If `-0.0` must match `0.0` and `NaN` must never match, create the tensors as `float32`. Converting `bfloat16` tensors with `ttnn.typecast` is not enough: on a Wormhole N150 it makes `-0.0` match `0.0`, but turns `NaN` into `inf`. |

Why the memory limits exist:
- **L1**: on every core it uses, isin reserves L1 for one chunk of each of its buffers (see [Work Distribution](#work-distribution)). Small inputs need little; the reservation grows with the sizes of the inputs, up to about 80% of L1. All L1 tensors that exist during the call must fit in the rest. A 1-D input, a flattened input and the mask are single pages, and a single page takes its whole size in every bank. For example, a 1-D `int32` `elements` of 171,000 values in L1 works, and 172,000 values fail.
- **DRAM**: for the same reason, the flattened inputs and the mask together must fit in one DRAM bank (about 1 GB on a Wormhole N150).

## Tensor Transformations

The host-side wrapper (`validate_inputs()`, `preprocess_isin_inputs()` and `process_isin_output()` in `isin.cpp`) checks and prepares the inputs before the device operation and restores the output afterwards. These steps are transparent to the user.

### Pre-IsIn Transformations

1. **Input checks**: both inputs must be device tensors with an allocated buffer, have the same dtype, and have a supported dtype (see [Usage Limitations](#usage-limitations)).
2. **Empty `elements`**: if `elements` has no values, the wrapper returns at once, and nothing runs on the device (see [Supported tensor shapes](#supported-tensor-shapes)).
3. **Chunk limit**: the largest chunk that fits in L1 (see [Work Distribution](#work-distribution)).
4. **Layout normalization**: each `TILE` input is converted to `ROW_MAJOR`, with one untilize operation per tiled input.
5. **Flattening**: each input with rank > 1 is reshaped to 1-D. For an input with a single row (for example `[1, 1, N]`) only the metadata changes. With more rows, a reshape operation copies the data.

### Post-IsIn Transformations

1. **Shape restoration**: unless `elements` is 1-D, the flat mask is reshaped to the shape of `elements`.
2. **Layout restoration**: if `elements` is in `TILE` layout, the mask is converted back to `TILE` with one tilize operation.

So a call with a non-empty `elements` runs between 0 and 6 helper operations around the IsIn device operation.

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

isin has a single program factory, `IsInProgramFactory`, so there is no strategy selection.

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

A call adds a new entry to the program cache when the size or dtype of an input changes, when `out` is passed, when the memory configuration of an input or of `out` changes, or when `invert` or `assume_unique` changes. The entry depends on the number of values, not on the shape: `[4, 25]` and `[100]` share it, although the helper operations of the 2-D call add entries of their own. The sizes of both inputs, the chunk and test chunk lengths and `invert` are compile-time kernel arguments, so new values of these also compile new kernels. The tensors are bound to the kernels at each launch, so later calls with new data of the same sizes reuse the cached program.

## Performance Characteristics

- **The work on a core grows with its share of `elements` × `M`** (the number of values in `test_elements`), because values are compared one pair at a time.
- **The data matters.** A value that is found early in `test_elements` is cheap; a value that is not found costs `M` comparisons.
- **Every core gets an equal share.** `elements` is spread over all cores, at least 64 values per core, so the time follows the chunk of the busiest core. Inputs of up to 64 values run on a single core.
- **`float32` is several times slower** than the other dtypes. Its comparisons call a software routine instead of a single integer compare.
- **Shape and layout affect transformation costs; memory placement affects transfers.** For the same flattened values, shape and layout do not change the comparison work, but tiled and multi-row inputs can require data-moving helper operations. DRAM versus L1 placement affects the kernel's input reads and output writes.
- **The first call with new sizes** compiles new kernels; see [Program Caching](#program-caching).

---

© Tenstorrent AI ULC 2026
