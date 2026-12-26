# Matmul Data Movement Tests

This test suite validates the data movement patterns required for matrix multiplication on Tenstorrent hardware. The tests do not perform actual matrix multiplication compute — they verify that the correct data arrives at the correct L1 memory location on every core.

The multiplication being modeled is:

```
out[M, N] = in0[M, K_total] x in1[K_total, N]
```

where `M`, `N`, and `K_total` are derived from the core grid dimensions and subblock sizes (see [Dimensions and Core Grid Mapping](#dimensions-and-core-grid-mapping) below).

Three variants are tested, covering different strategies for distributing input matrices across cores:

- **1D v1** (`test_matmul_1d.cpp`): Fixed sender, column 0 holds all `in0` data and multicasts it to every core in the same row. Row 0 of each column reads that column's `in1` slice from DRAM once and multicasts it down the column.
- **1D v2** (`test_matmul_1d_v2.cpp`): Rotating sender, `in0` K subblocks are distributed round-robin across columns, and each column takes turns multicasting its portion. Row 0 of each column reads that column's `in1` slice from DRAM once and multicasts it down the column.
- **2D** (`test_matmul_2d.cpp`): Rotating sender for both inputs — `in0` K subblocks are distributed round-robin across columns and multicast row-wise (same as 1D v2), while `in1` K subblocks are distributed round-robin across rows and multicast column-wise. No DRAM is used; all data is written to L1 by the host.

All three variants share test configurations defined in `test_matmul_common.hpp`. Each configuration runs as a 1D v1, 1D v2, and 2D test, producing 96 total test cases (32 per variant).

### Per-variant test IDs

Because all three variants share the same `MatmulTestConfig` list, a per-variant offset is added to `test_id` so that profiler output (CSVs, plots) from the three variants do not collide. The base IDs below (1000–1031) are the values in `test_matmul_common.hpp`; the actual IDs recorded in the profiler are shifted:

| Variant | Offset | ID range |
|---------|--------|----------|
| 1D v1   | +0     | 1000–1031 |
| 1D v2   | +100   | 1100–1131 |
| 2D      | +200   | 1200–1231 |

For example, the base config with `test_id = 1026` produces profiler entries `1026` (1D v1), `1126` (1D v2), and `1226` (2D) — one CSV/plot per variant. The offsets are defined as `MATMUL_{VARIANT}_TEST_ID_OFFSET` constants in `test_matmul_common.hpp` and applied at the top of each variant's `run_single_test`.

## Dimensions and Core Grid Mapping

A 2D grid of `R x C` Tensix cores is allocated, where:

- **R** (`num_subblocks_r_dim`) = number of **rows** of cores
- **C** (`num_subblocks_c_dim`) = number of **columns** of cores

Each core computes one subblock of the output matrix. The core at grid position `(r, c)` (0-indexed) is responsible for output subblock at row `r`, column `c`.

The full matrix dimensions are:

| Matrix | Rows | Columns | Description |
|--------|------|---------|-------------|
| **in0** | `R * subblock_r_dim` | `K * subblock_k_dim` | Left input matrix |
| **in1** | `K * subblock_k_dim` | `C * subblock_c_dim` | Right input matrix |
| **out** | `R * subblock_r_dim` | `C * subblock_c_dim` | Output matrix |

Here **K** (`num_subblocks_k_dim`) is the number of subblocks in the accumulation dimension. The subblock dimensions (`subblock_r_dim`, `subblock_c_dim`, `subblock_k_dim`) control how many pages each subblock contains.

### What each core needs

To compute its output subblock, core `(r, c)` needs:

- **in0**: The entire row `r` of the `in0` matrix — all `K` subblocks worth of data. This is the same for every core in the same row (columns 0 through C-1 all need the same in0 row data).
- **in1**: The column `c` slice of the `in1` matrix — the portion corresponding to its column index. This is the same for every core in the same column (rows 0 through R-1 all need the same in1 column data).

The `in0` data is distributed via NOC multicast across the row. In 1D, row 0 of each column reads that column's `in1` slice from DRAM once and multicasts it down the column; in 2D, the host places `in1` K subblocks in L1 across rows and the sender row multicasts them down the column. These two paths run concurrently on separate RISC-V processors (RISCV_0 for in0, RISCV_1 for in1).

## v1: Fixed Sender Methodology

In v1, column 0 is the sole sender for every row. All `in0` data is loaded into the first column of cores, and each column-0 core multicasts the complete data for its row to all other cores in that row.

### Host-side data placement

The host writes `in0` data to L1 of the **first column only**. For a grid with R rows:

```
Column 0, Row 0  <--  in0 row 0 data (all K subblocks for row 0)
Column 0, Row 1  <--  in0 row 1 data (all K subblocks for row 1)
...
Column 0, Row R-1 <-- in0 row R-1 data (all K subblocks for row R-1)
```

Columns 1 through C-1 receive no `in0` data from the host — they get it via multicast.

### On-device multicast (in0_kernel.cpp)

Each core determines if it is the sender by checking whether its physical X coordinate matches the first column:

```
is_sender = (my_x == physical_start_x)
```

**Sender (column 0):**
1. Waits for all C-1 receivers in the row to signal readiness (via `sender_sem`).
2. Multicasts the entire in0 row data from its L1 source address to the multicast output address on all cores in the row (`noc_async_write_multicast_loopback_src`).
3. Signals all receivers that data has arrived by multicasting `sender_valid_sem` into `receiver_sem` on every core.

**Receiver (columns 1 through C-1):**
1. Increments the sender's `sender_sem` via `noc_semaphore_inc` to signal readiness.
2. Waits for `receiver_sem` to be set to 1 by the sender's multicast.

**Special case — single column (C = 1):** When there is only one column, the sender uses a unicast self-write instead of multicast loopback, due to a known hardware limitation with single-core multicast.

### Example: R=3, C=4, K=2

```
Host writes to column 0 only:

     Col 0       Col 1       Col 2       Col 3
Row 0: [K0,K1] --> mcast --> [K0,K1]   [K0,K1]   [K0,K1]
Row 1: [K0,K1] --> mcast --> [K0,K1]   [K0,K1]   [K0,K1]
Row 2: [K0,K1] --> mcast --> [K0,K1]   [K0,K1]   [K0,K1]

After multicast: every core in the same row has identical in0 data.
```

## v2: Rotating Sender Methodology

In v2, the `in0` K subblocks are distributed across **all columns** using a round-robin assignment. Instead of one fixed sender per row, the sender rotates each K iteration, spreading the multicast workload evenly across cores.

### Host-side data placement (round-robin distribution)

For each row, the host assigns K subblock `k` to column `k % C`:

```
Column c holds K subblocks: { c, c + C, c + 2C, ... } for each row
```

Concretely, for row `r`, column `c` receives the following K subblocks in its L1 source buffer (in order):

```
K subblocks at indices: c, c+C, c+2C, ...  (while index < K)
```

### On-device K-loop (in0_kernel_v2.cpp)

The kernel iterates through all K subblocks. At each iteration `k`, the sender is column `k % C`:

```cpp
for (k = 0; k < K; k++) {
    sender_col = k % C;
    output_addr = mcast_output_base + k * k_subblock_size;

    if (my_col == sender_col) {
        // SENDER: multicast K subblock from local source to all cores in row
    } else {
        // RECEIVER: signal readiness to sender
    }
}
```

Each K subblock is written to a distinct offset in the output buffer (`output_addr = base + k * size`), so after all K iterations, every core in the row has the complete, correctly-ordered sequence `[K0, K1, K2, ..., K_{K-1}]`.

The sender maintains a `local_k_send_idx` counter that tracks which of its locally-held subblocks to send next. Since the subblocks were loaded in round-robin order by the host, sending them sequentially produces the correct global K index at each iteration.

### K-dimension partitioning scenarios

The relationship between K (number of K subblocks) and C (number of columns) determines how the multicast workload is distributed. Three key scenarios arise:

#### K < C: Some columns never send

When K < C, there are fewer K subblocks than columns. Only columns 0 through K-1 ever become the sender. The remaining columns participate only as receivers.

**Example: R=2, C=4, K=2**

```
Host placement (round-robin: column c gets K subblock c, c+4, c+8, ...):
  Column 0: holds K0        Column 2: holds nothing
  Column 1: holds K1        Column 3: holds nothing

K-loop (2 iterations):
  k=0: sender_col = 0%4 = 0  -->  Column 0 multicasts K0 to all 4 cores in row
  k=1: sender_col = 1%4 = 1  -->  Column 1 multicasts K1 to all 4 cores in row

Result: Every core has [K0, K1]. Columns 2 and 3 never sent anything.
```

#### K = C: Each column sends exactly once

When K equals C, each column holds exactly one K subblock and sends it during its corresponding iteration. This is the balanced case — every column contributes equally.

**Example: R=2, C=3, K=3**

```
Host placement:
  Column 0: holds K0
  Column 1: holds K1
  Column 2: holds K2

K-loop (3 iterations):
  k=0: sender_col = 0%3 = 0  -->  Column 0 multicasts K0
  k=1: sender_col = 1%3 = 1  -->  Column 1 multicasts K1
  k=2: sender_col = 2%3 = 2  -->  Column 2 multicasts K2

Result: Every core has [K0, K1, K2]. Each column sent exactly once.
```

#### K > C: Columns send multiple times

When K > C, the round-robin wraps around. Each column sends `ceil(K/C)` or `floor(K/C)` times depending on whether `K % C == 0`.

**Example: K evenly divisible — R=2, C=3, K=6**

```
Host placement:
  Column 0: holds K0, K3    (k=0 and k=3)
  Column 1: holds K1, K4    (k=1 and k=4)
  Column 2: holds K2, K5    (k=2 and k=5)

K-loop (6 iterations):
  k=0: Column 0 multicasts K0     k=3: Column 0 multicasts K3
  k=1: Column 1 multicasts K1     k=4: Column 1 multicasts K4
  k=2: Column 2 multicasts K2     k=5: Column 2 multicasts K5

Result: Every core has [K0, K1, K2, K3, K4, K5]. Each column sent exactly twice.
```

**Example: K not evenly divisible — R=2, C=3, K=5**

```
Host placement:
  Column 0: holds K0, K3    (2 subblocks)
  Column 1: holds K1, K4    (2 subblocks)
  Column 2: holds K2         (1 subblock)

K-loop (5 iterations):
  k=0: sender_col = 0  -->  Column 0 multicasts K0 (its 1st local subblock)
  k=1: sender_col = 1  -->  Column 1 multicasts K1 (its 1st local subblock)
  k=2: sender_col = 2  -->  Column 2 multicasts K2 (its 1st local subblock)
  k=3: sender_col = 0  -->  Column 0 multicasts K3 (its 2nd local subblock)
  k=4: sender_col = 1  -->  Column 1 multicasts K4 (its 2nd local subblock)

Result: Every core has [K0, K1, K2, K3, K4].
Column 0 sent 2 times. Column 1 sent 2 times. Column 2 sent 1 time.
```

### Why rotating sender matters

In v1, column 0 bears the entire multicast burden — it must send all K subblocks for its row. This creates a bottleneck at column 0, especially for large K values.

In v2, the multicast workload is spread across all columns. When K >= C, each column contributes approximately `K/C` multicasts. This distributes the NOC write traffic more evenly across the physical network, reduces congestion at a single sender, and allows each sender to use a smaller L1 source buffer (it only stores its own K subblocks, not the full row).

## in1 Path (1D v1 and v2)

The `in1` data movement is identical in both 1D variants. Row 0 of each column is the fixed sender: it reads that column's slice of `in1` from DRAM once, then multicasts the K subblocks down the column to the other rows.

### Host-side data placement

The host writes the complete `in1` matrix to a single DRAM bank. The `in1` data is laid out as a flat array partitioned by column:

```
DRAM:  [ column 0 slice | column 1 slice | ... | column C-1 slice ]
```

Each column slice has size `in1_pages_bytes / C` bytes.

### On-device DRAM read and column multicast (in1_kernel.cpp)

Each core receives its column's DRAM offset in `in1_per_core_dram_read_addr`, and only the row 0 sender uses it:

```
dram_read_addr = base_dram_addr + col_idx * per_core_read_size   // row 0 sender only
```

The row 0 core of each column issues one `noc_async_read` for the whole column slice into its L1 source buffer, then sends each K subblock to all cores in the column with `noc_async_write_multicast_loopback_src`. Every core in the column waits on `receiver_sem` for the sender's multicast. Cores in the same column therefore hold identical `in1` data, read from DRAM once per column instead of once per core.

## 2D: Rotating Sender for Both in0 and in1

The 2D variant (`test_matmul_2d.cpp`) extends the rotating sender approach to **both** input matrices. In the 1D variants, row 0 reads each column's `in1` slice from DRAM once and multicasts it down the column. In the 2D variant, the host places `in1` K subblocks in L1 round-robin across rows and each sender row multicasts its subblocks down the column, so all data movement is L1-to-L1 with no DRAM involvement.

### in0 path (row-wise multicast, RISCV_0)

The in0 data movement is identical to 1D v2: K subblocks are distributed round-robin across columns, and each column takes turns multicasting its portion across the row. See [v2: Rotating Sender Methodology](#v2-rotating-sender-methodology) above.

### in1 path (column-wise multicast, RISCV_1)

The in1 data movement mirrors the in0 rotating sender pattern, but operates along columns instead of rows:

- **Host-side placement**: For each column, the host distributes K subblocks round-robin across rows. Row `r` receives K subblocks at indices `{r, r+R, r+2R, ...}` for each column.
- **On-device K-loop** (`in1_kernel_2d.cpp`): At each iteration `k`, the sender is row `k % R`. The sender multicasts its K subblock to all cores in its column. After all K iterations, every core in the same column has the complete, correctly-ordered in1 data.

```cpp
for (k = 0; k < K; k++) {
    sender_row = k % R;
    output_addr = mcast_output_base + k * k_subblock_size;

    if (my_row == sender_row) {
        // SENDER: multicast K subblock from local source to all cores in column
    } else {
        // RECEIVER: signal readiness to sender
    }
}
```

The same K-vs-R partitioning scenarios apply (K < R, K = R, K > R), mirroring the K-vs-C behavior of the in0 path.

### NOC assignment

The two multicast paths run concurrently on separate RISC-V processors and separate NOCs:
- **RISCV_0 / NOC0**: in0 row-wise multicast
- **RISCV_1 / NOC1**: in1 column-wise multicast

NOC1 has reversed routing direction, so the in1 kernel swaps `start_y` and `end_y` when constructing multicast addresses.

### Example: R=3, C=4, K=2

```
in0 (row-wise multicast, same as 1D v2):
  Each row's K subblocks distributed across columns round-robin.
  k=0: column 0 multicasts K0 across row
  k=1: column 1 multicasts K1 across row

in1 (column-wise multicast):
  Each column's K subblocks distributed across rows round-robin.
  k=0: row 0 multicasts K0 down column
  k=1: row 1 multicasts K1 down column

After both K-loops complete: every core has all in0 data for its row
and all in1 data for its column.
```

### Why 2D matters

Both 1D and 2D multicast in1 down columns and read DRAM at most once per column. In 1D, row 0 holds the full column slice and is the fixed sender for all K subblocks. In 2D, the host writes the K subblocks to L1 round-robin across rows, so each row holds only its own subblocks and the sender rotates row by row (`k % R`). This spreads the in1 multicast workload and L1 source-buffer storage across rows instead of concentrating them on row 0, and removes the DRAM read entirely.

## Barrier Synchronization

Both RISCV_0 (in0 multicast) and RISCV_1 (in1 DRAM read or column multicast) execute a global barrier before starting data movement. This ensures all cores are ready before any multicast or DRAM read begins.

Each RISC processor has its own independent barrier using two semaphores:
- **Arrival semaphore**: Each core increments the coordinator's semaphore to signal it has reached the barrier.
- **Done semaphore**: The coordinator waits for all cores to arrive, then multicasts the done signal to all cores.

The coordinator is always the first matmul core (top-left corner of the grid).

## Verification

After program execution, the host reads back L1 memory from every core and verifies:

- **in0**: Each core's multicast output buffer contains the complete, correctly-ordered in0 data for its row. In v1, this is the data that column 0 multicast. In v2 and 2D, this is the reassembled sequence of K subblocks from the rotating senders.
- **in1**: Each core's output buffer matches the golden in1 data for its column. In 1D (v1 and v2), this is the column multicast output produced from the row-0 DRAM read. In 2D, this is the column-wise multicast output.

## Test Parameters

| Parameter             | Type         | Description |
|-----------------------|--------------|-------------|
| `test_id`             | `uint32_t`   | Base test case identifier (1000-1031). A per-variant offset is added at runtime: 1D v1 +0, 1D v2 +100, 2D +200. See [Per-variant test IDs](#per-variant-test-ids). |
| `start_logical_core`  | `CoreCoord`  | Top-left logical coordinate of the core grid. Default: (0,0). |
| `num_subblocks_r_dim` | `uint32_t`   | R — number of rows of cores. Default: 2. |
| `num_subblocks_c_dim` | `uint32_t`   | C — number of columns of cores. Default: 2. |
| `num_subblocks_k_dim` | `uint32_t`   | K — number of subblocks in the accumulation dimension. Default: 1. |
| `subblock_r_dim`      | `uint32_t`   | Pages per subblock in the R dimension. Default: 1. |
| `subblock_c_dim`      | `uint32_t`   | Pages per subblock in the C dimension. Default: 1. |
| `subblock_k_dim`      | `uint32_t`   | Pages per subblock in the K dimension. Default: 1. |
| `page_size_bytes`     | `uint32_t`   | Size of one page in bytes. Each variant sets it to 2048 in `run_single_test`. |
| `l1_data_format`      | `DataFormat` | Data format for moved data. Default: `Float16_b`. |
| `dram_bank_id`        | `uint32_t`   | DRAM bank that the row 0 cores read in1 from in the 1D variants. Default: 0. |

## Test Cases

All 32 configurations are defined in `test_matmul_common.hpp` and shared by 1D v1, 1D v2, and 2D.
Test names follow the pattern: `ID{id}_R{r}_C{c}_K{k}_sr{sr}_sc{sc}_sk{sk}_X{x}Y{y}_bank{b}` where `{id}` is the BASE id from the config. The actual profiler `test_id` has the per-variant offset added (see [Per-variant test IDs](#per-variant-test-ids)).

### Grid Shape Tests

| ID   | Grid (RxC) | K | Description |
|------|-----------|---|-------------|
| 1000 | 2x2       | 1 | Default 2x2 grid. |
| 1001 | 1x1       | 1 | Single core — sender multicasts to itself. |
| 1002 | 1x3       | 1 | Single row, 3-way multicast. |
| 1003 | 3x1       | 1 | 3 rows, single column — each row is its own sender. |
| 1004 | 3x2       | 1 | Non-square: 3 rows, 2 columns. |
| 1005 | 2x3       | 1 | Non-square: 2 rows, 3 columns. |
| 1006 | 4x4       | 1 | Large square grid. |
| 1007 | 6x6       | 2 | 36 cores, 6-way multicast per row, K=2. |
| 1008 | 1x8       | 1 | Maximum multicast fan-out (8 receivers). |
| 1009 | 8x1       | 4 | 8 independent single-column rows, deep K. |

### Non-Origin Start Tests

| ID   | Grid (RxC) | Start  | K | Description |
|------|-----------|--------|---|-------------|
| 1010 | 2x2       | (2,2)  | 1 | Grid offset to logical core (2,2). |
| 1011 | 3x5       | (2,3)  | 2 | Offset + large non-square grid. |

### K Dimension Tests

| ID   | Grid (RxC) | K | Description |
|------|-----------|---|-------------|
| 1012 | 2x2       | 2 | K=2, two multicast rounds (v2: each column sends once). |
| 1013 | 3x2       | 3 | K=3 with C=2 — v2: K > C, columns send multiple times. |

### Subblock Dimension Tests

| ID   | Grid (RxC) | Subblocks (r,c,k) | K | Description |
|------|-----------|--------------------|----|-------------|
| 1014 | 2x2       | 2,1,1              | 1  | Larger subblock in R. |
| 1015 | 2x2       | 1,2,1              | 1  | Larger subblock in C. |
| 1016 | 2x2       | 1,1,2              | 1  | Larger subblock in K. |
| 1017 | 2x2       | 2,2,2              | 2  | All subblocks=2, K=2. |
| 1018 | 2x2       | 4,4,4              | 2  | All subblocks=4, K=2. |
| 1019 | 2x6       | 3,2,2              | 3  | Mixed large subblocks, K=3, C=6. |

### Stress Tests

| ID   | Grid (RxC) | K | Subblocks (r,c,k) | Description |
|------|-----------|---|--------------------|-------------|
| 1020 | 4x4       | 4 | 2,2,2              | All dimensions exercised simultaneously. |
| 1021 | 1x6       | 3 | 3,2,2              | Single row, 6-way multicast, large data. |

### DRAM Bank Test

| ID   | Grid (RxC) | Bank | Description |
|------|-----------|------|-------------|
| 1022 | 2x2       | 1    | Reads in1 from DRAM bank 1 instead of 0. |

### K-vs-C Edge Case Tests (v2 specific)

These test the three key relationships between K and C that affect v2's rotating sender behavior:

| ID   | Grid (RxC) | K | Relationship | v2 Behavior |
|------|-----------|---|--------------|-------------|
| 1023 | 2x4       | 2 | K < C        | Only columns 0-1 send; columns 2-3 are always receivers. |
| 1024 | 2x3       | 3 | K = C        | Each column sends exactly once — balanced workload. |
| 1025 | 2x3       | 5 | K % C != 0   | Columns 0-1 send twice, column 2 sends once — uneven. |

### Subblock Sweep Tests (perf characterization)

These tests sweep subblock dimensions to characterize per-transaction bandwidth/latency on the in0 multicast path (1027, 1029), the in1 path (1028), or both (1030, 1031). All use a 4x4 grid except 1031, which uses a 7x8 grid (R=7, C=8).

| ID   | K | Sweep var | Sweep range | Held | Purpose |
|------|---|-----------|-------------|------|---------|
| 1026 | 4 | `subblock_k_dim` | {1, 2, 4, 8} | sub_r=4, sub_c=4 | K subblock size sweep — characterizes K-loop scaling. |
| 1027 | 8 | `subblock_r_dim` | {1, 2, 4, 8, 16, 32} | sub_c=1, sub_k=1 | R subblock size sweep — varies in0 transaction size; K-loop runs 8 iterations per sweep point. |
| 1028 | 8 | `subblock_c_dim` | {1, 2, 4, 8, 16, 32} | sub_r=1, sub_k=1 | C subblock size sweep — varies in1 per-core read size from DRAM. |
| 1029 | 1 | `subblock_r_dim` | {1, 2, 4, 8, 16, 32, 64, 128, 256} | sub_c=1, sub_k=1 | R subblock size sweep, **single transaction** (K=1). Lets each data point be a single multicast of `subblock_r * 2048` bytes (no K-loop overhead). Extends past 1027 to characterize multicast bandwidth as a function of single-transaction size. |
| 1030 | 8 | (sub_r, sub_c) 2D | sub_r ∈ {1, 2, 4, 8, 16}; sub_c ∈ {1, 2, 4, 8, 16} | sub_k=1 | 2D Cartesian sweep over (in0, in1) sizes, 25 sweep points. |
| 1031 | 8 | (sub_r, sub_c) 2D | sub_r ∈ {1, 2, 4, 8, 16}; sub_c ∈ {1, 2, 4, 8, 16} | sub_k=1 | 2D Cartesian sweep on a 7x8 grid (R=7, C=8), 25 sweep points. |

For 1029, 1030 and 1031 the kernel issues per-K-subblock transactions, so `Number of transactions` in the profiler equals K. For 1029 each sweep point is one transaction; for 1030 and 1031 each sweep point is K=8 transactions per core.

## Running the Tests

```bash
# Run all matmul tests (1D v1, 1D v2, and 2D)
./build/test/tt_metal/unit_tests_data_movement --gtest_filter="*Matmul*"

# Run only 1D v1 tests
./build/test/tt_metal/unit_tests_data_movement --gtest_filter="*Matmul1DSweep*"

# Run only 1D v2 tests
./build/test/tt_metal/unit_tests_data_movement --gtest_filter="*Matmul1DV2Sweep*"

# Run only 2D tests
./build/test/tt_metal/unit_tests_data_movement --gtest_filter="*Matmul2DSweep*"

# Run a specific test by ID (runs across all variants)
./build/test/tt_metal/unit_tests_data_movement --gtest_filter="*ID1000*"

# List all test names without running
./build/test/tt_metal/unit_tests_data_movement --gtest_filter="*Matmul*" --gtest_list_tests
```

## Performance Graphs

To generate performance graphs for the K subblock size sweep (base test ID 1026), use the following commands. Each must be run separately since they share the same profiler log file. The gtest fixture name selects which variant runs.

The gtest filter `ID1026` still refers to the base ID (from `test_matmul_common.hpp`), but the resulting CSV/plot is keyed by the offset-adjusted profiler ID: 1026 for 1D v1, 1126 for 1D v2, 1226 for 2D. So each variant produces a distinct output file.

```bash
# 2D matmul → profiler ID 1226, plot name "2D Matmul Test 1226 - ..."
pytest tests/tt_metal/tt_metal/data_movement/python/test_data_movement.py --gtest-filter="Test2DMatmul/ID1026" --plot --verbose-log

# 1D matmul → profiler ID 1026, plot name "1D Matmul Test 1026 - ..."
pytest tests/tt_metal/tt_metal/data_movement/python/test_data_movement.py --gtest-filter="Test1DMatmul/ID1026" --plot --verbose-log

# 1D V2 matmul → profiler ID 1126, plot name "1D V2 Matmul Test 1126 - ..."
pytest tests/tt_metal/tt_metal/data_movement/python/test_data_movement.py --gtest-filter="Test1DMatmulV2/ID1026" --plot --verbose-log
```

The R subblock size sweep (base test ID 1027) varies `subblock_r_dim` ∈ {1, 2, 4, 8, 16, 32} while holding the 4x4 grid, K=8, `subblock_k_dim`=1, and `subblock_c_dim`=1 fixed. Profiler IDs: 1027 (1D), 1127 (1D v2), 1227 (2D).

```bash
# 2D matmul
pytest tests/tt_metal/tt_metal/data_movement/python/test_data_movement.py --gtest-filter="Test2DMatmul/ID1027" --plot --verbose-log

# 1D matmul
pytest tests/tt_metal/tt_metal/data_movement/python/test_data_movement.py --gtest-filter="Test1DMatmul/ID1027" --plot --verbose-log

# 1D V2 matmul
pytest tests/tt_metal/tt_metal/data_movement/python/test_data_movement.py --gtest-filter="Test1DMatmulV2/ID1027" --plot --verbose-log
```

Graphs are saved to `tests/tt_metal/tt_metal/data_movement/data/<arch>/`.

## L1 Memory Layout Per Core

### v1
```
l1_base_address:                                  in0 source data (column 0 only)
l1_base_address + in0_size + 0x10:                in0 multicast output (all cores)
aligned64(l1_base + 2*(in0_size + 0x10)):         in1 DRAM read source (row 0 only)
in1_source + in1_size + 0x10:                     in1 multicast output (all cores)
align16(in1_output + in1_size):                   RISCV_0 barrier scratch (16 bytes)
align16(barrier_scratch_0 + 16):                  RISCV_1 barrier scratch (16 bytes)
```

### v2
```
l1_base_address:                                  in0 source data (this core's K subblocks)
l1_base_address + max_source_data + 0x10:         in0 multicast output (all K subblocks)
aligned64(mcast_output_end + 0x10):               in1 DRAM read source (row 0 only)
in1_source + in1_size + 0x10:                     in1 multicast output (all cores)
align16(in1_output + in1_size):                   RISCV_0 barrier scratch (16 bytes)
align16(barrier_scratch_0 + 16):                  RISCV_1 barrier scratch (16 bytes)
```

The `in1` DRAM read source address is aligned to 64 bytes so that the low address bits match the DRAM source address.

### 2D
```
l1_base_address:                              in0 source data (this col's K subblocks)
in0_source_end + 0x10:                        in0 multicast output (K * in0_k_sub_size)
in0_mcast_end + 0x10:                         in1 source data (this row's K subblocks)
in1_source_end + 0x10:                        in1 multicast output (K * in1_k_sub_size)
align16(in1_mcast_end):                       RISCV_0 barrier scratch (16 bytes)
align16(risc0_scratch + 16):                  RISCV_1 barrier scratch (16 bytes)
```

In the 2D variant, both in0 and in1 have separate source and multicast output regions in L1. No DRAM alignment is needed since all data movement is L1-to-L1.

## Notes

- All test cases use bfloat16 data format and a 2048-byte page size.
- For single-column grids (C = 1), the in0 kernel uses a unicast self-write instead of multicast loopback due to a known hardware limitation. Similarly, for single-row grids (R = 1), the in1 kernel (both 1D and 2D) uses a unicast self-write.
- Tests that request a grid exceeding the device's compute grid are skipped (`GTEST_SKIP`). On Quasar (7x4 compute grid with Tensix dispatch) these are IDs 1007, 1008, 1009, 1011 and 1031.
- Quasar has no legacy kernels, so there the same kernels run as a Metal 2.0 program (`kernels/*_2_0.cpp`, shared steps in `kernels/matmul_2_0.hpp`) with named arguments and bound semaphores. Quasar has one NOC, so both kernels use it.
- Barrier synchronization uses a coordinator-based polling pattern from `barrier_sync.hpp`, shared with other data movement test suites.
- This test suite uses the TT-Metal Mesh Device API with `UnitMeshFastDispatchFixture`, running on single-device unit meshes. The Mesh Device API only supports fast dispatch mode.
