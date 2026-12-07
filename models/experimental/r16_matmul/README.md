# R16 matmul

`C[M, N] = A[M, K] @ B[K, N]`, tile layout, Wormhole B0. Launched with `ttnn.generic_op`.
A and B are each bfloat16 or bfloat8_b; C is bfloat16.

```python
from models.experimental.r16_matmul.r16_matmul import input_memory_configs, output_memory_config, r16_matmul

a_cfg, b_cfg = input_memory_configs(device, M, N, K)   # L1, strips on their senders
a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=a_cfg)
b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=b_cfg)
c = r16_matmul(a, b, math_fidelity=ttnn.MathFidelity.HiFi2, memory_config=output_memory_config(device, M, N, K))
```

- Any memory config works. The sharded configs above move the least data.
- bfloat8_b operands halve the bytes moved and unpacked. LoFi needs them to run near the FPU rate.
- `fp32_dest_acc_en=True` accumulates in float32. Pass it to the three config helpers too.

## Algorithm

### Compute: rank-16 slab update

`MVMUL` does `Dst[8x16] += SrcB[8x16] @ SrcA[16x16]`. SrcA and SrcB hold 4 faces (16x16) each.

| | Stock `matmul_block` | R16 |
|---|---|---|
| SrcB holds | one A tile: 2 row halves x 2 k halves | A slab: 4 A faces of one k half (2 row tiles) |
| SrcA holds | one B tile: 2 k halves x 2 column halves | B slab: 4 B faces of the same k half (2 column tiles) |
| Useful face products per Src pair | 8 of 16 | 16 of 16 |
| MVMUL per Src pair, per phase | 16 | 32 |
| Src rows unpacked per MVMUL | 4 to 8 | 2 (reuse), 2.5 to 4 (stream) |
| Push per k step | several, per tile | 2 instructions per combo and phase (reuse), 1 MOP per row pair (stream) |

- A core's region is cut into Dst blocks of `2G x 2C` tiles.
- `G * C <= 4` for a bfloat16 Dst (16 tiles), `<= 2` for a float32 Dst (8 tiles).
- Dst accumulates all of K. Each block is packed once. No spill, no reload.
- Bank handoff uses the hardware flip bits. No semaphores between unpack and math.
- Flip bits ride on the last MVMUL of a combo. No extra FPU cycles.
- Unpack, bfloat16: ADC counters step through the strip in tensor order. No re-layout.
- Unpack, bfloat8_b: one frame per tile, because exponents and mantissas are indexed apart.
  - Frame = strip base + tile offset in the unpacker's offset register.
  - The slab program writes the offset from a GPR (`WRCFG`) and steps it (`ADDDMAREG`).
  - Still one replay per slab; the kernel pushes 3 instructions per slab either way.

Two schedules:

| | Reuse | Stream |
|---|---|---|
| Block | 4x4 tiles (`G = C = 2`) | 2 rows x 2, 4 or 8 tiles (`G = 1`) |
| Loaded at once | 2 A slabs and 2 B slabs: both banks of both Src registers | 1 A slab, B slabs pass through |
| Unpacks per k step | each slab once: 4 | `1 + C` |
| Src rows per MVMUL | 2 | `2 * (1 + C) / C` |
| Combo order | (a0 b0) (a0 b1) (a1 b1) (a1 b0) | row pair by row pair |

- Stream blocks take one row pair, never more.
  - Rows of A are then used block after block: a block starts on a part of the A strip.
  - Its result is written while the next blocks are computed.
  - Tall regions on DRAM: 34 to 46 TFLOP/s for 2048x512x1024 against blocks of 4 row pairs.
- A block has 1, 2 or 4 combos; Dst cannot be stepped in thirds.
- Reuse: A slabs are a two-bank FIFO on SrcB.
- Reuse: b0 stays in its SrcA bank for the first and the last combo.
- The unpacker skips b0's bank: the FPU releases it, the unpacker re-validates it unwritten.
- First halves of a k step (a0, b0) load during the previous step.
- Tail: the last k steps of a block run row pair by row pair.
  - a0's two combos finish first; their 8 tiles are packed while a1's two combos finish.
  - Dst returns to a row pair's first combo with the carriage-return register.
  - A row pair alone loads 3 slabs per 2 combos, so the tail is short: as long as that pack.
  - Off for LoFi with a bfloat16 operand, where slab loads are the limit.

### Data movement

- A core owns `2R x 2P` tiles of C. It needs an A strip and a B strip.
- Cores of a region row share an A strip. Cores of a region column share a B strip.
- Region (y, x) runs on core (x, y) when the regions fit the 8x8 grid.
  - A strip group is then one core row or column: one sender, the strip read once.
  - A plan that does not fit fills the grid row-major; strip groups fall apart, strips are read again.
- Plan choice: the fitting plan with the most cores.
  - A plan that does not fit is taken only with more than twice the cores.
  - Measured on DRAM: up to twice the cores, the plan that does not fit is still slower.
- The plan depends on where the operands are.
  - Sharded operands: regions of any width, and always a plan that fits the grid.
    - N of 1536, 2560, 3072 or 4096 gets 8 region columns.
    - Thin shapes (2048x128) run on fewer cores, with no reads.
  - Unsharded operands: regions 2, 4 or 8 tiles wide, unless a wider plan was measured faster.
    - That depends on K and on the fidelity, so the plan does too.
    - Only the wider plan fits the grid (N of 2560 to 4096): taken while its read cost is
      low enough. The limit rises with K, and at HiFi3 and HiFi4.
    - Both fit (N of 1536, 64 against 48 cores): the 64 cores with regions up to 4 tiles tall,
      or once K times the fidelity phases reaches 2048.
    - Measured on DRAM, 173 cases: within 0.2% of the better plan on average, 4.7% at worst.
  - `r16_matmul` takes the sharded plan when a tensor is placed as the config helpers ask.
- Each strip has one sender. It multicasts the strip once: A on NoC 0, B on NoC 1.
- Strips go out row block by row block (A) and column block by column block (B).
- Receivers hold whole strips, so nothing back-pressures.
- Compute starts on the first chunk. Movement and compute overlap.
- Sharded inputs: the sender owns the strip, sends from it and computes from it in place.
- Sharded output: results are packed into the output tensor. Nothing is written.
- Other inputs (DRAM, or interleaved in L1): the sender's core reads the strip, chunk by chunk.
  - Both data-movement kernels of that core read it, each on its own NoC.
  - B is read on NoC 0 only. Its sender then multicasts on NoC 1 in one transaction.
  - A is read on NoC 1 as far as that NoC carries (35% of all tiles from DRAM), the rest on NoC 0.
  - Two chunks are kept on their way. A chunk is multicast once both shares have landed.
- Output to DRAM, 16-tile blocks: cores of a grid column write in turns, one unicast channel per bank.
  - Blocks of 4 or 8 tiles are written by all cores at once: a turn costs more than it saves.
- Output to DRAM, a tile row of C a multiple of the 12 banks (N of 1536, 3072):
  - A tile's bank then follows from its column alone.
  - Region columns start with different column blocks, so that they write different banks.
  - The B strip, compute and the writer of a region column all follow that order.
- The chunk count follows the data through the same NoC command buffer.

Relay mode, for regions 2 tiles tall and 8 wide (`input_memory_configs(..., relay=True)`):

- There the B strip is 4x the A strip, and a core can take one multicast per NoC.
- B is sharded in two halves per region column, on rows 0 and 7 of the column.
- Each half has its own sender and its own NoC; both include the sender (loopback).
- A is passed core to core along the row by unicast writes, on the NoC the row's B sender leaves free.
- Unicast uses another channel class, so it shares a core's link with the multicast.
- Opt-in: it helps where delivery was the limit and costs start-up time where it was not.

## Roofline

Per core, useful FLOPs, 1 GHz. `python models/experimental/r16_matmul/roofline.py --m 1024 --n 1024 --k 1024`

| Limit | Rule |
|---|---|
| FPU | 4.096 / phases TFLOP/s (1 MVMUL per cycle, 2048 MAC each) |
| Unpack | 64 B/cycle from L1, shared by both unpackers; needs `rows_per_MVMUL * 32 B / phases` per cycle |
| NoC | larger strip stream at the multicast rate (25 B/cycle linked, 16 unlinked) |

64 cores, FPU roof: 262 / 131 / 87.4 / 65.5 TFLOP/s for LoFi / HiFi2 / HiFi3 / HiFi4.

## Results

WH n150, 64 cores, device kernel duration from the profiler, median of 5 warm runs.

### Against `ttnn.matmul`, best configuration on each side

`perf/compare_stock.py`: one harness, DEVICE KERNEL DURATION, same dtype, fidelity and Dst format.
`ttnn.matmul` is swept over its 2D multicast program config (in0_block_w, subblock, packer_l1_acc).
All numbers are TFLOP/s. bfloat16 Dst:

| Shape (MxNxK) | Fidelity | FPU roof | Stock default, DRAM | Stock best, DRAM | Stock best, L1 | R16, DRAM | R16, L1 |
|---|---|---|---|---|---|---|---|
| 1024x1024x1024 | HiFi4 | 65.5 | 28.8 | 30.9 | 50.1 | 42.4 | 62.5 |
| 1024x1024x1024 | HiFi3 | 87.4 | 30.5 | 31.6 | 58.2 | 46.5 | 82.0 |
| 1024x1024x1024 | HiFi2 | 131.1 | 31.5 | 32.4 | 66.5 | 50.7 | 117.8 |
| 1024x1024x1024 | LoFi | 262.1 | 32.3 | 32.8 | 70.0 | 50.8 | 152.5 |
| 2048x2048x512 | HiFi4 | 65.5 | 20.7 | 26.4 | 53.3 | 49.9 | 62.7 |
| 2048x2048x512 | HiFi2 | 131.1 | 23.6 | 26.9 | 70.5 | 56.1 | 119.2 |
| 2048x2048x512 | LoFi | 262.1 | 24.8 | 27.5 | 71.0 | 54.7 | 161.2 |
| 512x2048x1024 | HiFi4 | 65.5 | 27.9 | 28.8 | 41.1 | 40.8 | 61.4 |
| 512x2048x1024 | HiFi2 | 131.1 | 27.9 | 28.6 | 42.0 | 45.6 | 102.9 (relay) |

| R16 / best stock | HiFi4 | HiFi3 | HiFi2 | LoFi |
|---|---|---|---|---|
| L1, 1024x1024x1024 | 1.25x | 1.41x | 1.77x | 2.18x |
| L1, 2048x2048x512 | 1.18x | - | 1.69x | 2.27x |
| L1, 512x2048x1024 | 1.49x | - | 2.45x | - |
| DRAM, 1024x1024x1024 | 1.38x | 1.47x | 1.58x | 1.55x |
| DRAM, 2048x2048x512 | 1.89x | - | 2.08x | 1.99x |
| DRAM, 512x2048x1024 | 1.43x | - | 1.58x | - |

bfloat8_b operands (`--bfp8 ab`), bfloat16 result, L1:

| Shape (MxNxK) | Fidelity | FPU roof | Stock best | R16 | R16 / stock | R16 % of roof |
|---|---|---|---|---|---|---|
| 1024x1024x1024 | LoFi | 262.1 | 98.8 | 222.1 | 2.25x | 85% |
| 1024x1024x1024 | HiFi2 | 131.1 | 87.4 | 120.4 | 1.38x | 92% |
| 2048x2048x512 | LoFi | 262.1 | 110.0 | 221.3 | 2.01x | 84% |
| 2048x2048x512 | HiFi2 | 131.1 | 93.7 | 120.8 | 1.29x | 92% |
| 512x2048x1024 | LoFi | 262.1 | 68.7 | 185.5 (relay) | 2.70x | 71% |
| 512x2048x1024 | HiFi2 | 131.1 | 67.4 | 117.2 | 1.74x | 89% |

- DRAM, bfloat8_b: 1.60x, 1.97x to 2.06x, and 1.38x for the three shapes.

Relay mode against the normal placement, 512x2048x1024, L1:

| Operands | Fidelity | Normal | Relay | Change |
|---|---|---|---|---|
| bfloat8_b | LoFi | 159.4 | 185.5 | +16% |
| bfloat8_b | HiFi2 | 117.2 | 110.7 | -6% |
| bfloat16 | LoFi | 100.6 | 110.6 | +10% |
| bfloat16 | HiFi2 | 99.7 | 102.9 | +3% |
| bfloat16 | HiFi4 | 61.4 | 58.5 | -5% |

- With the NoC out of the way (operands preloaded) the first row would reach about 216.
- Only B as bfloat8_b, LoFi: 176 (1024x1024x1024) and 193 (2048x2048x512) TFLOP/s.
- LoFi results equal `ttnn.matmul` bit for bit on the same DRAM or L1 tensors.

float32 Dst (`--fp32`), L1:

| Shape (MxNxK) | Fidelity | Stock best | R16 | R16 / stock |
|---|---|---|---|---|
| 1024x1024x1024 | HiFi3 | 51.6 | 80.7 | 1.56x |
| 1024x1024x1024 | HiFi2 | 55.0 | 104.4 | 1.90x |
| 2048x2048x512 | HiFi3 | 51.9 | 79.8 | 1.54x |
| 2048x2048x512 | HiFi2 | 53.7 | 110.6 | 2.06x |
| 512x2048x1024 | HiFi3 | 38.5 | 80.6 | 2.10x |

- L1 for stock: in0 block-sharded, in1 interleaved, output block-sharded.
- L1 for R16: in0 height-sharded, in1 width-sharded, output block-sharded.
- Stock is far faster on L1 than on DRAM. Compare against its L1 numbers.
- DRAM: both ops are bound by reading and writing DRAM; fidelity matters little.
- Interleaved L1 operands and output, R16: 61 (LoFi), 58 (HiFi2), 44 (HiFi4) for 1024x1024x1024.
- Tall, 2048x512x1024 on DRAM: R16 46.6 (HiFi2), 37.3 (HiFi4); best stock 22.1 and 22.0.
- Shapes that are not multiples of 512, or thin, R16 at HiFi2 (TFLOP/s):

| Shape (MxNxK) | Cores | DRAM | L1 sharded |
|---|---|---|---|
| 768x768x512 | 36 | 24.5 | 61.5 |
| 768x1024x512 | 48 | 30.2 | 81.8 |
| 1280x1280x256 | 25 | 21.0 | 43.1 |
| 640x640x512 | 25 | 18.7 | 42.9 |
| 256x1024x1024 | 32 | 22.8 | 45.9 |
| 1024x256x1024 | 32 | 22.5 | 47.1 |
| 384x384x1024 | 36 | 19.6 | 45.5 |
| 1536x1536x256 | 48 / 64 | 26.4 | 88.9 |
| 512x1536x1024 | 64 | 37.7 | 96.4 |
| 1024x2560x256 | 64 | 25.8 | 90.0 |
| 3072x3072x256 | 64 | 32.4 | 114.2 |
| 1024x4096x256 | 64 | 29.7 | 110.2 |
| 2048x4096x256 | 64 | 34.0 | 113.8 |
| 2048x128x512 | 64 / 16 | 7.6 | 23.2 |

- Two core counts: the DRAM plan and the sharded plan differ.
- Run-to-run spread is under 3% on both sides (min and max are in the tool output).
- Not swept for stock: other grids, 1D multicast, sharded in1, in1 in DRAM with in0 in L1.

### Accuracy

rms error against float32 torch, 2048x2048x512, 14 seeds:

| Config | rms error | Wrong elements (off by > 12) |
|---|---|---|
| HiFi4, bfloat16 Dst | 0.329 | 0 of 59M |
| HiFi2, float32 Dst | 0.099 | 0 of 59M |
| HiFi3, float32 Dst | 0.038 | 0 of 59M |
| HiFi4, float32 Dst | 0.038 | 10 of 59M |

- Error comes mostly from rounding in a bfloat16 Dst, not from fidelity.
- HiFi3 with a float32 Dst is 8.6x more accurate than HiFi4 with a bfloat16 Dst, and faster.
- PCC at 1024x1024x1024: bfloat16 Dst 0.99983; float32 Dst 0.99999.
- Stock HiFi4 with `packer_l1_acc=True` and a bfloat16 Dst: 0.99997.
- HiFi4 with a float32 Dst is not safe on this hardware. See Hardware findings.

### Kernel alone (operands preloaded, `--preload`)

| Dst block | HiFi4 | HiFi3 | HiFi2 | LoFi |
|---|---|---|---|---|
| 4x4 tiles (reuse), 1 core | 99.5% | 99.3% | 99.0% | 78.0% |
| 4x4 tiles (reuse), 64 cores at once, median | 99.5% | - | 99.0% | 77.7% |
| 2x8 tiles (stream, C=4), 1 core | - | - | 98.8% | 71.4% |
| 4x4 tiles (reuse), A and B bfloat8_b, 1 core | - | - | 99.2% | 98.4% |
| 4x4 tiles (reuse), only B bfloat8_b, 1 core | - | - | 99.1% | 98.3% |
| 4x4 tiles (reuse), only A bfloat8_b, 1 core | - | - | 99.0% | 88.7% |
| 2x8 tiles (stream, C=4), A and B bfloat8_b, 1 core | - | - | - | 98.0% |
| 2x4 tiles (stream, C=2), float32 Dst, 1 core | - | 98.4% | 97.5% | - |

FPU utilisation = MVMUL count / cycles. The hardware FPU counter matches the MVMUL count exactly.

### Against `ttnn.experimental.minimal_matmul`

`perf/compare_stock.py --minimal`: the same harness. minimal_matmul is searched over its block
sizes, output subblock and Dst sync; bfloat16 Dst. It takes interleaved tensors, so R16 is shown
on interleaved L1 as well as on its sharded placement. TFLOP/s, single runs:

| Shape (MxNxK) | Fidelity | Minimal, DRAM | R16, DRAM | Ratio | Minimal, L1 | R16, L1 interleaved | Ratio | R16, L1 sharded |
|---|---|---|---|---|---|---|---|---|
| 1024x1024x1024 | HiFi4 | 36.0 | 41.7 | 1.16x | 38.0 | 44.2 | 1.16x | 62.6 |
| 1024x1024x1024 | HiFi3 | 36.7 | 45.4 | 1.24x | 38.2 | - | - | 82.1 |
| 1024x1024x1024 | HiFi2 | 37.0 | 50.0 | 1.35x | 38.8 | 58.7 | 1.51x | 118.1 |
| 1024x1024x1024 | LoFi | 37.7 | 50.6 | 1.34x | 39.2 | 60.6 | 1.55x | 153.4 |
| 2048x2048x512 | HiFi4 | 32.8 | 50.0 | 1.52x | 35.6 | 50.6 | 1.42x | 62.7 |
| 2048x2048x512 | HiFi2 | 37.8 | 55.8 | 1.48x | 42.5 | 57.3 | 1.35x | 119.3 |
| 2048x2048x512 | LoFi | 39.0 | 57.1 | 1.47x | 44.6 | 58.3 | 1.31x | 161.7 |
| 512x2048x1024 | HiFi4 | 30.0 | 41.1 | 1.37x | 28.1 | - | - | 61.5 |
| 512x2048x1024 | HiFi2 | 30.9 | 45.9 | 1.48x | 28.9 | 53.3 | 1.84x | 103.5 |
| 2048x512x1024 | HiFi2 | 31.5 | 44.4 | 1.41x | 26.8 | 54.1 | 2.02x | 100.1 |
| 768x768x512 | HiFi2 | 21.7 | 24.6 | 1.13x | 23.2 | 28.3 | 1.22x | 61.6 |
| 1536x1536x256 | HiFi2 | 21.8 | 25.6 | 1.18x | 25.7 | 28.5 | 1.11x | 89.0 |
| 1024x3072x256 | HiFi2 | 23.6 | 26.2 | 1.11x | 27.5 | 33.9 | 1.23x | 108.3 |
| 3072x3072x256 | HiFi2 | 24.2 | 32.1 | 1.33x | - | - | - | 114.2 |
| 1024x4096x256 | HiFi2 | 24.7 | 29.8 | 1.20x | 27.6 | 32.4 | 1.17x | 110.4 |
| 2048x4096x256 | HiFi2 | 25.5 | 33.4 | 1.31x | - | - | - | 113.7 |

Back to back (`perf/soak.py --minimal`), TFLOP/s:

| Case | Minimal | R16, same placement | Ratio | R16, L1 sharded |
|---|---|---|---|---|
| 1024x1024x1024 HiFi2, DRAM | 34.3 | 47.8 | 1.39x | 91.6 |
| 1024x1024x1024 HiFi4, DRAM | 30.0 | 35.9 | 1.20x | 47.9 |
| 2048x2048x512 HiFi2, DRAM | 35.7 | 53.0 | 1.48x | 100.3 |
| 2048x2048x512 HiFi4, DRAM | 27.5 | 41.8 | 1.52x | 49.8 |
| 3072x3072x256 HiFi2, DRAM | 23.3 | 31.6 | 1.36x | 97.7 |
| 1024x1024x1024 LoFi, L1 interleaved | 38.0 | 59.6 | 1.57x | 129.8 |
| 1024x1024x1024 HiFi2, L1 interleaved | 36.2 | 54.3 | 1.50x | 91.6 |
| 1024x1024x1024 HiFi4, L1 interleaved | 30.6 | 38.1 | 1.25x | 47.9 |
| 2048x2048x512 HiFi2, L1 interleaved | 39.1 | 53.0 | 1.36x | 100.3 |

- Same placement: R16 is 1.11x to 2.02x minimal_matmul in single runs, 1.20x to 1.57x back to back.
- R16's sharded placement has no counterpart there: 1.65x to 4.7x against its best of either.
- minimal_matmul is the more accurate at long K: it adds up its K blocks in L1.
  - PCC against torch 0.99996 to 1.00000; R16 0.99983 to 0.99998.
- It beats `ttnn.matmul` on DRAM (21.7 to 39.0 against 14.5 to 32.8), not `ttnn.matmul` on sharded L1.
- It also has bias, activation and batch, which R16 does not.
- Its search goes one knob at a time; every combination was run for two cases (304 candidates)
  and came within 3% of it.
- 3072x3072x256 and 2048x4096x256 on L1: no minimal_matmul blocking ran.

### Sustained load (`perf/soak.py`)

All other figures are single runs at the full 1000 MHz AI clock. Back to back on 64 cores,
TFLOP/s, against `ttnn.matmul` in its best single-run configuration (`--stock`):

| Case | Stock | R16 | R16 / stock | Single-run ratio |
|---|---|---|---|---|
| 1024x1024x1024 LoFi, L1 | 67.8 | 129.8 | 1.91x | 2.18x |
| 1024x1024x1024 HiFi2, L1 | 59.0 | 91.6 | 1.55x | 1.78x |
| 1024x1024x1024 HiFi4, L1 | 39.0 | 47.9 | 1.23x | 1.24x |
| 2048x2048x512 LoFi, L1 | 66.3 | 147.4 | 2.22x | 2.27x |
| 2048x2048x512 HiFi2, L1 | 60.2 | 100.3 | 1.67x | 1.69x |
| 2048x2048x512 HiFi4, L1 | 40.1 | 49.8 | 1.24x | 1.18x |
| 512x2048x1024 HiFi2, L1 | 40.3 | 81.3 | 2.02x | 2.48x |
| 2048x512x1024 HiFi2, L1 | 58.8 | 78.4 | 1.33x | 1.46x |
| 1024x3072x256 HiFi2, L1 | 46.4 | 97.4 | 2.10x | 2.15x |
| 3072x3072x256 HiFi2, L1 | 47.9 | 97.7 | 2.04x | 1.96x |
| 2048x4096x256 HiFi2, L1 | 51.6 | 99.4 | 1.93x | 1.85x |
| 1024x1024x1024 HiFi2, DRAM | 30.9 | 47.8 | 1.55x | 1.56x |
| 1024x1024x1024 HiFi4, DRAM | 27.7 | 35.9 | 1.30x | 1.35x |
| 2048x2048x512 HiFi2, DRAM | 26.4 | 53.0 | 2.01x | 2.12x |
| 2048x2048x512 HiFi4, DRAM | 24.9 | 41.8 | 1.68x | 1.91x |
| 3072x3072x256 HiFi2, DRAM | 16.0 | 31.6 | 1.98x | 1.96x |

- Sustained: a trace of 100 runs replayed for 20 s, gaps between runs included. L1: sharded.
- Launch rate: a run on 64 cores can repeat every 6 us; `ttnn.matmul` needs 10 to 14 us.
  - The cores of a program are one core range per rectangle. A range of its own for every
    core costs 33 us a launch, and then R16 only matches stock on runs shorter than that.
- Power limit: the board holds about 100 W by lowering the AI clock, for both ops.
  - It is what keeps sustained HiFi2 and HiFi4 below the single runs.
  - 1024x1024x1024 L1: HiFi2 91.6 against 118, clock 837 MHz; HiFi4 47.9 against 62.5, 809 MHz.
- Launched from the host instead of a trace: 380 us per run, 5.6 TFLOP/s.
- Long runs, 1024x1024x1024 L1, no output mismatch in any:
  - HiFi4, 10 minutes: 10.07M runs, 100,746 outputs checked.
  - LoFi, 5 minutes at 129.3 TFLOP/s: 10.02M runs. HiFi2, 5 minutes at 89.8: 8.05M runs.
  - A checked output equals the first output of the same operands bit for bit.
  - Temperature settles at 57 to 62 C (limit 75 C); at most 135 A.

### Where the rest goes

1024x1024x1024, LoFi, bfloat8_b, sharded: 9.7K cycles, 8.2K of them MVMUL.

| Part | Cycles | Cause |
|---|---|---|
| First kernel start to sender kernel start | 390 | firmware starts BRISC and NCRISC kernels last |
| Sender kernel start to first MVMUL | 610 | route reservation 110, first chunk 174, count, relay, unpack |
| Spread of the go signal over cores | up to 165 | the last core to start ends last |
| Math, beyond the MVMUL count | 90 | operand waits, slower tail steps |
| Pack after the last MVMUL | 254 | second row pair, 8 tiles at the packer rate |

- Cycle counts per core are taken from that core's own go signal.
- The math thread's init is no longer on this path: 869 cycles before, 50 now.
- The go signal reaches grid column 0 about 100 cycles after column 1; A owners sit in column 0.
- LoFi, bfloat16, reuse: unpack-bound. 64 B per MVMUL needed, 64 B/cycle available, less set-up time.
- LoFi, bfloat16, 64 cores: also NoC-bound. A core needs 64 B/cycle, two NoCs bring 50.
- 512x2048x1024: NoC-bound. The B strip is 4x the A strip and uses one NoC.
  - bfloat8_b lifts it for HiFi2. Relay mode lifts part of it for LoFi.
  - Relay mode: a chain hop shares its link with a B multicast and gets about half of it.
  - So a hop costs about 400 cycles (bfloat16); the last core of a row starts 1.9K to 2.6K late.
  - Relay mode: one NoC carries half of B and all of A, the other half of B alone.

## Hardware findings

- `UNPACR` sees a `WRCFG` only from two instructions behind it. One gave the old value.
  - The ISA doc says one instruction suffices; the LLK also uses two.
- The unpacker offset shares its config word with format fields: write the upper half as 0.
- A kernel that moves the unpacker offsets must zero them at its end.
  - Left set, `ttnn.matmul` on those cores returns wrong data until a reset or a clean run.
- An instruction names address-mode slots 0-3 only; slots 4-7 need the bias bit or `ADDR_MOD_SET_Base`.
- Dst carriage return: `SETRWC` with C_TO_CR marks the current row, `INCRWC` with CR_D returns to it.
- 31 `TT_MVMUL` built at run time cost 870 cycles on a TRISC; as `TTI_` constants about 50.
- A lower output CB index starts TRISC kernels 80 cycles earlier and BRISC 56 later.
- Kernels have one multicast virtual channel; a linked multicast holds it on its whole tree.
- A path-reserve broadcast refused 2 or more hops away hangs the NoC (ISA doc).
- So two multicast streams must not meet at a core on one NoC. Unicast may: other channel class.
- Shards are placed in the order of the core list given to `CoreRangeSet`.
- DRAM replies: along the DRAM tile's row, then down the reader's column, on NoC 0.
  - On NoC 1: up the DRAM tile's column first. All readers share the two DRAM columns.
- Reads from DRAM with nothing else on the NoC (`perf/dram_read_probe.py`), DRAM itself gives 264:
  - NoC 0: 155 B/cycle for 8 readers on 8 columns, 180 for 16, 200 for 64; 42 for 8 in one column.
  - NoC 1: 65 B/cycle whatever the readers; 34 for 8 in one row.
  - Both at once, 16 cores: 150 + 65. R16 gets 150 to 180 with its multicasts running.
  - Request size (2, 4 or 8 KB) changes nothing. 8 to 16 tiles on their way per reader is best.
- Writes to DRAM: 140 to 200 B/cycle on NoC 1, 54 on NoC 0.
  - A bank takes 2 KB tiles at about 17 B/cycle, not the 22 of large writes.
- The NCRISC kernel is copied to its instruction memory at every launch.
  - All kernels of the core start about 1 cycle later per 7 bytes of it.
- `UNPACR_NOP` with SET_DVALID on a bank the FPU still holds: deadlock.
- SET_DVALID acts about 2 rows before the previous UNPACR ends.
- It needs `STALLWAIT(STALL_UNPACK, UNPACKx | SRCx_CLR)` first.
- `noc_semaphore_set_multicast` uses another command buffer than data writes.
- A count sent that way can land before the data it follows.
- A count sent from a RISC stack variable never arrived (hang). The NoC source must be in L1.
- Linked multicast moves 25 B/cycle; unlinked 16 (path reserved per packet).
- Both unpackers together read 64 B/cycle from L1.
- Dst32b rows 512.. use the same storage as rows 256.. (`Adj32`).
- 32 separate `cb_push_back` calls cost about 500 cycles on BRISC.
- FPU float32 accumulation: rare element off by -32, -64 or -128.
  - Documented erratum: tt-isa-documentation, WormholeB0 `MatrixUnitArithmetic.md`.
  - An accumulator value of exactly -1 unit normalizes as -16 times the common exponent.
  - Seen with HiFi4: about 1 in 10M elements at 2048x2048x512. Deterministic for given data.
  - `ttnn.matmul` with `fp32_dest_acc_en` shows it at the same rate.
  - Not seen with HiFi2 or HiFi3 (59M elements each), but the erratum is not tied to a phase.
  - Not possible with a bfloat16 Dst.
  - `perf/fp32_glitch_repro.py` shows one case on both ops.

## Tools

| Tool | Use |
|---|---|
| `perf/bench.py` | Device-cycle benchmark vs FPU roof. Needs `TT_METAL_DEVICE_PROFILER=1`. |
| `perf/compare_stock.py` | R16 vs `ttnn.matmul`, best config each, one harness. Sweeps stock configs. |
| `perf/bench.py --preload` | Kernel speed alone: compute waits for all operands. |
| `perf/bench.py --breakdown` | Start, end and length of every RISC zone over cores. Finds the limiter. |
| `--fp32` on both | float32 Dst on both ops. |
| `--bfp8 a`, `b` or `ab` on both | Operands as bfloat8_b on both ops. |
| `bench.py --relay` | Relay placement. `compare_stock.py` tries it by itself. |
| `roofline.py --dtype bfloat8_b` | Targets for bfloat8_b operands. |
| `perf/fp32_glitch_repro.py` | One wrong float32 accumulation, on `ttnn.matmul` and R16. |
| `perf/dram_read_probe.py` | DRAM read rate by reader placement, NoC, request size and window. |
| `perf/soak.py` | Runs back to back for a set time; checks outputs; reports sustained rate, clock, power, temperature. |
| `perf/soak.py --stock` | The same for `ttnn.matmul` with a given program config. |
| `perf/compare_stock.py --minimal` | Adds `ttnn.experimental.minimal_matmul`, searched over its config. |
| `perf/soak.py --minimal` | Runs back to back for minimal_matmul with a given config. |
| `TT_METAL_PROFILE_PERF_COUNTERS=1` with bench | Hardware FPU counter per core; checks the MVMUL count. |
| `roofline.py` | Per-core limits and chip target for a shape. |
| `tests/test_r16_matmul.py` | Per-tile PCC vs torch, stock parity, cache reuse, determinism, early reads, dtypes. |
| Device profiler zones `R16-UNPACK`, `R16-MATH` | In the compute kernel; bench reads them. |
| `python -m tracy -r -m pytest ...` | Host and device timeline, ops report. |
| `TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1` + tt-npe | NoC link load and congestion. |
| `TT_METAL_WATCHER`, `tools/tt-triage.py` | Hang location: waypoints, call stacks. |
| tt-isa-documentation (WormholeB0) | Instruction models, unpacker and NoC rates. |

```bash
pytest models/experimental/r16_matmul/tests/test_r16_matmul.py
TT_METAL_DEVICE_PROFILER=1 python models/experimental/r16_matmul/perf/bench.py \
    --case 1024x1024x1024:HiFi2 --mem sharded --breakdown
```

Testing rule: strip memory keeps the last run's operands. A read that comes too early returns
them, and the result is still right when two runs use the same data. Check with new data per
run; `test_no_operand_read_before_arrival` does.

## Limits

- bfloat16 or bfloat8_b operands; bfloat16 output.
- M and N multiples of 64, K a multiple of 32, K <= 2016.
- Per-core L1 holds both strips: `(2R + 2P) * K/32` tiles, plus shards on sender cores.
- No-read, no-write path needs regions that fit the grid: all 169 shapes with M, N from 64 to 2048.
  - N up to 4096 fits too, with regions up to 16 tiles wide, while the strips fit L1.
  - Thin and long shapes (64x2048, 2048x128) fit on a quarter of the cores or fewer.
- Relay mode: only regions 2 tiles tall and 8 wide on a full grid; choose it per case.
- LoFi is unpack-bound and NoC-bound with bfloat16 operands; use bfloat8_b.
- bfloat8_b: a strip is at most 963 tiles (16-bit frame offset). The L1 budget keeps it lower.
- bfloat16 Dst: less accurate than stock with `packer_l1_acc=True` for long K.
- float32 Dst: HiFi4 hits the FPU erratum. HiFi2 and HiFi3 showed none, without a guarantee.
- float32 Dst: blocks are 2x4 tiles, stream schedule (3 Src rows per MVMUL).
- No bias, activation, batch, transpose or other dtypes; `ttnn.matmul` has them.
- Sustained load on 64 cores: correct for 10 minutes; the board's 100 W limit lowers the AI clock.

## Next steps

- Start-up: put A owners where the go signal arrives first. Needs a sender inside its rectangle.
- Pack: finish one combo of the second row pair early (about 100 more cycles).
- bfloat4_b operands and bfloat8_b output.
- Relay mode: uneven B halves (5 + 3 tiles) would balance the NoCs; shards must be equal.
- Relay mode for tall regions (A the large strip).
- Output writes start only when the writer's kernel has moved its whole strip.
  - Wide regions with several column blocks would gain from writing earlier.
- Unsharded plans that do not fit the grid (very thin shapes) run unevenly: 2048x128x512.
- N of 1536 on DRAM, 64 cores, K of 512: HiFi3 is slower than HiFi4 (39.0 against 41.8).
  - The planner avoids that plan there; the cause is not known.
- DRAM output in turns for small blocks too, where regions have many: 4096x512x256 HiFi4 lost 9%.
- DRAM inputs: start-up. The larger NCRISC kernel costs about 450 cycles (see hardware facts).
- Several Dst blocks, HiFi2 and up: half-Dst blocks so pack overlaps the next block's math.
- Smaller first chunk: about 160 cycles off start-up.
- Larger K: stream K in chunks, accumulate with the packer in L1.
