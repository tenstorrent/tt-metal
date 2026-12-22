# Zig-zag load balancing for causal context parallelism

Opt-in: `cp_sharding: zigzag` in `device_config`, or `ContextParallelConfig::sharding = CpSharding::ZigZag` in C++. The
default is `Contiguous`.

## 1. Problem

Context parallelism (CP) splits the sequence over the N devices of the CP axis. Ring attention keeps Q on each
device and passes K/V around the ring: at ring step s, device d attends to the K/V of device
src = (d + s) mod N.

With a contiguous split, device d holds sequence block d. Under a causal mask:

| K/V source | Work on device d |
|---|---|
| src < d | full block, no mask |
| src == d (step 0) | diagonal block, causal mask |
| src > d | nothing (fully masked), the device waits |

Device N-1 computes N blocks and device 0 computes one. Every ring step waits for the slowest device, so the attention
time is set by device N-1, which does about twice the average work.

Causal attention over the whole sequence, N = 4. Rows are the Q blocks each device holds, columns the K/V blocks;
`█` is a full block, `◣` a causal diagonal block, `·` a block the mask removes:

```
              K/V block:   0    1    2    3      work (blocks)
device 0   Q block 0       ◣    ·    ·    ·      0.5
device 1   Q block 1       █    ◣    ·    ·      1.5
device 2   Q block 2       █    █    ◣    ·      2.5
device 3   Q block 3       █    █    █    ◣      3.5   <- every step waits for this device
```

What each device does at each ring step:

| step | device 0 | device 1 | device 2 | device 3 |
|---|---|---|---|---|
| 0 | ◣ | ◣ | ◣ | ◣ |
| 1 | idle | idle | idle | █ |
| 2 | idle | idle | █ | █ |
| 3 | idle | █ | █ | █ |

## 2. Design

### 2.1 Layout

Cut the sequence into 2N blocks. Device d holds blocks d and 2N-1-d, in that order:

```
N = 4, blocks 0..7:   device 0: [0 | 7]   device 1: [1 | 6]   device 2: [2 | 5]   device 3: [3 | 4]
```

This is the same device layout as ttnn's `ring_joint_sdpa` with `is_balanced` and `ring_distributed_sdpa`.

The same causal attention in half blocks, N = 4. Each cell shows the device that computes it (the device that holds
that Q half); `◣` is a causal diagonal half block:

```
              K/V half:   0  1  2  3  4  5  6  7      device: full + diagonal half blocks
Q half 0  (device 0)      ◣  ·  ·  ·  ·  ·  ·  ·      device 0:  0 + 7 full, 2 diagonal
Q half 1  (device 1)      1  ◣  ·  ·  ·  ·  ·  ·      device 1:  1 + 6 full, 2 diagonal
Q half 2  (device 2)      2  2  ◣  ·  ·  ·  ·  ·      device 2:  2 + 5 full, 2 diagonal
Q half 3  (device 3)      3  3  3  ◣  ·  ·  ·  ·      device 3:  3 + 4 full, 2 diagonal
Q half 4  (device 3)      3  3  3  3  ◣  ·  ·  ·
Q half 5  (device 2)      2  2  2  2  2  ◣  ·  ·      every device: 7 full + 2 diagonal
Q half 6  (device 1)      1  1  1  1  1  1  ◣  ·
Q half 7  (device 0)      0  0  0  0  0  0  0  ◣
```

Call the local halves chunk 0 (block d) and chunk 1 (block 2N-1-d). At a ring step s >= 1 with source src:

| Q half × K/V half | Visible? |
|---|---|
| Q chunk 1 × K/V chunk 0 | always fully visible |
| Q chunk 0 × K/V chunk 0 | fully visible if src < d, else fully masked |
| Q chunk 1 × K/V chunk 1 | fully visible if src > d, else fully masked |
| Q chunk 0 × K/V chunk 1 | never visible |

So at every step >= 1 every device computes exactly two unmasked half × half blocks: the cross block plus one of the
two diagonal pairs. Step 0 is one causal call over the local sequence on every device. No device ever idles, and no
block needs a mask other than "none" or "causal".

What each device does at each ring step, N = 4 (`cross` = Q chunk 1 × K/V chunk 0; `c0` / `c1` = the diagonal pair
`get_ring_step_work` picks):

| step | device 0 | device 1 | device 2 | device 3 |
|---|---|---|---|---|
| 0 | causal, full local | causal, full local | causal, full local | causal, full local |
| 1 | cross + c1 | cross + c1 | cross + c1 | cross + c0 |
| 2 | cross + c1 | cross + c1 | cross + c0 | cross + c0 |
| 3 | cross + c1 | cross + c0 | cross + c0 | cross + c0 |

Per device, the attention work becomes N/2 full-block units instead of up to N - 1/2 on the busiest contiguous device,
so the compute-bound ceiling on the attention speedup is (2N - 1) / N: 1.5x at CP2, 1.88x at CP8.

### 2.2 Why two calls per step

ttml's SDPA kernels need Sq == Sk, so one call cannot cover "Q full × K/V half". Two half × half calls cover the two
visible blocks with the existing kernels. One call per step needs a kernel change.

## 3. Costs

| Cost | Contiguous | Zig-zag |
|---|---|---|
| SDPA calls per ring step >= 1 (fw; bw is the same) | 1 | 2 |
| ring_shift dispatches per step (K, V) | 2 full tensors | 4 half tensors (same bytes) |
| Online-softmax merges per step (fw) | 1 | 3 (one on half the rows has weight 0 on each device) |
| Extra device memory while a layer runs | none | half-size buffers for the cross and the two chunk calls: outputs and intermediates in the forward, dQ/dK/dV in the backward |

Each extra call is one program per mesh coordinate, so at small local sequences the extra host dispatch can exceed the
balance gain (see §4).

## 4. When it wins

The 1k and 2k tokens-per-device thresholds come from CP8 on an 8x4 Galaxy (TP4). CP2 and CP4 were measured only from
4k tokens per device, where zig-zag is faster; their break-even was not measured.

- From about 2k tokens per device, zig-zag is faster, and the gain grows with the local sequence toward the
  (2N - 1) / N ceiling (§2.1).
- With 1k tokens per device, contiguous is faster: each step is too short to hide the extra dispatches (§3).
- A full training step follows the attention layer: faster from about 2k tokens per device, slower at 1k.

## 5. Limits

- Causal attention only; a non-causal mask with ZigZag is rejected.
- The local sequence must split into two tile-aligned halves (S_local % 64 == 0), and S % (2N) == 0.
- The data loader must deliver tokens in zig-zag order: `cp_global_position` gives the global position of each
  device-order slot. `train.py` does it through `ttml.core.distributed.shard_sequence`.
- Not tested with pipeline parallelism.
