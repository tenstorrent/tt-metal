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

So at every step >= 1 the two visible half × half blocks share either `Q` (`src > d`) or `K/V` (`src < d`), and
collapse into one unmasked rectangular SDPA call per device:

- `c0` (`src < d`): full `Q` × `K/V` chunk 0 (covers both `Q chunk 0 × K/V chunk 0` and `Q chunk 1 × K/V chunk 0`)
- `c1` (`src > d`): `Q` chunk 1 × full `K/V` (covers both `Q chunk 1 × K/V chunk 0` and `Q chunk 1 × K/V chunk 1`)

Step 0 is one causal call over the local sequence on every device. No device ever idles, and no block needs a mask
other than "none" or "causal".

What each device does at each ring step, N = 4 (`c0` / `c1` = the rectangular chunk `get_ring_step_work` picks):

| step | device 0 | device 1 | device 2 | device 3 |
|---|---|---|---|---|
| 0 | causal, full local | causal, full local | causal, full local | causal, full local |
| 1 | c1 | c1 | c1 | c0 |
| 2 | c1 | c1 | c0 | c0 |
| 3 | c1 | c0 | c0 | c0 |

Per device, the attention work becomes N/2 full-block units instead of up to N - 1/2 on the busiest contiguous device,
so the compute-bound ceiling on the attention speedup is (2N - 1) / N: 1.5x at CP2, 1.88x at CP8.

### 2.2 One call per step

Each device runs `c0` or `c1` inside a single `ring_sdpa_fw` / `ring_sdpa_bw` call. `SDPASequenceRange` limits
the K/V length for `c0` or starts Q halfway through the tensor for `c1`. Readers and writers address the full
tensors directly. K and V travel around the ring as full tensors, with the same total payload as shifting both halves.

In forward, each device runs `c1` steps before `c0` steps. The untouched first half of the step's logsumexp
stays at `-inf` until the first `c0` step, so those rows get zero weight in the merge. Backward visits steps in
reverse: the second half of `dK` and `dV` stays zero until `c1`, and we clear `dQ` between steps so `c1` cannot
reuse stale first-half gradients from `c0`.

## 3. Costs

| Cost | Contiguous | Zig-zag |
|---|---|---|
| SDPA calls per ring step >= 1 (fw; bw is the same) | 1 | 1 (`c0`: full Q × half K/V; `c1`: half Q × full K/V) |
| ring_shift dispatches per step (K, V) | 2 full tensors | 2 full tensors |
| Online-softmax merges per step (fw) | 1 | 1 |
| Step gradient buffers cleared between backward steps | `dQ`, `dK`, `dV` | `dQ` |

## 4. Trade-offs

On a Blackhole LoudBox (1×8, CP8, BF16, B=1, Hq=8, Hkv=2, D=128, no forward K/V reuse), zig-zag was
already faster at **1K tokens per device**, the shortest length measured. Forward + backward took 12.63 ms
vs 16.66 ms contiguous at 8K global, and 32.33 ms vs 52.40 ms at 16K global (2K per device). The exact
crossover below 1K is unknown. These are `ring_attention_benchmark` wall times at `77284188099`, averaged
over two rounds of one warm-up and three timed iterations, summing the forward and backward medians per round.

- At longer local sequences (where attention compute dominates), zig-zag wins because every device runs the same amount
  of work per step, approaching the (2N - 1) / N compute ceiling (§2.1).
- At short local sequences, dispatch and communication can dominate, so the compute ceiling alone does not predict
  end-to-end performance.

## 5. Limits

- Causal attention only; a non-causal mask with ZigZag is rejected.
- The local sequence must split into two tile-aligned halves (S_local % 64 == 0), and S % (2N) == 0.
- The data loader must deliver tokens in zig-zag order: `cp_global_position` gives the global position of each
  device-order slot. `train.py` does it through `ttml.core.distributed.shard_sequence`.
- Not tested with pipeline parallelism.
