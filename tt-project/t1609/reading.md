## Reading (03:33 EST 12-09, written before the bf16 curve was in; the curve's section added 04:10 EST)

Video rows, in % of the float32 output of that half:

| device block | attention half: the device adds | plain bf16 adds | device ÷ bf16 | feed-forward half: the device adds | plain bf16 adds | device ÷ bf16 | device's own share of the block's output error |
|---|---|---|---|---|---|---|---|
| 0 | 1.78 | 0.45 | 3.9 | 0.73 | 0.53 | 1.4 | 97 % |
| 24 | 0.77 | 0.27 | 2.9 | 0.28 | 0.25 | 1.1 | 4.6 % |
| 30 | 1.36 | 0.34 | 4.0 | 0.48 | 0.50 | 1.0 | 1.2 % |
| 38 | 1.49 | 0.34 | 4.4 | 0.39 | 0.34 | 1.2 | 0.2 % |

1. **The attention half makes error of its own in all four blocks, the feed-forward half does not.** The device's
   attention half (norm, attention, residual) is 0.8-1.8 % off the authors' float32 half on the same input, 2.9 to
   4.4 times what the authors' code adds when it runs that half in bf16 (0.27-0.45 %). The feed-forward half adds
   0.3-0.7 %, the same as plain bf16 (1.0-1.4 times). Audio rows say the same (attention 1.7-5.4 times bf16,
   feed-forward 1.02-1.03 times), text rows too (attention 2.1-4.3 times, feed-forward 0.96-1.22 times).
2. **Block 0 is not special; it only looks so because its input is still clean.** Its attention half adds 1.78 %, blocks
   30 and 38 add 1.36 % and 1.49 %. In block 0 that is 99 % of the half's output error; in blocks 24, 30 and 38 it is
   5.5 %, 1.1 % and 0.2 %, because the error they are given is already 4 %, 17 % and 38 %.
3. **The large numbers of the late blocks are error the blocks are given, multiplied by the model itself.** The authors'
   float32 block run on the device's input gives the device's output error almost exactly: 4.90 % against the device's
   5.09 % at block 24, 20.58 % against 20.74 % at block 30, 39.18 % against 39.24 % at block 38. The float32 block
   multiplies the size of the error it is given by 1.41, 1.29 and 1.10 (attention half 1.06-1.15, feed-forward half
   0.99-1.33). No late block computes worse than an early one.
4. The device's attention error is not bf16 rounding with a larger size: the device's output is as far from the
   authors' bf16 output on the same input (0.9-1.9 % of the half's output) as from the float32 one.

### What it means for the fix

- The half to fix is attention, in every block: a change that brings the device's attention half to plain bf16's level
  cuts the error each block adds by about 3 to 4 times; nothing is to be gained in the feed-forward half.
- A fix cannot be judged on, or aimed at, the late blocks: their 20-39 % is early error that the model magnifies by
  1.1-1.4 a block from about block 17 on, so the early and middle blocks' attention counts most.
- Written before the curve: if this reading holds, the authors' bf16 forward should run at roughly a third of the
  device's curve (about 1.5-2 % at block 24, 6-8 % at block 30, 11-15 % at block 38 on video rows); that curve is the
  floor a bf16 device can reach without a change to the model's own sensitivity.

### The bf16 curve (04:10 EST 12-09; the table is in `../t1577/blocks-table.md`)

The authors' bf16 forward 0 on host CPUs (f201), each block's output against the float32 run, beside the device's.
The run gives blx04's bf16 run of task 1517 exactly (difference 0), so it is the same forward.

| video rows, % off float32 | block 0 | 16 | 24 | 30 | 38 | 46 | final velocity |
|---|---|---|---|---|---|---|---|
| device | 2.14 | 1.99 | 5.09 | 20.74 | 39.24 | 20.06 | 9.60 (target rows) |
| authors' bf16 | 0.67 | 0.82 | 1.50 | 6.90 | 18.49 | 8.93 | 4.16 (whole tensor) |
| device ÷ bf16 | 3.2 | 2.4 | 3.4 | 3.0 | 2.1 | 2.2 | 2.3 |

- The expectation holds at blocks 24 and 30 (1.50 % for 1.5-2 %, 6.90 % for 6-8 %) and does not hold at block 38
  (18.49 % for 11-15 %). The device runs at 2.4-3.4 times the bf16 curve up to block 23, 3.0-3.5 times on blocks
  24-30, then the two close in: 2.4-2.9 times on blocks 31-35 and 2.0-2.3 times from block 36 to the end. Audio rows:
  2.1-5.5 times (median 2.8); final audio 6.13 % against 2.57 %.
- The shape is the model's, the level is the run's precision. The bf16 run has the device's curve at a lower level:
  flat at 0.5-0.8 % to block 16, a step at block 17, the steep rise from block 24, the peak at block 40 (19.2 %; the
  device: 39.6 % at block 39) and the fall to the last block. The authors' own bf16 run is up to 19 % off inside the model
  and 4.2 % off at its output.
- The text rows' jump at device block 36 is in the bf16 run too (31 % to 48 %; the device: 45 % to 104 %), so it is
  not a device fault.
- For the fix: a device attention half at plain bf16's level gives at best this curve, 9.6 % to about 4.2 % on the
  final velocity (2.3 times less), not the 3-4 times of the single blocks. Under 4.2 % needs more than bf16 in the
  model itself, in both halves.
- Beside task 1608's device test (fp32 accumulation in the ring SDPA of all 47 blocks, blx04 job 397): it
  moved the device from 20.74 to 13.58 % at block 30, from 39.24 to 31.52 % at block 38 and from 9.60 to 6.25 % on the
  final velocity, which is 52 %, 37 % and 62 % of the way to this bf16 curve (6.90, 18.49, 4.16 %; task 1608's pass
  line names 4.13 %). The rest of the gap is still in the attention half, by the halves table; which operation is not
  known.
- Not known: why the two curves close in late. From block 30 to 38 the device's error grows 1.9 times and the bf16
  run's 2.7 times, which fits a gain that falls as the error gets large; that is a guess, no run here tests it.

### Not known

- Which operation inside the attention half makes the error (the norm and its modulation, the query-key product, the
  softmax, the output projection): the half was run as one piece.
- Blocks other than 0, 24, 30 and 38. Task 1577's curve is flat at about 2 % from block 0 to 16, so either the early
  blocks add less than block 0 or they damp what they are given; this table does not say which.
- Later forwards, other seeds and clips: one forward (0) of one clip (seed 42, 4 s hedgehog ex4).
- Why the text rows are 100 % off on arrival at block 38 (both halves pass that on unchanged, gain 1.00); the bf16
  run has the same jump at block 36, at half the size.
- Whether the fp32-accumulation device test removes the attention half's error: no device job ran here.
