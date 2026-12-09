# Task 1609: HyperFlow Flash forward 0, the device's own error per half against the error it is given

Seed 42, 4 s hedgehog ex4, forward 0. Device tensors: task 1577's dump (arm flashorefp, blx04 job 350). CPU side: the authors' code in float32 and in bf16 (torch 2.14.0+cpu), run on f201's host CPUs. No device job.

For each half, on the device's own input of that half (attention half: the device's block input; feed-forward half: the device's attention-half output), the authors' half was run in float32 and in bf16:

- **given**: the error of the half's input, device against the float32 run, relative to the float32 run.
- **total**: the error of the device's output of the half against the float32 run's.
- **own (device)**: device output against the authors' float32 half on the same input: what the device adds.
- **own (bf16)**: the authors' bf16 half against their float32 half on the same input: what plain bf16 adds.
- **given, after**: the float32 half on the device's input against the float32 run: the given error after the half; **gain** = that error divided by the given error, both as absolute sizes (1.00: passed on unchanged).
- **own share**: own (device) squared over total squared; the rest is the given error after the half and the cross term (cos: the cosine between the own and the given error; 0 means they add in squares).
- **own, % of update**: own error beside the size of the half's float32 update on that input.

All errors are relative L2 in % of the float32 run's output of that half, summed over the rows of the group.

Checks:

- float32 forward run again on f201 against task 1577's float32 forward of blx04: velocity 7.7e-04 %, audio 4.8e-04 % off
- device block 0: the float32 halves on the float32 run's own inputs give its outputs to 0.0e+00 % (attention) and 0.0e+00 % (feed-forward)
- device block 24: the float32 halves on the float32 run's own inputs give its outputs to 0.0e+00 % (attention) and 0.0e+00 % (feed-forward)
- device block 30: the float32 halves on the float32 run's own inputs give its outputs to 0.0e+00 % (attention) and 0.0e+00 % (feed-forward)
- device block 38: the float32 halves on the float32 run's own inputs give its outputs to 0.0e+00 % (attention) and 0.0e+00 % (feed-forward)
- bf16 forward on f201: velocity 4.16 % off the float32 run (task 1517's bf16 run of blx04: 4.16 %; the two bf16 runs differ by 0.0e+00 %)

## Video rows (33264)

| device block (authors') | half | given % | total % | own (device) % | own (bf16) % | device ÷ bf16 | given, after % | gain | own share % | cos | own, % of update: device | bf16 | device vs bf16 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (0) | attention | 0.58 | 1.79 | 1.78 | 0.45 | 3.95 | 0.26 | 1.29 | 99.2 | -0.05 | 1.90 | 0.48 | 1.85 |
| 0 (0) | feed-forward | 1.79 | 2.14 | 0.73 | 0.53 | 1.37 | 1.97 | 1.11 | 11.5 | +0.06 | 0.82 | 0.60 | 0.59 |
| 0 (0) | whole block | 0.58 | 2.14 | 2.11 | 0.67 | 3.16 | 0.52 | 2.58 | 97.2 | -0.06 | 2.28 | 0.72 | 2.20 |
| 24 (27) | attention | 4.01 | 3.29 | 0.77 | 0.27 | 2.87 | 3.22 | 1.06 | 5.5 | -0.02 | 1.72 | 0.60 | 0.86 |
| 24 (27) | feed-forward | 3.29 | 5.09 | 0.28 | 0.25 | 1.14 | 5.07 | 1.33 | 0.3 | +0.06 | 0.56 | 0.49 | 0.35 |
| 24 (27) | whole block | 4.01 | 5.09 | 1.09 | 0.41 | 2.64 | 4.90 | 1.41 | 4.6 | +0.06 | 2.49 | 0.94 | 1.21 |
| 30 (33) | attention | 17.08 | 13.05 | 1.36 | 0.34 | 3.95 | 12.99 | 1.15 | 1.1 | -0.00 | 2.12 | 0.54 | 1.40 |
| 30 (33) | feed-forward | 13.05 | 20.74 | 0.48 | 0.50 | 0.96 | 20.72 | 1.12 | 0.053 | +0.03 | 0.53 | 0.55 | 0.58 |
| 30 (33) | whole block | 17.08 | 20.74 | 2.28 | 0.69 | 3.31 | 20.58 | 1.29 | 1.2 | +0.02 | 3.95 | 1.19 | 2.33 |
| 38 (41) | attention | 37.85 | 32.93 | 1.49 | 0.34 | 4.38 | 32.92 | 1.11 | 0.2 | -0.01 | 3.04 | 0.69 | 1.53 |
| 38 (41) | feed-forward | 32.93 | 39.24 | 0.39 | 0.34 | 1.15 | 39.22 | 0.99 | 0.010 | +0.03 | 0.65 | 0.56 | 0.51 |
| 38 (41) | whole block | 37.85 | 39.24 | 1.83 | 0.51 | 3.60 | 39.18 | 1.10 | 0.2 | +0.01 | 3.79 | 1.05 | 1.90 |

## Audio rows (356)

| device block (authors') | half | given % | total % | own (device) % | own (bf16) % | device ÷ bf16 | given, after % | gain | own share % | cos | own, % of update: device | bf16 | device vs bf16 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (0) | attention | 0.48 | 1.92 | 1.85 | 0.34 | 5.44 | 0.23 | 1.52 | 92.3 | +0.27 | 1.95 | 0.36 | 1.80 |
| 0 (0) | feed-forward | 1.92 | 1.93 | 0.081 | 0.079 | 1.02 | 1.92 | 1.00 | 0.2 | +0.03 | 4.52 | 4.41 | 0.060 |
| 0 (0) | whole block | 0.48 | 1.93 | 1.85 | 0.35 | 5.27 | 0.23 | 1.52 | 92.4 | +0.27 | 1.95 | 0.37 | 1.80 |
| 24 (27) | attention | 1.50 | 1.59 | 0.23 | 0.14 | 1.67 | 1.56 | 1.00 | 2.0 | +0.06 | 2.38 | 1.42 | 0.23 |
| 24 (27) | feed-forward | 1.59 | 1.60 | 0.12 | 0.12 | 1.02 | 1.59 | 0.99 | 0.6 | +0.09 | 4.83 | 4.75 | 0.091 |
| 24 (27) | whole block | 1.50 | 1.60 | 0.26 | 0.18 | 1.47 | 1.56 | 1.00 | 2.6 | +0.08 | 2.55 | 1.74 | 0.25 |
| 30 (33) | attention | 7.74 | 7.85 | 1.14 | 0.25 | 4.57 | 7.75 | 1.10 | 2.1 | +0.02 | 3.63 | 0.79 | 1.16 |
| 30 (33) | feed-forward | 7.85 | 11.60 | 0.31 | 0.31 | 1.03 | 11.60 | 1.36 | 0.074 | -0.01 | 0.69 | 0.67 | 0.40 |
| 30 (33) | whole block | 7.74 | 11.60 | 1.76 | 0.44 | 4.01 | 11.42 | 1.50 | 2.3 | +0.03 | 3.74 | 0.93 | 1.81 |
| 38 (41) | attention | 23.84 | 19.19 | 1.13 | 0.29 | 3.92 | 19.18 | 1.14 | 0.3 | -0.01 | 2.54 | 0.65 | 1.16 |
| 38 (41) | feed-forward | 19.19 | 22.67 | 0.27 | 0.27 | 1.02 | 22.66 | 1.10 | 0.015 | +0.02 | 0.78 | 0.77 | 0.35 |
| 38 (41) | whole block | 23.84 | 22.67 | 1.40 | 0.42 | 3.35 | 22.64 | 1.25 | 0.4 | -0.01 | 3.00 | 0.90 | 1.44 |

## Text rows (1272)

| device block (authors') | half | given % | total % | own (device) % | own (bf16) % | device ÷ bf16 | given, after % | gain | own share % | cos | own, % of update: device | bf16 | device vs bf16 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (0) | attention | 1.36 | 0.77 | 0.73 | 0.33 | 2.21 | 0.26 | 1.33 | 88.5 | -0.00 | 0.74 | 0.34 | 0.82 |
| 0 (0) | feed-forward | 0.77 | 1.97 | 0.47 | 0.39 | 1.22 | 1.74 | 29.58 | 5.7 | +0.39 | 0.47 | 0.39 | 0.49 |
| 0 (0) | whole block | 1.36 | 1.97 | 2.04 | 0.65 | 3.14 | 0.53 | 35.56 | 107.1 | -0.26 | 2.05 | 0.65 | 1.77 |
| 24 (27) | attention | 2.81 | 2.68 | 0.47 | 0.22 | 2.08 | 2.64 | 1.09 | 3.0 | -0.02 | 1.44 | 0.69 | 0.54 |
| 24 (27) | feed-forward | 2.68 | 3.39 | 0.23 | 0.22 | 1.02 | 3.37 | 1.13 | 0.5 | +0.06 | 0.65 | 0.63 | 0.28 |
| 24 (27) | whole block | 2.81 | 3.39 | 0.63 | 0.32 | 1.97 | 3.30 | 1.22 | 3.4 | +0.05 | 1.79 | 0.91 | 0.72 |
| 30 (33) | attention | 22.67 | 20.17 | 1.48 | 0.35 | 4.26 | 20.13 | 1.23 | 0.5 | -0.01 | 2.48 | 0.58 | 1.51 |
| 30 (33) | feed-forward | 20.17 | 28.54 | 0.42 | 0.44 | 0.96 | 28.52 | 1.13 | 0.022 | +0.03 | 0.53 | 0.56 | 0.54 |
| 30 (33) | whole block | 22.67 | 28.54 | 2.22 | 0.63 | 3.54 | 28.43 | 1.39 | 0.6 | +0.01 | 4.00 | 1.13 | 2.26 |
| 38 (41) | attention | 102.72 | 100.32 | 0.63 | 0.30 | 2.08 | 100.26 | 1.00 | 0.004 | +0.09 | 3.78 | 1.82 | 0.78 |
| 38 (41) | feed-forward | 100.32 | 102.21 | 0.22 | 0.22 | 1.03 | 102.08 | 1.00 | 4.8e-04 | +0.58 | 1.27 | 1.23 | 0.16 |
| 38 (41) | whole block | 102.72 | 102.21 | 0.72 | 0.21 | 3.38 | 102.02 | 1.00 | 0.005 | +0.26 | 4.71 | 1.39 | 0.82 |

## All rows (34892)

| device block (authors') | half | given % | total % | own (device) % | own (bf16) % | device ÷ bf16 | given, after % | gain | own share % | cos | own, % of update: device | bf16 | device vs bf16 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (0) | attention | 0.63 | 1.65 | 1.63 | 0.43 | 3.81 | 0.26 | 1.29 | 98.7 | -0.04 | 1.73 | 0.46 | 1.70 |
| 0 (0) | feed-forward | 1.65 | 1.97 | 0.48 | 0.39 | 1.23 | 1.74 | 6.09 | 5.9 | +0.37 | 0.48 | 0.39 | 0.49 |
| 0 (0) | whole block | 0.63 | 1.97 | 2.04 | 0.65 | 3.14 | 0.53 | 15.16 | 106.8 | -0.25 | 2.05 | 0.65 | 1.79 |
| 24 (27) | attention | 3.96 | 3.27 | 0.76 | 0.27 | 2.85 | 3.20 | 1.07 | 5.4 | -0.02 | 1.72 | 0.60 | 0.85 |
| 24 (27) | feed-forward | 3.27 | 5.03 | 0.28 | 0.25 | 1.14 | 5.01 | 1.33 | 0.3 | +0.06 | 0.56 | 0.49 | 0.35 |
| 24 (27) | whole block | 3.96 | 5.03 | 1.08 | 0.41 | 2.62 | 4.85 | 1.40 | 4.6 | +0.06 | 2.47 | 0.94 | 1.19 |
| 30 (33) | attention | 17.38 | 13.40 | 1.36 | 0.34 | 3.97 | 13.34 | 1.16 | 1.0 | -0.01 | 2.13 | 0.54 | 1.41 |
| 30 (33) | feed-forward | 13.40 | 21.19 | 0.47 | 0.49 | 0.96 | 21.17 | 1.12 | 0.050 | +0.03 | 0.53 | 0.55 | 0.58 |
| 30 (33) | whole block | 17.38 | 21.19 | 2.28 | 0.69 | 3.32 | 21.03 | 1.30 | 1.2 | +0.02 | 3.96 | 1.19 | 2.32 |
| 38 (41) | attention | 67.24 | 57.63 | 1.33 | 0.33 | 4.01 | 57.60 | 1.03 | 0.053 | +0.01 | 3.07 | 0.77 | 1.38 |
| 38 (41) | feed-forward | 57.63 | 66.05 | 0.35 | 0.31 | 1.13 | 65.98 | 1.00 | 0.003 | +0.20 | 0.68 | 0.60 | 0.43 |
| 38 (41) | whole block | 67.24 | 66.05 | 1.57 | 0.44 | 3.58 | 65.94 | 1.02 | 0.056 | +0.06 | 3.83 | 1.07 | 1.63 |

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

