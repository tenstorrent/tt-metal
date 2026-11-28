# t847: the small step kernels of an H3 block at 10 s (item 2 of #806)

One device-profiler job: exabox Slurm job 242118 on bh-glx-120-a07u02, 16:19-16:26 PST 11-27, COMPLETED, exit 0
(run `exa-small-t847-1127T231444`, fetched to `/home/smarton/fasth3/data/exabox/exa-small-t847-1127T231444/`).
Driver `test_t847_small.py`, job script `exa-small.sh`, reader `sum847.py`; the result files are in `job-242118/`.

What ran: one transformer block on the 4x8 mesh at the 10 s geometry (1344x768, 243 frames, 73425 tokens, 9216 rows
per device), tile-row adaLN tables on, 3 profiled calls after a compile and a warm call, 32 chips at 1350 MHz.
A program's time is the span from its first kernel start to its last kernel end on a chip, median over chips and calls.
Not as served: random weights, dense attention (no Sol mask), the block built without the served row capacities,
and the adaLN projection run per block (the served path selects from resident tables instead).

## Result

| bucket (programs in it) | ms per block call | x 50 blocks = ms per step | #697's profile |
|---|---|---|---|
| RMS norm kernels: norm1 0.240, norm2 0.239 (both apply the adaLN scale and shift), norm_q 0.207, norm_k 0.208 (both also split the heads and apply RoPE) | 0.894 | 44.7 | 52 |
| head split of V 0.152, head merge after attention 0.155 | 0.307 | 15.4 | 17 |
| row gathers (one-hot `minimal_matmul`): 4 for the norms' weight and bias at 0.009, 2 for the gates at 0.096 | 0.227 | 11.4 | 14 |
| **small kernels in the block** | **1.428** | **71.4** | 83 |

- 71.4 ms is 5.0% of the 1418 ms sparse step (#832).
- Not in this run: the all-gather #697 counted with the small kernels (10 ms per step), and the six per-block table
  selects of the served path (the size of the 0.009 ms gathers, about 3 ms per step, an estimate). With both the
  total is about 84 ms against #697's 93.
- Residual add and modulation have no kernel of their own. The gated residual is the epilogue of the to_out and
  FF-down kernels; the modulation is inside the norm1 and norm2 kernels. So the fuse the stop check names
  (residual + RMS norm + modulation) is already in the code.

Earlier A/B of the same stages: none on record for the norm kernels, the head split and merge, or the gathers
(#697 and #765 are profiles; #791 did not profile them). The driver's extra bucket, the adaLN projection and table
build (0.436 ms per block call, 21.8 ms per step if it ran per block), agrees with #648's on/off of the resident
tables (26 ms per step, Turbo): `fasth3-reconcile bucket ... 0.436 50 26` exits 0.

## Reconcile of the block call (ms)

| part | ms |
|---|---|
| programs, sum (45 per call) | 36.10 |
| gaps between programs on a chip | 5.47 |
| = block span on a chip | 41.57 |
| host before the first and after the last kernel | 3.06 |
| = wall of a profiled call (44.63, 44.73, 44.36) | 44.63 |

The labelled buckets sum to 36.103 against 36.100 for the programs (residue 0.002). Programs: small kernels 1.428,
adaLN projection and tables 0.436, to_qkv 2.258, to_out 1.592, FF up 3.853, FF down 1.688, attention (dense) 24.848.
Profiler overhead: none measurable. Unprofiled wall of the same call, 10 iterations: median 44.98 ms
(41.65-45.12), against 44.63 profiled.

## Stop check and whole clip

The check: fuse only if the profile shows 0.3 s or more per 8-step clip (37.5 ms per step).
- Residual add and modulation: 0 ms as separate kernels.
- The four norm kernels cost 44.7 ms per step (0.36 s per 8-step clip, 0.18 s per 4-forward clip). That is the
  cost of their arithmetic (sum of squares, scale, modulation, RoPE), not a saving: folding them into the matmul
  before or after would save only the extra pass and launch, a part of it.
- No single fold reaches 37.5 ms per step. Ceilings: norm1 + norm2 23.9, norm_q + norm_k 20.7, head split and
  merge 15.4, the two gate gathers 9.6 ms per step.

So nothing was built. Whole clip, 10 s 10Eros-Max at 4 forwards (#832): 7.50 s = 0.13 + 4 x 1.418 + 1.70
(residue -0.004), before and after the same. The small kernels are 4 x 71.4 ms = 0.29 s of it: at most 0.29 s
(8%) of the 3.8 s gap to NVIDIA's 3.7 s, and only if they cost nothing.
