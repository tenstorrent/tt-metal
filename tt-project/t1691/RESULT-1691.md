# Task 1691: result

Question: do the device's per-block settings that have no switch (fp32 accumulation in the attention product; HiFi4
without approx mode in to_out, ff2 and the modulation config) explain why forward 1 of base-H3 arm lxr-fl leaves the
authors' code on CPU in fp32?

Answer by RULE-1691.md (written before the job, commit 1b1997308f80, not rewritten): **'partly'** (end 2). The rule's
arm P reads 0.7464 in latent frames 12-42 against arm S's 0.7363; the line is 0.95. The patches close 0.010 of the
0.214 gap to the line. No claim beyond the rows; no second job.

## The reference, in full

The authors' code on CPU in fp32, seed 44, forward 1 (the first of the 4 LightX2V forwards), base H3 `transformer_ref`
with the LightX2V ref2v 4-step v1.0 adapter, references + first + last picture (the ex4 request of task 1542), 243
frames at 1344x768 (72 latent frames of 1008 rows).
- Velocity: task 1663's `ref/forward00.pt`, from task 1542's `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/`, made
  on yyz2-c21u08's host CPUs.
- Per-block samples: task 1678's CPU forward 1 with a save after each of the 50 blocks, made on yyz2-c31u02's host CPUs
  (24 threads), `/mnt/raid/smarton/fasth3-t1678`.

## The job

One device job: `c1210-0754-1` on yyz2-d30u08 (4x8 mesh), tree c1c2bd5c8ad3 on build a29b7b89691c, 02:57-03:02 EST
12-10, rc 0. Each arm in its own process; the device was closed after each. `RESULT1691 S=ok F=ok P=fail Pc=ok
twinS=equal`. The compare ran on yyz2-c31u02 at nice 19 (rc 0 0).

| arm | what the driver changed (`patches1691.json`) | ran |
| --- | --- | --- |
| S | nothing: as served (attention product HiFi2, no fp32 accumulation, chunks q 256 / k 512; to_out, ff2, block matmul HiFi2 with approx mode) | yes; its dumps equal task 1663's twin in bytes (max abs diff 0.0) |
| F | to_out (50 calls), ff2 and the block matmul config (50 blocks): HiFi4, approx mode off | yes |
| P | F plus fp32 accumulation in the attention product (50 attentions), served chunks | refused: L1 room |
| Pc | P with chunks q 128 / k 256 | yes: this is the rule's arm P |

Arm P's refusal, first error line: `TT_THROW: Statically allocated circular buffers on core range [0-0 - 10-9] grow to
1712128 B which is beyond max L1 size of 1572864 B` (program.cpp:2716; the same refusal as task 1196 at 448x256).
Its start, error lines and last 20 log lines: `arm-P-refusal.txt`.

The modulation projection linear was called 0 times in forward 1, so the modulation patch is the gathers' config only.

## Rows: velocity of forward 1, PCC against the fp32 reference, per pool of latent frames (`rows1691.txt`)

| | 12-42 (decides) | 0-11 | 43-71 | all | rel err 12-42 / 0-11 / 43-71 |
| --- | --- | --- | --- | --- | --- |
| arm S / fp32 | 0.7363 | 0.9042 | 0.9386 | 0.8459 | 0.7277 / 0.4409 / 0.3521 |
| arm F / fp32 | 0.7364 | 0.9065 | 0.9297 | 0.8429 | 0.7251 / 0.4346 / 0.3762 |
| arm P / fp32 | missing (refused) | | | | |
| arm Pc / fp32 | 0.7464 | 0.9227 | 0.9780 | 0.8689 | 0.7125 / 0.3955 / 0.2101 |
| arm F / arm S | 0.9667 | 0.9940 | 0.9775 | 0.9757 | 0.2570 / 0.1095 / 0.2117 |
| arm Pc / arm S | 0.8386 | 0.9406 | 0.9476 | 0.8997 | 0.5670 / 0.3443 / 0.3225 |

`SELFCHECK ok`: arm S reproduces the twin's row 0.7363 / 0.9042 / 0.9386 within 0.0005, so the rows count. (The rule's
text names the device sign as -1, as in task 1663's compare; `cmp1691.py` finds the sign and the row offset itself and
found +1 and 0 for these dumps. The self-check shows it is the same quantity.)

What the rows say:
- The linears alone (arm F) read 0.7364: at arm S.
- With fp32 accumulation in the attention product as well (arm Pc) the decisive pool gains 0.0101, the last pool
  0.0394 (0.9386 to 0.9780). The gain comes with the attention change, which in this job is not apart from the smaller
  chunks (128/256 against 256/512).
- Two device runs agree with each other less than a small numeric change would suggest: arm Pc against arm S reads
  0.8386 in frames 12-42, arm F against arm S 0.9667, while each stays near 0.74 against fp32.

## Per-block samples (`blk1691.txt`): PCC against the fp32 reference after each block, each side running freely

S = task 1678's `dev/arm-S` (the same twin in bytes), P = arm Pc. Frames 12-42:

| block | S | P | 1-PCC, S over P |
| --- | --- | --- | --- |
| B00 | 0.9992 | 0.9999 | |
| B12 | 0.9998 | 0.9999 | |
| B24 | 0.9990 | 0.9996 | 2.5 |
| B28 | 0.9969 | 0.9990 | 3.1 |
| B32 | 0.9790 | 0.9929 | 3.0 |
| B36 | 0.9472 | 0.9789 | 2.5 |
| B38 | 0.9133 | 0.9623 | 2.3 |
| B40 | 0.8499 | 0.9353 | 2.3 |
| B42 | 0.7432 | 0.8741 | |
| B44 | 0.5972 | 0.7341 | |
| B46 | 0.4485 | 0.5616 | |
| B48 | 0.4611 | 0.5198 | |
| B49 | 0.6139 | 0.6467 | |

Other pools at B49: S 0.8096 (0-11) and 0.8714 (43-71); P 0.8622 and 0.9515. First fall over 0.03 a block: arm S at
block 40 (0.8499, 0.0383 under B39), arm P at block 42 (0.8741, 0.0371 under B41). The patched arm carries 2.3 to 3.1
times less difference at blocks 24-40, and the fall has the same shape about 2 blocks later.

## The fault a user would see (records only; `FAULT-1691.md`)

- No visible artifact (flash, blur, tearing, flicker, colour error) is on record for this cell. Task 1659's read of our
  clip (task 1524, `/home/smarton/fasth3/data/t1524/lxr-fl/frames.yuv`) against the reference clip of task 1542: "What
  is visible: content, not an artifact", "No blur seen in the crops", "Flicker: none by measure".
- What is on record is different content on one seed: ours moves 3.2 times as much (frame difference 5.41 against
  1.71), pushes in at frames 47 and 120 while the reference stays wide, is 2-4.5 grey levels darker at frames 4-24 and
  4.5-5.5 brighter at frames 47-144; sharpness 102-104% of the reference at frames 0-24 and 200-242, 87-95% at 47-144.
- No served clip of exactly this cell is on record (sulphur's served ex4 clip matched arm lxr-rfl).
- TT Console's LightX2V on this request: not known. No record holds such a clip, and none was rendered.

## Not known

- The seconds cost of any setting here: unknown. Nothing was timed.
- One seed, one forward, one request.
- Arm P at the served chunks did not run; arm Pc changes the chunks together with the accumulation, so the two are
  not apart.
- Arm F's per-block samples were not read (only its velocity).
- Settings left as they are: ff1 at HiFi2 with approx mode, bf16 weights and stream, bf16 AdaLN tables, the adapter's
  rounding to bf16.
- Whether the picture differences are another sample of a sensitive forward or a steady bias: one seed cannot say.

## What is known, in one paragraph

Forward 1 of this cell on the device reads 0.7363 against the authors' code on CPU in fp32 in latent frames 12-42, and
the read repeats in bytes. Seven switchable optimizations off (task 1678: 0.7430) and now the per-block settings
without a switch (this task: 0.7464) each leave it near 0.74, far under the 0.95 line. The patches do make each block
2.3 to 3.1 times closer up to block 40, yet the late blocks grow what is left the same way, and two device runs with
different numerics agree with each other at only 0.84 to 0.97 in these frames. That fits task 1678's same-input check
(one device block on the same input agrees to 0.9996-1.0000; the authors' own blocks grow a small difference the same
way); it does not prove that no other device difference is left (see 'Not known'). In the picture no artifact is on
record for this cell, only different content and a few grey levels on one seed. Nothing lands and no default changes.
