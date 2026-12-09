# Rule for the bf16 row of arm lxr-fl, written 2026-12-09 14:25 EST, before any bf16 run exists

Order: the coordinator's update of 14:10 EST 12-09 (task 1659), after task 1663's finding that the device's forward 1
differs from the authors' code in fp32.

What is run: the authors' code on CPU with bf16 weights and a bf16 stream, forward 1 only, the request of arm lxr-fl
(base H3 + LightX2V ref2v v1.0, 4 forwards, transformer_ref, ex4 first + last pictures as references on the anchored
layout, seed 44, 243 frames, 1344x768), the same start noise and the same inputs as the fp32 reference
(/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44), dumped as the fp32 run was (forward00.pt: x, xa, v, va).

Measure: PCC of forward 1's v, the 72576 target rows, pooled over latent frames 12-42 (rows 12*1008 to 43*1008), bf16
against fp32, computed as tt-project/t1663/cmp1663.py does (`pcc(span(v, MID), span(v_ref, MID))`).
The device's row by the same measure: 0.7363 against fp32 (task 1663, /home/smarton/fasth3/data/t1663/lane-cmp/CMP-1663b.txt).

Rule:
- bf16 against fp32 within 0.05 of 0.7363 (0.6863 to 0.7863): bf16 arithmetic explains the gap.
- bf16 against fp32 at 0.95 or more: it does not.
- between (above 0.7863 and below 0.95, or below 0.6863): partly; the share is given as
  (1 - bf16 PCC) / (1 - 0.7363), with a value below 0.6863 reported as "bf16 on CPU is worse than the device".

Also reported, not part of the rule: device against bf16 by the same measure (if cheap), and the frames 0-11 and 43-71
pools beside the device's 0.9873 and 0.9985.

Not known whatever the row says: one seed, one case, forward 1 only; CPU bf16 kernels are not the device's kernels
(where each rounds inside an operation differs), so a match in size is not a proof of the same cause.
