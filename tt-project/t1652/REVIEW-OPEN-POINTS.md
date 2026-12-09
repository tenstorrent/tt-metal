# Task 1652: open points of the review (run 6413, 2026-12-09 EST)

Review only. Nothing of task 1652 lands: the constant-shift softmax is not built further (proposal 25; the
coordinator's update of 17:11 EST). The points below are for a later build that takes the kernel code up again
(`ttp/t1652-land` at 6953aaab4633, `ttp/t1652-land-text` at 2de39149a67b, the timing variant acbfaec90d1d on
`ttp/t1652-flash-softmax-with-a-constant-shift-per-`, head 3c1b9f18d3a3). None is fixed.

## Ponytail lane on head 3c1b9f18d3a3 (review run 6401): verdict fail

The findings as the lane wrote them (`block` = must be fixed before a landing, `note` = smaller).

1. **block**: ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_streaming.hpp:384 (also 400, 414, 1273-1287) — the timing variant is a debug switch hidden in the lowest bit of the shift's float value. Any caller whose shift has an odd bit pattern (for example softmax_shift=20.1, bits 0x41A0CCCD) silently runs a different kernel path that no test checks, and neither the validation nor the program factory refuses it. Cut every `SDPA_SOFTMAX_SHIFT & 1u` branch and its 'Task 1652 / task 1643' comments. This is flagged only because the timing variant, which the commit labels 'never lands', is on the branch.

2. **block**: models/tt_dit/tests/unit/test_ring_joint_attention.py:1584 — test_ring_joint_sdpa_softmax_shift_timing is an experiment harness, not a test. It has no assert, wall-clock budgets of 240/420 s, T1652_TIME/T1652_PCC log tags and host-load reads. Cut the whole test (about 80 lines). This is part of the timing variant that never lands.

3. **block**: models/tt_dit/tests/unit/test_ring_joint_attention.py:325 and 527-541 (with `import os`/`import time` at 6-7) — the `timing` parameter adds measurement tooling to the shared helper run_ring_joint_sdpa, and only the timing test uses it. Cut it along with the two imports. This is part of the timing variant that never lands.

4. **block**: models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py:300-307 — the shift table was measured on one fl2va checkpoint's weights, but it is applied to whatever Flash folder is loaded. `adopt` swaps Flash folders on a live pipeline, and ref2va builds this way too. A re-distilled folder gets shifts its rows can exceed (the exp is out of range above shift+0.72), which gives wrong pictures with no error. A folder that drops a listed block crashes in `kept.index` even with the flag at 0. Fix: run the loop only when rows is non-empty and the loaded folder's `_flash_digest` matches the measured one.

5. **note**: models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:1008-1020 — this rebuilds the class pin field by field, which nearly copies the pin construction at 322-332. A field added to the pins later is silently dropped on the shift rows. Build the shifted pins next to the pins with one shared constructor. The comment at 1008 only restates the code.

6. **note**: models/tt_dit/tests/unit/test_ring_joint_attention.py:610 — `assert passing or pcc_threshold < 0` uses a negative threshold as a magic value to switch off the helper's own check. The helper still computes a full torch SDPA on every call, which the shift test then computes again. Smaller: return the device outputs when skip_check is set, and let the test pass skip_check=True.

7. **note**: models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py:468-470 — the off-value lines only check that `os.environ.get(...) == "0"` empties the rows, which is an env-parsing check. Cut them. The rest of the test relies on hand-written stubs (SimpleNamespace blocks, a patched `_build_transformer` and `ttnn.SDPAProgramConfig`), but it follows the file's existing pattern and covers the block-index and canvas gate, so keep it.

8. **note**: models/tt_dit/tests/unit/test_ring_joint_attention.py:1551 — the device test holds PCC >= 0.999 against the row-max pass, while spec step 2 asks for 0.9999. The hand-off says 0.9999 is out of reach (0.99945-0.99968). This is disclosed, but a landing task needs the coordinator to accept the lower bar.

9. **note**: ttnn/cpp/ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_device_operation.cpp:473 — validate_softmax_shift sits just after the anonymous namespace closes, while its sibling validators (validate_dynamic_local_n at 406) sit inside it, so it gets external linkage for no reason. Move it inside the namespace.

10. **note**: ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sdpa_streaming_common.hpp:533 — the comment cites a ticket id (tenstorrent/tt-metal#58433), which the lean rule lists to cut. Keep the reason (the SFPI replay recording overwrites the matmul image) and drop the id.

11. **note**: spec `why this size:` lines — the last one says the branch holds 'only notes, drivers and a timing variant', but the head also holds the full kernel option, define, binding, pipeline switch and both tests. That is about 415 lines without the timing pieces, still over 400. The earlier why line covers those (the kernel option, define, binding, caller and device test as one change), so the size rule passes. The roughly 125 timing-variant lines are covered by neither line as landing content and go with the three blocks above.

## Numbers of the hand-off checked against the records (run 6413)

Checked and matching: the five gate rows (post/GATE-*.txt), the host loads, the picture table
(post/QUAL-ss1652t-vs-ss1652t0.txt), the unit A/B medians and PCCs (jobs/t1652-unit-1-211834/unit.log), the table of
26 of 47 blocks and six shift values, the chain cost of $272.67 at 16:32 EST, the three ledger entries, the two
unpushed land branches, the job time limit (150-570 s, no 1200), `ttp checks` passed on the head (run 6401).

To correct:

- Seconds table: its saved columns are 5-clip means that include each process's second clip (seed 44). On the 4
  steady clips an arm (post/AB-*.txt, the `fasth3_ab.py table` method, which the hand-off's own reconcile line uses)
  the shift saves 0.12 / 0.16 / 0.13 s a clip and 20 / 27 / 23 ms a forward on text (hand-off: 0.092 / 0.154 /
  0.078 s and 15.4 / 26.6 / 25.4 ms) and 0.16 / 0.16 s and 27 / 27 ms on first + last (hand-off: 0.147 / 0.154 s
  and 23.2 / 25.8 ms). So 20-27 ms a forward, not 15-27; under the 50 ms line on both cells either way.
- Breakdown row 4 (the cost the shift path adds) is then 52-59 [62] ms a forward, not 52-63 [62-65]; the batched
  variant carried by ratio is 31-49 [42-48] ms, not 24-48 [36-47]: still under 50, by 1-2 ms at the top.
- Picture table, seed 46 luma: 113.0 against 111.6 at frame 0 (112.9 against 111.5 at frame 8), not 113.0 against
  111.5.
- Row 7 of FLASH-BEYOND.txt says 1.9-2.3 ms a block-call for the shift path's extra cost; the breakdown says 2.0-2.4
  (it adds row 3's 2.5 ms). Same records, two ways of counting.
