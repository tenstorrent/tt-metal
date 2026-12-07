# oqie.22: #68547's staging gains, re-measured on bh-glx-110-c10u20

Work item `tt_metal_tracker-oqie.22`. Owner sources (read as data): PR #68547 (`db8ee377fb2` on main `03012cc5c28`)
and the follow-ups page PBeuoamiB5raxLiprgJuRy, version 1796470804-9f61.

STATUS: in progress. Values below are filled from `oqie22/summarize.py` output as runs complete.

## Method

### What runs

- **Test:** the in-tree `test_sparse_mla_perf.py::test_sparse_mla_real_data_perf` on the Galaxy 4x4 subtorus
  (`single_bh_galaxy_subtorus_xy4` descriptor, `TT_VISIBLE_DEVICES=2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31`,
  FABRIC_2D_TORUS_XY, 2560-token chunks), real data (K3.1 `k31-real-prompt-517k`, GLM-5.3 `glm53-real-prompt-517k`),
  pretrained layer weights. Each item fills its caches with the real prompt's chunks up to the case's depth, then times
  the next chunk (the "timed call").
- **Both sides with the model's `l1_small_size`:** the PR adds it to `gate_params`; main gets the same 3-line test hunk
  (`patches/main-l1small-perf-test.patch`), as the PR's table states.
- **Plan readout:** a host-only log line in `select_plan` (`patches/pr-plan-log.patch`, `patches/main-plan-log.patch`),
  printed only while `OQIE22_LOG_PLAN` is set, which the plugin sets around one warm call. It is in every build,
  baseline included; it does not change device code.
- **Driver:** `oqie22/run_case.sh` (one pytest process per job through `scripts/run_safe_pytest.sh`, priority marker
  `P0b-oqie22`, one JIT cache per variant), `oqie22/driver.sh` (plan files of variant switches and jobs).

### Metrics

- **Layer (claim a):** the test's own metrics, unchanged: untraced = fastest of 10 timed forwards after 10 warm-up;
  traced = one replay of the captured trace. Host-observed ms per forward of the timed chunk.
- **Op alone, timed call (claims b, c):** the owner's numbers come from his "op server" (isolated sparse_sdpa call on
  real data, median of 30–50 replays; page header). That server is not in the tree: not in `db8ee377fb2`, not on main,
  not on any pushed `pjosipovic/*` branch (checked with `git ls-remote`). The closest in-tree path, used here
  (`oqie22/oqie22_opalone.py`): after the test's own measurement, one more untraced forward of the timed chunk; at its
  sparse_sdpa call, before the call runs, the same call (same tensors, same in-situ L1 state with q and the output slot
  of that forward) is replayed alone: a warm call, then a trace of 1 call and a trace of 10 back-to-back calls, each
  replayed 10 times through a device sync. Per-call time = (median T10 − median T1) / 9, which removes the trace launch
  and sync overhead. Differences from the owner's server:
  - in-situ L1: the replay sees the forward's own free L1 (q in L1, the output slot), i.e. the model's capacity, as the
    PR's mla.py reservation intends; an op server that frees the layer first sees more L1 (his page: "the op server
    had overstated free L1");
  - mesh-wide: 16 chips, the time is the slowest chip's;
  - back-to-back calls in a trace: no host dispatch in the interval, no other op between calls.

### Spread and verdict rule

Each (side or variant, case) runs in ≥ 3 separate pytest processes, interleaved with its comparison side (rotated
order). Reported: median [min–max] over runs. A difference counts as **reproduced** when its sign matches the owner's
and the two sides' run ranges do not overlap (or, for a "no change" claim, when the difference is within both sides'
ranges); otherwise **not reproduced**; **not measured** with a reason.

## Results

(pending)
