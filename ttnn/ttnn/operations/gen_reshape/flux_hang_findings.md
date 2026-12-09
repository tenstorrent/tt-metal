# FLUX.2-dev hang on the 2x2 mesh with the group-6 ops switched in — findings (Refinement 4)

## Verdict

- **Culprit op: `gen_permute`** (not `gen_reshape`), regime `blocks_rm_gather` / `blocks_rm_bank_coalesced`,
  kernel `ttnn/ttnn/operations/gen_permute/kernels/gen_permute_blocks_writer.cpp` (grouped-write path).
- **Culprit call:** the VAE decoder's latent unpatchify, the only `ttnn.permute` of the run:
  `ttnn.permute(x, (0, 1, 4, 2, 5, 3))`, `x` bf16 ROW_MAJOR DRAM-interleaved `[1, 32, 64, 32, 2, 2]` per device
  (`models/tt_dit/layers/embeddings.py:387`; call #2709 of `results/flux_hang2_trace.log`).
- **Defect:** the grouped writer issues `noc_async_write_one_packet_with_trid(..., trid = 1 + buffer)` and exits
  with BRISC's write command buffer (NoC1, cmd_buf 0) still tagged: `NOC_PACKET_TAG = trid 1`.
  `NOC_PACKET_TAG` is sticky per command buffer; a plain `noc_async_write` never rewrites it, and the
  firmware does not clear it between programs (its own end-of-kernel check, `ncrisc_noc_packet_tags_cleared`,
  only runs in assert builds of the dynamic-NoC mode). So from that permute on, **every "untagged" write of
  every later program on every worker core of every chip carried transaction id 1**.
- **Why it hangs only at the next denoising step:** the native `RingJointSDPADeviceOperation` writer
  (`ring_joint_writer.cpp`) uses trids 1..3 for its accumulator saves and waits on them with
  `noc_async_write_barrier_with_trid` ("TRID 0 is the default for all NOC writes and must not be used for
  per-TRID barriers"). With the stale tag its ordinary output writes land in the trid-1 counter
  (`NIU_MST_REQS_OUTSTANDING_ID(1)`, 8 bits, max 255 outstanding, shared by reads and writes), so the barrier
  waits on traffic it never meant to wait on and the counter can be driven past its range under the ring's
  write volume; the barrier never sees 0. The permute runs at the start of the VAE decode, i.e. after the
  first pipeline call's denoising step, which is why the warm-up call always completed and the next call
  hung at its first ring attention.
- **Fix:** `noc_async_write_set_trid(0)` after the last grouped write (one line, commit `bebdc167187`).
  No other g6 kernel issues trid-tagged writes; every g6 reader that tags reads (`set_read_trid`) already
  restores 0 before it exits (the probe below confirms it for every FLUX call form).

## Evidence

1. **Triage at the hang** (`results/flux_triage2.d/triage.txt`): stuck op is the native
   `RingJointSDPADeviceOperation` on every core of every chip; brisc `ring_joint_writer` in
   `noc_async_write_barrier_with_trid` (line 1239), ncrisc `ring_joint_reader` in `reserve_back` /
   `noc_semaphore_wait`, trisc in `sdpa_ring_v2`. No g6 kernel running. All runs hang in the SECOND
   pipeline call (`pipeline_flux2.py:674` -> first transformer block -> attention): the warm-up call
   (text encode, 1 denoise step, VAE decode) always completes.
2. **Bisection on FLUX** (`/localdev/pmilojevic/e2e/flux_bisect_run.sh NAME OPS`, `G6_SHIM_OPS`, 1 step, untraced;
   outputs `results/bis_*.out`):

   | run | ops switched in | result |
   |---|---|---|
   | (earlier) | all 22 | hang (4/4) |
   | (earlier) | all but reshape | hang |
   | bis_tolayout | to_layout | passes |
   | bis_scp | slice, concat, pad | passes |
   | bis_minor | typecast, fill, expand, embedding, clone, permute, unsqueeze | **hang** |
   | bis_emb | embedding | passes |
   | bis_fct | fill, clone, typecast | passes |
   | bis_epu | expand, permute, unsqueeze | **hang** |
   | bis_perm | **permute** | **hang** (same signature, second denoise) |
3. **Single-chip reproduction of the mechanism** — `tests/ttnn/unit_tests/operations/gen_reshape/noc_trid_probe.py`
   (kernel `kernels/noc_trid_probe.cpp`) runs one program on every worker core that reads the per-trid NIU
   counters and the `NOC_PACKET_TAG` of all 4 command buffers of both NoCs.
   `test_flux_noc_trid_hygiene.py` replays each of the 76 distinct g6 call forms FLUX dispatched
   (`flux_gen_call_forms.json`, from `flux_hang2_trace.log`) and probes after each:
   - before the fix: `permute-2709` leaves `packet_tag[NoC1][cmd_buf 0] = 1024` (= trid 1 << 10) on
     **all 110 cores**, and the tag is still there for the next test (a reshape), i.e. it outlives the program;
   - after the fix: 76/76 forms leave every counter and tag at 0.
   Counters alone were not enough to see it: the per-trid outstanding counters are back at 0 when the permute
   ends; the damage is the tag, which only bites once a later kernel barriers on that trid.
4. **FLUX after the fix** (all 22 ops switched in, results under `/localdev/pmilojevic/e2e/results/`):
   - `flux_spec_run.sh flux_fix_spec`: passes, 0 output-spec mismatches against the native ops;
   - `flux_devtime_run.sh flux_fix_dev_on_b on 2` and `flux_fix_dev_on_c on 2` (the latter with
     `TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=40000`): pass, rc=0. With/without device-time table:
     `flux_fix_devtime_with_without.txt` (stock: `flux_dev_off_devtime.txt`). Measured pass, device time
     without the marker ops: stock 2.380 s, with g6 2.972 s. The difference is the g6 copies of what stock serves
     as views, chiefly `gen_reshape` (1366 programs for 1366 calls, ~1.17 s, vs 1 program in 1550 calls stock:
     the FSDP weight reshapes `(1,1,6144,N) -> (6144,N)` move ~113 MB each). The parser reports
     2432 of 2755 marker windows, so the per-op rows of the g6 column are indicative only.
   - A first device-time run (`flux_fix_dev_on`) completed the model (PASSED) but the device profiler aborted at
     teardown ("End marker found without a corresponding start marker", 10 native Tilize TRISC zones and one
     `g6.permute` zone of the gen_reshape mover) and wrote no CSV; the two reruns did not repeat it. Profiler
     bookkeeping, not a device hang; the per-block `DeviceZoneScopedN` zones the g6 kernels compile in
     unconditionally are the likely contributor (they also make the marker windows come back short).

## Hypotheses of the refinement, as tested

1. Aliasing (views vs copies): not the cause — the hang reproduces with reshape/unsqueeze switched off, and a
   replay of all 76 forms, with the DRAM allocations shifted between calls so the second call is a
   descriptor-cache hit on new addresses, equals the native op bit for bit (`test_flux_forms_cache_rebind.py`).
2. Padded-shape / spec metadata: not the cause (spec comparison clean; the culprit's output spec matches native).
3. Device memory use: not the cause.
4. Program order / core use: **this class** — not core overlap, but hardware state a g6 program left on the
   cores for the programs after it.
5. A specific op other than reshape: **yes, permute.**

## Rule for every g6 kernel (and the hygiene test that enforces it)

A data-movement kernel must leave the NoC as it found it: every `set_read_trid` / `*_with_trid` write ends with
the tag set back to 0 on the command buffer it used, and every trid it used is drained. `noc_trid_probe.py`
is reusable by any op's tests: call `dirty_trid_counters(device)` after the op.

## Shim op list

No op has to stay switched off for FLUX for correctness: all 22 are switched in and FLUX completes. For speed,
`reshape` (and `unsqueeze`, should it start accepting these calls) costs FLUX ~0.6 s of device time per 2-step pass
because the stock calls are views of the same buffer; a run that wants stock speed should leave reshape out
(`G6_SHIM_OPS` without it, or `EXCLUDE=reshape` for `flux_devtime_run.sh`) until gen_reshape returns views for
the layout-preserving cases.

## Addendum — gate retry (golden 0/53)
The first attempt's gate failure was not the FLUX culprit resurfacing. The golden suite hung in the precompile collect pass
at BB-16 (trace replay captured inside `helpers.run`, invisible to the plugin's source scan of the test function, so it ran
under NO_DISPATCH and `execute_trace(blocking=True)` timed out). Native `ttnn.add` behind a helper hangs identically.
Fixed in `tests/plugins/up_front_collect.py` with a runtime trace-capture guard in the collect window.
