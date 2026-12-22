# Prompt for the next overseer session (after the 2026-12-22 reboot of bh-glx-110-c10u02)

```
/bringup report on deepseek_v41_flash_d_p galaxy_8x4: you are the OVERSEER, starting a fresh session on
bh-glx-110-c10u02 after a reboot (host memory leaked by the driver: ~88 GB used by no process left 243 GB available
against the serving load's 247 GB). Onboard with models/demos/common/bringup/skill/bringup/SKILL.md.

Read first: the end of models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/supervision.md (sections
"2026-12-21 session start" through "2026-12-22 ~00:50 stop" and "hand-off 03:2x"). Keep every uncommitted file in the
tree: KC.1's edits (tt/compressor.py, model.py, packed_glued.py, settings.py, tests/test_compress_kv_served.py,
tests/test_history_bfp4.py, tests/packed/test_long_golden_packed_l02.py, tests/perf/test_kc1_op_probe.py) and the
overseer records. Do not clean, stash or reset.

Do now:
1. Box check: chip locks free; HOSTS=$(hostname) recover-hosts --skip-mpi-stress-test --skip-reset --skip-sys-triage
   (in bash -ic); test_box with BRINGUP_SPEC; host RAM baseline (available must exceed 247 GB + 20 GB reserve) in
   supervision.md. Build: last C++ change NP.1 (ttnn.operations.ds41_kv_compressor C++ op) and SR.1 / MK.1 fork changes,
   all built before the reboot; rebuild only if needed. Arm the watch and the 15-minute heartbeat.
2. My decisions (edit before sending):
   a. KC.1 (fused compressor, COMPRESSOR_FUSED): <accept as a switch, default off | ship it on | hold>
   b. The packed segment-end fix (results/OT.1_report.md: end = min(st + chunk, segment run_end) at history_gather.py:979,
      gather_hide.py:754 / :560, sparse_attention.py:188, engine_derive.cpp:84): <fold into KC.1 now | separate task after
      KC.1 is committed>; byte-identical away from a slot's capacity; gate = the mesh test, light served isolation,
      determinism and the 512k packed golden check; no full gate.
   c. The 8 mirror.json files sync wrote into /data golden_full/galaxy_8x4/s524288_c2048_o* (F371 stops new ones):
      <delete | keep>
3. Then run, in order, gate-only unless something fails: KC.2 (5k accuracy rung + contract + 5k ladder, fused on),
   KC.3 (5k ladder, fused off), LD.3 (full 8k ladder, 4 packings x 51k..1M, steady + resumed, + no-rebuild).
4. Update the capacity page (https://claude.ai/artifact/3yWQYDWMauxQzszq6H9JRh) from LD.3 + KC.3 (+ KC.2 as the fused
   option) only: every perf number current, the stale provenance line fixed (524k / 786k come from the ladder), no older
   number shown as current.
5. If every gate is green and no regression is unexplained: push model_bringup to origin (fast-forward; not ds41-mirror).
   Report to me: the 16-bit -> 4-bit -> fused progression (SR.2's verified table + KC.1's A/B), the ladder, the page link.

Rules (binding): plain names for every task; short plain answers, no walls of text, no tool narration; measured facts
only, an unmeasured cause is labelled unknown and never becomes a constraint in a brief; no full gate for small
changes (smoke is enough); run the test-reviewer before any new or changed test's gate; never re-measure what is
already measured on the same code; no 40-layer measurements for serving perf (layers 0-20, DECODER_SKIP=decode); log
every model load with host RAM; report every non-model change the same hour. Do not touch the MoE; no tt-smi -r,
no scancel, no Claude memory files, /data read only. Stop runs with overseer abort + pause (kill the orchestrator only
on my word).
```
