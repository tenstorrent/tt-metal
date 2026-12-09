# entry_memo (Perf 3, operator candidate 1): memoize the d != 0 same-spec decision per _Entry

- `entry_memo.patch`: drop-in diff of `gen_move.py` (git apply). Per `_Entry`: the last d != 0 pair
  (src, dst), its `last_plan()` dict, chosen CachedProgram and MeshProgramDescriptor. A hit (same
  pair, and the shared program's descriptor still patched with it) skips l1_stage_wins / cb_base /
  regime / dict build / mesh_descriptor() -> descriptor(). Also: entry dtype/layout canonicalised
  to the SUPPORTED objects so the per-hit registry re-check short-circuits on identity.
  DRAM-sharded entries are never memoised (DRAM_SHARDED_MOVES is not _KnobWatch-watched).
- Runnable side (pytest cannot collect from inside the ttnn package):
  `tests/ttnn/unit_tests/operations/gen_move/perf_experiments/entry_memo/`
  - `memo_patch.py`: the same candidate as an apply()/revert() monkeypatch (swaps gen_move.__code__).
  - `test_entry_memo_ab.py`: in-process A/B (base / cand / stock, 3 alternated blocks of 60 calls).
  - `bench_cases_memo.py` + `run_bench.sh`: bench of record copy with BENCH_IMPL=memo.
  - `memo_plugin.py`: `PYTHONPATH=<dir> scripts/run_safe_pytest.sh <suite> -p memo_plugin`.
