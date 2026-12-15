# Task 1925: resident AdaLN tables allocated at the build (arm tabfirst)

## Run 7563 (began 17:05 PST 12-14), state at 17:25 PST
Done
- Code commit 1f1a3ed0714e on ltx-rt tip 5b8e5dee0004: `MiniMaxH3Pipeline.__init__` allocates the resident tables right
  after the transformer load (coresident), through new `_allocate_adaln_tables`; `_adaln_segment` keeps the lazy path
  for a swapped-in transformer. Review notes b (prepare-site comment) and c (`WRITE_SLOTS` in `prepare_modulation`) in it.
- Host tests on blx04 (build /home/smarton/fasth3/data/builds/91b739f8f40b, through fasth3-cpu):
  `pytest -q -p no:cacheprovider models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py` -> 12 passed.
  New test `-k test_tables_allocated_at_the_build` with the base's pipeline file (5b8e5dee0004) -> 1 failed, 11 deselected.
- Why at the build: serving's capture-first load runs `_decode_audio` with trace_audio before any forward
  (sulphur worker.py, read only), so only the build is ahead of every capture.

Not measured / to say in the hand-off
- Weights switch: the old transformer's tables stay held by `_adaln_plan_owner`; a swapped-in transformer under a live
  trace stays on the per-job prepared table (as on forward-first workers today). Follow-up: hand the tables over.
- Memory: capture-first workers now hold about 100 MB a device (128 rows) from the build.

Next (exact)
1. Rig: copy 1916's rig (`git show 'ttp/t1916-set-up-dependence-fix-the-adaln-table-a-':tt-project/t1916/<f>`) into
   tt-project/t1925/ and adapt: SHA=1f1a3ed0714e, task 1925, five cells all on `serving`, arms `lazy,first`
   (never arm `tabfirst`: the driver's own allocate would raise "already allocated").
2. Stage tree-1f1a3ed0714e on yyz2-d30u08 under /mnt/raid/smarton/fasth3-d30u08/t1925 (`--link-dest` against
   t1916/tree-03e000630779, COMMIT file), ledger entry, device-lint, chain detached.
3. Memory jobs (10 s, 15 s voice + first + last), quiet timing job (tip tree against change tree, capture-first),
   FSDP pair on h3-hyperflow-r2v.
4. Ponytail lane, `ttp checks --target origin/ltx-rt`, note to ltx-rt-mac (`--reply e507442db34a726d`), land branch,
   final voice cell on the landing head, `ttp push --detach`, landed note, serving note (`--reply 2b6c5549fcdfea25`:
   no rollout of its own, rides the next ordinary fleet move), serve line, gap row.
Hashes that must hold: lxvs cb3e5994dbb07653/6de36759eb4e705f, lxfl 7af952b15179b38c/f57fadb103cc8f24,
lxtext 4f22a1784540ba04/4fc783f6b12a6f5a, eros 5481000b72838e54/b00199da8fb065cb, fltext 004e7d66061566a2/3a4914c03fc0b7ce.
