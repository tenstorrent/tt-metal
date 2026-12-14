# Task 1916: set-up dependence fix (AdaLN prepared table projected a tile row a call)

## Done
- Code commit 6529b06a6551 (on ltx-rt tip 91b739f8f40b): block's `prepare_modulation` projects 32 rows a call and concats.
  New host test `test_prepared_table_is_projected_a_write_at_a_time` fails on base (`assert 256 <= 32`), file passes (11).
- Python diff c1386094baad..HEAD is only this commit; 91b739f8f40b is C++ (MeshDevice close). Build key of the head: 91b739f8f40b
  (on yyz2-d30u08: /mnt/raid/smarton/fasth3-d30u08/build-91b739f8f40b, done 12:58 PST).

## Device proof (yyz2-d30u08, broker only, kit tt-project/harness/templates/broker-box/send.sh)
- Box folder: /mnt/raid/smarton/fasth3-d30u08/t1916 (tree-6529b06a6551, bin/, job.env, in/ copied from t1908/in).
- Job script tt-project/t1916/job1916.sh = task 1908's job1908.sh with Q=t1916; driver = task 1908's drive1908.py unchanged.
- State of sends: tt-project/t1916/broker (BROKER_BOX_STATE). Chain: tt-project/t1916/chain.sh under `ttp detach`.
- Reference hashes (clip / sound, first 16), task 1908:
  - lx voice+first+last: cb3e5994dbb07653 / 6de36759eb4e705f (capture-first today: b35bb38b35597dbb / 029f0b54195dbff5)
  - lx first+last: 7af952b15179b38c / f57fadb103cc8f24 (capture-first today 1bbec331d069274c / afa5b82b10a7d14e)
  - lx text: 4f22a1784540ba04 / 4fc783f6b12a6f5a (capture-first today 5ea1e337f453c281 / 1fb2ae7865f70b31)
  - flash first+last: 436e15def240e56d / 32797334e39ce385; flash text: 004e7d66061566a2 / 3a4914c03fc0b7ce
  - erosmax first+last as served (serving's set): 5481000b72838e54 / b00199da8fb065cb
- Cells: lx-voice-fl-serving, lx-voice-fl-tree, lx-text, lx-fl, flash-fl, flash-text, erosmax-fl, seconds.
- A cell not byte-equal: stop, land nothing, report rows.

## Next step
See the bottom section "State" (updated as jobs go).

## State
- 13:39 PST update acked (go confirmed, no load key in notes, serving note goes to thread 2b6c5549fcdfea25 per kind);
  13:46 PST update (o942 is mine too) acked; `ttp obligation progress` sent for o939 and o942.
- Ledger entry #10650 for /mnt/raid/smarton/fasth3-d30u08/t1916 on yyz2-d30u08 (expires 12-21).
- Proof chain: `ttp detach t1916-chain` started about 13:44 PST (tt-project/t1916/chain.sh; log and rc in the run folder
  of run 7513, t1916-chain.{log,rc}). Cells in order lxvs lxvt lxfl lxtext flfl fltext eros; results in
  tt-project/t1916/proof.log (`CELL <tag> clips 2 PASS|FAIL`) and rows/<tag>.jsonl; a rerun of chain.sh resumes at the
  first cell without rows/<tag>.ok. First job 334 (lxvs) ran from about 13:51 PST.
- Seconds cell: `ttp detach t1916-time` started 13:52 PST (tt-project/t1916/time.sh sec first 4; quiet option; rig
  commit 6b1762d20bd1). Driver time1916.py: LightX2V plain first + last (the 10 s clip), serving's device set,
  capture-first; arms N (tree's 32-row prepare) and O (old one-call body) switched on the block class per clip;
  clips N first, O drop, N drop, then timed pairs NO ON NO, sync N O (prepare between two device synchronizes),
  pair ON, sync O N; rows in rows/sec.jsonl (kind clip: arm, role, wall_s, sections_s, step_end_s, prep_s, sha, seq,
  load1, aiclk, load_end) plus the QUIET rows. Expected hashes: N 7af952b15179b38c, O 1bbec331d069274c.
  If N costs over 0.05 s a clip more than O: `time.sh sec2 first,tabfirst 3` (one job, both set-ups) and say which
  is cheaper.
- Landing: land branch = 6529b06a6551 itself (child of ltx-rt tip 91b739f8f40b, so the landed sha is the proven one)
  unless ltx-rt moved; ponytail lane and `ttp checks --target origin/ltx-rt` first; note to ltx-rt-mac before the push.
- Next: read proof.log and rows/sec.jsonl; then steps 4 and 5 of the spec.
