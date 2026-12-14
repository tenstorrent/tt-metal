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
- 13:55 PST: update of 13:39 PST acked (go confirmed, no load key in notes, serving note to thread 2b6c5549fcdfea25 per kind).
- Rig: tt-project/t1916/job1916.sh (task 1908's job script, folder t1916, kernel path left at t1908's tree),
  drive1908.py (unchanged), chain.sh (7 cells, compares with the forward-first hashes; rows in tt-project/t1916/rows,
  verdict lines in tt-project/t1916/proof.log, broker state in tt-project/t1916/broker).
- Next: stage /mnt/raid/smarton/fasth3-d30u08/t1916 (tree-6529b06a6551 with COMMIT, bin, job.env, in), ledger entry,
  `ttp detach t1916-chain --idle-ok ... --step none -- bash tt-project/t1916/chain.sh`, then the seconds job.
