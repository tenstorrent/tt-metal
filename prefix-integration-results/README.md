# Prefix / ack integration, host 34

CPU integration verified: **80 passed in 36.10 s**, no skips. New device correctness and latency **not measured**. Host 34 was occupied. No speedup, slowdown, or numeric break-even is established. The earlier resident correctness result belongs to `5d9a493b9da`, not to this branch.

Worktree: `/home/ttuser/sdawle/tt-metal-prefix-integration-34`; branch: `sdawle/dnij-prefix-ack-integration-34`. `0b75c965415` integrates `da352d1957f` atop `5d9a493b9da`, retaining the separate restored/computed counters. `a420af038dc` adds the strict completion check, regressions and paired device fixture. No push, serving configuration change, deployment or DS41F-0183 document edit. `DNIJ_HOST_PREFIX_MIB` remains off by default.

## What changed and was checked
- Nonempty computed/restored chunks synchronize, publish cumulative restored tokens, send all 40 acks, and flush to the producer count on the caller's thread. Empty declines publish reuse when enabled, emit and flush the same 40 acks, without doing model work.
- The imported flush logged a timeout but returned success. The integration raises `TimeoutError` instead; late valid records can still drain. A completion check takes the pump lock, so the daemon cannot expose a retired sequencer state to the caller before updating the counter.
- `cpu34-final.log` covers real shared-memory queue/bridge/counter, compiled C++ endpoints, runtime capture → hit → two same-key empty declines with its bridge worker paused, repeat-key saturation/backpressure, timeout, failure/retry, CP2 writer, serving and port T0 gates. It also exercises the paired harness with CPU stand-ins for every hardware arm. Stub timings are not performance evidence.

Host34 CPU reproduction from the worktree:

```bash
cd models/demos/deepseek_v3_d_p/tests/v41_dnij
env DNIJ_TTDGEN_SRC=$HOME/sdawle/tt-d-gen/tt-d-gen-dsv41 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  $HOME/sdawle/tt-metal-dnij/python_env/bin/python -m pytest --noconftest \
  -p no:cacheprovider -c /dev/null --rootdir . -v -ra test_dnij_host_prefix.py \
  test_dnij_prefix_pairs_cpu.py test_dnij_cp2_writer.py test_dnij_port_t0.py \
  test_dnij_serving_interface.py test_dnij_ack_bridge.py
```

## Memory (actually measured on host 34)
`memory34.log` uses the real `ChunkStore` and representative 5,120-token BF16 tensor shapes, in a fresh CPU process. A record occupies 19.375 MiB of row arena plus 20 KiB of token IDs, metadata extra. Two records (10,240 tokens) use 38.75 MiB of resident arena, but process RSS after dropping sources increased **59.87 MiB** over the torch baseline. At 13 records (66,560 tokens) the 256 MiB budget fits **251.875 MiB** of rows plus 260 KiB of IDs; the RSS increase was **275.43 MiB**. These measurements include allocator retention, not the serving runtime, resident Engram, driver/H2D/D2H staging, or a full serving RSS maximum. From the worktree root:

```bash
PYTHONPATH=$PWD OMP_NUM_THREADS=2 $HOME/sdawle/tt-metal-dnij/python_env/bin/python \
  models/demos/deepseek_v3_d_p/tests/v41_dnij/measure_prefix_memory.py
```

## Device status and prepared experiment
The ledger was free at 11:23 UTC; our claim was immediately released when `sudo fuser` found PID 3588545 on all 32 devices. A later availability check saw another GLM process, PID 3630577, and another saw 3639728, under an active `_r32m/chain_r32m.sh` sequence. A transient gap between children is not an available mesh. `host34-availability.log` records handles and ledger state; `device34-correctness.log` is a **blocked preflight**, not a pytest result. No device was opened or reset. No production host or live T5d was accessed.

When the independent workload has ended, check the ledger, acquire the host-34-only prefix-integration claim and verify zero holders. From the isolated worktree `bash device34-integration.sh` runs correctness first, then timings in the same warmed resident CP2/every process. It validates hashes for the complete mapped export on all chips at four boundaries, plus actual history, suffix continuation, reuse and ack counts. Timings are unreachable on a correctness failure. Release after verifying our process has closed all handles; no reset.

The benchmark runs one unmeasured triple, then six paired triples in rotating order with an identical 17,664-token prompt, slot words and positions. It primes or evicts two records outside the timers and displaces the private slot with the same unrelated prompt before every arm. Off means **prefix off**, with normal export/every still on. The timer wraps `prefill_chunk` through final sync and ack publication, excluding input preparation, model/Engram initialization, priming, displacement, and correctness hashing. It asserts 0/0/10,240 effective restored tokens in off/miss/hit respectively; suffix chunks are computed. `PREFIX_PAIR` gives per-position timings, reuse and process memory. `PREFIX_SUMMARY` reports medians and paired differences separately for the reusable prefix and whole burst: extra snapshot cost = miss − off, hit saving = off − hit. If extra cost is positive and hits save time, amortization requires `ceil(extra / saving)` subsequent hits. These are isolated prefill-runtime costs, not client TTFT. No device timing was substituted from the predecessor.
