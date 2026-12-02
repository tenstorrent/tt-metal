# Prefix-cache load and log tools

Measure Flash-Next prefix caching on the vLLM server at concurrency above 1: how many repeated prefixes vLLM reports
as hits, how many of those the model resumes on device, and where the others go. Stdlib only, no install.

- `load.py`: groups of requests that share a token-level prefix (random token ids, so the shared part is exact), sent
  at a fixed concurrency through `/v1/completions`. Reads vLLM's `vllm:prefix_cache_hits_total` and
  `vllm:prefix_cache_queries_total` from `/metrics` before and after, and writes a JSON summary with the run's time
  window.
- `parse_log.py`: totals the server log's prefix-cache lines over a time window:
  - the model's prefill lines (`tt/qwen38_vllm.py`): vLLM-cached tokens against tokens resumed on device, and the
    recomputed ones by cause (slot affinity, row split, other);
  - vllm-tt-plugin's routing lines (DEBUG, `lane_scheduler.py`): where each arriving request was routed and why, its
    prefix-cache lookup, and the requests held back to wait for the row that holds their prefix.

These are quick checks of the routing. The graded measurement is `run.py --workflow benchmarks --tools aiperf
--prefix-cache --prefix-cache-preset highcache_50k` in tt-inference-server.

## Run (Galaxy)

1. Start the server with prefix caching (the default; not `QWEN38_PREFIX_CACHE=0`), `enable_prefix_caching` and `block_size` 128, lane DP 8 x 4
   (`data_parallel_size` 8, `max_num_seqs` 4), and a `max_model_len` that fits the prompts. The routing lines need
   the server's DEBUG logging (the dev-mode server has it).
2. Once it serves, from a second shell (`L` is the server log):

   ```bash
   python3 load.py --url http://localhost:8000 --seed 18 --groups 4 --per-group 8 --prefix 16384 --suffix 1024 \
     --max-tokens 16 --concurrency 8 --out $R/c8_s18.json
   python3 parse_log.py $L --after '<start>' --before '<end>' --load $R/c8_s18.json --out $R/report_c8_s18.json
   ```

   `load.py` prints the `parse_log.py` line with the run's time window. `--order warm` sends one request per prefix
   first, to separate the cold start from the steady state.

Prompts whose shared prefix is a multiple of 8192 tokens (the model's stride snapshots) can resume from their first
repeat; other lengths save a snapshot at the hit on the first repeat and resume from the second.

## Reading the result

- `resumed on device` against `vLLM cached tokens`: the share of vLLM's hits the model resumed.
- `routing (arrivals)`: `to its row` (a free row holds the prefix), `waits for its row` (a busy row does: the
  request waits for it), `no row holds a block` (nothing to reuse), `lane too loaded`, `busy`, `reserved`.
- `prefix lookups`: hits and misses as vLLM looked them up, and requests that missed the row they were routed for.
- `prefix holds`: requests held back and why each was released (its row is free, a longer miss in the step, another
  request already waits for the row, or the time limit).
- `vLLM /metrics hit rate` against `ideal`: vLLM's own token-level counters (what Milestone-0 scores) against the best
  this load allows (every request but the first of each prefix hits).
