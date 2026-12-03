# `fused/serve`: what was measured

State: 2026-11-20 UTC. Everything here is CPU only: the engine behind the loop is EMULATED (it sleeps for the
measured cost of each device operation, `config.ServeConfig`), the client is the real AgentX client (`aiperf`, the
MiMo kit's install, read only). (M) measured here, (S) simulated (`sim_policy.py` on `agentx_model/sim.py`),
(E) estimate. Run directories are under `/mnt/data/zni/hy4/serve_runs/` (`<run>/agentx` = the client's artifacts,
`<run>/server` = configuration, per-request log, 10 s snapshots of the scheduler).

The token CONTENT of an emulated run is meaningless (filler text). What an emulated run measures is the loop: the
client's behaviour against it, the scheduling, the store's bookkeeping, the host work, the HTTP path.

## 1. The real client against the emulated engine (M), and the simulator on the same runs (S)

AgentX `ci` shape as the MiMo kit's driver builds it (`agentx_cmd.py ci`: 16 lanes, 900 s of profiling, a pool of
32 traces, warmup 3 requests per lane with `max_tokens` 1), 8 decode rows, traced prefill (0.430 s + 0.030 ms per
token + 0.021 s per 100K of context per pass), copies and table writes at the store's measured cost. One server
and one client per run (`run_agentx.sh`); up to 14 runs at a time on the 16 hardware threads this piece was allowed.

- "client tok/s" is the client's `output_token_throughput`: the output tokens of the requests that COMPLETED,
  over the phase's length. The client issues nothing after 900 s, gives what is in flight 30 s, then cancels the
  rest and does not count it; it then waits 10 s more for the cancelled requests (in every run here: "Timeout
  waiting 10.0s for cancelled credits", although the server saw all the disconnects within 0.2 s), so the
  phase is 940 s. "emitted" is what the server produced in the 900 s, cancelled requests included.
- "sim" is `sim_policy.PolicySim` (the trace simulator `agentx_model/sim.py` with the loop's rules, the run's
  configuration and the client's end-of-run rule) on the workload of the RUN ITSELF: the client's export plus the
  requests it cancelled (from the server's log); `summarize.py <run dir>` prints all of it.

| run | pass ms | KV M | which pass next / prefill queue | decode rows | client tok/s (M) | sim (S) | diff | emitted tok/s (M) | sim (S) | diff | completed | cancelled at the end (tokens) | TTFT p50 / p90 / p99 s | ITL p50 / p90 ms | longest gap in a request p90 / max s | request p50 / p90 s | prefill share | rows / pass | evictions | device thread between passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ci_43_kv8_best` | 43 | 8 | fill_rows 1:4 / srpt | burst 8 | **110.2** | 108.5 | +1.6% | 114.3 | 115.2 | -0.8% | 132 | 4 (4618) | 1.32 / 7.9 / 17.7 | 122 / 288 | 51.5 / 76.6 | 55 / 125 | 22% | 6.38 | 0 | 1.0% |
| `ci_43_kv6_best_b` | 43 | 6 | fill_rows 1:4 / srpt | burst 8 | **108.0** | 109.1 | -1.0% | 111.2 | 115.0 | -3.3% | 130 | 5 (3779) | 1.35 / 6.9 / 32.4 | 130 / 350 | 54.8 / 68.5 | 59 / 130 | 23% | 6.31 | 11 | 0.8% |
| `ci_43_kv8_pfq8` | 43 | 8 | prefill_first / fifo | round robin, quantum 8 | **77.7** | 77.7 | -0.0% | 108.2 | 108.9 | -0.6% | 156 | 11 (29662) | 1.41 / 9.7 / 12.9 | 97 / 122 | 10.1 / 12.9 | 29 / 106 | 25% | 6.36 | 0 | 0.8% |
| `ci_43_kv6_pfq8` | 43 | 6 | prefill_first / fifo | round robin, quantum 8 | **70.9** | 77.0 | -7.9% | 104.5 | 107.7 | -3.0% | 152 | 14 (32870) | 1.59 / 8.5 / 30.3 | 95 / 125 | 9.6 / 14.4 | 30 / 93 | 27% | 6.24 | 8 | 0.5% |
| `ci_43_kv8_fr4` | 43 | 8 | fill_rows 1:4 / srpt | round robin, quantum 8 | **77.3** | 77.3 | -0.0% | 108.3 | 109.2 | -0.9% | 155 | 11 (30216) | 1.42 / 6.0 / 20.4 | 98 / 131 | 2.1 / 3.1 | 30 / 104 | 25% | 6.35 | 0 | 0.7% |
| `ci_43_kv6_fr4` | 43 | 6 | fill_rows 1:4 / srpt | round robin, quantum 8 | **70.9** | 76.4 | -7.2% | 104.2 | 107.5 | -3.1% | 152 | 13 (32480) | 1.47 / 6.0 / 33.2 | 99 / 146 | 2.2 / 3.3 | 29 / 94 | 27% | 6.21 | 11 | 0.6% |
| `ci_43_kv8_ratio12` | 43 | 8 | ratio 1:12 / fifo | round robin, quantum 8 | **71.1** | 74.6 | -4.6% | 105.3 | 108.4 | -2.9% | 148 | 13 (33434) | 2.67 / 15.0 / 33.6 | 95 / 132 | 2.2 / 2.8 | 31 / 91 | 25% | 6.19 | 0 | 1.7% |
| `ci_43_kv8_df10` | 43 | 8 | decode_first <= 10 s / fifo | round robin, quantum 8 | **70.3** | 72.3 | -2.8% | 101.4 | 104.0 | -2.5% | 142 | 9 (30562) | 11.56 / 22.5 / 34.2 | 78 / 106 | 9.6 / 24.5 | 36 / 101 | 23% | 5.90 | 0 | 2.2% |
| `ci_43_kv6_pf_a` | 43 | 6 | prefill_first / fifo | kept to the end | **105.8** | 108.9 | -2.9% | 111.6 | 114.9 | -2.8% | 127 | 5 (3881) | 32.86 / 58.6 / 79.6 | 51 / 69 | 8.9 / 32.3 | 58 / 129 | 23% | 6.32 | 7 | 1.1% |
| `ci_26_kv8_best` | 26.3 | 8 | fill_rows 1:4 / srpt | burst 8 | **144.9** | 147.4 | -1.7% | 161.7 | 164.3 | -1.6% | 194 | 5 (15878) | 1.27 / 5.4 / 13.8 | 76 / 209 | 25.5 / 37.5 | 32 / 80 | 29% | 6.13 | 0 | 1.0% |
| `ci_26_kv6_best` | 26.3 | 6 | fill_rows 1:4 / srpt | burst 8 | **146.1** | 148.5 | -1.6% | 160.6 | 165.4 | -2.9% | 187 | 3 (12829) | 1.23 / 5.1 / 21.8 | 71 / 214 | 29.7 / 39.7 | 34 / 86 | 29% | 6.11 | 11 | 1.1% |
| `ci_26_kv8_pfq8` | 26.3 | 8 | prefill_first / fifo | round robin, quantum 8 | **144.6** | 149.6 | -3.3% | 155.0 | 157.8 | -1.8% | 202 | 6 (11855) | 1.88 / 7.2 / 12.3 | 62 / 81 | 10.5 / 12.6 | 23 / 90 | 30% | 6.09 | 0 | 1.4% |
| `ci_26_kv6_pfq8` | 26.3 | 6 | prefill_first / fifo | round robin, quantum 8 | **144.1** | 149.1 | -3.4% | 151.9 | 158.2 | -4.0% | 201 | 5 (9706) | 2.03 / 6.5 / 25.8 | 61 / 83 | 9.4 / 25.5 | 23 / 88 | 32% | 6.05 | 8 | 1.1% |
| `ci_26_kv8_fr4` | 26.3 | 8 | fill_rows 1:4 / srpt | round robin, quantum 8 | **145.4** | 150.4 | -3.3% | 156.4 | 158.9 | -1.5% | 201 | 6 (12129) | 1.61 / 5.3 / 12.0 | 65 / 91 | 2.0 / 2.8 | 25 / 88 | 30% | 6.12 | 0 | 1.2% |
| `ci_26_kv6_fr4` | 26.3 | 6 | fill_rows 1:4 / srpt | round robin, quantum 8 | **141.1** | 150.4 | -6.2% | 152.4 | 159.2 | -4.2% | 200 | 6 (13099) | 1.45 / 5.8 / 22.5 | 63 / 94 | 2.1 / 3.2 | 24 / 90 | 32% | 6.08 | 10 | 1.2% |

Reading:
- The loop and the simulator agree when the simulator is given the loop's rules and the client's end rule:
  with 8 M of KV the emitted rate is within -0.6 to -1.8 % of the simulated one in the six runs that did not
  overlap with other runs' start-up (-2.5 and -2.9 % in `ratio12` and `df10`, whose passes ended 6 to 7 s late in
  all because of that load), and the client's figure within +1.6 to -3.3 % (it is a noisier quantity: one long
  request that ends just before or just after the 930 s cut moves it by several per cent).
- With 6 M of KV the real store evicts (7 to 11 conversations in a run; one of them, 98,304 tokens = 24 passes,
  came back) where the simulator's accounting evicts nothing: emitted is 3 to 4 % under the simulation. The pool
  with 8 M peaked at 6.9 to 7.2 M tokens in 45 to 47 conversations (section 6).
- Against `sim.py`'s figures for the recorded hour (158 tok/s at a 43 ms pass, 237 at 26.3 ms: tokens EMITTED in
  3600 s) the ci runs are far lower, for reasons that are not the loop's: section 6.
- The policy "which pass next" moves the client's figure little (prefill_first 77.7, fill_rows 77.3 at 43 ms /
  8 M; ratio 1:12 and decode_first with a 10 s bound 71.1 and 70.3, in runs that also lost 2 % to machine load).
  What moves it is how the decode ROWS are shared when more requests are prefilled than there are rows:
  round robin 77.7, rows kept to the end 105.8 (6 M), first burst then oldest first 110.2 tok/s at 43 ms. At
  26.3 ms the three give the same client figure in this shape (144.6 to 146.1) although burst emits 4 % more
  (161.7 against 155.0). Section 4.


## 2. How output length is decided in an AgentX run

By the client, exactly, per request. (M)
- The scenario `inferencex-agentx-mvp` sets `max_completion_tokens` of every request to the trace's RECORDED output
  length of that turn (`aiperf/dataset/loader/weka_trace.py: _cap_output`; a recorded 0 becomes 1) and injects
  `ignore_eos: true` (`agentx.log`: "injecting extra_inputs.ignore_eos=true"). The body the server receives has
  exactly: `messages`, `model`, `stream: true`, `max_completion_tokens`, `ignore_eos: true`,
  `stream_options: {include_usage: true}`; headers `X-Request-ID`, `X-Correlation-ID` (376 captured bodies,
  `capture1/requests.jsonl`). No `tools`, no sampling parameters.
- So the model's EOS plays no part: a server must generate exactly `max_completion_tokens` tokens and not stop
  at EOS. The recorded MiMo run did (2101 of 2101 requests have `osl_mismatch_diff_pct` = 0); its p50 310 /
  p90 2192 output tokens are the trace's lengths, not MiMo's. The emulated decode ends a request the same way: at
  `max_completion_tokens`, EOS ignored when the request says so (without `ignore_eos` the loop stops at the
  tokenizer's EOS, id 120025; the emulated engine never emits it). In the runs here every profiling request got
  exactly its length (`ci_43_kv6_pf_a`: 127 of 127, server `max_new` = client OSL, server prompt count = client
  ISL: the client takes both from `usage`, `--use-server-token-count`).
- Warmup requests carry `max_completion_tokens: 1` (65 of them in the ci shape, all answered with one token).
- The next turn's prompt is the previous prompt + the trace's RECORDED assistant text + the new user / tool
  content, never what the server generated: 316 of 316 pure-append turn pairs in the capture continue with recorded
  text, 0 with the server's output (the capture server answered "x x x"). The other 17 of 333 pairs are not pure
  appends (the earlier messages changed: compaction or an edit).
- What this makes of an emulated result: output lengths, prompts and the request sequence are those a real
  Hy4-preview server would see (its tokenizer and template are the real ones: prompt lengths are real). The
  Hy4 template ends the prompt with `<think:opensource>` (reasoning on): a real server would stream the first part
  as `reasoning_content`; the emulation streams everything as `content`. The client counts both from `usage`.
- Hy4's tokenizer gives 3.2 % fewer tokens than MiMo's on the same text (28 captured prompts: 6,640,057
  against 6,862,175), so the recorded run's "756K" largest prompt is about 701K here.

## 3. Host costs per request (M; `bench_host.py`, one thread, log `serve_runs/host/host_costs.log`, `.json`)

Requests captured from the client (`capture1/bodies`, 376 in arrival order); the four nearest to the workload's
p10 / p50 / p90 / max prompt that continue a conversation. Hy4 tokenizer (`tokenizers` 0.22.2) and template.

| prompt tokens (target) | 36,459 (37K) | 94,177 (94K) | 233,234 (225K) | 701,476 (756K) |
|---|---|---|---|---|
| body, bytes | 141,709 | 365,959 | 907,897 | 2,721,195 |
| JSON parse (orjson), ms | 0.1 | 0.4 | 1.1 | 2.8 |
| chat template (jinja, 5 / 51 / 47 / 422 messages), ms | 0.3 | 1.4 | 1.4 | 10.3 |
| tokenise whole, `encode` (holds the GIL), ms | 60.1 | 184.4 | 454.0 | 1465.7 |
| tokenise whole, `encode_batch_fast` (GIL released, no offsets), ms | 49.8 | 148.0 | 398.9 | 1080.6 |
| tokenise incrementally (lookup + tail + chains), ms | 5.2 | 1.7 | 34.2 | 12.7 |
| ... new tokens tokenised | 3,409 | 464 | 18,962 | 3,472 |
| `PrefixIndex.match` as shipped (list of ints), ms | 0.8 | 2.1 | 5.6 | 21.2 |
| `PrefixIndex.register` as shipped, ms | 0.8 | 2.2 | 4.9 | 21.2 |
| block chain of the whole prompt on a numpy array, ms | 0.1 | 0.4 | 1.0 | 3.0 |
| block chain, new blocks only + lookup in the index, ms | 0.006 | 0.013 | 0.10 | 0.12 |
| exact common prefix with the stored ids (numpy), ms | 0.006 | 0.015 | 0.031 | 0.093 |
| detokenise (`DecodeStream`), us per output token | 0.88 | 0.90 | 0.89 | 0.88 |
| SSE chunk (orjson), us per output token | 0.5 | 0.6 | 0.8 | 1.5 |

- Tokenising a whole prompt is NOT negligible against a 0.47 s prefill pass: 2.0 us per token, 0.15 to 0.19 s at
  the median prompt, 1.1 to 1.5 s at the largest; and `Tokenizer.encode` holds the GIL for all of it (another
  Python thread ran at 0.4 to 5 % of its speed meanwhile), which in a one-process server stops the device thread.
  `encode_batch_fast([text])` releases the GIL (other thread at 96 to 102 %) and is 1.2 to 1.4 times faster.
- Incremental form (`prompt.py`; PLAN.md section 5), built and used by the server: over the 340 continuation
  turns of the capture it tokenises 1,807 tokens at the median (mean 7,965) instead of the whole prompt; template
  + encode p50 4.9 ms, mean 14.3 ms. Its ids are those of the whole tokenisation on 376 of 376 captured requests in
  arrival order (`bench_host.py` asserts it on its rows; `tests/test_prompt.py` on the first 120 and on synthetic
  turns with edits and with a turn token inside a message), 0 fallbacks.
- The store's prefix search costs 21 ms twice per request at 700K tokens as shipped (the chain is hashed from a
  Python list); the loop computes the same chain (`scheduler.block_chain`, digest for digest, asserted) on the
  numpy ids in the host worker, reusing the stored conversation's digests: 0.1 ms. `KvStore` bookkeeping itself is
  negligible: `begin` + pairs + `end` 7 us, `tables()` for 8 bound rows 0.19 ms.
- In the live server (4 host threads beside the asyncio loop and the device thread) the host work of a
  continuation was p50 17 to 30 ms per request over the fifteen ci runs (all requests: p50 20 to 38, p90 133 to 583 ms; four to five times the single-thread figure: the host threads share the interpreter with the asyncio loop and the device thread, and the machine with up to 13 other runs), a whole tokenisation 0.13 s at the
  median; these are real work in every run below, not sleeps. The client's TTFT is the server's own
  (submit -> first token) + host time + 2.5 ms at the median (p90 13.8 ms; `ci_43_kv6_pf_a`).
- The emulated passes end on time: a bare `time.sleep` ended 2.9 ms late after 0.57 s and 0.27 ms late after
  43 ms on this host (it would have biased decode by 0.6 to 1 %); the engine sleeps to just before the end and
  spins the last 0.5 ms (3 us late per pass; the first run, `ci_43_kv6_pf_a`, still had the bare sleep).


## 4. Policies

Two decisions, of very different weight.

**Which pass next (prefill or decode).** A prefill pass stalls every decoding row for 10 to 13 decode passes, and a
request cannot decode before its prefill. Implemented (`policy.py`): `prefill_first`; `decode_first(max_wait)`;
`ratio(k)` (one prefill pass per k decode passes while rows are active); `fill_rows(k)` (prefill first while a row
is free and the next prefill is short, 2 passes or fewer; otherwise `ratio(k)`); and the order of the prefill
queue, `fifo` or `srpt` (fewest remaining passes first; a long prefill is put aside at a chunk boundary: one
copy-out and one copy-in more).
Result, simulator and client alike: the choice moves throughput by about 1 % as long as prefill is not held back
for long, because the device is saturated and every pass it runs is needed (decode_first with a 60 s bound loses 6
to 20 %: rows run empty). It moves latency: prefill_first has the best median TTFT but lets one long first-turn
prefill stall every stream for up to 20 s (a 500K prompt is 120 passes); `ratio 1:12` bounds the longest gap in a
request to 2.8 s and pays with TTFT p90 (9.0 against 4.0 s); `fill_rows 1:4` with `srpt` is the compromise used
below: TTFT p50 / p90 1.6 / 4.1 s against prefill_first's 1.5 / 4.0, longest gap p90 / max 3.1 / 4.4 s against
7.3 / 20.9 (S, recorded hour, 43 ms). With the client: longest gap p90 / max 2.1 / 3.1 s against 10.1 / 12.9 s,
TTFT p90 6.0 against 9.7 s, the same throughput (`ci_43_kv8_fr4` against `ci_43_kv8_pfq8`).

**Who holds the decode rows** when more requests are prefilled than a pass has rows (with 16 lanes and 8 rows:
most of the time; 11 to 13 requests in flight). The simulator hands every prefilled request a row in turn, each
pass, free of charge. On the store a change of binding is a table write (3.6 ms), so the loop offers:
- rows kept to the end of the request (`row_quantum = 0`);
- round robin: hand-overs every `row_quantum` passes, all of a round in one table write (quantum 8: 0.5 % of the
  device's time in table writes; every pass: 8 %);
- `first_burst = b`: a request gets its first b tokens as soon as it is prefilled, then rows stay with the
  OLDEST requests until they end; optionally `short_first = n`: requests with at most n tokens left go before the
  long ones (the length is known: `max_completion_tokens` with `ignore_eos`).
This decides TTFT, request latency AND the client's throughput figure, because the client counts only requests
that complete: what is part-way through when the run ends is cancelled and lost (section 6). Round robin keeps 11
to 13 requests part-way, oldest-first 8.

Simulator, the recorded hour (the MiMo run's export as the workload, 16 lanes, KV 6 M, traced prefill, the
client's end-of-run rule; `sim_policy.py --client-end`; all tables, also for 900 s, in
`serve_runs/sim/policy_tables.md`, raw in `policies_recorded_*_client_end.json`). "client" = tokens of the requests
completed by 3630 s over the phase; "emitted" = tokens produced in the 3600 s:

3600 s of profiling, decode pass 43 ms:

| which pass next / prefill queue; decode rows | client tok/s | emitted tok/s | completed | cancelled (tokens) | TTFT p50 / p90 / p99 s | ITL p50 / p90 ms | longest gap p90 / max s | request p50 / p90 s | table writes |
|---|---|---|---|---|---|---|---|---|---|
| the simulator's own rules: prefill first; every prefilled request takes turns each pass, free | 140.8 | 151.6 | 541 | 10 (38751) | 1.17 / 4.1 / 17.2 | 108 / 150 | 7.8 / 19.1 | 40 / 240 | 0 |
| prefill_first / fifo; rows kept to the end | 147.2 | 153.0 | 495 | 5 (19510) | 69.17 / 125.6 / 171.9 | 51 / 64 | 6.2 / 22.5 | 97 / 208 | 529 |
| prefill_first / fifo; round robin every pass | 123.6 | 141.4 | 511 | 14 (64176) | 1.15 / 3.5 / 16.9 | 123 / 164 | 8.2 / 20.9 | 44 / 257 | 60835 |
| prefill_first / fifo; round robin, quantum 8 | 137.3 | 150.0 | 537 | 11 (45874) | 1.53 / 4.0 / 18.8 | 110 / 151 | 7.3 / 20.9 | 40 / 241 | 8360 |
| prefill_first / fifo; round robin, quantum 64 | 140.8 | 151.4 | 539 | 8 (38085) | 5.63 / 11.3 / 25.6 | 100 / 144 | 14.3 / 27.7 | 43 / 242 | 1360 |
| ratio 1:4 / fifo; quantum 8 | 136.9 | 150.0 | 535 | 12 (46907) | 1.64 / 4.5 / 16.8 | 110 / 152 | 3.1 / 4.4 | 40 / 238 | 8373 |
| ratio 1:12 / fifo; quantum 8 | 138.0 | 149.8 | 534 | 11 (42497) | 1.98 / 9.0 / 24.6 | 109 / 151 | 2.0 / 2.8 | 43 / 239 | 8348 |
| ratio 1:48 / srpt; quantum 8 | 142.2 | 147.6 | 541 | 8 (19274) | 4.54 / 20.8 / 161.0 | 107 / 131 | 1.6 / 1.8 | 43 / 253 | 8211 |
| fill_rows 1:4 / srpt; quantum 8 | 137.2 | 150.1 | 535 | 10 (46497) | 1.58 / 4.1 / 15.0 | 111 / 152 | 3.1 / 4.4 | 40 / 240 | 8365 |
| fill_rows 1:12 / srpt; quantum 8 | 138.0 | 150.0 | 535 | 11 (43046) | 1.80 / 5.3 / 23.5 | 111 / 151 | 2.0 / 2.9 | 41 / 240 | 8350 |
| decode_first <= 2 s / fifo; quantum 8 | 138.0 | 149.8 | 531 | 11 (42367) | 3.57 / 6.7 / 26.1 | 108 / 150 | 7.3 / 23.7 | 44 / 241 | 8314 |
| decode_first <= 10 s / fifo; quantum 8 | 139.7 | 148.6 | 525 | 13 (31374) | 11.58 / 15.2 / 30.4 | 104 / 139 | 7.3 / 27.2 | 50 / 235 | 8255 |
| decode_first <= 60 s / srpt; quantum 8 | 132.3 | 143.2 | 484 | 11 (39201) | 46.69 / 68.8 / 82.6 | 91 / 127 | 14.3 / 30.9 | 85 / 219 | 6773 |
| prefill_first / fifo; burst 8, then oldest first | 147.9 | 152.7 | 496 | 4 (16147) | 1.15 / 4.2 / 16.7 | 205 / 731 | 109.5 / 263.8 | 96 / 244 | 1266 |
| **fill_rows 1:4 / srpt; burst 8, then oldest first** | 146.2 | 152.6 | 488 | 8 (22536) | 1.30 / 3.5 / 22.2 | 210 / 778 | 108.5 / 215.6 | 100 / 222 | 1339 |
| ratio 1:12 / srpt; burst 8, then oldest first | 146.9 | 152.5 | 491 | 7 (19801) | 1.63 / 4.9 / 29.9 | 205 / 776 | 121.4 / 197.0 | 99 / 208 | 1425 |
| decode_first <= 10 s / srpt; burst 8, then oldest first | 145.6 | 151.2 | 485 | 8 (19727) | 11.15 / 16.3 / 31.2 | 185 / 684 | 114.4 / 190.9 | 99 / 209 | 1015 |
| fill_rows 1:4 / srpt; burst 8, <= 512 tokens left first, then oldest | 146.3 | 152.0 | 537 | 9 (20476) | 1.28 / 3.2 / 12.8 | 54 / 242 | 189.4 / 460.9 | 21 / 357 | 1204 |
| fill_rows 1:4 / srpt; burst 8, then fewest tokens left first | 138.1 | 145.5 | 639 | 16 (26585) | 1.28 / 3.0 / 13.2 | 52 / 77 | 1.7 / 1160.3 | 21 / 110 | 1301 |

3600 s of profiling, decode pass 26.3 ms:

| which pass next / prefill queue; decode rows | client tok/s | emitted tok/s | completed | cancelled (tokens) | TTFT p50 / p90 / p99 s | ITL p50 / p90 ms | longest gap p90 / max s | request p50 / p90 s | table writes |
|---|---|---|---|---|---|---|---|---|---|
| the simulator's own rules: prefill first; every prefilled request takes turns each pass, free | 220.6 | 226.2 | 745 | 6 (19080) | 1.15 / 4.0 / 13.9 | 60 / 87 | 7.0 / 17.0 | 24 / 143 | 0 |
| prefill_first / fifo; rows kept to the end | 221.7 | 228.6 | 712 | 12 (25016) | 25.56 / 62.8 / 164.5 | 33 / 44 | 6.9 / 24.1 | 48 / 156 | 774 |
| prefill_first / fifo; round robin every pass | 195.6 | 207.2 | 687 | 6 (42258) | 1.12 / 3.4 / 16.3 | 69 / 102 | 8.0 / 18.2 | 28 / 158 | 82480 |
| prefill_first / fifo; round robin, quantum 8 | 208.3 | 223.5 | 728 | 10 (55317) | 1.27 / 4.0 / 15.2 | 58 / 89 | 7.2 / 17.8 | 25 / 145 | 11496 |
| prefill_first / fifo; round robin, quantum 64 | 213.4 | 225.5 | 737 | 7 (43721) | 3.03 / 7.4 / 16.5 | 52 / 85 | 9.4 / 19.5 | 25 / 143 | 1903 |
| ratio 1:4 / fifo; quantum 8 | 212.6 | 223.8 | 728 | 8 (40621) | 1.38 / 4.5 / 13.5 | 60 / 90 | 2.5 / 4.1 | 25 / 146 | 11397 |
| ratio 1:12 / fifo; quantum 8 | 210.7 | 223.2 | 725 | 7 (45659) | 1.58 / 5.3 / 16.4 | 60 / 89 | 1.6 / 1.9 | 26 / 146 | 11474 |
| ratio 1:48 / srpt; quantum 8 | 209.7 | 223.6 | 720 | 13 (47882) | 2.91 / 12.7 / 68.7 | 55 / 79 | 1.1 / 1.3 | 26 / 148 | 11244 |
| fill_rows 1:4 / srpt; quantum 8 | 219.6 | 223.8 | 729 | 5 (14755) | 1.29 / 3.4 / 11.8 | 61 / 91 | 2.6 / 3.4 | 25 / 148 | 11455 |
| fill_rows 1:12 / srpt; quantum 8 | 212.7 | 223.7 | 729 | 6 (39610) | 1.50 / 4.3 / 14.5 | 61 / 91 | 1.7 / 3.2 | 26 / 146 | 11424 |
| decode_first <= 2 s / fifo; quantum 8 | 208.0 | 222.5 | 724 | 10 (52835) | 3.32 / 7.0 / 15.5 | 57 / 87 | 7.9 / 23.4 | 27 / 139 | 11246 |
| decode_first <= 10 s / fifo; quantum 8 | 207.5 | 218.9 | 701 | 8 (40704) | 11.26 / 15.3 / 21.7 | 50 / 81 | 9.1 / 21.4 | 33 / 145 | 10123 |
| decode_first <= 60 s / srpt; quantum 8 | 181.9 | 186.2 | 583 | 10 (13828) | 58.33 / 72.7 / 87.6 | 45 / 67 | 12.6 / 38.4 | 78 / 155 | 5473 |
| prefill_first / fifo; burst 8, then oldest first | 219.0 | 228.0 | 710 | 12 (32716) | 1.12 / 4.2 / 16.5 | 84 / 329 | 57.9 / 192.5 | 48 / 149 | 1758 |
| **fill_rows 1:4 / srpt; burst 8, then oldest first** | 217.3 | 228.4 | 703 | 15 (40270) | 1.20 / 3.2 / 12.1 | 83 / 322 | 58.8 / 189.6 | 46 / 155 | 1886 |
| ratio 1:12 / srpt; burst 8, then oldest first | 217.5 | 228.0 | 706 | 14 (38114) | 1.41 / 4.0 / 16.7 | 86 / 337 | 58.9 / 187.3 | 48 / 159 | 2024 |
| decode_first <= 10 s / srpt; burst 8, then oldest first | 216.6 | 223.4 | 697 | 12 (24985) | 11.12 / 16.1 / 29.3 | 65 / 256 | 52.8 / 146.3 | 49 / 154 | 1301 |
| fill_rows 1:4 / srpt; burst 8, <= 512 tokens left first, then oldest | 220.5 | 227.7 | 708 | 7 (25799) | 1.17 / 2.7 / 10.8 | 35 / 113 | 80.7 / 346.0 | 15 / 188 | 1587 |
| fill_rows 1:4 / srpt; burst 8, then fewest tokens left first | 209.4 | 218.5 | 853 | 7 (32928) | 1.19 / 2.9 / 11.7 | 34 / 59 | 1.7 / 1000.2 | 15 / 80 | 1708 |

With the real client (ci shape; rows of section 1): rows kept 105.8 tok/s with TTFT p50 32.9 s; round robin 77.7
with TTFT p50 1.41 s; burst 8 then oldest first 110.2 with TTFT p50 1.32 s (43 ms, KV 8 M except the first, 6 M).

What the choice costs, said plainly:
- "burst, then oldest first" has the best client throughput and a TTFT as good as round robin's, but a request
  that is not among the 8 oldest WAITS after its first 8 tokens: the longest gap inside a request is 51 s at p90
  with the client (109 s in the simulated hour), the client's ITL doubles (122 against 97 ms), and the median
  request takes 55 s instead of 29 s (client, 43 ms). It is "rows kept" with the first tokens moved forward; it
  improves the TTFT number, not the time a request takes.
- Round robin serves the short requests sooner (median request 29 s) and more requests per hour (537 against 488,
  S), and emits the same tokens (150.0 against 152.6 tok/s, S); the client's figure is 7 % lower in an hour (137
  against 146, S) and 30 % lower in the 900 s shape at 43 ms (77.7 against 110.2, M) only because more of what
  it emitted belonged to requests that were cancelled at the end.
- `short_first = 512` in the simulated hour keeps the throughput of oldest-first (146.3) and brings the median
  request to 21 s, at the price of the long requests (p90 357 s against 240 s); in the 900 s shape it loses
  (97 against 115 tok/s, S): the long requests it delays are the ones cut off. One ci run with the client
  (`ci_43_kv8_short512`, 43 ms, 8 M): 89.5 tok/s, 159 requests completed, 9 cancelled, TTFT p50 / p90 1.30 /
  5.5 s, median request 17.7 s, p90 186 s (burst 8 alone: 110.2 tok/s, 132 requests, median 55 s, p90 125 s).
  That run's per-request client export was overwritten (section 7); the figures are from its
  `first_run/profile_export_aiperf.json`.
- For the owner's objective as the client measures it, the configuration used for the full run is
  `fill_rows 1:4 / srpt / first_burst 8`. If request latency counts, round robin with quantum 8 is the other
  candidate, and the difference between them is an artefact of where the benchmark stops.


## 5. The interface the real engines must implement, and what each lacks today

`engine.Engine` (six operations, each one atomic use of the device, called only from the device-owner thread):

    copy_in(pairs)                 [(pool frame, workbench frame)]: the prefix [0, restart) before a prefill
    prefill_pass(start, end, ids)  one chunk pass in the workbench; start % 4096 == 0, end - start <= 4096
    copy_out(pairs)                [(workbench frame, pool frame)]: whole frames from restart // 8192
    copy_pool(pairs)               [(pool frame, pool frame)]: the shared start of a forked conversation
    write_tables(tables)           KvStore.tables() after a binding or a mapping changed
    decode_pass(steps) -> ids      steps = [(row, input token, position)] of the active rows; one token per step

`rows` (8, later 16) and `chunk` (4096) are attributes. The pairs and tables come from the real `KvStore`
(`begin`, `copy_in`, `copy_out`, `fork`, `bind`, `unbind`, `tables`, `end(cached, trim=True)`), which the
scheduler owns; conversations are found with the store's `PrefixIndex` (through `scheduler.ChainIndex`, the same
dictionaries fed with chains computed on the host workers). The loop's contract towards the engine, asserted
by `tests/test_scheduler.py` on a checking engine: the prefix of a pass is in the workbench before it; a request
joins a decode pass only after its copy-out; its first step is (last prompt token, position N - 1), then
consecutive positions; never more steps than rows, a row at most once per pass; tables are rewritten before
the first pass after any bind / unbind.

What is missing behind it today (read from the pieces' code and documents, nothing of this was run here):

| engine | has | lacks for this interface |
|---|---|---|
| store: `fused/kv_store/engine.py` `Engine` | `copy_in` / `copy_out` (`KvCopy`), `sync_tables()`, `prefill` per pass (`StackPrefill.__call__`), all exercised on 32 chips with the prefill stack | (1) `Engine.begin` runs a WHOLE request (reserve, copy-in, every pass, copy-out) in one call: the loop needs the four steps as separate calls (they exist as members; a 40-line adapter) so that decode passes and other conversations' prefills can go between chunk passes. (2) No pool-to-pool copy object for `copy_pool` (README: "three `KvCopy` objects"; the engine builds two). (3) The constructor replaces `store.on_evict` with its own: the loop's callback has to be chained. (4) The workbench is a user slot of the stack: 131,072 tokens in the runs so far; the workload needs 1,048,576 (prompts up to 701K: "Not done: a workbench of 819,200 tokens"). (5) Pool of 6 M tokens = 732 frames: 183 on the board so far. (6) `max_new` reservation and `trim` not exercised on the board; copies and table writes untraced (9 ms per request; the emulation charges that). |
| prefill: the stack's adapter (`StackPrefill`) | one traced pass for one conversation at any 32-grid start; KV only | (1) Prefill and decode weights resident together on one mesh: not done (DRAM: 20.9 GB prefill + 15.0 GB decode per chip against 34.2 GB: one copy of the experts in one layout is the open joint decision), and the two sides open the mesh differently (torus fabric, L1_SMALL 1536, 256 MB trace region). This is the blocker for a real engine behind this loop. (2) It returns nothing but KV, which is what the loop assumes (the first token costs a decode pass at N - 1). (3) Pass time: the fit used here (0.430 s + 0.030 ms per token + 0.021 s per 100K) gives 0.47 s for a small append at 100K; the store's own 78-layer replay measured 0.52 s for one-pass requests and 0.551 s per pass on average (`mk10_engine_replay_L78`): 10 % more than the fit for small passes; both are one `ServeConfig` field. |
| decode: `fused/model` (`Stack`) | 6 chained layers, 8 rows, one trace, 502 us per layer (39.2 ms per 78 layers, extrapolated) | (1) 78 layers (per-layer L1 state fits 8 layers: its requests 1 to 5). (2) The KV side of a pass: the selection table and the new token's cached row are written by the host; no full-indexer layer (scan, merge, cut), no latent append kernel, the frame-table patch not applied: decode has never read or written a pool the store filled, so `write_tables` + `decode_pass` on bound rows does not exist yet. (3) The ends of a step on the device: embedding in and head / final norm / LM head / arg-max out go through the host and ttnn modules and are not in the 39 ms. (4) A step always computes 8 rows: an unbound row must cost nothing and write nothing (the patched append skips unmapped frames; what the selection does for an unbound row is not stated). (5) Positions per row per step (`set_rope`) and per-row context lengths as launch arguments. (6) Sampling: greedy on the host today; the interface returns ids. |

Things the loop does that the engines' owners should know:
- It restarts every append on the 4096 grid (the store's `Grant.restart`), so every request with new tokens costs
  at least one pass; a prompt that is cached whole costs none.
- It may take the workbench away from a long prefill at a chunk boundary (`queue = srpt`): `copy_out` of what was
  written so far, later `copy_in` of everything up to there. Only whole chunks, so the prefill is the same
  sequence of passes as without the interruption.
- Row hand-over: with more prefilled requests than rows, rows change hands every `row_quantum` passes, all changes
  of a round in ONE table write. If the store could bind more conversations than a pass decodes (tables for 16
  rows, 8 of them active per pass), hand-overs would cost no table write at all.
- A conversation is continued in place only when the new prompt's stored prefix reaches the stored
  conversation's last whole 4096-block (the store README's rule) and the conversation is idle; otherwise the
  shared frames are copied inside the pool (`KvStore.fork`) and the old conversation stays until the LRU takes
  it. In the ci runs this happened 5 to 6 times per run (two subagent conversations of 645K tokens that share
  32,768 tokens with their parent; one turn whose prompt grew from 45,560 to 76,897 tokens but shares only 8,192
  with the previous one).
- Conversations whose prompt is shorter than 4096 tokens can never be found again (no whole block): each turn is a
  new conversation of one frame, the old one waits for the LRU. Nothing is lost in passes (the restart would be
  0 anyway), only frames.


## 6. Where the loop, the client and `sim.py` disagree, and why

`sim.py`'s figures for 16 lanes with traced prefill (26.3 ms pass 237 tok/s, 35 ms 190, 45 ms 151, 55 ms 126; 158
at 43 ms) are tokens EMITTED in the recorded hour with the simulator's own rules. From there to what the client
reports, step by step (S; the recorded hour; `sim_policy.py`, files in `serve_runs/sim/`):

| | 26.3 ms | 43 ms |
|---|---|---|
| `sim.py` as quoted: pass time varying with the rows, appends restart on the 32 grid, KV 7.2 M: emitted | 237.0 | 158.0 |
| the pass time constant (as the emulation has it) | 236.4 | 157.3 |
| appends restart on the 4096 grid (the store's `Grant.restart`), KV 6 M | 226.1 | 151.6 |
| a compaction turn prefilled whole (the known `_admit` bug) | 225.8 | 151.6 |
| the store's copies | 225.6 | 151.4 |
| rows shared by round robin with quantum 8 and its table writes, instead of every pass for free | 223.5 | 150.0 |
| ... or rows to the oldest (burst 8): emitted | 228.4 | 152.6 |
| WHAT THE CLIENT REPORTS (completed requests only, 30 s of grace, over the phase): the simulator's own rules | 220.6 | 140.8 |
| ... round robin, quantum 8 | 208.3 | 137.3 |
| ... `fill_rows 1:4 / srpt / burst 8` | 217.3 | 146.2 |
| the same in the ci shape's 900 s on that workload (its first 900 s): client, round robin / burst 8 | 148.9 / 158.7 | 93.9 / 115.5 |

Every difference above 5 % and its cause:

1. `sim.py` counts emitted tokens; the client counts the tokens of requests that COMPLETED by the end of its
   grace (profiling time + 30 s) and cancels the rest. For MiMo (100 tokens/s per user) nothing was in flight at
   the end (cancelled 0), so the validation (551 against 547) could not see it. For this engine (23 tokens/s per
   user at 43 ms, outputs up to 15,568 tokens = 11 minutes) 4 to 14 requests with 4K to 33K generated tokens
   are cancelled in a 900 s run: the client's figure is 4 to 9 % below the emitted one in an hour (S) and 4 to
   32 % below it in the ci shape (M: 110.2 against 114.3 with oldest-first, 77.7 against 108.2 with round robin).
   The simulator is "wrong" here in the sense that its number is not the benchmark's; `PolicySim` has the rule
   (`stop_arrivals_at`, `grace`, `cancel_drain`).
2. The ci shape is not the recorded hour: a pool of 32 traces instead of 393 (prompts p50 100K, mean 117K Hy4
   tokens; the 16 first prompts alone are 3.5 M tokens), lanes that start at their trace offsets over the first
   300 s (with a slow engine only 3 trees are active for the first 5 minutes: nothing is "system idle", so the
   client's 10 s idle cap never pulls them forward; rows per pass 6.2 to 6.4 instead of 7.9), and 900 s. Emitted:
   108 tok/s (M, 43 ms) against 134 for the first 900 s of the recorded hour and 152 for the hour (S). This is
   the workload, not the loop: the simulator fed the run's own workload gives 108.9.
3. Decode rows: the simulator's round robin every pass costs nothing; on the store it would be a table write per
   pass (-7 % emitted, -12 % client, S). The loop's rounds of 8 passes cost 0.5 % (M: 0.52 % of the device's time
   in `ci_43_kv8_pfq8`).
4. KV: `sim.py` and `kv_occupancy.md` count exact tokens of the conversations the profiling phase uses and find 6 M
   enough for 16 lanes (no eviction in any simulation of these runs). The real store at 6 M evicted 7 to 11
   conversations per ci run, one of which (98,304 tokens, 24 passes) was needed again: emitted 3 to 4 % under
   the simulation, where the 8 M runs are within 1 to 2 %. What the simulator does not hold: whole frames of 8192
   (half a frame per conversation), `prompt + max_new` reserved while a request runs, conversations of the warmup
   that profiling never touches again, a conversation left behind by every turn that is not a continuation
   (5 to 7 forks per run; turns of conversations shorter than 4096 tokens), and stale copies never freed
   because the server is never told a conversation ended. The 8 M pools peaked at 6.9 to 7.2 M tokens in 45 to 47
   conversations (ci); the full run's pool held 5.86 M after its warmup alone.
5. The device thread's own time between passes: 0.5 to 0.8 % of the wall time at 43 ms, 1.0 to 1.4 % at 26.3 ms
   (bookkeeping, handing 6 tokens to the HTTP loop, the interpreter lock; of it 0.2 to 0.4 % is the emulation's
   sleeps ending late under the load of up to 14 runs at once). It is per pass, so its share grows as the pass
   shrinks: about 0.2 ms per pass.
6. Shared prefixes are a matter of content, not of lengths: `workload.py` takes the whole previous prompt as the
   prefix whenever the new prompt is longer. In `ci_43_kv6_pf_a` 2 of 80 turn pairs were not that (one prompt
   grew from 45,560 to 76,897 tokens but shares 8,192; one conversation had been evicted): 14.10 M tokens shared
   against 14.24 M assumed of 14.63 M. Conversely two subagent conversations of 645K tokens share their first
   32,768 tokens with their parent, which the store uses (fork) and the simulator does not know. Net effect on
   passes: 1 % (415 measured against 416 simulated at 8 M; 437 against 412 at 6 M with the re-prefill).
7. Host work in front of the loop: 17 to 30 ms per continuation (section 3), on the request's lane, not on the
   device: it lengthens TTFT by that much and nothing else measurable.
8. The client's phase is 940 s, not 930 s, whenever it cancels something: it waits 10 s for the cancelled
   requests to "return" although the server sees every connection closed within 0.2 s of the cancellation
   (`aiperf.log`: "Timeout waiting 10.0s for cancelled credits to return"). 1.1 % of every figure above.

**The full run** (`full_43_kv8_best`, M: the `full` shape, 3600 s of profiling, 393 traces, warmup 10 requests per
lane; 43 ms pass, 8 rows, KV 8 M, `fill_rows 1:4 / srpt / burst 8`; 2026-11-20 01:58 to 03:20 UTC):

| | measured | simulator on the run's own workload, loop's rules | `sim_policy` on the recorded MiMo hour, same policy (KV 6 M) | `sim.py` as quoted (emitted, its own rules) |
|---|---|---|---|---|
| client tok/s | **144.8** (527210 tokens of 525 requests / 3640 s) | 147.0 (-1.5%) | 146.2 | - |
| emitted tok/s in the 3600 s | 147.4 | 149.1 (-1.1%) | 152.6 | 158.0 |
| cancelled at the end | 4 requests, 7538 tokens | 1, 2306 | 8, 22536 | - |
| TTFT p50 / p90 / p99 s | 1.31 / 3.5 / 14.7 | 1.28 / 3.3 / 14.3 | 1.30 / 3.5 / 22.2 | 1.17 / 4.1 / 17.2 |
| ITL p50 / p90 ms | 176 / 599 | 174 / 538 | 210 / 778 | 108 / 150 |
| request p50 / p90 s | 79 / 192 | 80 / 177 | 100 / 222 | 40 / 240 |
| device: prefill / decode / tables + copies / thread between passes | 17.9% / 80.9% / 0.23% / 0.90% | 17.0% / 83.0% | 17 % / 83 % | 18 % / 82 % |
| rows per pass | 7.82 | 7.68 | 7.91 | 7.91 |
| prefill passes | 1178 | 1122 | - | - |
| KV | peak 8.00 M in 55 conversations, 29 evictions, 20480 tokens prefilled again | no eviction | - | - |

The loop under the real client is within 1.5 % of the simulator given its rules and the run's own workload, and
within 1 % (client figure) and 3.4 % (emitted) of `sim_policy`'s prediction from the MiMo recording. Against
`sim.py`'s quoted 158 the client's 144.8 is 8.4 % lower; the steps of the table at the top of this section take
158 to 146.2 (the 4096 grid and the KV budget 4 %, the client's end rule and the rows the rest), and the last 1 %
is in the measured column: evictions at 8 M (29 conversations, almost all stale), 0.9 % of the device thread's time
between passes, 6.2 s of late passes under machine load. Prompt tokens are Hy4's (mean 127,043 per request).

## 7. What did not behave as documented

- The interpreter named in the brief, `/mnt/data/zni/hy4/kernel/tt-metal/python_env/bin/python`, does not exist;
  the kernel tree is run with `/mnt/data/zni/hy4/tt-metal/python_env` (`tools/run_in_ktree.sh`), which is what
  this piece uses (it has aiohttp, tokenizers, jinja2, orjson: no venv was made, nothing installed).
- The client refuses a tokenizer PATH when `HF_HUB_OFFLINE=1` (`aiperf/common/tokenizer.py:
  _from_pretrained_local` calls `snapshot_download` on the name: "Repo id must be in the form ..."). The MiMo
  kit's driver passes a path and does not set the variable. To keep the hub offline the runs here give the
  client `--tokenizer tencent/Hy4-preview` and a hub cache of their own (`serve_runs/hf_hub`: the five tokenizer /
  template / config files copied from the model directory, and a link to the kit's cached trace dataset).
  Nothing was downloaded.
- `AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES` (in tt-inference-server's run spec) is not read by the client at
  the kit's pinned revision; the client replays recorded assistant text regardless (verified, section 2).
- `tokenizers.Tokenizer.encode` holds the GIL (section 3).
- `PrefixIndex` cannot find a conversation whose prompt is shorter than one 4096-block, and matches at block
  grain; the loop adds the exact common prefix (numpy) for a continued conversation, as `kv_store/engine.py` does.
- `kv_store/engine.py: Engine.__init__` overwrites `store.on_evict`.
- `KvStore.for_budget` accepts any budget, but a table entry is a frame's byte offset inside a DRAM bank as
  uint32: a pool has at most 2,445 frames (20.0 M tokens with 78 latent layers), and `tables()` raises
  `OverflowError` when a bound row holds a frame beyond it. This stopped the device thread of
  `goal_zero_c16_full` 2256 s into profiling (kv_tokens 1e9); the loop now caps the pool
  (`scheduler.max_pool_frames`).
- A mistake of this piece: `run_agentx.sh` was edited at 02:28 UTC while two runs started from it were still
  in their client step. bash reads a script as it goes, so `ci_43_kv8_short512` started its client a second time
  when the first ended (stopped by hand 3 minutes later; its first pass's summary files were saved, its
  per-request export was overwritten), and the full run would have done the same at its end: the old text was
  put back into the file the full run's shell holds open (02:46 UTC, compared byte for byte, the shell's read position at the line after the client). The script now gets a new inode when it
  changes.
- The store README's "16 slots need 6 M tokens" is a statement about exact tokens of live conversations; with
  the store's own overheads the ci shape wants about 7.2 M (item 4 above).

## 8. Not verified

- Anything on the device. No operation of the interface has run against a real engine; every latency is a
  parameter, and the three measured ones do not come from one configuration (decode 43 ms = two half-layers
  times 78; prefill from the trace-mode fit, which the store's replay found 10 % optimistic for small passes;
  store costs from a 131,072-token workbench).
- 16 rows; more than one prefill conversation per pass; a real sampler; `reasoning_content`; tool calls
  (`tools` goes to the template, the output is not parsed); non-streaming requests beyond a smoke test.
- The simulator comparison of the ci runs rests on `workload.load`'s reconstruction of trees and gaps from an
  export (written for the full shape); it reproduces the request sets to within 1 to 4 requests of 130 to 200.
- Behaviour when the pool is too small for the requests in flight (requests then wait for KV room in arrival
  order; `kv_waits` was 0 in every run).
- Robustness: no authentication, no request limits, no back-pressure towards a client that reads slowly (tokens
  queue in memory), one process.

## 9. What the client itself allows (the 800 tokens/s question; M, 2026-11-20 02:30 to 04:00 UTC)

The same server and emulated engine with the device made fast: 16 decode rows, the pass time for any number of rows,
KV not limiting (capped at the 20.0 M tokens a frame table can address), `fill_rows 1:4 / srpt / burst 8`.
"zero": decode pass 0.05 ms, prefill pass 1 ms, store operations 0. "traced / 10": every term of the traced prefill
pass divided by 10. The per-user rate is the client's own (`output_token_throughput_per_user`, median over
requests), so it includes whatever stalls a stream (prefill passes of other requests) and the loop's overhead.
Table: `summarize.py --goal`; rows as JSON in `serve_runs/sim/goal_*.json`.

ci shape (900 s of profiling, 32 traces):

| run | shape | lanes | decode pass ms | prefill | client tok/s | requests completed | mean output tokens / request | mean (p50) gap, a turn's return -> the next turn's send, s | lane time not in a request, per request, s | mean request s | per-user decode rate the client saw (p50), tok/s | TTFT p50 s | cancelled at the end (tokens) | server: emitted tok/s in the profiling time | server: tokens of completed requests | device prefill / decode / idle | rows / pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `goal_zero_c16` | ci | 16 | zero (0.05) | zero | **674.6** | 621 | 1010 | 15.3 (1.9) | 23.1 | 0.13 | 23070 | 0.03 | 0 (0) | 694.2 | 627419 | 0% / 3% / 95% | 1.01 |
| `goal_d1.7_pf01` | ci | 16 | 1.7 | traced / 10 | **619.2** | 534 | 1078 | 17.0 (2.0) | 24.6 | 2.36 | 570 | 0.13 | 0 (0) | 627.3 | 575832 | 8% / 60% / 31% | 1.77 |
| `goal_d5_pf01` | ci | 16 | 5 | traced / 10 | **539.8** | 491 | 1022 | 14.4 (2.0) | 23.5 | 5.86 | 186 | 0.13 | 0 (0) | 556.6 | 501992 | 7% / 87% / 4% | 3.18 |
| `goal_d10_pf01` | ci | 16 | 10 | traced / 10 | **445.8** | 424 | 988 | 14.8 (1.9) | 22.9 | 11.02 | 94 | 0.13 | 1 (12037) | 465.3 | 419082 | 6% / 93% / 0% | 5.03 |
| `goal_d15_pf01` | ci | 16 | 15 | traced / 10 | **348.9** | 371 | 884 | 13.9 (1.9) | 24.3 | 14.53 | 63 | 0.14 | 3 (31304) | 389.4 | 328010 | 6% / 93% / 0% | 6.25 |
| `goal_d20_pf01` | ci | 16 | 20 | traced / 10 | **276.8** | 338 | 770 | 14.1 (1.9) | 26.0 | 16.60 | 47 | 0.15 | 6 (56911) | 341.2 | 260238 | 4% / 95% / 0% | 7.20 |
| `goal_d1.7_pf1` | ci | 16 | 1.7 | traced | **495.9** | 454 | 1027 | 13.7 (1.9) | 21.3 | 10.40 | 269 | 2.04 | 6 (2046) | 518.7 | 466126 | 61% / 29% / 9% | 3.07 |
| `goal_d5_pf1` | ci | 16 | 5 | traced | **370.4** | 386 | 902 | 14.8 (1.9) | 23.3 | 14.04 | 94 | 1.79 | 4 (36408) | 422.4 | 348154 | 50% / 48% / 0% | 4.41 |
| `goal_d10_pf1` | ci | 16 | 10 | traced | **316.9** | 334 | 892 | 14.9 (1.8) | 23.3 | 19.82 | 58 | 1.36 | 4 (30878) | 342.4 | 297904 | 43% / 55% / 0% | 6.24 |
| `goal_d15_pf1` | ci | 16 | 15 | traced | **244.1** | 311 | 738 | 14.5 (1.8) | 23.5 | 22.79 | 38 | 1.46 | 5 (35491) | 280.1 | 229493 | 41% / 58% / 0% | 7.31 |
| `goal_d20_pf1` | ci | 16 | 20 | traced | **205.2** | 283 | 682 | 13.0 (1.8) | 24.6 | 26.33 | 30 | 1.27 | 6 (30076) | 234.4 | 192894 | 39% / 60% / 0% | 7.84 |
| `goal_zero_c32` | ci | 32 | zero (0.05) | zero | **1689.8** | 1656 | 949 | 12.6 (1.6) | 17.3 | 0.13 | 21522 | 0.03 | 0 (0) | 1739.7 | 1571503 | 0% / 9% / 89% | 1.03 |

full shape (3600 s, 393 traces), over the first 2100 s of profiling (the zero-cost run's server stopped at 2256 s:
with KV "unlimited" its pool reached the 20.0 M tokens a table can address, section 7; the other three were
stopped by hand at 2140 s for the same reason; figures from the clients' exports, counted the client's way:
tokens of the requests completed in the window over the window):

| run | window | tokens of requests completed in the window / window, tok/s | requests | mean output tokens / request | mean (p50) gap return -> next send, s | lane time not in a request, per request, s | mean request s | per-user rate the client saw (p50), tok/s | TTFT p50 s | server: emitted tok/s in the window | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `goal_zero_c16_full` | first 2100 s of 3600 | 860.1 | 1938 | 932 | 16.6 (1.7) | 17.2 | 0.11 | 23298 | 0.03 | 860.8 | last response in the export at 2245 s |
| `goal_full_d1_pf01` | first 2100 s of 3600 | 817.6 | 1798 | 955 | 17.0 (1.8) | 17.4 | 1.30 | 984 | 0.12 | 819.0 | last response in the export at 2166 s |
| `goal_full_d1.7_pf01` | first 2100 s of 3600 | 765.3 | 1599 | 1005 | 18.7 (1.8) | 18.9 | 2.16 | 570 | 0.13 | 768.8 | last response in the export at 2167 s |
| `goal_full_d5_pf01` | first 2100 s of 3600 | 646.2 | 1250 | 1086 | 20.4 (1.9) | 20.7 | 6.16 | 188 | 0.13 | 648.6 | last response in the export at 2154 s |

and over their first 900 s, for comparison with the ci shape:

| run | window | tokens of requests completed in the window / window, tok/s | requests | mean output tokens / request | mean (p50) gap return -> next send, s | lane time not in a request, per request, s | mean request s | per-user rate the client saw (p50), tok/s | TTFT p50 s | server: emitted tok/s in the window | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `goal_zero_c16_full` | first 900 s of 3600 | 827.5 | 691 | 1078 | 15.8 (1.9) | 20.7 | 0.11 | 21523 | 0.03 | 827.9 | last response in the export at 2245 s |
| `goal_full_d1_pf01` | first 900 s of 3600 | 726.0 | 634 | 1031 | 16.4 (1.9) | 21.3 | 1.41 | 990 | 0.12 | 727.4 | last response in the export at 2166 s |
| `goal_full_d1.7_pf01` | first 900 s of 3600 | 669.1 | 597 | 1009 | 16.1 (1.9) | 21.9 | 2.22 | 575 | 0.13 | 693.2 | last response in the export at 2167 s |
| `goal_full_d5_pf01` | first 900 s of 3600 | 622.1 | 558 | 1003 | 13.8 (1.9) | 20.0 | 5.76 | 186 | 0.13 | 623.2 | last response in the export at 2154 s |

Answers:
1. Zero cost, 16 lanes, ci shape: the client reports 674.6 tok/s (627,419 tokens of 621 requests; it divides by
   930 s, the 30 s of grace included although nothing was in flight: 697 per second of profiling; the server's own
   count 694). Nothing on the host bounds it: a request took 0.13 s on average (host work 12 ms at the median,
   26 ms mean; 1,010 tokens streamed at 23,000 tokens/s per stream) against 23.1 s that a lane spent outside a
   request per request. The bound is the client's own pacing (the traces' gaps, parents waiting for subagents, lanes
   starting over the first minutes). The simulator's 875 is for the recorded hour: the full shape with the real
   client gives 860 over its first 2100 s (828 over the first 900 s), so the ci shape's ceiling is about 20 % below
   the full shape's.
2. Per-user rate against throughput, measured. A lane's cycle is (time outside a request) + (request time), and
   the measurements fit `lanes x mean output / (outside + request)` with the "outside" time the client showed
   (17 to 23 s per request, more in the ci shape and early in a run, not the 17.9 s of the zero-cost
   simulation: a slower server gets less far into each trace, where the gaps are longer).
   | per-user rate the client saw | ci, prefill traced / 10 | ci, prefill traced | full shape, first 2100 s, prefill traced / 10 | the lead's arithmetic |
   |---|---|---|---|---|
   | zero cost | 675 | - | 860 | 875 |
   | 984 (1.0 ms pass) | - | - | 818 | - |
   | 570 (1.7 ms pass) | 619 | 496 at 269 per user: the 1.7 ms pass with traced prefill | 765 | about 800 |
   | 186 to 188 (5 ms) | 540 | - | 646 | - |
   | 94 (10 ms) | 446 | 370 (5 ms pass, traced prefill) | - | 566 at 100 |
   | 58 to 63 | 349 (15 ms) | 317 (10 ms pass, traced) | - | - |
   | 47 (20 ms) | 277 | - | - | 418 at 50 |
   | 30 to 38 | - | 205 to 244 (20 and 15 ms passes, traced) | - | - |
   So the measured values are 21 % (at 94 per user) to 34 % (at 47) below the arithmetic in the ci shape, and
   4 % below it at 570 per user in the full shape (2 % at zero cost);
   and with the prefill pass at its traced cost the per-user rate itself collapses (a 1.7 ms decode pass shows the
   client 269 tokens/s per user, because prefill takes 61 % of the device and stalls every stream).
3. Zero cost, 32 lanes, ci shape: 1689.8 tok/s as the client reports it (1,571,503 tokens of 1,656 requests;
   1,746 per second of profiling; the server's count 1,740). Simulator: 1,814 (recorded hour).

The one sentence: with 16 lanes, 800 tokens/s is above what the client allows in the ci shape at ANY speed (675),
and in the full shape it is 93 % of the client's ceiling (860): measured over the first 35 minutes, 570 tokens/s
per user gave 765 and 984 gave 818, so 800 needs about 800 tokens/s per user (interpolated), every stream,
with a prefill pass ten times cheaper than today's traced one. Not measured: the full hour at these settings (the
ceiling rose with the window: 828, 847, 860 at 900, 1600, 2100 s), and anything on the device.

Output length (section 2) cannot help: the client sets `max_completion_tokens` to the trace's recorded length for
every request and counts what the server reports in `usage`; a server that follows the request produces exactly
those tokens (mean 923 to 1,086 per completed request in the runs above, depending on which requests finish). More
tokens per request would mean ignoring `max_completion_tokens`. What does move the total is the number of lanes
(1,690 with 32) and anything that shortens the client's own gaps, which the server does not control.


## 10. The real engine behind the loop (2026-11-26, on the board)

Section 5's table ("what is missing behind it today") is answered by `board_engine.BoardEngine` on
`fused/model/prefill_decode_model.py` `PrefillDecodeModel(pool_frames=)`: the prefill stack's caches are ONE user slot,
the workbench; every conversation lives in a pool of frames of 8,192 positions; the fused decode model reads and
appends pool frames through the rows' frame tables (`DecodeModel(tables=True)`); the three copies are `KvCopy` programs
replayed as traces. `server.py --engine board` (launcher `serve_engine_board.sh`: the Galaxy lock for the server's
life, the device in the main thread, SIGTERM closes it) drives it with the unchanged `Scheduler`, which now takes the
pool's frames and the longest context from the engine. Changes to the loop itself: `KvStore.tables()` also gives the
rows' frames (the engine makes its own tables: its pool tensors are not both frame-major, kv_store/README.md);
`Scheduler.run_here` / `request_stop`; a submit after the loop ended is answered at once; `max_tokens` is cut to
what is left of the context instead of refusing a prompt that fits; `/health` is 503 once the device loop has died.

(M) = measured on the Galaxy in the named log. Everything at 6 layers is a cut model (its text has no meaning).

### 10.1 What was shown, in the order of the steps
| step | what | result |
|---|---|---|
| 2 | `fused/model/tests/test_decode_tables.py`: 8 conversations across two frames each, in place (identity tables) / on frames elsewhere in the pool / continued on other rows / two rows unbound | tokens equal, logits equal in every bit; slot-major stores (`g50e_tables_L6`), frame-major latent store (`g50e_tables_L6_frames`, also equal to the slot-major run), shared expert order (`g50e_tables_L6_shared`); 6 layers, traced, tp8g4 (M) |
| 3, 4 | `tests/test_board_engine.py` conv: 10 turns of 7 conversations (300 to 30,000 tokens) through the store and the one workbench: appends that restart at 4,096 and 8,192, an eviction and the re-prefill into other frames, an LRU eviction, a fork; each decoded and compared with the same prompt prefilled alone | tokens equal, logits equal in every bit, 10 of 10; four conversations in one pass, and the same with a prefill of another conversation between their passes: equal in every bit (6 layers: `g50e_engine_L6`, `g50e_engine_L6_b`; 78 layers: 10.2) (M) |
| 4 | the same test, sched: `tests/test_scheduler.py`'s contract asserted on the real engine under the real `Scheduler` (first and second turns, a fork, a prompt cached whole, 10 requests through 8 rows, a pool too small: waits, evictions, a re-prefill) | passed (same logs) (M) |
| 3 | `tests/test_copies_l1.py`: the copies write nothing of the decode step's L1 (read back on 32 chips), a prefill pass without the restore does | 10.2 |
| 5 | `server.py --engine board` + `engine_requests.py` through the OpenAI interface: a long prompt, its second turn, 8 users at once, 12 conversations at once | 6 layers: 22 of 22 requests served, the second turn continued with 20,480 of 22,119 prompt tokens not prefilled again (`g50e_serve_L6`, run `serve_runs/g50e_L6_a`); 78 layers: 10.3 (M) |
| 6 | the AgentX client, 8 users, `ci` | 10.4 |

### 10.2 The engine at 78 layers (M; log `g50e_engine_L78`, 2026-11-26 05:44 to 05:59 UTC)
`tests/test_board_engine.py` with all 77 MoE layers on ONE copy of the experts (gate / up and down shared with the
stack, `HY4_PDM_SHARED=1,...,77`), workbench 786,432 positions, key store 8 x 96 frames, a pool of 16 frames, experts
tp8g4, the step one trace. The job held the Galaxy lock for its whole run; no foreign process.

- conv: 19 of 19 comparisons tokens equal and logits equal in every bit: the 10 turns against the same prompt
  prefilled alone into frames in order, C after its eviction against C before, 4 conversations in one pass against
  each alone, the same 4 with a prefill of another conversation (two passes, the restore, a copy) between their
  passes. sched: the contract passed (20 requests, 39 prefill passes, 120 decode passes, 25 table writes of which
  6 needed no device write: they only unbound rows).
- The store's operations, host seconds from the call to the device's end, 32 chips:

  | operation | 78 layers | 6 layers (`g50e_engine_L6_b`) |
  |---|---|---|
  | `copy_in` (1 frame: 14.8 MB a chip) | 1.06 to 1.14 ms | 0.44 to 0.60 ms |
  | `copy_out` (1 to 4 frames) | 1.11 ms median, 1.31 max | 0.66 to 0.97 ms median, 1.20 max |
  | `copy_pool` (1 frame) | 1.05 to 1.17 ms | 0.44 to 0.76 ms |
  | `write_tables` (four L1 tensors: readers, latent append, key append, scan) | 5.8 to 6.4 ms median, 7.2 max | 3.7 to 5.0 ms median |
  | `prefill_pass` | 1,087 ms (the stack's part 1,060 ms, every MoE layer sliced; the restore 1.67 ms) | 59 ms (restore 1.43 ms) |
  | `decode_pass` | 45.7 ms median (54.6 ms when the logits are read back; 525 ms when `status()` is read, every 64th here) | 5.2 ms |

  A copy at 78 layers is two programs (latent 78 slots, keys 21 slots a frame) in one trace plus two plan writes;
  per frame it is the device's 0.09 ms (kv_store/README.md), the rest is the host. `emulated` charges 1.5 to 2.9
  ms + 0.085 ms a frame for a copy and 3.6 ms for a table write (`ServeConfig`): the copies are cheaper than
  emulated, a table write costs 6 ms.
- `tests/test_copies_l1.py` (6 layers, `g50e_cl1_L6`): after the three copies none of the L1 tensors the host
  registered differs on any of the 32 chips and the four table tensors hold what was written; a decode pass before
  and after them is equal in every bit. The control, a prefill pass WITHOUT the restore: 1,184 (tensor, chip)
  pairs differ and all four table tensors are overwritten; after the restore and the tables written again the
  decode pass is equal in every bit. So a copy needs no restore, and the tables are written again after every
  prefill pass (they are "per step" for the restore, so a binding never makes its image stale).
- DRAM a chip at 78 layers (the same log): the 77 layers' shared tensors 12,863 MiB; with the workbench (1.42 GB),
  the key store (535 MiB) and a 16-frame latent pool, 21.45 GB allocated and 12.33 GB free; the decode range uses
  3,138 MiB of the 4,037 reserved; the stack's capture took at least 366 MB at its worst (sampled) with 10,856 MiB
  free before it; the trace region holds 146 MB (the stack's 142). Build: the stack 168 s, the decode model and
  the captures 581 s.

### 10.3 The server on the real engine at 78 layers (M; log `g50e_serve_L78b`, run `serve_runs/g50e_L78_agentx`)
`serve_engine_board.sh g50e_serve_L78b 18760 --engine-arg layers=78 --engine-arg max_positions=786432 --engine-arg
check_every=512 --engine-arg reserve_gb=3.3 --engine-arg shared_layers=[1..77] --set policy=ratio --set policy_k=4`:
every MoE layer on one copy of the experts, workbench 786,432 positions, `pool_frames="auto"` = **754 frames =
6,176,768 positions** (goal50/engine/MEMORY_PLAN.md has the DRAM account). Built in 14 minutes (the stack 80 s; the
decode model's own weights 12 minutes with other jobs' compiles on the host).

`engine_requests.py --long-tokens 60000 --users 8 --more 12 --tokens 64` (`requests.json`), 22 of 22 served, no error:

| request | figures |
|---|---|
| a prompt of 66,530 tokens (1,500 numbered records, "the access code of record 500?", `reasoning_effort=no_think`) | first token after 18.2 s (17 passes), 48 tokens in 2.05 s after it (23.4 tokens/s alone) |
| its second turn, 66,604 tokens | 65,536 tokens found in the store (`cached_tokens`), 1 pass, first token after 1.06 s |
| 8 users at once, 5,541 to 5,571 prompt tokens each (2 passes each, one after the other), 64 tokens each | 22.2 s for all; first tokens after 2.1 to 19.2 s; 3.6 to 21.4 tokens/s a user after its first token (mean 8.4); 23.1 tokens/s in all |
| 12 conversations at once (more than rows) | 32.1 s; 3.4 to 20.9 tokens/s a user (mean 6.7); 23.9 tokens/s in all |
| the engine's time over these 22 requests (`/stats`) | 58 prefill passes 60.0 s (1,035 ms each), 368 decode passes 17.2 s (46.7 ms each), 23 copies 24.7 ms (1.07 ms each, 38 frames), 21 table writes 241.5 ms (11.5 ms each; 15 more needed no device write), the loop's own Python 0.10 s |

A user's rate while others are prefilled is the policy's: 4 decode passes (0.19 s) per prefill pass (1.04 s) give
3.3 tokens/s; a row alone decodes at 21 to 23 tokens/s.

THE ANSWER WAS NOT RIGHT, and that was a defect of this run, found afterwards (10.5): asked for record 500's code
(`violet-onyx-9896`) the model wrote text in the document's manner ("Record 1484: the depot at grid 1485; its access
code is its access code is grid 1492 ..."). Shorter documents through the same server (`acc_*.json`): 1,361 prompt
tokens right, 3,348 a near miss, 6,656 and 11,055 wrong, 33,023 an end-of-sequence at once. With frame tables on,
every full-indexer layer's scan read the FIRST full layer's keys (10.5), so a context above the top-k of 2,048
positions selected the wrong rows. The timings of this section and of 10.4 are those of the same programs doing the
same work; the text is not the model's.

### 10.4 The AgentX client against the board (M; run `serve_runs/g50e_L78_agentx`, 2026-11-26 06:25 to 06:51 UTC)
The server of 10.3 (78 layers, pool 6.18 M positions, workbench 786,432, policy 1 prefill : 4 decode, rows kept to
the end of a request); the client `run_agentx_client.sh g50e_L78_agentx ci 18760` with `CONCURRENCY=8` and
`MAX_CONTEXT=786432` (it replaces the kit's `--max-context-length 1048576`: the client drops trajectories whose peak
context is above it), 900 s of benchmark after its warm-up of 31 requests (9.3 minutes: every lane's first request
prefills its whole context). Client exit 0, no failed request. The 22 requests of 10.3 ran before it on the same
server; nothing else used the device.

| | the board, real engine | emulated "today" (AGENTX_8USERS.md: 47 ms pass, 0.8 M positions) | emulated "kv2" (47 ms, 2 M) |
|---|---|---|---|
| output tokens/s per user (`Output Token Throughput Per User`), avg / p50 / p90 | **15.4 / 16.2 / 19.9** | 14.5 / 13.3 / 21.2 | 16.3 / 18.4 / 21.2 |
| output tokens/s in all | 33.0 | 3.9 | 27.6 |
| requests in the 900 s | 94 | 11 | 82 |
| time to first token, avg / p50 / p90 | 3.0 / 2.3 / 5.8 s | - / 305 / 358 s | - / 1.5 / 18.7 s |
| inter-token latency, avg / p50 | 77.5 / 61.8 ms | 94 / 75 ms | 77 / 54 ms |
| prompt tokens a request, avg / p50 / max | 122,895 / 71,648 / 518,402 | | |
| prompt tokens not prefilled again (`cached_tokens`) | 95.8 % | | |

The server over the client's whole run (warm-up included; `stats_at_start.json` to `stats_at_end.json`, 1,529 s):
130 requests admitted (20 new conversations, 110 continued in place, no fork), 125 done and 5 cancelled by the
client at its end, none refused; 681 prefill passes in 744.9 s (1,094 ms each: 49 % of the wall), 15,049 decode
passes in 740.5 s (49.2 ms each, 3.7 rows a pass: 55,379 tokens), 110 copy-ins and 130 copy-outs of 2,465 frames in
0.45 s (1.9 ms a copy, 10 frames on average), 92 table writes in 0.87 s (9.5 ms each; 131 more only unbound rows),
the loop's own Python 3.7 s, idle 38.6 s. The store: 326 frames at its peak (2.67 M positions, 41 conversations)
of 754; no eviction, no wait for room, nothing prefilled again.

Reading. (1) With the pool the run does not collapse: 94 requests against the 11 of the emulation with 0.8 M
positions and fixed rows, and nothing was evicted at 2.67 M of 6.18 M. (2) Half of the device's time is prefill
(1.09 s a pass with every MoE layer sliced; 748 ms with 21): the per-user figure is the decode pass (49 ms: 20
tokens/s alone) cut by the passes that stall the rows, as AGENTX_8USERS.md's reading (2) says. (3) The store's own
operations are 1.3 s of 1,529 s (0.09 %).
What this run does not show: the text. The client replays recorded conversations and counts tokens, and this run
decoded with the scan-rank error of 10.5 (wrong selections above 2,048 positions of context: the same programs, the
same time). It also ran on the trunk BEFORE the two halves' latency work was merged (a 78-layer step of 8 rows 42.95
ms on the device then, 34.80 ms since): not repeated.

### 10.5 Is the pool form the model? The scan-rank error, and what holds after it (M, 2026-11-26 06:57 to 07:55 UTC)
10.2's comparisons hold two table bindings against each other, and both carried one error. Found by sending the
in-place test's 9,000-token prompt (`fused/model/tests/test_prefill_decode_model.py`: the stack's caches read by the
slot, no table) through workbench and pool at 6 layers: first tokens [5309, 1654] against the in-place model's
(111507, 85910) (`g50e_golden_L6`). The cause (read independently in goal50/draft/CHANGES.md 1.1):
`Stack.selection_programs` gives the scan a layer's `slots` and no `rank`; with frame tables the key reader's slot
step is `geometry.slot_bytes(rank)` and the Scan's own rank is 0, so EVERY full-indexer layer scanned the keys of the
first one. Below the top-k (2,048 positions) every position is selected whatever the scores, which is why short
prompts were right; above it the selection was wrong. `DecodeModel(tables=True)` now takes the rank from the slots
the Stack gives (`_scan_rank_from_slots`, a declared shim until model/program.py passes `rank=state.rank`).

With the shim, trunk 0e4a62d3ea4 merged (both halves' latency work on), 6 layers, layers 1, 2 shared:

| check | result |
|---|---|
| `DecodeModel(tables=True)` in place against the model WITHOUT tables (`test_decode_tables.py`, `HY4_DT_TABLES=0` writes the reference): 80 passes x 8 rows across two frames | tokens equal, logits equal in every bit (`g50e_m2_notables_L6`, `g50e_m2_tables_L6`) |
| prompts of 1,000, 3,000, 4,000, 5,000, 8,000, 8,100, 9,000 and 12,000 tokens (one to three passes, one and two frames) fresh through workbench and pool against the IN-PLACE `PrefillDecodeModel` (`model/tests/test_inplace_ref.py` writes its first token and logits) | 8 of 8: first token equal, logits equal in every bit (`g50e_m2_inplace_L6`, `g50e_m2_engine_L6`) |
| the 31-token and 3,000-token goldens through the engine (prompt -> workbench -> pool -> decode, teacher-forced) | 28 of 32 (lost 4, 17, 23, 25) and 6 of 6; logits pcc min 0.989936 / 0.995555: the in-place test's 28 of 32 (the same four), 6 of 6, 0.989936 / 0.995982 (`g50e_pdm_L6_sh12`, before the merge) |
| conv again (the 19 comparisons of 10.2) | equal in every bit (`g50e_m2_engine_L6`) |
| idle rows with the MLP half told the live rows (`DecodeModel._set_live_rows`): a pass with rows 2 and 5 idle against the pass with all rows | the 6 active rows' tokens and logits equal in every bit, with and without tables |

78 layers with the shim, every MoE layer on one copy of the experts, workbench 786,432 positions, pool 16 frames, the
trunk's latency work merged (`g50e_m2_engine_L78`, 07:45 to 07:55 UTC, 634 s with the build; the lock held, no
foreign process):

| check | result |
|---|---|
| retrieval through the engine (`tests/test_board_engine.py` stage `retrieval`: documents of numbered records, "the access code of record k?", the checkpoint's template, reasoning off, each prompt fresh through workbench and pool, greedy) | the exact code at 1,361 / 3,348 / 6,656 / 11,055 / 33,023 / 66,530 prompt tokens: **6 of 6** (before the shim: right only at 1,361) |
| the 31-token and 3,000-token goldens through the engine | 28 of 32 (lost 13, 20, 23, 27), logits pcc min 0.778 mean 0.954; 6 of 6, pcc min 0.969 mean 0.987. The in-place model's of record with 21 layers' gate / up shared (`g50_pdm_L78_sh21`): 30 of 32 (lost 20, 27), 0.759 / 0.954; 6 of 6, 0.968 / 0.986 |
| the in-place test's 9,000-token prompt (three passes, two frames) through workbench and pool | first token 3636: the in-place model's of that log (3636) |
| conv | 19 of 19 comparisons tokens equal and logits equal in every bit |
| operations | prefill pass 1,055 ms the stack's part (restore 1.80 ms), copy_in 1.19 to 1.45 ms, copy_out 1.29 ms median / 1.42 max, copy_pool 1.19 ms, tables 6.6 ms median / 7.8 max |

So the pool form IS the model: bit for bit the in-place one at 6 layers, the goldens' tokens to the in-place
model's extent at 78 (two more near-tie steps lost on the 31-token golden with 77 sliced layers and the merged
trunk; not examined), and a 66,530-token prompt prefilled by 17 passes of the stack is answered from the pool.

The server again after the shim and the merge, the configuration of 10.3 (log `g50e_serve_L78c`, run
`serve_runs/g50e_L78_fixed`; the lock held 07:59:35 to 08:09:21 UTC: build 8.3 minutes, the requests 72 s, no AgentX
run), `engine_requests.py --long-tokens 60000 --users 8 --more 12 --tokens 64`, 22 of 22 served:

| request | result |
|---|---|
| the 66,530-token prompt, "the access code of record 500?" | `violet-onyx-9896`: RIGHT (9 tokens, the model's own end); first token after 18.2 s |
| its second turn (66,565 tokens, record 300) | `kelp-ember-5683`: RIGHT; 65,536 tokens from the store, one pass, first token after 1.05 s |
| 8 users at once, 5.5 K-token prompts, 64 tokens each | 21.0 s; 3.7 to 27.1 tokens/s a user (mean 9.6); 24.4 tokens/s in all |
| 12 conversations at once | 30.7 s; mean 7.5 tokens/s a user; 25.0 tokens/s in all |
| the engine's time | 58 prefill passes 60.0 s (1,035 ms each); 289 decode passes 10.95 s = **37.9 ms a pass** in the loop (46.7 ms in 10.3, before the latency merge); 23 copies 23.8 ms (1.04 ms each); 21 table writes 210.8 ms (10.0 ms each) |

NOT repeated after the shim and the merge: the AgentX run of 10.4 (its command is there; by the passes above its
decode pass would be 38 ms instead of 49 ms, its prefill pass the same).


## 11. Round two (2026-11-26): the board run g50_ax2 taken apart, the simulator calibrated on it, what reaches 50

Tools (CPU only): `analyze_run.py <run dir>` (the profiling phase from the server's `requests.jsonl` / `stats.jsonl`
and the client's export, joined by X-Request-ID; `--config` writes the measured costs as a `ServeConfig`),
`sim_blocks.py` (`sim_policy.PolicySim` with the client's per-user figure, prompt deltas fed through decode rows and
verify blocks on spare rows), the sweep `goal50/engine/r2/sweep.py` (its output `sweep.txt`, `sweep.json`).

### 11.1 g50_ax2, profiling phase only (M; `goal50/engine/r2/g50_ax2_analysis.json`)
The lead's run: 78 layers, 45 shared layers, pool 319 frames, policy 1 prefill : 4 decode, 8 users, ci.
Window 890 s (the 10-s snapshots inside the phase). The per-user figure recomputed from the SERVER's log, per
request (tokens - 1) / (last token - first token): 18.87 / 19.52 / 24.52 avg / p50 / p90 = the client's 18.9 / 19.5 /
24.5.

| | |
|---|---|
| requests | 108, all completed (5 more cancelled by the client at its end); 9 new conversations and 1 fork, 98 continued in place, none after an eviction |
| prompt / output tokens a request | 120,573 mean, 70,597 p50, 518,405 max / 519 mean, 154 p50, 15,568 max |
| what the store had of a prompt | 95.8 % of the prompt tokens |
| prefill passes a request | 1.75 mean, 1 p50, 2 p90, 16 max; no request without a pass |
| NEW tokens a request (prompt - what the store holds, to the token) | 3,234 mean, 1,609 p50; <= 256: 16 requests, <= 1,024: 44, <= 4,096: 95 of 108 |
| real tokens a pass | 2,908 prefilled (the passes restart on the 4,096 grid), of them 1,848 new |
| the wall | prefill 19.7 % (194 passes, 905 ms each), decode 79.8 % (17,971 passes, 39.54 ms each), copies 0.04 % (216, 1.73 ms each, 1,778 frames), table writes 0.04 % (70 on the device, 5.5 ms each; 143 only unbound rows), the loop's Python 0.37 %, idle 0 |
| rows a decode pass | 3.55 (63,725 row steps); 59.4 tokens/s |
| a request's decode period | 1 / (per user) = 61.6 ms a token on average over requests (51.5 p50): 39.5 ms of pass + 22.0 ms of STALL (12.0 p50, 39.7 p90, 232 max): its row standing while others' prefill passes run; the stall is 25 % of a request's decode period on average (23 % p50, 50 % p90). Weighted by tokens: 55.3 ms = 39.5 + 15.7 |
| time to first token | 2.48 s mean, 1.44 p50, 5.41 p90: waiting for the workbench 0.57 s mean (0 p50, 1.75 p90), its own passes 1.72 s mean (0.92 p50) |
| the store | 2.54 M of 2.61 M positions at the end, no eviction |

### 11.2 The simulator and the emulated engine on this run's costs
`g50_ax2_cfg.json`: decode pass 39.54 ms, prefill pass 0.905 s (flat: the traced pass does not depend on the real
tokens), table write 5.5 ms, copy 1.73 ms, pool 2,613,248 positions, 1:4.

| | per user avg / p50 / p90 | tokens/s | requests | TTFT p50 | prefill share | rows a pass |
|---|---|---|---|---|---|---|
| the board, g50_ax2 | 18.9 / 19.5 / 24.5 | 59.6 | 108 | 1.44 s | 19.7 % | 3.55 |
| `sim_blocks.py` on g50_ax2's own workload | 19.6 / 20.8 / 25.3 | 62.3 | 109 | 1.42 s | 20 % | 3.71 |

The simulator is 4 % high on the average (7 % on the median): it has no host, no jitter, no status reads. Its
figures below are to be read with that; a run takes 0.4 s. The real client against the emulated engine at the same
costs: 11.5.

### 11.3 What moves the per-user figure (S: `sim_blocks.py` on g50_ax2's workload, 8 users, ci; 4 % optimistic)
One lever at a time, from the measured costs (19.6 simulated, 18.9 on the board):

| lever | per user avg / p50 / p90 (S) | note |
|---|---|---|
| (a) decode pass 30 / 25 / 20 / 16 ms | 26.3 / 27.6 / 33.3; 31.8 / 33.9 / 40.0; 38.9 / 44.3 / 50.0; 48.4 / 57.0 / 62.5 | the p90 is 1 / pass: the requests that meet no prefill pass |
| (b) prefill pass 0.95 / 0.7 / 0.5 / 0.25 s | 19.5; 21.0; 21.8; 23.3 (avg) | capped by the pass: 25.3 = 1 / 39.5 ms; TTFT p50 1.84 / 1.35 / 0.64 / 0.34 s |
| (c) ratio 1:1 / 1:2 / 1:8 / 1:12 / 1:24 / 1:48 | 20.2 / 20.3 / 20.2 / 20.3 / 20.8 / 21.4 (avg) | TTFT p50 1.1 / 1.5 / 1.4 / 2.2 / 2.8 / 3.8 s; 1:48 loses 13 requests |
| (c) prefill first; fill rows | 21.1 / 21.8 / 25.3; 21.3 / 21.8 / 25.3 | TTFT p50 1.9 s, p90 7.3 s; the passes come in a row and fewer decode periods meet one |
| (c) decode first, wait <= 0.5 / 1 / 2 / 5 s | 21.5 / 21.1 / 21.1 / 21.5 (avg) | TTFT p50 2.4 / 2.9 / 3.9 / 6.9 s; 5 s loses 16 requests |
| (c) srpt (1:4; 1:12); first burst 16 with a quantum of 8 | 19.7; 19.9; 19.6 (avg) | nothing: one prefill at a time is the rule already, and 8 users fit 8 rows |
| (d) deltas <= 256 through decode rows, 1 / 2 / 4 positions a pass | 20.6 / 20.2 / 20.0 (avg) | 12 requests fed; 12 prefill passes fewer of 209 |
| (d) deltas <= 1,024, 1 / 2 / 4 positions | 21.7 / 21.4 / 21.6 (avg) | 34 to 40 fed, 52 to 61 passes fewer; TTFT p90 24 / 15 / 13 s; 91 / 101 / 103 requests done instead of 109 |
| (d) deltas <= 4,096, 4 positions | 24.9 (avg) | TTFT p50 21 s, 64 requests done: a 4,096-token delta is 1,024 passes of feed against ONE prefill pass |
| (e) verify 2 on 8 rows; verify 4 on 8 rows | 29.0 / 25.3 / 47.3; 26.6 / 25.3 / 46.4 | 3.7 users a pass leave 4.3 rows: 2-row blocks for most, 4-row blocks for one |
| (e) verify 2 on 16 rows; verify 4 on 16 rows (the pass x 1.3) | 28.5 / 30.7 / 36.5; 41.1 / 42.3 / 62.9 | |

The policies at a 20 ms pass: ratio 1:4 38.9, prefill first 42.1, decode first with 2 s 42.7, with 5 s 44.1: 3 to 5
tokens/s for seconds of first-token time. The feed at a 20 ms pass: <= 1,024 : 4 gives 41.8 (38.9 without).

Combinations (avg (p50), ratio 1:4, no feed; columns: prefill pass 0.905 / 0.7 / 0.5 / 0.25 s). **Bold: 50 or more.**

| rows, verify | decode 39.5 ms | 30 ms | 25 ms | 20 ms |
|---|---|---|---|---|
| 8, none | 19.6 (20.8) / 21.0 / 21.8 / 23.3 | 26.3 (27.6) / 27.5 / 28.9 / 30.0 | 31.8 (33.9) / 32.4 / 33.9 / 36.2 | 38.9 (44.3) / 40.0 / 42.0 / 45.2 (48.8) |
| 8, 2 rows (1.87) | 29.0 (25.3) / 30.8 / 32.5 / 35.0 | 39.4 (34.9) / 41.3 / 44.5 / 49.1 (55.3) | 48.5 (46.1) / **52.9 (55.2)** / **55.8** / **63.1** | **61.4 (62.9)** / **67.8** / **74.1** / **81.0** |
| 8, 4 rows (3.20) | 26.6 (25.3) / 29.4 / 33.3 / 37.4 | 48.7 (33.3) / **52.9 (34.5)** / **58.0 (43.1)** / **67.2 (62.0)** | **69.5 (47.0)** / **74.5** / **83.1** / **91.3** | **97.4 (94.0)** / **114.9** / **118.4** / **128.1** |
| 16, 2 rows, pass x 1.3 | 28.5 (30.7) / 30.4 / 31.5 / 33.5 | 37.1 (38.8) / 39.5 / 41.0 / 43.0 | 44.0 (50.3) / 45.3 / 48.7 / **52.1 (55.3)** | **55.7 (68.4)** / **58.1** / **61.6** / **64.0** |
| 16, 4 rows, pass x 1.3 | 41.1 (42.3) / 43.6 / 46.2 / **50.5 (57.3)** | **56.4 (57.7)** / **60.1** / **63.3** / **69.7** | **69.3 (75.1)** / **70.4** / **77.5** / **86.9** | **90.2 (102.9)** / **97.1** / **101.5** / **109.6** |

Reading. (1) Without verify blocks nothing in the grid reaches 50: a 20 ms pass with the prefill pass at a quarter
gives 45; it takes a 16 ms pass (48.4 at today's prefill). (2) With 2-row verify blocks on today's 8 rows: a 25 ms
pass and a 0.7 s prefill pass, or a 20 ms pass alone. (3) With 4-row blocks on 16-row passes (x 1.3): a 30 ms pass
of 8 rows (39 ms of 16) at today's prefill; at TODAY's pass it gives 41, or 50.5 with the prefill pass at 0.25 s.
(4) 4-row blocks on 8 rows have the high average and a low median (one user gets the block): the 16-row pass is
what gives every user one. (5) Policy and delta feed are worth 1 to 5 tokens/s and cost first-token time; the feed
only pays for deltas of a few hundred tokens.
Caveats: the simulator's (above); a verify block's commit is the constant the lead gave (1.87 / 3.20), every
decoding request is given one when rows are spare (longest in decode first, feeders before them), a 16-row pass is
1.3 x an 8-row one whatever the rows in use; the client's per-user figure counts a block's tokens as arriving
together; the workload is this ONE ci run's 113 requests (its trees and gaps), the store never short.

### 11.4 The pool for the same DRAM, and the engine's own cost per prefill pass
- The decode range from what the decode side uses: 3,138 MiB with every MoE layer shared (`g50e_engine_L78`),
  8,484 MiB with 45 (g50_ax2: + 32 x 167.06), 16,002 MiB with none. `PrefillDecodeModel` now reserves that + 192 MiB
  (8,675 MiB at 45 layers; the rule before left 897 MiB unused): 372 frames instead of 319 at 45 layers (M: 11.6).
- The key store frame-exact: `goal50/engine/PATCH_KEYSTORE.md` has the exact change of `Stack.set_indexer` (two
  arguments, the slot assert) and of `Scan.__init__` (the shape assert), no kernel. At 45 layers: 313 MiB = 22
  frames, and the cap of 8 x 96 frames goes. Not applied (not my files).
- The fewest shared layers: a frame is 13.41 MiB of latent store, a shared layer brings 12.06 frames (M: 319 frames
  at 45 layers, 754 at 77 with a 658 MiB smaller range). The ci run at 8 users peaks at 2.54 to 2.67 M positions (310
  to 326 frames; g50_ax2, g50e_L78_agentx). With 15 % of room, 366 frames: 45 layers with the range from use (371
  frames), 43 with the frame-exact key store too, 49 with neither. Each layer less is 4.76 ms of a prefill pass
  (E, the lead's figure): 45 against 77 layers is 0.905 s against 1.06 s a pass (M).
- The engine's own cost per prefill pass (M, g50_ax2's profiling phase): the four table tensors written again 5.5 ms,
  the restore 1.7 ms, and per REQUEST a copy-in and a copy-out of 1.7 ms each: 7.2 ms a pass = 0.8 % of the pass,
  1.4 s of 890 s (0.16 % of the wall), with the copies 0.2 %. Not on the way to 50. What would remove the table
  rewrite: a DRAM twin of the tables copied into the four L1 tensors by a small data-movement program in the restore
  trace (`restore.py` has the hook for it); a new kernel on the board for 5 ms of 905: not built. Putting the tables
  into the restore's image instead was looked at and is worse: `Restore.refresh()` re-reads every registered host
  tensor at each binding change.

### 11.5 The real client against the EMULATED engine at g50_ax2's costs (M, CPU; run `serve_runs/g50e_emu_ax2`)
`CONCURRENCY=8 MAX_CONTEXT=786432 run_agentx.sh g50e_emu_ax2 ci decode_pass_s=0.03954 prefill_pass_s=0.905
prefill_per_token_s=0 prefill_per_context_token_s=0 table_write_s=0.0055 copy_in_s=0.00173 copy_out_s=0.00173
copy_per_frame_s=0 kv_tokens=2613248 max_context=786432 policy=ratio policy_k=4`:

| | per user avg / p50 / p90 | tokens/s | requests | TTFT avg / p50 / p90 | ITL avg / p50 |
|---|---|---|---|---|---|
| the board, g50_ax2 | 18.9 / 19.5 / 24.5 | 59.6 | 108 | 2.5 / 1.4 / 5.0 s | 61.6 / 51.4 ms |
| emulated engine, real client | 19.9 / 20.8 / 25.1 | 65.5 | 111 | 2.3 / 1.6 / 4.2 s | 60.6 / 48.2 ms |
| simulator | 19.6 / 20.8 / 25.3 | 62.3 | 109 | - / 1.4 / 4.2 s | |

The emulated run is 5 % above the board on the average (1.0 token/s), 6 % on the median, 2.5 % on the p90, and the
simulator agrees with it to 0.3. What neither has: a decode pass that is longer with more live rows and longer
contexts (the emulation charges the mean, 39.54 ms, to every pass; the requests that decode beside many others pay
more on the board, and the per-user figure is an average over requests), and the host's jitter. So: a figure from
the emulator or the simulator x 0.95 is what the board gives, at these costs.

### 11.6 The run of record on the board (M; log `g50e_serve_r2`, run `serve_runs/g50e_r2_agentx`): NOT completed
Trunk d342d4c930a + round two (no shim; the Stack passes the scan its rank), 78 layers, 45 shared layers, the decode
range from use (8,675 MiB for 8,484 used), `pool_frames="auto"` = 372 frames = 3,047,424 positions beside the
786,432-position workbench, policy `prefill_first` (11.3: the simulator's + 1.5 tokens/s a user over 1:4; predicted
for the board before the run: 20.0 / 20.7 / 24.0). Built in 557 s (09:12 to 09:21 UTC).

- The retrieval requests through the OpenAI interface, all RIGHT (8 of 8): the 66,530-token prompt
  (`violet-onyx-9896`; first token after 15.5 s) and its second turn (65,536 tokens from the store, 0.90 s); 3,348,
  11,055 and 33,023 prompt tokens and their second turns, the two longer ones as FORKS of the first conversation
  (8,192 and 32,768 tokens copied inside the pool). 8 users at once: 16.5 s (21.0 s at 1:4), 25.7 tokens/s a user
  after its first token; 12 at once: 25.8 s. 58 prefill passes at 883 ms, 209 decode passes at 37.5 ms.
- The AgentX client: NO FIGURE. At 09:29:02, 6.4 minutes into its warm-up, a prefill pass of the stack (its trace
  replay; about the 345th pass of the process) ran into the 120 s operation timeout: "TIMEOUT: device timeout,
  potential hang detected, the device is unrecoverable". The loop ended, the client exited with 1, the server was
  told to stop and its teardown reported "Device 0: Timeout (120000 ms) waiting for physical cores to finish: 15-3,
  15-2". The board is down (goal50/engine/NOTES.md 09:29 has what ran before it and what differs from the two
  AgentX runs that completed on the same client trajectories).

### 11.7 The timeout of 11.6 read from the code and the logs (CPU; `goal50/engine/HANG_r2.md`)
- The pass that did not return: the 62nd of the client's seventh warm-up request (positions [249,856, 253,952) of a
  433,790-token prompt): a full chunk, no padding, no fork, nothing copied in. The same prompt's same pass completed
  in g50_ax2 and in g50e_L78_agentx (the client's seven warm-up prompts are the same in all three runs), and the
  sixth request had passed that position in the same process.
- DRAM: no overlap in any of the three runs, and none can come from a smaller decode range or a larger pool: the
  pool is allocated before the stack's capture and the range is held by the ballast during it; the decode side is
  allocated with every other free block plugged ("outside the range: {}" in all three logs); the capture had the
  same free DRAM in all three (1,740 to 1,748 MiB, the largest block 1,488 to 1,495; its tensors 366 to 671 MB).
  `PrefillDecodeModel` now asserts it at every build (`work_area_check`: no buffer allocated after the capture lies
  in the DRAM that was free at the capture).
- `prefill_first` is the one difference that changes the order of programs: the hung pass was the 281st pass +
  restore in a row with no decode pass between (106 at most in the runs that completed). No reader of the state
  that this leaves different is known.
- Cause: not established (an address overlap and the chunk are ruled out; left are `prefill_first`'s long run of
  passes and an intermittent fault: one such timeout in about 1,850 passes today).

### 11.8 The run of record, round three (M; log `g50e_serve_r3`, run `serve_runs/g50e_r3_agentx`, 09:54 to 10:29 UTC)
The configuration that completed in g50_ax2 (78 layers, 45 shared layers, policy 1 prefill : 4 decode, 8 users, ci,
`MAX_CONTEXT=786432`) with ONE change, the decode range sized from use (`reserve_gb="use"`: pool 372 frames =
3,047,424 positions instead of 319). At the build: "none of the 520 buffers allocated since [the capture] lies in
[the DRAM free at the capture]". The server held the board 35 minutes (build 604 s, requests 63 s, the client 24
minutes) and closed cleanly.

- Before the client, through the OpenAI interface: the 66,530-token prompt answered RIGHT (`violet-onyx-9896`,
  first token after 15.6 s), its second turn RIGHT (`kelp-ember-5683`, 0.91 s); 8 and 12 conversations at once
  served without an error.
- AgentX, 900 s of benchmark, client exit 0, no failed request:

| | g50e_r3_agentx | g50_ax2 | the requirement |
|---|---|---|---|
| per user avg / p50 / p90, tokens/s | **19.0 / 19.7 / 24.2** | 18.9 / 19.5 / 24.5 | 50 |
| tokens/s in all; requests | 59.6; 108 | 59.6; 108 | |
| TTFT avg / p50 / p90 | 2.5 / 1.9 / 4.8 s | 2.5 / 1.4 / 5.0 s | |
| ITL avg / p50 | 61.2 / 50.7 ms | 61.6 / 51.4 ms | |
| profiling phase: prefill / decode share of the wall | 19.5 % (194 passes, 905 ms) / 80.0 % (18,102 passes, 39.8 ms, 3.59 rows) | 19.7 % / 79.8 % (39.5 ms, 3.55 rows) | |
| a request's stall in its decode period | 21.4 ms a token (11.0 p50) | 22.0 (12.0 p50) | |
| the store at the end | 2.77 M of 3.05 M positions, no eviction | 2.54 M of 2.61 M | |

  (`goal50/engine/r3/g50e_r3_analysis.json`.) The figure is g50_ax2's, as it should be: the same passes at the
  same costs; what the run adds is the text checked on the same server, 9 % of room in the store instead of 3 %,
  and the whole client run on the range sized from use without a fault (about 700 prefill passes, the seventh
  warm-up request's 62nd among them).


## 12. Round four (2026-11-26, CPU only): verify blocks in the serving loop

Read first: `fused/mtp/plan.py` and its host tests (the bookkeeping of blocks: `Layout`, `Conv`, `plan_pass`, the
accept walk `verify`, stale rows, forced tokens) and `goal50/draft/CHANGES.md` section 8. The loop keeps to that
contract and does not import `fused/mtp`; 12.7 says what differs. Nothing here ran on the board.

### 12.1 The protocol (`engine.py`)
An engine that has blocks says so with `max_block` > 1 and two more operations:

    decode_blocks(blocks) -> [BlockResult]     one pass; blocks = [Block(rows, token, position, drafts, want)]
    pass_cost(live_rows) -> seconds            what the scheduler weighs a further row against

`Block`: the conversation's rows of the pass (`rows[0]` runs the last committed token at position P, `rows[j]` the
draft of the token at P + j; `len(rows) == 1 + len(drafts)`; one row = a plain step); `want` = the drafts its next
block can use (a pass in which no block wants any needs no draft pass behind it). `BlockResult(accepted, tokens,
drafts)`: a = the leading drafts that were right, the a + 1 tokens the pass commits (positions P + 1 .. P + a + 1),
and the drafter's tokens for the next block. An engine without them (`BoardEngine` today) is driven with
`decode_pass` as before: `block_max` is then 1 whatever the configuration asks.

### 12.2 The scheduler
- Rows. A conversation keeps ONE binding slot (`KvStore.bind` unchanged). The rows of a pass are dealt
  (`policy.deal_rows`) only where the tables are written anyway (a request took or left a slot): every request one
  row; a further row goes where weight x expected commit is largest, as long as it raises the pass's weighted
  tokens a second: (value + the row's) / (the pass with one more live row) > value / (the pass as it is). The
  expected commit of a block's 2nd / 3rd / 4th row = the measured P(at least 1 / 2 / 3 drafts accepted) (0.85 / 0.71
  / 0.56 on the AgentX-style texts); the pass's cost is the engine's. Blocks are consecutive rows from row 0 in
  binding order (plan.py `Layout`). A layout costs nothing extra: one table write per change of binding, as today.
- The weights are the rule (`block_rule`):
  - `short` (the default): 1 / the request's output limit. The client's per-user figure is the mean over REQUESTS
    of tokens / decode time; a second saved is worth rate / decode time to it, so a row is worth most on the request
    with the fewest tokens. AgentX sends `ignore_eos` with `max_tokens` = the recorded length (159 of 161 requests
    of the board run of record ended at their limit), so the limit IS the length; with equal limits the rule is
    the equal one. The lengths are what makes it matter: p10 / p50 / p90 / max of the output lengths 87 / 162 /
    1,217 / 26,571 tokens (mean 833): a few long requests hold rows nearly all the time.
  - `young`: 1 / (128 + the tokens the request has so far): the same idea without knowing the length.
  - `equal`: equal blocks first (a row's gain falls with the block's depth, so this maximises the pass's tokens).
  What a pass looks like at today's costs (rows per request; the pass; tokens/s of each request while it decodes):

  | decoding | 8 rows, blocks of 2 | 8 rows, up to 4 | 16 rows, up to 4 | no blocks |
  |---|---|---|---|---|
  | 1 | 2; 39.4 ms; 46.9 | 4; 40.4; 77.0 | 4; 42.9; 72.5 | 26.2 |
  | 2 equal | 2 2; 40.4; 45.7 | 4 4; 43.4; 71.7 | 4 4; 47.0; 66.1 | 25.8 |
  | 4 equal | 2 2 2 2; 43.4; 42.5 | 2 2 2 2; 43.4; 42.5 | 4 4 4 4; 63.6; 48.9 | 25.1 |
  | 4: two of 150 tokens, two of 3,000 (short) | 2 2 1 1; 41.4; 44.6, 24.1 | 3 3 1 1; 43.4; 58.8, 23.0 | 4 4 1 1; 52.1; 59.7, 19.2 | 25.1 |
  | 6 equal | 2 2 1 1 1 1; 43.4; 29.5 | the same | 3 3 3 3 2 2; 63.6; 36.4 | 24.5 |
  | 8 | 1 x 8; 42.8; 23.4 | the same | 2 x 8; 63.6; 29.0 | 23.4 |

- A pass. A request's block is what the layout gave it, cut to the drafts there are (none in its first pass, or in
  the pass after its block grew: the drafter runs behind a verify) and to the tokens it may still take (so no row
  writes above position n + max_new - 1: the frames reserved at admission). Its tokens are committed in order;
  each is emitted to the client as it is committed (several SSE chunks from one pass: the server's per-token path
  as it is).
- Stop conditions inside a block: the stop token (unless `ignore_eos`) or `max_tokens` ends the request at that
  token; what the pass committed behind it is dropped, nothing of it reaches the client.
- The store: nothing has to happen for the rows of rejected drafts (or of tokens dropped behind a stop): the
  conversation's length is the committed one (the scheduler's `n - 1 + generated`), every reader is bounded by its
  row's visible length, and the next block rewrites those rows before any row reads them. What the tables must
  do: every row of a block carries the conversation's frames (the scheduler hands `tables["frames_by_row"]` and
  `tables["blocks"]` to the engine; `BoardEngine.write_tables` writes by row when they are there).
  `DecodeModel.set_tables` must accept one frame list in several rows: that file is with the MTP work this round
  (12.7).
- Tests (`tests/test_scheduler.py`, 17 more than before the round, CPU): every request gets exactly its tokens on
  8 and 16 rows with blocks of 2 and 4 under the three rules; the block contract on a checking engine (rows
  disjoint and bound, a conversation's blocks at consecutive positions by what was committed, its first block one
  row, no row above its frames or its limit); a stop inside a block; the layouts (2 2 2 2 for 4 on 8; 3 3 2; 4 4;
  one row each for 8; on the 16-row program the dealing stops where a row would lower the pass's rate; by length:
  4 1 4 for limits 30 / 2,000 / 30 on 16 rows, the long request with the rows when it is alone); the drawn
  acceptance against the histogram; the draft pass charged only behind a pass that wants drafts.

### 12.3 The emulated engine with drafts (`engine.EmulatedEngine`, `config.py`)
- Acceptance: per block the accepted count of a depth-3 block is DRAWN from the measured histogram of anchors with
  0 / 1 / 2 / 3 accepted (goal50/mtp/ACCEPTANCE.md section 3; default `accept="agentx"`: texts A + L, 78 / 71 / 74 /
  283, i.e. A_1 / A_2 / A_3 = 0.85 / 1.55 / 2.11; "all": 130 / 139 / 145 / 598 = 0.87 / 1.61 / 2.20, which is what the
  MTP layer gives at device precision; "L": 63 / 54 / 50 / 86); a block of k drafts accepts min(k, the draw).
  Consecutive blocks are drawn independently. The board's chain with blocks of 2 committed 1.835 tokens a pass and
  conversation (goal50/draft/NOTES.md); the emulation's full block of 2 commits 1.846.
- The draft pass: 0.63 ms, MEASURED on the board at 78 layers (1.7 ms, the estimate, in the runs marked so).
  This is the drafter on the device. The board's chain today relays through the host (hidden read, selection,
  streams: 30.5 ms a pass in the draft notes); with that charged the rule declines nearly every block and the
  simulator gives 19.8 with blocks of 2 on 8 rows (19.7 without blocks); 10 ms a pass 20.9, 5 ms 23.7, 0.63 ms 24.6.
- The pass by its live rows (`pass_rows=True`, `ServeConfig.decode_cost`): MEASURED, the MLP half a MoE layer: 153 /
  173 / 192 us at 4 / 7 / 8 live rows of the 8-row program, 227 / 254 / 264 / 288 us at 8 / 10 / 12 / 16 of the
  16-row program (linear between, the nearest slope outside); a block's rows cost what other rows cost (measured
  on the board: 8 conversations 36.65 ms, 4 blocks of 2 36.26, 2 blocks of 4 35.76). ASSUMED, the attention half:
  242 us a layer on the 8-row program whatever the live rows (it has no row mask; the figure is what is left of
  the 34.80 ms step); on the 16-row program + 12 us a layer (the site stage, layer_attn PLAN) and + 63 % of the
  half at 16 rows, linear in the rows above 8 (from the one measurement there is: 16 rows in one P2 202.6 us
  against 124.0 for 8). The rest of a pass (ends, host writes, the loop) is what makes the pass 39.54 ms at 3.55
  rows, the board's figure in the loop. Result: 38.2 / 39.8 / 42.8 ms at 1 / 4 / 8 rows of the 8-row program; 46.4 /
  51.5 / 55.2 / 63.0 ms at 8 / 10 / 12 / 16 rows of the 16-row program: a full 16-row pass is 1.47 x a full 8-row
  pass (round two assumed 1.3), and a 16-row program with 8 live rows 1.08 x. `decode_pass_s` scales the whole
  function ("an 8-row pass of 30 ms" = 30 ms at the same 3.55 rows).

### 12.4 The REAL client against the emulated engine (M on CPU; `run_agentx.sh`, ci, 8 users, 900 s)
Costs: prefill pass 0.905 s, table write 5.5 ms, copies 1.73 ms, pool 3.05 M, ratio 1:4, the pass model of 12.3,
acceptance "agentx", draft pass 0.63 ms. Runs `serve_runs/g50e_r4_*` (`goal50/engine/r4/client_table.txt` has all
26 with their server counters; two runs of one configuration differ by about 1). **Per user avg / p50 / p90; 50 required.**

| | today's costs (pass 39.54 ms) | an 8-row pass of 30 ms |
|---|---|---|
| no blocks, 8 rows | 19.44 / 20.34 / 24.58 | 25.80 / 27.54 / 32.39 |
| blocks of 2, 8-row passes, rule short | 29.62 / 29.55 / 43.39 | 38.52 / 36.23 / 57.34 |
| blocks of 2, 8-row passes, rule equal | 25.28 / 22.78 / 41.66 | 33.12 / 29.69 / 55.79 |
| blocks up to 4, 16-row passes, rule short | 43.07 / 44.46 / 63.15 | **54.37 / 54.15 / 83.44** |
| blocks up to 4, 16-row passes, rule young | 39.86 / 40.58 / 63.17 | **52.77 / 52.69 / 85.87** |
| blocks up to 4, 16-row passes, rule equal | 31.46 / 28.58 / 50.74 | 39.94 / 37.64 / 66.89 |
| blocks up to 4, 8-row passes, rule short | 38.51 / 33.85 / 71.53 | 48.61 / 42.49 / 87.28 |

Further runs: rule equal, blocks up to 4 on 16 rows at a 25 ms pass 45.25 / 41.74 / 79.66; at a 20 ms pass with the
prefill pass at 0.25 s 71.56 / 70.02 / 102.20 (both with the draft pass at 1.7 ms). The same six configurations
with the draft pass at 1.7 ms: 0 to 4 % lower (equal 24.87, 30.57, 31.69, 38.41; short 29.56, 42.75, 37.93, 52.26;
young on 16 rows 41.05, 51.97).
- No blocks at today's costs is the board's run of record again (19.0 / 19.7 / 24.2 measured, 19.44 here).
- What the rule does (16 rows, up to 4, today's costs; equal -> short): average 31.5 -> 43.1, median 28.6 -> 44.5,
  p90 50.7 -> 63.2, p10 17.7 -> 18.4, the slowest request 8.6 -> 10.8; requests of 1,000 tokens and more 29.2 ->
  27.1 (14 of them), requests under 200 tokens 31.4 -> 49.5 (66); the client's total 84.9 -> 84.2 tokens/s; rows a
  pass 9.39 -> 8.16, the pass 52.0 -> 49.6 ms. The long requests lose 7 %: they keep one row, and the pass they
  share is shorter.
- The equal rule keeps the median BELOW the average here (28.6 against 31.5), the short rule puts it at the
  average or above (44.5 against 43.1): the median request is a short one.
- Streaming: for every request of the block runs the client's count of output tokens = the tokens the server
  committed (148 of 148 and 162 of 162 requests of the first two block runs); every request ended at its limit,
  none above it. Per block (16 rows, equal): 2.51 tokens; rows of rejected drafts 17 % of the rows.

### 12.5 The simulator's table on the measured costs (S; `goal50/engine/r4/sweep.py`, `sweep_{equal,short,young}.txt`)
`sim_blocks.py` with the loop's own rule, the pass by its live rows, the drawn acceptance, the draft pass 0.63 ms.
Two corrections to round two's table besides the costs: (1) the WORKLOAD. The client is a closed loop: a faster
server is sent more requests (108 in 900 s without blocks, 147 with blocks at a 30 ms pass, 238 at 20 ms), and
g50_ax2's 113 recorded requests ran out in every cell that was faster than the run they came from, leaving the
simulator fewer users than the client has (16 rows up to 4 at today's costs: 35.3 on that workload, 32.9 on a long
one, 31.5 by the client). The table below is on the 239 requests of the fastest emulated run. (2) the rule.
Against the client's runs of 12.4 the simulator is now 0 to 5 % high (none 19.7 / 26.0 against 19.44 / 25.80; short
on 16 rows 44.7 / 54.6 against 43.07 / 54.37; equal on 16 rows 32.9 / 41.3 against 31.46 / 39.94); a cell moves by
about 1 from one run of it to the next. Per user avg (p50); columns: prefill pass 0.905 / 0.7 / 0.5 / 0.25 s.
**Bold: 50 or more.**

Rule short:

| rows, blocks | pass 39.54 ms | 30 ms | 25 ms | 20 ms |
|---|---|---|---|---|
| 8, none | 19.7 (20.7) / 20.7 / 21.3 / 22.7 | 26.0 (27.1) / 26.8 / 27.9 / 29.6 | 30.8 (31.8) / 31.6 / 33.0 / 35.1 | 36.5 (37.2) / 38.2 / 40.2 / 43.7 |
| 8, of 2 | 30.5 (32.1) / 32.0 / 32.3 / 35.1 | 39.7 (38.3) / 40.4 / 43.8 / 47.5 | 46.5 (45.3) / 48.8 / **52.7** / **57.0** | **59.1 (61.1)** / **60.6** / **63.4** / **69.9** |
| 8, up to 4 | 38.6 (32.8) / 41.5 / 42.2 / 43.4 | 48.5 (41.7) / **50.0** / **56.6** / **61.6** | **60.5 (61.4)** / **63.3** / **69.1** / **80.2** | **74.2 (66.6)** / **73.3** / **75.0** / **89.5** |
| 16, of 2 | 30.7 (32.6) / 31.5 / 32.9 / 34.3 | 39.4 (42.4) / 39.6 / 41.7 / 44.4 | 44.6 (46.7) / 47.0 / 48.9 / **54.7** | **54.1 (55.2)** / **57.4** / **60.5** / **66.5** |
| 16, up to 4 | 44.7 (47.0) / 45.9 / 46.6 / **50.0** | **54.6 (50.2)** / **58.3** / **61.0** / **66.5** | **65.2 (60.1)** / **67.6** / **72.5** / **78.8** | **78.3 (77.8)** / **78.5** / **84.5** / **93.2** |

Rule equal:

| rows, blocks | pass 39.54 ms | 30 ms | 25 ms | 20 ms |
|---|---|---|---|---|
| 8, of 2 | 24.6 (23.0) / 26.4 / 28.3 / 29.8 | 33.4 (30.2) / 34.4 / 36.5 / 39.7 | 39.1 (36.1) / 40.3 / 42.8 / 48.8 | 46.9 (44.8) / **50.1** / **55.5** / **63.6** |
| 8, up to 4 | 28.2 (23.0) / 29.0 / 30.5 / 32.3 | 35.6 (30.2) / 37.3 / 39.5 / 44.1 | 40.3 (35.7) / 44.6 / 45.7 / **52.7** | **53.9 (44.8)** / **56.6** / **61.2** / **68.6** |
| 16, of 2 | 26.9 (28.2) / 28.4 / 29.5 / 31.5 | 35.1 (35.8) / 36.9 / 37.6 / 40.9 | 40.0 (41.0) / 41.2 / 45.5 / **50.3** | 48.4 (49.4) / **52.0** / **56.0** / **63.4** |
| 16, up to 4 | 32.9 (30.0) / 33.6 / 35.2 / 37.0 | 41.3 (38.4) / 41.9 / 45.1 / **51.7** | 46.8 (43.6) / **50.3** / **55.1** / **60.7** | **57.7 (49.6)** / **62.0** / **65.7** / **77.5** |

Which combinations still reach 50 (cells within 5 % of 50 are not safe: the simulator's margin):
- With the equal rule and the measured 16-row cost, at today's prefill pass: only a 20 ms pass with blocks up to
  4 (57.7 on 16 rows, 53.9 on 8). Round two's "16 rows, 4-row blocks, a 30 ms pass" (56.4 with x 1.3 on the short
  workload) is 41.3, 39.94 by the client; its "25 ms pass" 46.8, 45.25 by the client.
- With the short rule: blocks up to 4 on 16-row passes from a 30 ms pass at today's prefill pass (54.6; the client
  54.37 / 54.15); blocks up to 4 on 8-row passes from a 25 ms pass (60.5), or a 30 ms pass with the prefill pass at
  0.5 s (56.6); blocks of 2 from a 20 ms pass (59.1 on 8 rows, 54.1 on 16), or a 25 ms pass with the prefill pass at
  0.25 s (57.0 / 54.7). At today's pass nothing reaches 50: 44.7 with blocks up to 4 on 16 rows, 50.0 in the cell
  with the prefill pass at 0.25 s (not safe).
- Without blocks nothing reaches 50, as before (43.7 at a 20 ms pass with the prefill pass at 0.25 s).
- Blocks up to 4 on the 8-row program give 86 to 93 % of the 16-row program's average under the short rule (38.6 /
  48.5 / 60.5 against 44.7 / 54.6 / 65.2 at 39.5 / 30 / 25 ms; the client 38.51 and 48.61 against 43.07 and 54.37):
  3.5 requests decode at a time, the short ones take the spare rows, and the 8-row pass is the cheaper one. The
  median is what the 16-row program adds: 33.85 / 42.49 on 8 rows against 44.46 / 54.15.

### 12.6 What was assumed, what was not done
- The attention half's cost on the 16-row program (12.3) is one measurement extended; the MLP half is measured.
- Acceptance is drawn per block from the A + L histogram, blocks independent; the draft pass is the device's 0.63
  ms with NO host relay (12.3 says what a relay does).
- The emulated engine returns a fixed text: the drafts' ids, the model's tokens and the stop token play no part
  beyond the unit tests.
- `short` relies on `max_tokens` being the length (AgentX with `ignore_eos`); `young` does not and gave 39.86 /
  52.77 where `short` gave 43.07 / 54.37 (41.05 / 51.97 against 42.75 / 52.26 with the draft pass at 1.7 ms).
- Not run: anything on the board. `BoardEngine` has no
  `decode_blocks`: with it the loop runs one row a conversation, as in the run of record.

### 12.7 Needed outside these files
- `fused/mtp/plan.py`: nothing has to change for the serving loop. The loop's layout is `plan.Layout(rows, widths)`
  with the widths of `policy.deal_rows` (`Layout.spread` deals equal widths without the cost of a row or the
  request's length: not the rule to use); `plan.verify`'s limit and stop are the loop's, except that the loop does
  not send the stop token to the client.
- `DecodeModel.set_tables` (with the MTP work this round): rows of one block carry the SAME frame list; the assert
  "a frame is in two rows' tables" has to hold between different lists only. `BoardEngine.write_tables` already
  passes `tables["frames_by_row"]` when the scheduler gives it.
- The engine side still to write when the device has blocks: `BoardEngine.decode_blocks` (block input and drafts
  on the device, the accept walk's result back per conversation, `Block.want` to skip the draft pass) and
  `pass_cost` from measured passes of the built program.


## 13. Round five (2026-11-26): verify blocks on the board

### 13.1 The draft form in the engine (`model/prefill_decode_model.py`, `serve/board_engine.py`, `kv_store/copy.py`)
- `PrefillDecodeModel(pool_frames=, draft_steps=0 | 1 | 2)`: the decode model with the MTP layer, the block input
  on the device and that many draft steps in the pass's trace (`set_draft_input` inside the range, before the first
  step and before `make_restore`); `decode_blocks(blocks)`, `max_block`. `BoardEngine.decode_blocks` / `max_block` /
  `pass_cost` (the measured pass by live rows of `config.py`). The scheduler's `Block` carries `start`, the
  request's first decode position.
- The pool's latent frames have one more layer slot (the MTP layer's cache: 79 slots, a frame 13.58 MiB a chip
  instead of 13.41); a copy between the workbench (78) and the pool moves the stack's 78 and leaves that slot
  (`KvCopy`: the two stores may differ in layer slots).
- Two things the trunk's `DecodeModel(mtp=True)` does not do and serving needs; here in a subclass of mine
  (`PoolDraftModel`), to be moved into `decode_model.py`:
  1. A prefilled prompt has NO entries of the MTP layer (the stack does not run it), and the trunk's fill reads the
     selection the backbone's last full-indexer layer left: prompt positions, where the pool's slot 78 holds what
     the frame's last owner left. Here the fill reads a table of its own with the positions [the request's first
     decode position, the row's own], host-written before a pass whose draft rows changed (74 KB a chip; 2.3 ms at
     6 layers), and the steps' tables start at the same position. It goes with sparse_mla's range form
     (goal50/draft/REQUESTS.md B4a), which needs the start as a page written when a row is bound.
  2. With shared experts every MoE layer of the Stack is compiled for the shared order; `_load_mtp` asserts the
     present order. The MTP layer's experts in the shared order: `goal50/engine/r5/prepare_mtp_shared.py` (fused/moe
     prepare.py format 2), `/mnt/data/zni/hy4/kernel/weights/moe_mtp_shared` (HY4_MTP_SHARED_STREAMS).
- The restore after a prefill pass: the block input's parameter pages are host-written L1 and are in the registry
  before the restore is made (11 stored tensors, 39 zeroed ranges at 6 and at 78 layers); nothing of the draft form
  is host-written L1 per pass (feed=True); the fill's and the steps' tables are DRAM inside the range.
- DRAM the draft form takes a chip, inside the decode range (mock at 6 layers with and without it: 4,055 against
  2,442 MiB): **1,613 MiB**: the token table 1,407 MiB, the MTP layer's experts 167, the rest 39. At 78 layers with
  56 shared layers the decode side takes 8,356 MiB of a 9,244 MiB range (`DRAFT_MB` = 1,700 added to the range).
  **The token table is on EVERY chip** (a replicated mesh tensor through the model's IN kernel) and only the root
  reads it, as with the embedding table (1,407 MiB more). To hold it once: either a DRAM allocation on one chip
  that a mesh program's root kernel may address (a mesh tensor has one address range on every chip: not there
  today), or the table sharded by token id over the 32 chips (44 MiB a chip, as the head's stream is) with the
  owning chip sending the row to the root (8 rows of 12 KB a pass on the transport: a kernel pair in the model's IN
  program). Each table held once gives back 1,363 MiB a chip: 100 pool frames, 0.82 M positions.
- The pool that is left. With 45 shared layers and the default range: 319 frames -> about 178 (1.46 M positions).
  Simulator, no blocks, 8 users: 319 frames 19.7 per user and no eviction; 246 frames 17.9 (5 evictions, 76 requests
  instead of 108); 189 frames 7.0 (15 evictions, 14 requests, the first token after 200 s). So the draft form does
  not fit beside 45 shared layers: the runs below have **56 shared layers** (1 .. 56), default range: pool 325
  frames (2.66 M), the prefill pass 993 ms (905 with 45).

### 13.2 Mock and 6 layers (logs g50e_r5_blocks_mock, g50e_r5_blocks_L6; `tests/test_board_engine.py` stage `blocks`)
The same 18 requests through the Scheduler twice on the real engine (prompts of 300 to 9,000 tokens through the
stack, second turns of two of them, ten at once; a scheduler and a store of its own each time): one row a
conversation, then blocks of up to 4 rows (rule short); the block contract asserted on every call (rows disjoint,
every row of a block bound to the block's frames on the device, no row above the frames, accepted + 1 tokens).
- Mock (draft_steps=2): 558 tokens in 202 passes without blocks, in 118 with (the mock's ids are all equal:
  every draft "accepted", 3.42 tokens a pass and request): the walk, the chain, the layouts.
- **Board, 6 layers, layers 1, 2 shared, first run: passed.** 558 tokens in 202 passes without blocks, in 201 with
  (937 rows; a 6-layer backbone's drafts: 3 of 356 accepted): **18 of 18 requests equal token for token**; status at
  rest; store check. The decode call 4.77 ms without blocks, 11.42 ms with (the fill's table 2.34 ms a write and
  the steps' two tables). 33 prefill passes of 55 ms with the restore behind each.

### 13.3 78 layers through the server (log g50e_serve_r5; runs `serve_runs/g50e_r5*`; one server life 15:12 to 16:14)
`serve_engine_board.sh` with `draft_steps=2`, shared layers 1 .. 56, `--set block_max=4 block_rule=short
draft_pass_s=0.005 policy=ratio policy_k=4`; built in 654 s; pool 325 frames; trace region 145 of 256 MB. Driver
`goal50/engine/r5/serve78_r5.sh`. New in the server: `POST /admin/block_max?value=N` (the widest block from the next
pass on) and `POST /admin/clear_store` (every conversation forgotten once nothing is served: the second
measurement starts as the first).
- Requests with blocks up to 4 (`engine_requests.py`): the 66,530-token prompt **right** ("violet-onyx-9896"), its
  second turn **right**; 8 at once and 12 at once served, no error; 1,297 tokens in 216 decode passes (289 without
  blocks in 11.8).
- The text with blocks against the same requests without (`r5/same_text.py`: 3, 2 and 4 conversations at once, 160
  tokens each, greedy; one row a conversation, blocks of 2, blocks up to 4): **9 of 9 rounds equal on every
  request.** Tokens a pass and conversation / the pass on the host:

  | conversations | one row | blocks of 2 | blocks up to 4 |
  |---|---|---|---|
  | 2 | 1.000 / 31.7 ms | 1.778 / 37.6 ms | 2.302 / 48.2 ms |
  | 3 | 1.000 / 32.3 ms | 1.791 / 39.0 ms | 2.051 / 48.8 ms |
  | 4 | 1.000 / 32.9 ms | 1.773 / 40.2 ms | 1.798 / 42.8 ms (the rows are spent: blocks of 2) |

  Draft 1 accepted 212 of 264, 140 of 177, 279 of 356 (0.79). A conversation alone in blocks of 2: 46 tokens/s;
  two in blocks of 4: 48; one row: 31. (The plain pass is 32 ms here where it was 38.4 in 11.8: the pass's inputs
  are on the device since.) A pass with drafts costs 5 to 6 ms more than a plain one with the same rows (the
  fill's table 4.3, the tail 1.1, the reads); with draft steps 9 to 10 ms more again (their two tables).

### 13.4 The runs of record: AgentX ci, 8 users, on the board, with blocks (M; the store cleared before each)
**Per user avg / p50 / p90; 50 required.**

| | the board | emulated in 12.4, same settings | no blocks (11.8, an older trunk) |
|---|---|---|---|
| blocks of 2 (`g50e_r5_b2`, 15:25 to 15:49) | **29.00 / 31.20 / 40.02** | 29.62 / 29.55 / 43.39 | 18.97 / 19.71 / 24.18 |
| blocks up to 4 (`g50e_r5_b4`, 15:49 to 16:14) | **27.48 / 26.06 / 40.25** | 38.51 / 33.85 / 71.53 | |

| | blocks of 2 | blocks up to 4 |
|---|---|---|
| requests, failed; total tokens/s | 115, 0; 68.2 | 109, 0; 60.9 |
| TTFT avg / p50 / p90 | 2.57 / 1.51 / 5.12 s | 2.66 / 1.56 / 4.79 s |
| requests of 1,000 tokens and more; under 200 | 23.0 (10); 31.0 (64) | 25.3 (8); 30.2 (63) |
| decode pass on the host (whole client run) | 41.74 ms, 4.95 rows, 3.55 conversations | 49.55 ms, 5.80 rows, 3.85 conversations |
| tokens a pass and conversation | 1.324 | 1.360 |
| blocks by rows | 1: 37,630; 2: 24,354 | 1: 40,504; 2: 9,388; 3: 2,129; 4: 5,099 |
| **draft 1 accepted** | 20,084 of 24,354: **0.825** | 13,612 of 16,616: **0.819** |
| **draft 2 accepted, given 1** | | 4,592 of 6,322: **0.726** |
| **draft 3 accepted, given 2** | | 2,341 of 3,406: **0.687** |
| prefill passes; a pass; share of the wall | 710; 993 ms; 48.4 % | 702; 992 ms; 47.8 % |
| store at the end; evictions | 2.50 of 2.66 M; 0 | 2.49 of 2.66 M; 0 |

The device closed cleanly at 16:14 (no timeout in the server's life of 62 minutes).
- Acceptance on AgentX's text is the study's "entries of decode rows only" line or better (0.80 / 1.32 / 1.60 for
  A_1 / A_2 / A_3 there; here 0.82 / 1.41 / 1.82 from the three depths): the synthetic prompts do not hurt it.
- Blocks of 2 give the emulated figure (29.0 against 29.6) by two differences that cancel: a pass with drafts
  costs the host 5 ms more than the emulation's 0.63 ms (the fill's selection table, which a prefilled prompt
  needs until the range form exists), and the plain pass on this trunk is about 4 ms shorter at AgentX's contexts
  than the 39.5 ms the emulation was calibrated on; the prefill pass is 993 ms instead of 905 (56 shared layers),
  the first draft accepted 0.825 instead of 0.846.
- Blocks up to 4 are 11 below the emulated figure and 1.5 below blocks of 2, in this order of size (simulator with
  the measured parameters, `goal50/engine/r5/sim_board.json`): the draft steps' two selection tables, 8 ms on every
  pass in which a block wants more than one draft (49.6 against 41.7 ms a pass; without them 33.1 simulated
  against 29.7 with); the fill's table (without any table 35.6); the chain's form: only a block accepted whole
  hands on three drafts, any other one, so blocks of 3 and 4 rows are 13 % of the blocks (the emulation handed on
  three every time: 37.6); the deeper drafts' acceptance (0.73 and 0.69 given the one before, 0.83 and 0.79 in the
  emulation's histogram). The rule does not know what a third row costs today (it weighs the measured row costs
  and one draft cost): with the tables it should not deal one.
- No run without blocks on this trunk: the simulator at this trunk's pass (35.8 ms at 3.55 rows, from the run of
  blocks of 2) gives 21.7, so blocks of 2 are worth about 7 per user today.
- With the range form in place (no host table for the fill or the steps), the simulator at the measured
  acceptance gives 31 with blocks of 2 and 36 with blocks up to 4 on 8 rows (38 on the 16-row program): the pass
  and the prefill pass are what is left between that and 50 (12.5).

### 13.5 The emulation after the board (`config.py`, `engine.py`, `sim_blocks.py`)
`chain_whole` (more than one draft only behind a block accepted whole), `step_pass_s` (what a pass with draft
steps costs more), `accept_hist` (a histogram as a setting). With the board's parameters (pass 35.8 ms at 3.55
rows, prefill 993 ms, draft 5.2 ms, steps 9.3 ms, the measured acceptance, 325 frames) the simulator gives 28.5 /
28.4 / 42.4 for blocks of 2 (board 29.00 / 31.20 / 40.02) and 29.7 / 28.9 / 45.6 for blocks up to 4 (board 27.48 /
26.06 / 40.25).

### 13.6 Not done, and what is needed outside these files
- Not run: AgentX without blocks on this trunk; the range from use with the draft form; `prefill_first`.
- `fused/model/decode_model.py`: `PoolDraftModel`'s two points (13.1) belong there: a per-row first position for the
  fill's and the steps' selection, and the MTP layer's streams in the shared order.
- `fused/sparse_mla` (the range form, B4a): `start` must be a per-row page written when the row is bound (the
  request's first decode position), for the fill as well as for the steps: then no host table is left in a pass.
- `fused/model/ends_fused.py`: the token table and the embedding table held once (13.1).
- The layout rule: `policy.deal_rows` has one draft cost; a cost for a block's third row (the steps) is in the
  emulation (`step_pass_s`) and not in the rule.


## 14. Round six (2026-11-26): the range form and every row's chain, like for like with round five

### 14.1 What changed in the engine
- The trunk's draft form taken as it is (869325b1763): `PoolDraftModel`, the fill's table and its per-pass write,
  the `_load_mtp` override are gone; the model is `DecodeModel(mtp=True)` with `set_draft_input(block, steps)` (the
  range form, the chain every live row runs); `PrefillDecodeModel.decode_blocks` hands `Block.start` to
  `dm.set_draft_starts` (a page of 64 B a chip, written when a row is bound to another request).
- The emulation and the layout rule in the device's form (`config.py`, `engine.py`, `scheduler.py`,
  `sim_blocks.py`): the draft tail is in EVERY pass of a model with drafts (`draft_always`: no row and no block
  pays for it in the rule); any anchor hands on what the next block can use (`chain_whole` False); a third and a
  fourth row cost what rows cost (`step_pass_s` 0); the default acceptance is `prefilled` (the host control behind
  a prefilled prompt: 0.79 / 1.27 / 1.53), and the rule's gains are the configured histogram's.
- Mock (g50e_r6_blocks_mock) and the board at 6 layers (g50e_r6_blocks_L6, 18:39): 18 of 18 requests equal token
  for token with and without blocks; the decode call 8.06 ms with blocks (11.42 in 13.2), 4.79 without; blocks
  of 3 and 4 rows 181 of 555 (13 in 13.2).

### 14.2 78 layers through the server (log g50e_serve_r6; one server life 18:43 to 19:46; built in 815 s)
The configuration of 13.3 (56 shared layers, default range, pool 325 frames, ratio 1:4, rule short, `draft_steps=2`).
The 66,530-token prompt and its second turn right. The text with blocks against the same requests without: 9 of 9
rounds equal. Tokens a pass and conversation / the pass on the host (13.3's in brackets):

| conversations | one row | blocks of 2 | blocks up to 4 |
|---|---|---|---|
| 2 | 1.000 / 31.6 ms | 1.778 / 34.4 ms (37.6) | 2.388 / 37.2 ms (2.302 / 48.2) |
| 3 | 1.000 / 32.2 ms | 1.791 / 36.0 ms (39.0) | 2.115 / 37.2 ms (2.051 / 48.8) |
| 4 | 1.000 / 32.9 ms | 1.773 / 36.9 ms (40.2) | 1.823 / 37.7 ms (1.798 / 42.8) |

### 14.3 The runs of record: AgentX ci, 8 users, the store cleared before each (M)
**Per user avg / p50 / p90; 50 required.**

| | round six | round five (13.4) |
|---|---|---|
| blocks of 2 (`g50e_r6_b2`, 18:58 to 19:22) | **29.91 / 29.90 / 42.22** | 29.00 / 31.20 / 40.02 |
| blocks up to 4 (`g50e_r6_b4`, 19:22 to 19:46) | **34.90 / 31.63 / 57.74** | 27.48 / 26.06 / 40.25 |

| | blocks of 2 | blocks up to 4 | round five: of 2; up to 4 |
|---|---|---|---|
| requests, failed; total tokens/s | 120, 0; 79.8 | 120, 0; 79.8 | 115, 0; 68.2 and 109, 0; 60.9 |
| TTFT avg / p50 / p90 | 2.66 / 1.96 / 4.50 s | 2.64 / 1.87 / 4.82 s | 2.57 / 1.51 / 5.12; 2.66 / 1.56 / 4.79 |
| requests of 1,000 tokens and more; under 200 | 25.3 (13); 31.9 (64) | 26.6 (13); 38.2 (64) | 23.0; 31.0 and 25.3; 30.2 |
| tokens a pass and conversation | 1.326 | **1.457** | 1.324; 1.360 |
| blocks by rows | 1: 40,904; 2: 25,674 | 1: 45,210; 2: 6,453; 3: 4,590; 4: 10,101 | 3 and 4 rows: 13 % (here 22 %) |
| draft 1 accepted | 21,676 of 25,674: 0.844 | 17,210 of 21,144: **0.814** | 0.825; 0.819 |
| draft 2 accepted, given 1 | | 9,036 of 12,211: **0.740** | 0.726 |
| draft 3 accepted, given 2 | | 4,091 of 6,728: **0.608** | 0.687 (behind whole blocks only) |
| IN THE PROFILING PHASE (`analyze_run.py`): | | | |
| the decode pass on the host; rows a pass | 38.10 ms; 4.93 | **39.04 ms; 6.15** | 41.69 ms; 4.94 and 49.45 ms; 5.79 |
| decode passes; their share of the wall | 18,265; 76.4 % | 18,075; 76.6 % | 17,230; 78.0 % and 14,505; 78.7 % |
| prefill passes; a pass; share of the wall | 207; 960 ms; **21.8 %** | 208; 959 ms; **21.7 %** | 205; 960 ms; 21.4 % and 195; 959 ms; 20.5 % |
| evictions; store at the end | 0; 2.51 of 2.66 M | 0; 2.51 of 2.66 M | 0; 2.53 of 2.66 M |

(The prefill pass is 960 ms in the profiling phase and 992 ms over the whole client run: the warm-up's passes are
the long contexts'.) The device closed cleanly at 19:46.
- Blocks up to 4 gained 7.4 per user on round five (the pass with drafts 39.0 ms instead of 49.5, blocks of 3 and
  4 rows 22 % of the blocks instead of 13 %); blocks of 2 gained 0.9 (the pass 38.1 instead of 41.7 ms; two runs
  of one configuration differ by about 1).
- Acceptance on AgentX's text by depth, the chain every row runs: 0.814 / 0.740 / 0.608 (A_1 / A_2 / A_3 0.81 /
  1.42 / 1.78), above the host control behind a prefilled prompt (0.79 / 1.27 / 1.53).
- 68 % of the blocks are one row: a request's first pass, the requests the rule gives no second row (the long
  ones while short ones decode), and passes with more than four conversations.

### 14.4 What is between this run and 50 (S; `goal50/engine/r6/distance.py`, `distance.txt`)
The simulator calibrated on the run: the pass 37.8 ms at 3.55 rows (39.04 at the run's 6.15), the prefill pass 959
ms, the measured acceptance by depth, 325 frames, rule short. It gives 37.9 / 33.8 / 69.0 where the client measured
34.90 / 31.63 / 57.74 (blocks of 2: 30.5 against 29.91): **every line below is the simulator's and reads 8 % high.**

| | per user avg / p50 / p90 (S) | avg x 0.92 |
|---|---|---|
| the run as measured | 37.9 / 33.8 / 69.0 | 34.9 |
| ONE lever: the prefill pass 905 ms (45 shared layers again, once the two token tables are sharded) | 38.6 / 34.5 / 68.6 | 35.5 |
| the MTP layer with the prompt's entries (0.87 / 1.61 / 2.20: the prefill stack running it) | 40.6 / 37.7 / 79.4 | 37.4 |
| 16-row passes (the MLP rows measured, the attention half as assumed in 12.3) | 42.0 / 43.8 / 62.7 | 38.6 |
| the prefill pass 0.7 / 0.5 / 0.25 s | 39.7 / 40.6 / 43.5 (avg) | 36.5 / 37.4 / 40.0 |
| the decode pass 30 ms (at 3.55 rows) | 48.1 / 42.4 / 85.5 | 44.3 |
| the decode pass 25 ms | 56.3 / 51.1 / 100.0 | **51.8** |
| the decode pass 20 ms | 64.4 / 54.6 / 127.9 | **59.2** |
| TOGETHER: prompt entries + prefill 905 ms | 42.2 / 43.0 / 81.0 | 38.8 |
| prompt entries + prefill 905 ms + 16 rows | 48.2 / 48.9 / 73.9 | 44.3 |
| the pass 30 ms + prefill 905 ms (8 rows, the measured acceptance) | 49.6 / 48.0 / 86.9 | 45.6 |
| the pass 30 ms + prefill 905 ms + prompt entries, 8 rows | 50.8 / 45.8 / 96.3 | 46.7 |
| the pass 30 ms + prefill 905 ms + prompt entries, 16 rows | 56.9 / 56.2 / 91.0 | **52.3** |
| the pass 30 ms + prefill 0.5 s (8 rows, the measured acceptance) | 53.7 / 52.7 / 85.2 | 49.4 |
| the pass 30 ms + prefill 0.5 s + prompt entries, 8 rows; 16 rows | 59.2; 62.1 (avg) | **54.5; 57.1** |
| the pass 25 ms + prefill 905 ms (8 rows, the measured acceptance) | 58.5 / 55.9 / 105.4 | **53.8** |

Reading: the decode pass is the lever (7.8 ms off it are worth 9 per user; the prefill pass's 54 ms are worth
0.6, the prompt's entries 2.5, 16-row passes 3.7). 50 is a 25 ms pass alone, or a 30 ms pass with 16-row passes
and the prompt's entries, or a 30 ms pass with the prefill pass at 0.5 s and the prompt's entries.

### 14.5 The longer kernel config ring and the serving form (mock; `tests/test_serving_ring.py`)
The serving pass (tables, the MTP layer, the fill and two draft steps: L1 tensors 592,000 B a core against the
plain model's 574,656) does NOT fit a ring 16,384 B longer: the first program's static buffers end 7,616 B above
the lowest L1 tensor (log g50e_r6_sring_mock). With 8,192 B more it fits by 576 B and gains nothing: the replay of
the 78-layer serving trace (323 launches, 24 of them the draft tail) records a stall on the program directly
before at 64 launches with the default ring (9 of them in the tail), 88 with 8,192 B more, 1 with 16,384 B more (0
to 4 over 40 draws of the sizes). With `HY4_MLP_ROLE_BUFFERS=1` (the MoE's large buffers per role) every program
fits the 16,384 B and the engine's own mock passes (g50e_r6_sring_mock_role, g50e_r6_blocks_mock_ring: the copies,
the restore, 18 of 18 requests equal). `PrefillDecodeModel.open` and the test's fixture open the mesh with
`program.worker_l1_size()`.

### 14.6 The slow fifth of the run with blocks up to 4 (`goal50/engine/r6/tail.py` on the server's records; `policies.py`, S)
`g50e_r6_b4`, the 120 requests of the profiling phase by fifths of the client's per-user figure (p5 8.9, p10 16.9,
p25 21.9, p50 32.1, p75 48.8, p90 57.8); a request's stall = its decode period less its passes x the decode pass:
the time its rows stood while the device ran prefill passes (and tables, copies).

| fifth | per user (range) | output tokens, median | tokens a pass | decode period, median | stall, share of the period | prefill passes met |
|---|---|---|---|---|---|---|
| 1 | 14.6 (5.8 .. 20.9) | 274 | 1.29 | 22.1 s | **39.8 %** | 21.0 |
| 2 | 23.8 (21.2 .. 26.1) | 330 | 1.24 | 14.7 s | 29.5 % | 11.3 |
| 3 | 32.5 (26.3 .. 39.5) | 405 | 1.63 | 13.2 s | 20.7 % | 2.8 |
| 4 | 45.3 (39.9 .. 49.8) | 128 | 2.03 | 3.1 s | 16.2 % | 1.0 |
| 5 | 58.3 (50.2 .. 85.7) | 132 | 2.31 | 2.3 s | none | 0 |

Both guesses hold, and for the same requests: the slow two fifths decode for 15 to 22 s, so they meet 11 to 21
prefill passes of 0.96 s each (ratio 1:4: while a prompt is being prefilled a decoding row gets 4 passes in 1.12 s),
AND they are the requests the short rule gives no spare row (1.24 to 1.29 tokens a pass; 16 of the slowest 24 have
under 1.2; they are the 200-to-1,000-token and longer outputs). Without any stall the same passes would give a
mean of 44.1 instead of 34.9. What lifts them, in the simulator calibrated on this run (mean; p5 / p10 / p25 / p50;
TTFT p50 / p90; every figure reads 8 % high):

| | mean | p5 / p10 / p25 / p50 | TTFT p50 / p90 |
|---|---|---|---|
| the run: ratio 1:4, rule short | 37.9 | 11.0 / 13.8 / 21.7 / 33.8 | 2.0 / 5.5 s |
| rule equal (rows for every request) | 28.7 | 8.7 / 14.4 / 19.6 / 24.5 | 1.3 / 4.4 s |
| rule short on 16-row passes | 42.0 | 13.3 / 15.3 / 29.4 / 43.8 | 2.0 / 5.7 s |
| ratio 1:8; 1:16; 1:32 | 39.0; 39.2; 40.1 | p10 17.4; 19.4; 21.1 | p90 8.7; 16.9; 25.2 s |
| decode first, a prefill waits at most 0.5 s; 2 s; 5 s | 41.2; 41.7; 45.2 | p10 19.3; 20.5; 24.5 | 2.5 / 8.2; 4.0 / 12.6; 7.0 / 15.6 s |
| the prefill pass 0.5 s | 40.6 | 14.9 / 19.5 / 24.1 / 39.0 | 0.6 / 3.2 s |

Rows do not lift the slow fifth (the equal rule moves p10 by 0.6 and costs the mean 9; 16-row passes lift the
middle); the interleave does: decode passes first while any row decodes, a waiting prefill at most 0.5 s, is worth 3
on the mean and 5 on p10 for 0.5 s of median first-token time. Not run on the board.

### 14.7 The new settings on the board (the ring 16,384 B longer, `HY4_MLP_ROLE_BUFFERS=1`, trunk a9c927db160): NOT completed
- 6 layers (log g50e_r6_ring_L6, 20:32): passed; 18 of 18 requests equal with and without blocks; the decode call
  4.46 ms without blocks (4.79), 7.74 with (8.06). First board run of the per-role buffers on the 8-row layout.
- 78 layers (log g50e_serve_r6n; the configuration of 14.2 with the two changes; built in 579 s, ready 21:26:05; the
  decode side 8,355 MiB of the 9,244 MiB range, pool 325 frames): the retrieval prompt and its second turn right;
  the text with blocks against without: 9 of 9 rounds equal; the pass on the host:

  | conversations | one row | blocks of 2 | blocks up to 4 |
  |---|---|---|---|
  | 2 | 27.7 ms (31.6 in 14.2) | 31.5 ms (34.4) | 34.2 ms (37.2) |
  | 3 | 28.4 ms (32.2) | 32.7 ms (36.0) | 34.2 ms (37.2) |
  | 4 | 29.1 ms (32.9) | 34.1 ms (36.9) | 34.1 ms (37.7) |

  3 to 4 ms off every pass.
- **The AgentX run did not complete: at 21:34:09, 7 minutes into the client's warm-up, the prefill stack's traced
  pass timed out ("TIMEOUT: device timeout, potential hang detected, the device is unrecoverable", in
  `prefill_chunk`'s replay; the 335th prefill pass of the server's life, after 1,079 decode passes and 35 requests,
  ratio 1:4).** No per-user figure. The same kind of failure as 11.6 (the stack's traced pass, in the warm-up's long
  run of prefill passes), in another configuration; the four runs of record of 13.4 and 14.3 and the two before
  them ran the default ring without it. What this server had and they had not: the shorter worker L1 (the ring),
  the per-role MoE buffers, the trunk's new Stack defaults. Not analysed further.

### 14.8 The interleave swept on the calibrated simulator (S; `goal50/engine/r7/policy_sweep.py`, `policy_sweep.txt`)
The simulator of 14.4 (the pass 37.8 ms at 3.55 rows, prefill 959 ms, the measured acceptance, rule short, blocks up
to 4, the client's 900 s schedule). `decode_first`: decode passes while a row decodes, a waiting prefill held at
most W; `few_rows` (new in `policy.py`): a prefill pass only while at most N conversations decode, or once a
prefill has waited W. Per user avg / p10 / p50 / p90; first-token time p50 / p90; the requests the client
completes; tokens a pass and conversation. Every per-user figure reads 8 % high (14.4).

| 8-row passes | per user | TTFT p50 / p90 | requests | tokens a pass and conv. |
|---|---|---|---|---|
| ratio 1:4 (the run) | 37.9 / 13.8 / 33.8 / 69.0 | 2.0 / 5.5 s | 120 | 1.448 |
| decode first, W = 0.5 s | 41.2 / 19.3 / 40.6 / 69.2 | 2.5 / 8.2 s | 119 | 1.460 |
| W = 1 s; 2 s | 41.3 / 17.9 / 40.1 / 68.8; 41.7 / 20.5 / 39.3 / 70.3 | 3.0 / 8.8; 4.0 / 12.6 s | 119; 119 | 1.471; 1.514 |
| W = 5 s | 45.2 / 24.5 / 44.1 / 69.8 | 7.0 / 15.6 s | 110 | 1.605 |
| W = 10 s | 48.3 / 24.5 / 45.1 / 71.2 | 12.0 / 19.3 s | 100 | 1.746 |
| few rows, N = 2, W = 2 s | 39.9 / 19.7 / 35.4 / 68.5 | 3.7 / 7.8 s | 120 | 1.518 |
| **N = 2, W = 5 s** | **46.7 / 23.9 / 46.2 / 71.2** | 6.1 / 10.9 s | 116 | 1.602 |
| N = 2, W = 10 s | 50.4 / 25.0 / 50.5 / 71.7 | 11.0 / 16.3 s | 107 | 1.720 |
| N = 4, W = 2 s; 5 s; 10 s | 40.9 / 17.7 / 36.7 / 67.7; 43.3 / 20.2 / 41.6 / 69.7; 49.2 / 24.5 / 54.8 / 71.2 | 3.0 / 7.7; 5.7 / 10.8; 5.5 / 12.9 s | 121; 118; 109 | 1.486; 1.560; 1.581 |

| 16-row passes | per user | TTFT p50 / p90 | requests | tokens a pass and conv. |
|---|---|---|---|---|
| ratio 1:4 | 42.0 / 15.3 / 43.8 / 62.7 | 2.0 / 5.7 s | 124 | 1.850 |
| decode first, W = 0.5 s; 5 s; 10 s | 46.3 / 25.5 / 50.0 / 63.4; 45.8 / 27.9 / 48.1 / 61.7; 47.8 / 28.8 / 49.2 / 63.7 | 2.5 / 8.3; 7.0 / 13.5; 12.0 / 20.6 s | 123; 114; 100 | 1.863; 1.957; 2.040 |
| few rows, N = 2, W = 5 s; N = 4, W = 5 s | 45.7 / 25.1 / 47.8 / 64.3; 45.4 / 22.5 / 50.9 / 64.3 | 6.1 / 10.9; 5.0 / 8.0 s | 117; 122 | 1.943; 1.905 |

Reading. (1) Holding prefill back raises the per-user figure as far as one is willing to wait for a first token:
on 8 rows every second of hold is worth about 1 per user up to 10 s. (2) The client completes fewer requests from
a hold of 5 s on (110 of 120 with decode first; 116 with few rows N = 2): that is where the schedule starts to be
cut; at 10 s it loses a sixth. (3) Gathering does NOT cost tokens a pass: the figure rises with the hold (1.45 ->
1.60 -> 1.75), because the requests that decode are let finish in fewer, undisturbed passes rather than more of
them decoding at once. (4) On 16-row passes the hold is worth less (0.5 s already gives 46.3; nothing beats it
clearly). (5) For 8 rows `few_rows` with N = 2, W = 5 s beats decode first with 0.5 s clearly in the simulator
(46.7 against 41.2 on the mean, 23.9 against 19.3 on p10) for 3.6 s more median first-token time and 3 requests
fewer: the setting taken for run B.


## 15. Round seven (2026-11-26 / 27): one server life on the longer ring; the policy's two rules; the pool or the layers

### 15.1 The life on the ring (log g50e_serve_r7; trunk 04708ee8990; 22:54 to 23:59 UTC)
The configuration of 14.2 with the kernel config ring 16,384 B longer and `HY4_MLP_ROLE_BUFFERS=1` (`HY4_RING_EXTRA`;
the engine opens the default ring unless it is set). Without the per-role buffers the serving form does not fit
even 16,256 B more ON THE BOARD (6 layers, g50e_r7_ring2_L6: the decode model's first program 6,144 B over; the
mock, which has neither the stack's L1 tensors nor the shared order, had passed). 6 layers on the board with both
(g50e_r7_ring3_L6): 18 of 18 requests equal with and without blocks. 78 layers: the retrieval prompt and its second
turn right; 9 of 9 text rounds equal; the pass on the host 27.7 to 29.0 ms with one row a conversation, 30.7 to 33.8
with blocks of 2, 32.8 to 33.5 up to 4 (14.2: 31.6 to 32.9, 34.4 to 36.9, 37.2 to 37.7).

**Run A (g50e_r7_a, 23:26 to 23:50): AgentX ci, 8 users, blocks up to 4, rule short, ratio 1:4: COMPLETED.**

| | r7_a, the longer ring | r6_b4, the default ring (14.3) |
|---|---|---|
| per user avg / p50 / p90 (50 required); p10 | **37.03 / 32.57 / 60.06**; 18.6 | 34.90 / 31.63 / 57.74; 16.9 |
| requests, failed; total tokens/s | 124, 0; 82.9 | 120, 0; 79.8 |
| TTFT avg / p50 / p90 | 2.46 / 1.51 / 4.42 s | 2.64 / 1.87 / 4.82 s |
| the decode pass on the host; rows a pass (profiling phase) | 37.28 ms; 6.21 | 39.04 ms; 6.15 |
| prefill passes; a pass; share of the wall (profiling phase) | 216; 960 ms; 22.8 % | 208; 959 ms; 21.7 % |
| tokens a pass and conversation | 1.378 | 1.457 |
| accepted by depth | 0.705 / 0.728 / 0.711 | 0.814 / 0.740 / 0.608 |

- The acceptance: with several conversations decoding draft 1 is accepted as in r6 (0.775; 0.779 there); with ONE
  conversation decoding alone in blocks of 4 it is 0.573 where r6 had 0.89 (3,193 of 7,486 such blocks with no
  draft accepted). The trunk's draft form changed between the two (three scalars folded into BFP8 streams); not
  separated here from the text of the one long request.
- The 16 evictions the store counted in this run were of the driver's own check conversations (the retrieval
  prompt and the 27 short ones: the store was not cleared before run A): 67,195 tokens, none asked for again, no
  re-prefill. The client's conversations fitted (15.4).
- The slow fifth as in 14.6: its rows stood 37 % of their decode period, 1.25 tokens a pass; without any stall the
  same passes would give 46.2.

**Run B (g50e_r7_b) did not complete: a device time-out at 23:59:45 in the prefill stack's traced pass, the 1,198th
prefill pass of the life, in the client's warm-up** (`goal50/engine/HANGS.md`: the three events, what was read
of the runtime, what the inspector dump says). Run B's policy (`few_rows`, N = 2, W = 5 s) ran prefill passes back
to back through the warm-up, in which the client sends seven new prompts of 49,110 to 433,792 tokens with ONE output
token each: a prefill had always waited 5 s, and six prefilled requests waited beside free rows.

### 15.2 Two rules over every policy (`policy.Capped`, `ServeConfig.prefill_cap`; `tests/test_scheduler.py`)
1. A prefilled request that a row is free for is bound before anything else (a decode pass): no policy can leave
   prefilled requests waiting beside free rows.
2. At most `prefill_cap` (8) prefill passes in a row while anything can decode.
`test_no_policy_runs_prefill_only`: the warm-up arrivals of the life that hung (the seven prompts, then next
turns), with two requests decoding beside them, under few_rows, decode_first, ratio and prefill_first with the
"or after W" clause true all the time: never more than the cap in a row, never a prefilled request beside a free
row; 44 CPU tests pass. What the cap does NOT bound: a stretch in which nothing can decode at all (the seven
warm-up prompts alone are 324 passes; under ratio 1:4 the completed lives had stretches of up to 117): there is no
decode pass to put between them (a pass with no live row has never run on the device), and the restore trace runs
between any two prefill passes as it is.

### 15.3 The interleave again, with the two rules (S; `goal50/engine/r7/policy_sweep.py`, `policy_sweep_cap.txt`)
The simulator of 14.4 (calibrated on g50e_r6_b4; reads 8 % high). Per user avg / p10 / p50; first-token time p50 /
p90; the requests the client completes in its schedule (the run: 120); with a cap of 8. **The limit: from a hold
of 5 s on the client completes fewer requests** (marked).

| 8-row passes | per user avg / p10 / p50 | TTFT p50 / p90 | requests |
|---|---|---|---|
| ratio 1:4 (the run) | 37.7 / 16.2 / 33.2 | 2.1 / 5.6 s | 120 |
| decode first, a prefill waits at most 0.5 s | 38.7 / 16.4 / 32.2 | 2.2 / 5.5 s | 120 |
| at most 2 s | 37.5 / 15.1 / 33.6 | 3.6 / 7.0 s | 119 |
| at most 5 s | 42.4 / 22.8 / 39.0 | 6.9 / 10.0 s | 111 (fewer) |
| at most 10 s | 43.6 / 18.8 / 40.7 | 12.0 / 17.9 s | 99 (fewer) |
| prefill while at most 2 rows decode, or after 2 s | 37.1 / 16.7 / 33.5 | 3.1 / 5.9 s | 121 |
| at most 2 rows, or after 5 s | 43.4 / 21.6 / 44.3 | 6.0 / 8.9 s | 116 (fewer) |
| at most 2 rows, or after 10 s | 50.0 / 28.4 / 49.8 | 11.0 / 13.0 s | 107 (fewer) |
| **at most 4 rows, or after 5 s** | **41.5 / 17.2 / 43.0** | 5.0 / 8.0 s | **119** |
| at most 4 rows, or after 10 s | 46.7 / 20.6 / 48.2 | 5.7 / 12.0 s | 110 (fewer) |

- The cap costs nothing: caps of 4, 8, 16 and none differ by the simulator's noise (about 1) in every row; without
  a cap the longest run while something could decode is 17 passes.
- With rule 1 the short holds lose what 14.8 gave them (decode first 0.5 s: 38.7, not 41.2): part of that gain was
  prefilled requests kept waiting beside free rows.
- The best setting that keeps the client's schedule whole: prefill while at most 4 conversations decode, or after
  5 s (41.5 against 37.7: +3.8 on the mean, +10 on the median, +1 on p10; 3 s more median first-token time). With
  at most 2 rows it is +5.7 for four requests fewer. On 16-row passes no setting beats ratio 1:4 clearly (42.3 to
  43.6 against 42.8) without losing requests.

### 15.4 The pool, and what the sharded tables' DRAM is best spent on (S; `goal50/engine/r7/pool_or_layers.py`)
- What the 124-request run needed: the pool was full (325 frames) because 36 frames were the driver's own check
  conversations; 24 of those were evicted, so the client's conversations took about 310 frames (2.55 M positions)
  at the end and none of them was evicted: 325 frames were enough with 15 to spare. (The simulator's store counts
  less than the board's: it has no eviction down to 280 frames; its pool figures below are for the prefill pass,
  not for the margin.)
- The two tables sharded give back 2 x 1,371 MiB a chip. Simulated per user avg / p50 (blocks up to 4, ratio 1:4):
  all on the pool (527 frames, 56 shared layers) 36.4 / 31.4, the same as 325 frames: a larger pool buys nothing at
  this load. All on shared layers (41 shared, the prefill pass 889 ms, 325 frames) 37.7 / 32.9. 45 shared layers
  (908 ms) and the rest on the pool (379 frames) 37.8 / 30.7. So: fewer shared layers, i.e. the shorter prefill
  pass, about +1.3 per user; but with 15 frames to spare at 124 requests a faster run will start to evict the
  client's own conversations, so not all of it: 45 shared layers with 379 frames (the same +1.4, and 54 frames
  more) is the split to take.

### 15.5 The requests by length, and a floor for the long ones (records: `goal50/engine/r7/by_length.py`; S: `r7/floor.py`)
From the server's records joined with the client's export, profiling phase (a request-pass: one decode pass one
request is in; the rows a request had in a pass are not in its record: 1.0 tokens a pass is one row):

| generated tokens | requests | share of the request-passes | tokens a pass | per user, mean (min .. max) | decode period, mean |
|---|---|---|---|---|---|
| g50e_r6_b4: under 200 | 64 | 8.2 % | 1.657 | 38.2 (5.8 .. 79.9) | 3.5 s |
| 200 to 1,000 | 43 | 28.0 % | 1.529 | 32.5 (7.9 .. 64.5) | 18.9 s |
| over 1,000 | 13 | 63.8 % | 1.442 | 26.6 (16.9 .. 85.7) | 134.6 s |
| g50e_r7_a: under 200 | 64 | 7.9 % | 1.620 | 41.2 (7.8 .. 88.4) | 3.3 s |
| 200 to 1,000 | 47 | 30.7 % | 1.478 | 34.6 (8.3 .. 79.0) | 19.0 s |
| over 1,000 | 13 | 61.5 % | 1.398 | 25.5 (18.1 .. 64.9) | 131.6 s |

The 13 long requests are a tenth of the requests and nearly two thirds of all request-passes; they get the fewest
tokens a pass and weigh a tenth in the client's mean.
A floor for them, in the simulator calibrated on r6_b4 (`block_rule="short_floor"`: after the short rule's dealing
every request it left at one row gets a second one while the pass has rows free). Per user mean / p10 / p50; then
per class: mean rate, tokens a pass:

| | mean / p10 / p50 | under 200 | 200 to 1,000 | over 1,000 | requests; total tokens/s |
|---|---|---|---|---|---|
| 8 rows, short | 37.7 / 16.2 / 33.2 | 43.1, 1.77 | 33.4, 1.50 | 25.6, 1.46 | 120; 80.3 |
| 8 rows, short with the floor | 37.3 / 16.4 / 31.6 | 42.6, 1.77 | 32.8, 1.50 | 25.7, 1.47 | 120; 80.3 |
| 8 rows, young | 36.8 / 16.3 / 31.4 | 41.5, 1.66 | 33.2, 1.52 | 25.3, 1.47 | 120; 78.3 |
| 8 rows, equal | 28.0 / 14.4 / 24.5 | 28.3, 1.21 | 28.0, 1.38 | 26.0, 1.53 | 119; 78.5 |
| 16 rows, short | 42.8 / 15.3 / 44.4 | 49.1, 2.71 | 37.4, 2.43 | 27.6, 1.97 | 122; 73.8 |
| 16 rows, short with the floor | 38.1 / 18.8 / 37.6 | 42.7, 2.68 | 35.0, 2.48 | 27.5, 2.12 | 125; 84.2 |
| 16 rows, young | 41.3 / 18.7 / 42.6 | 46.8, 2.74 | 37.7, 2.40 | 26.0, 1.81 | 122; 81.5 |
| 16 rows, equal | 31.2 / 16.3 / 30.2 | 31.7, 2.10 | 30.8, 2.23 | 29.4, 2.34 | 126; 83.6 |

A floor changes nothing on 8 rows (the short rule leaves no row free that a long request could use: when rows are
free it gives them one already) and costs the mean 4.7 on 16 rows without lifting the long requests' rate (their
tokens a pass rise from 1.97 to 2.12, the pass they share gets longer; the server's total rises from 73.8 to 84.2
tokens/s). Even the equal rule moves the long class by 0.4 to 1.8 only: its rate is set by the prefill passes its
rows stand behind (14.6) and by the pass, not by rows. For the client's per-request mean "short" is right.


## 16. Round eight (2026-11-27): the interleave on the board, and the client's run-to-run spread

One server life on the DEFAULT ring (log g50e_serve_r8, 02:20 to 03:20 UTC; built in 632 s), on the tree r6_b4 ran on
with only the serving loop's changes on top (branch `hy4-kernel/g50-engine-pol` ad3e43ce5f1 = 3b036fd3c2e + the
policy's two rules, `few_rows`, the policy switch): 56 shared layers, pool 325 frames, blocks up to 4, rule short,
the store cleared before each run. The retrieval prompt and its second turn right; 9 of 9 text rounds equal. No
time-out (1,446 prefill passes, 36,000 decode passes); the device closed cleanly at 03:20:34.

**Per user avg / p50 / p90; 50 required; time to first token next to it.**

| | g50e_r8_b1: few rows (a prefill pass only while at most 4 conversations decode, or after 5 s) | g50e_r8_a: ratio 1:4, a REPEAT of r6_b4 | r6_b4 (14.3) |
|---|---|---|---|
| per user avg / p50 / p90 | **39.04 / 38.00 / 56.76** | **34.77 / 31.04 / 53.54** | 34.90 / 31.63 / 57.74 |
| p5 / p10 / p25 | 18.4 / 20.1 / 27.5 | 10.9 / 17.0 / 23.7 | 8.9 / 16.9 / 21.9 |
| TTFT avg / p50 / p90 | **4.94 / 5.67 / 7.81 s** | 2.70 / 1.64 / 4.58 s | 2.64 / 1.87 / 4.82 s |
| requests, failed; total tokens/s | 119, 0; 79.6 | 120, 0; 79.8 | 120, 0; 79.8 |
| requests of 1,000 tokens and more; under 200 | 29.8 (13); 45.2 (63) | 28.9 (13); 37.6 (64) | 26.6 (13); 38.2 (64) |
| tokens a pass and conversation | 1.535 | 1.448 | 1.457 |
| accepted by depth | 0.825 / 0.672 / 0.549 | 0.812 / 0.736 / 0.637 | 0.814 / 0.740 / 0.608 |
| the decode pass on the host; rows a pass (profiling phase) | 39.86 ms; 6.16 | 39.59 ms; 6.18 | 39.04 ms; 6.15 |
| prefill passes; a pass; share of the wall (profiling phase) | 205; 960 ms; 21.6 % | 206; 960 ms; 21.5 % | 208; 959 ms; 21.7 % |
| the slowest fifth: per user; stall share of its decode period | 19.0; 35.0 % | 15.3; 40.1 % | 14.6; 39.8 % |

- **The run-to-run spread, measured for the first time: the repeat gives 34.77 where r6_b4 gave 34.90.** Matched
  by (conversation, turn) (116 requests in both; the texts differ from run to run: the client opens every
  conversation with a random id): the per-request difference is -0.23 on the mean with a standard deviation of 5.6
  (correlation 0.94): a standard error of 0.5 on the mean of a run. The p90 moved by 4.2, the median by 0.6.
- **The policy is worth +4.1 to +4.3 on the mean** (39.04 against 34.77 and 34.90; matched by (conversation, turn)
  +4.14 with a standard error of 1.2), +7 on the median, +3 on p10 and +7.5 on p5, for 3.8 s more median
  first-token time (5.67 against 1.64 s; p90 7.81 against 4.58 s) and one request fewer. The simulator had said 41.5
  x 0.92 = 38.2 and a median first-token time of 5.0 s (15.3).
- Where it comes from: the same prefill passes (205 of 960 ms) and the same decode pass, moved: the requests under
  200 tokens run at 45.2 instead of 37.6 (2.00 tokens a pass instead of 1.78: fewer conversations decode at a time
  while prefill is held, so the short rule has rows to give), the slowest fifth's rows stand 35 % of its decode
  period instead of 40 %. Without any stall the same passes would give 47.5.
- Host load: another implementer's 78-layer mock build ran on 7 cores until 02:47, through the first 7 minutes of
  b1's profiling phase (off the client's cores from 02:38). The decode pass in that window (one conversation alone
  in a 4-row block: 36.8 to 38.3 ms a minute, mean 37.4) is the same as in the same phase of the repeat an hour
  later without it (37.0 to 37.6, mean 37.3): no caveat on the figure.



## 17. Rounds nine to thirty (2026-11-27 to 2026-12-03): the lives on the board, by round

Every life below is one server process at 78 layers on the board (the standalone server on `BoardEngine`), driven by
the round's script: the start-up checks (a prompt across a frame boundary, the retrieval pair, the same text at block
widths 1 / 2 / 4, from r21 on the text check of the row rule), then the AgentX runs (the real client, 8 users, 900 s,
seed 42, the store cleared before each run), then GPQA where the round ran it. All figures are (M). How to read the
columns:

- **client's table**: the averages the client prints ("Output Token Throughput Per User" / "E2E Output Token
  Throughput"), per user / E2E in tokens/s.
- **full durations**: the same pair with every request's rate taken over its whole stream. The client's table stops a
  request's decode clock at the last chunk that carries text, so one forced-length answer whose text ends early enters
  the table's mean at several hundred tokens/s (r14_a: a 15,568-token answer at 507.1; also r24_a, r25_b, r27_a). Where
  the pair was not worked out for a round, the client's own "Full-Response" per-user average stands in its place and
  the E2E half reads "not recorded".
- **first token p50**: the client's "Time to First Token", p50.
- **decode**: the engine's decode call, mean ms a pass over the run's decode passes (the pass clock), and its least-squares
  fit by rows in use.
- Run directories are `serve_runs/<run>`; a life's own directory (start-up checks, server records, `stats_final.json`)
  is `serve_runs/g50e_rNN`; the server's log is `g50e_serve_rNN.log`; the driver's output is
  `goal50/engine/rNN/serve_rNN.out`; from r18 on the model-build switches are in `goal50/engine/rNN/set.env` and the
  launch line in `LAUNCH.txt`. Commit ids are those of the development tree a life ran from. The launch of the last
  form's switches (r29's) is in this tree: `agentx/` (`r30.env`, `serve_r30.sh`, `run_r30.sh`; its README says
  where the form of record, r30, differs from what r29 ran).
- Every life here ran the serving loop as it was in the development tree (`server.py`, `scheduler.py` beside the
  engine); section 17.3 has the lives through `vllm serve`, whose loop is the plugin's (tenstorrent/vllm-tt-plugin-hy4
  at 1e677e7dbb5f).

### 17.1 The runs

| run | started (UTC) | rule between prefill and decode; per-run settings | client's table | full durations | first token p50 | decode: ms a pass (fit) | requests |
|---|---|---|---|---|---|---|---|
| g50e_r9_a | 11-27 16:05 | few_rows 4 / 5 s | 38.71 / 21.85 | 38.27 / not recorded | 5.66 s | not recorded | 118 |
| g50e_r9_b | 11-27 16:29 | ratio 1:4 | 36.66 / 25.93 | 36.51 / not recorded | 1.52 s | not recorded | 122 |
| g50e_r10_a | 11-27 17:56 | guard 512 / 5 s, queue sjf; spin wait on | 43.74 / 28.11 | 42.96 / not recorded | 1.93 s | 35.51 (29.75 + 0.945 x rows) | 126 |
| g50e_r10_b | 11-27 18:20 | as a; spin wait off | 41.62 / 26.77 | 41.13 / not recorded | 1.95 s | 37.00 (31.21 + 0.946 x rows) | 123 |
| g50e_r12_a | 11-27 22:03 | guard 512 / 5 s, sjf; prefill grid 4,096 | 44.23 / 27.51 | 43.83 / not recorded | 2.02 s | 34.09 (27.36 + 1.109 x rows) | 127 |
| g50e_r12_b | 11-27 22:28 | as a; prefill grid 512 | 46.04 / 30.33 | 45.95 / not recorded | 1.30 s | 34.14 (27.59 + 1.076 x rows) | 135 |
| g50e_r13_a | 11-28 00:03 | guard 512 / 5 s, sjf, grid 512 | 47.69 / 31.03 | 47.66 / 31.01 | 1.49 s | 32.38 (25.91 + 1.064 x rows) | 139 |
| g50e_r13_b | 11-28 00:27 | guard 256 / 7 s, sjf, grid 512 (every later run) | 47.44 / 32.16 | 47.18 / 31.91 | 1.14 s | 32.32 (25.88 + 1.065 x rows) | 138 |
| g50e_r14_a | 11-28 04:24 | | 52.55 / 35.67 | 49.47 / 32.70 | 1.15 s | 31.91 (26.12 + 0.953 x rows) | 141 |
| g50e_r14_b | 11-28 04:48 | | 50.27 / 33.70 | 49.03 / 32.52 | 1.11 s | 31.75 (25.56 + 1.028 x rows) | 142 |
| g50e_r15_a | 11-28 10:59 | | 51.23 / 34.67 | 51.20 / 34.65 | 1.01 s | 30.42 (24.42 + 0.987 x rows) | 148 |
| g50e_r15_b | 11-28 11:23 | | 53.37 / 36.47 | 52.23 / 35.38 | 1.05 s | 30.38 (24.29 + 1.013 x rows) | 150 |
| g50e_r16_a | 11-28 15:03 | | 54.49 / 36.47 | 54.45 / 36.42 | 1.01 s | 28.93 (22.76 + 1.018 x rows) | 153 |
| g50e_r16_b | 11-28 15:27 | | 55.18 / 37.06 | 53.88 / 35.82 | 1.01 s | 29.05 (23.23 + 0.957 x rows) | 153 |
| g50e_r17_a | 11-28 19:42 | | 56.12 / 36.71 | 55.87 / 36.47 | 1.05 s | 27.72 (21.73 + 0.991 x rows) | 158 |
| g50e_r17_b | 11-28 20:06 | | 57.19 / 37.55 | 56.79 / 37.16 | 1.19 s | 27.83 (22.11 + 0.945 x rows) | 154 |
| g50e_r18_a | 11-29 02:41 | | 58.59 / 38.12 | 58.52 / 38.06 | 1.19 s | 27.00 (20.68 + 1.049 x rows) | 160 |
| g50e_r18_b | 11-29 03:05 | | 57.85 / 38.36 | 57.44 / 37.99 | 1.18 s | 27.03 (20.67 + 1.056 x rows) | 160 |
| g50e_r18_c | 11-29 03:28 | probes every 16 passes (not a run of record) | 50.53 / 34.36 | 49.29 / not recorded | 1.04 s | 27.07 (21.04 + 0.998 x rows) | 141 |
| g50e_r19_a | 11-29 08:17 | | 60.00 / 38.20 | 59.41 / 37.68 | 1.28 s | 26.36 (20.13 + 1.042 x rows) | 159 |
| g50e_r19_b | 11-29 08:41 | | 59.21 / 38.12 | 58.81 / 37.76 | 1.26 s | 26.36 (20.08 + 1.045 x rows) | 165 |
| g50e_r20_a | 11-29 11:59 | | 66.15 / 41.16 | 65.12 / 40.23 | 1.29 s | 26.38 (20.44 + 0.992 x rows) | 168 |
| g50e_r20_b | 11-29 12:23 | | 69.10 / 41.81 | 68.57 / 41.36 | 1.17 s | 26.40 (20.18 + 1.040 x rows) | 163 |
| g50e_r21_a | 11-29 15:48 | rows kept for short answers: 5 rows, at most 256 tokens, 2 s | 73.39 / 44.62 | 72.99 / 44.30 | 1.01 s | 26.34 (19.99 + 1.060 x rows) | 163 |
| g50e_r21_b | 11-29 16:12 | the row rule off (control, same life) | 65.85 / 41.35 | 65.60 / 41.17 | 1.10 s | 26.32 (20.28 + 1.016 x rows) | 165 |
| g50e_r21_c | 11-29 16:35 | as a (every later run) | 72.18 / 42.77 | 72.10 / 42.76 | 1.06 s | 26.35 (20.25 + 1.021 x rows) | 159 |
| g50e_r22_a | 11-29 18:14 | | 72.77 / 44.51 | 72.19 / 43.99 | 1.05 s | 26.41 (20.31 + 1.018 x rows) | 164 |
| g50e_r22_b | 11-29 18:38 | | 73.00 / 44.14 | 72.63 / 43.83 | 1.00 s | 26.36 (20.16 + 1.044 x rows) | 161 |
| g50e_r23_a | 11-30 22:02 | | 73.66 / 47.96 | 73.35 / 47.70 | 0.99 s | 26.32 (20.21 + 1.024 x rows) | 165 |
| g50e_r23_b | 11-30 22:26 | | 75.41 / 49.54 | 74.79 / 48.97 | 1.00 s | 26.47 (20.34 + 1.015 x rows) | 169 |
| g50e_r24_a | 12-01 04:18 | | 77.77 / 52.28 | 75.92 / 50.55 | 0.88 s | 26.52 (20.09 + 1.058 x rows) | 167 |
| g50e_r24_b | 12-01 04:41 | | 75.98 / 51.12 | 74.99 / 50.23 | 0.91 s | 26.40 (19.76 + 1.099 x rows) | 170 |
| g50e_r25_a | 12-01 11:47 | | 76.57 / 52.68 | 76.06 / 52.27 | 0.81 s | 26.55 (20.52 + 0.989 x rows) | 177 |
| g50e_r25_b | 12-01 12:09 | | 78.69 / 55.78 | 75.48 / 52.70 | 0.81 s | 26.54 (20.21 + 1.040 x rows) | 171 |
| g50e_r26_a | 12-01 17:23 | | 77.43 / 53.92 | 77.06 / 53.59 | 0.80 s | 25.95 (19.70 + 1.025 x rows) | 178 |
| g50e_r26_b | 12-01 17:45 | | 78.63 / 54.41 | 77.90 / 53.76 | 0.79 s | 25.87 (19.61 + 1.031 x rows) | 177 |
| g50e_r27_a | 12-01 21:19 | | 81.39 / 57.59 | 78.36 / 54.69 | 0.77 s | 25.72 (19.40 + 1.043 x rows) | 175 |
| g50e_r27_b | 12-01 21:41 | | 78.34 / 54.87 | 77.53 / 54.15 | 0.79 s | 25.66 (19.55 + 1.008 x rows) | 178 |
| g50e_r28_a | 12-02 01:34 | | 79.07 / 54.90 | 78.25 / 54.18 | 0.78 s | 25.44 (19.02 + 1.054 x rows) | 174 |
| g50e_r28_b | 12-02 01:56 | | 77.98 / 54.81 | 77.42 / 54.33 | 0.79 s | 25.28 (18.72 + 1.086 x rows) | 180 |
| g50e_r29_a | 12-02 18:14 | the client's `--max-context-length 1048576` (786432 before) | 79.74 / 56.42 | 79.57 / 56.34 | 0.77 s | 25.49 (18.92 + 1.083 x rows) | 176 |
| g50e_r29_b | 12-02 18:36 | as a | 78.33 / 54.65 | 78.06 / 54.50 | 0.79 s | 25.45 (19.08 + 1.049 x rows) | 179 |
| g50e_r30_a | 12-03 01:25 | as r29's, every setting given at the start; the plugin's loop; `check_every` 4096 | 78.29 / 52.82 | 78.06 / 52.68 | 0.81 s | 25.59 (19.50 + 1.006 x rows) | 179 |
| g50e_r30_b | 12-03 01:48 | as a | 79.33 / 55.58 | 79.12 / 55.45 | 0.79 s | 25.70 (19.37 + 1.043 x rows) | 175 |

The four runs of the form of 11-29 (r21_a, r21_c, r22_a, r22_b: one form, two lives, the second on a tree with a
host-side fix only) span 72.2 to 73.4 per user, 42.8 to 44.6 E2E and 1.00 to 1.06 s first token p50 (1.014, 1.061,
1.047, 1.002 s).

### 17.2 The rounds: what changed, the pool, the prefill pass, GPQA

"Prefill" gives the engine's prefill time and pass count over the whole life (start-up checks, runs and GPQA) as
`stats_final.json` of the life has them, and the ms a pass where the round's record states one. From r23 on a life's
passes are of two stacks (4,096 and 1,024 rows), so its mean is over both.

| round | life (UTC), commit | changed against the round before | pool frames | prefill | GPQA in the life |
|---|---|---|---|---|---|
| r9 | 11-27 16:03 to 16:54, 1452287f24f | The first life with the cross-boundary check before the client. Default ring, shared layers 1 to 45, blocks up to 4, rule short. Run a few_rows, run b ratio 1:4. The host was loaded by other jobs during the life | 391 | 1,436.8 s / 1,538 passes | not run |
| r10 | 11-27 17:53 to 18:44, 5108cf16a89 | The policy `guard` with the queue order `sjf`; the pass clock; the spin wait (run a on, run b off) | 391 | 1,469.0 s / 1,589 | not run |
| r11 | 11-27 | `HY4_DM_PACK=1` for the first time. No figures: a device time-out in a prefill pass during run a's warm-up; log `g50e_serve_r11.log` | 391 | not recorded | not run |
| r12 | 11-27 22:01 to 22:52, 6bb6430db5a | The first completed life with `HY4_DM_PACK=1` (one host write and one host read a pass), spin wait on. Run a prefill grid 4,096, run b grid 512: r12_b is the round's figure | 391 | 1,453.6 s / 1,569; in the runs 934.8 ms a pass (a, 3,653 tokens a pass) and 930.4 (b, 3,511) | not run |
| r13 | 11-28 00:00 to 01:37, fbb7bda1236 | `HY4_LINK2=2` (the second fabric link). Run b tries guard 256 / 7 s: the policy from here on | 391 | 1,456.9 s / 1,584 | 48 questions at 24,000 tokens: 44 as the runner scores, 40 strict (6 answers reach the limit inside the thinking) |
| r14 | 11-28 04:21 to 06:00, 5c1c6996d50 | `HY4_ATTN_LIVE=1 HY4_DM_TAIL_SPLIT=1`; the server's reasoning split, on for GPQA. r14_b is the round's figure (r14_a's table carries + 3.2 from one answer) | 391 | 1,465.6 s / 1,594 | 45 of 48 (six at 64,000 tokens: 5 of 6; 42 at 24,000: 40) |
| r15 | 11-28 10:57 to 12:32, e1d3a20bf8a | `HY4_LINK2=4 HY4_MLP_LINK2=2`, `HY4_SHARED_TRIMS=out,skip`. A first start with `HY4_P1_XA1=1` (ready 10:21) was ended by its own start-up checks (wrong text; no AgentX run; log `g50e_serve_r15_xa1_failed.log`); the cause was fixed in 52232809e45 | 391 | 1,424.6 s / 1,608 | 45 of 48 (5 of 6, 40 of 42): r14's answers |
| r16 | 11-28 15:01 to 16:33, e3583227d38 | `HY4_P1_XA1=1`; `HY4_MLP2_PRE=6 HY4_MLP2_PRE_TABLE=<the pick-count table> HY4_MLP2_ROOT_PRE=0` | 391 | 1,437.4 s / 1,623 | 42 of 48 (4 of 6, 38 of 42); the first life whose answers differ from r13 to r15 (the early slots move logits) |
| r17 | 11-28 19:40 to 21:13, 434396043f6 | `HY4_MLP2_XSTREAM=1 HY4_SITE_SPLIT=1 HY4_SITE_SPLIT_OS=np HY4_SITE_PAD_P1=3328 HY4_SITE_PAD_P2=23616` | 391 | 1,455.3 s / 1,642 | 42 of 48 (5 of 6, 37 of 42) |
| r18 | 11-29 02:39 to 04:36, c42e0ff5dd4 | `HY4_TOPK_HUB2=2 HY4_TAIL_HEADS=1 HY4_TAIL_GATHER=1 HY4_TAIL_P1=1 HY4_SITE_PAD_HEAD=3168 HY4_SITE_PAD_MLPH=3056 HY4_SITE_PAD_HEADR=3024 HY4_SITE_PAD_P1U=3152 HY4_SM_CONVERTERS=2 HY4_SM_K_RELAY=1` (the first `set.env`). Run c carries probes and is not a run of record | 391 | 2,091.3 s / 2,352 (three runs) | 42 of 48; the same text as r17 on 48 of 48 |
| r19 | 11-29 08:14 to 09:47, e77fd75aa52 | `HY4_DM_WALK=1` (the acceptance walk on the device, the next pass queued ahead). Over the life 146,090 device passes, 842 host-written, 0 mismatches | 391 | 1,481.7 s / 1,672; from the server's request records a request's prefill 0.844 s (r18: 0.842); fit over 1,641 passes 727 ms + 37.3 ms per 1,000 real tokens + 0.267 ms per 1,000 context tokens | 42 of 48; the same text as r18 on 48 of 48 |
| r20 | 11-29 11:57 to 13:30, 831b874a3b9 | `HY4_PROMPT_ENTRIES=1` (the MTP layer's entries for the prompt); `PREFILL_TTNN_CACHE` = the cache root that holds that level's weight files. Form of record | 374 | 1,509.9 s / 1,678 | 42 of 48; the same text as r19 on 48 of 48 |
| r21 | 11-29 15:43 to 17:42, f14f4285d78 | `set.env` unchanged. The row rule for short answers (`park_rows=5 park_short=256 park_max_s=2` through `/admin/model`, per run; run b without it). Form of record. Over the life 175,945 device passes, 0 walk mismatches | 374 | 2,233.0 s / 2,497 (three runs); 139 of 168 requests of a run need one pass, 0.82 s | 42 of 48; the same text as r20 on 48 of 48 |
| r22 | 11-29 18:09 to 19:02, 5622b91944e | r21's form on r21's tree with one host-side fix (the prompt lookup's hash chain, `prompt.py`); two more runs of the form | 374 | 1,528.6 s / 1,713 | not run (model code and tokens unchanged) |
| r23 | 11-30 21:57 to 23:29, dfcf4a9d20e | The short prefill stack beside the long one: `HY4_PREFILL_SHORT=1024 HY4_SHORT_SCRATCH=shared HY4_SHORT_WORK_MB=350`, `HY4_KBUILD` = a build whose host C++ is 9bb84ba03e2. Form of record; its GPQA texts are the reference from here on | 335 | 1,457.2 s / 1,773 | 42 of 48 (4 of 6, 38 of 42); 0 of 48 texts identical to r21's (a short pass is not bit-equal to a long one) |
| r24 | 12-01 04:14 to 05:16, e6dbb3ce975 | `HY4_PF_FUSE=ihc,coef`, `HY4_SHARED_TRIMS=out,skip,xg`. Form of record. r24_a's table is lifted by one request (without it 75.86 / 50.27) | 335 | 1,282.1 s / 1,725 = 743 ms a pass | the six long questions only: 4 of 6, texts identical to r23's on 6 of 6 |
| r25 | 12-01 11:43 to 12:43, 9a3b4c22864 | `HY4_SHARED_TRIMS=out,skip,xg,unit`. A step to r26. r25_b's table is lifted by one request | 335 | 1,184.6 s / 1,746 = 678 ms a pass | six: 4 of 6, texts equal to r23's |
| r26 | 12-01 17:19 to 18:19, f1e27bb2908 | `HY4_SEL_ONE=1 HY4_DRAFT_HEAD_BFP8=1` (with the router kernels and the prefill stack's capped unit program in the tree). Form of record | 348 | 1,148.0 s / 1,757; 653.4 ms a pass | six: 4 of 6, texts equal to r23's |
| r27 | 12-01 21:14 to 22:14, 74650b7e6e6 | Six site pads retuned: `HY4_SITE_PAD_P1=3376 HY4_SITE_PAD_MLP=32 HY4_SITE_PAD_MLPH=2960 HY4_SITE_PAD_HEAD=3072 HY4_SITE_PAD_HEADR=2928 HY4_SITE_PAD_P1U=3072`. Form of record. r27_a's table is lifted by one request | 348 | 1,145.2 s / 1,752; 653.7 ms a pass | six: 4 of 6, texts equal to r23's |
| r28 | 12-02 01:29 to 02:29, 494e822b13b | `HY4_P1_QA2=1 HY4_MLP_RELAY_PAUSE=1`. Form of record | 348 | 1,161.7 s / 1,775; 654.5 ms a pass | six: 4 of 6, texts equal to r23's |
| r29 | 12-02 18:10 to 19:09, 8828ce5dea7 | `set.env` = r28's. The launch adds `--engine-arg max_positions=1048576 --engine-arg key_slots=auto` (one conversation of 1,048,576 positions); the client's context limit 1,048,576. Form of record | 314 | 1,147.9 s / 1,753; ms a pass not recorded | six: 4 of 6, texts equal to r23's |
| r30 | 12-03 01:15 to 02:21, this tree's `agentx/serve_r30.sh` | r29's switches; the sliced MoE's dispatch buffer at the picks a token (8, the default now); the pass's checks on the feed and walk paths with `check_every` 4096; the walk's limit by the rows' tables; the scheduler's settings at the start; the serving loop is the plugin's (admission past a request that does not fit, a default limit for a request without one, the queue's aging). Form of record. A first start (00:01 UTC) met the device time-out in a prefill pass 4.5 minutes into run a | 314 | 1,148 s / 1,750; 656.2 ms a pass | six: 4 of 6, texts equal to r23's |

From r19 on every life ended with 0 mismatches of the device's acceptance walk against the host's. None of the lives r12 to
r29 ended in a device time-out; r11 did.

### 17.3 The same forms through `vllm serve` (the plugin's loop)

| life, form | run | client's table | full durations | first token p50 | decode, ms a pass | requests |
|---|---|---|---|---|---|---|
| g50v3_L78_a, r24's form (12-01 23:13 to 12-02 00:21) | g50v3_L78_a_a | 75.12 / 49.95 | 74.91 / 49.80 | 0.90 s | 26.325 | 170 |
| | g50v3_L78_a_b | 75.01 / 50.31 | 74.88 / 50.25 | 0.89 s | 26.388 | 168 |
| g50v3_L78_b, r28's form (12-02, ready 03:43) | g50v3_L78_b_a | 79.58 / 55.41 | 79.36 / 55.27 | 0.80 s | 25.332 | 175 |

Run b of g50v3_L78_b did not complete: a device time-out in a long-stack prefill pass's trace replay at 04:18 UTC.
