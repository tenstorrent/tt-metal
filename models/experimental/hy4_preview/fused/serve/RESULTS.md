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

