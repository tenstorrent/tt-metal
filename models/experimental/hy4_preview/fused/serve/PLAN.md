# `fused/serve`: the serving loop, host side

State of this file: sections 1 to 6 written 2026-11-20 00:55 UTC before any code of this piece ran (section 4's row
rule and section 5's tokeniser call corrected 01:25 UTC after the first measurements), from
`AGENTX_SHAPE.md`, `agentx_model/`, `fused/kv_store/README.md` + `manager.py`, `handback/prefill_stack.md`,
`DESIGN.md` 14 / 18 / 19 / 24 / 25 and the AgentX client's source. What this piece measures is in `RESULTS.md`.
CPU only: nothing here opens the device; the engine behind the interface is emulated (it sleeps for the measured
cost of each operation).

## 1. What the loop is

    HTTP (asyncio, aiohttp)                 one process, localhost
      POST /v1/chat/completions  ->  host work in a worker pool: JSON, chat template, tokenise (incremental),
                                     find the conversation that holds the longest prefix
                                 ->  Request(ids, max_new, ignore_eos, out queue)  ->  scheduler.submit()
      <- SSE stream: one chunk per token as the decode passes return them, then usage

    scheduler (ONE device-owner thread; everything that touches the engine or the KvStore runs here)
      loop:  admit      waiting requests in arrival order: store.begin(key, prompt + max_new, shared prefix);
                        None = the pool is full of conversations in flight: the request waits for one to end
             choose     policy(state) -> PREFILL | DECODE | IDLE            (policy.py; section 4)
             PREFILL    one chunk pass of ONE conversation in the workbench (with the copy-in before a
                        conversation's first pass and the copy-out after its last)
             DECODE     bind / unbind rows that changed, one table rewrite if the store's table version moved,
                        one pass for every bound row: one token per row, pushed to the request's stream
      every operation of the engine is atomic and synchronous: the thread calls it and nothing else runs on the
      device meanwhile (all 32 chips work on the same layer).

A request's life: host work -> wait for KV room -> [copy-in, k chunk passes, copy-out] (k = 0 when the prompt
is cached whole) -> wait for a decode row -> `max_new` decode passes (the first runs the LAST PROMPT TOKEN at
position N - 1, the stack's contract: `prefill_stack.md` 3, and gives the first output token) -> `store.end`.

## 2. The engine interface (`engine.py`, `Engine`)

Exactly what the one device offers; the loop calls nothing else. `K` = a conversation key of the KvStore.

| operation | what it is on the device | real engine, later |
|---|---|---|
| `copy_in(pairs)` | pool frames -> workbench frames (the prefix `[0, restart)` of the conversation about to be prefilled) | `kv_store/engine.py`: `copy_in.set_pairs(...); copy_in()` |
| `prefill_pass(start, end, ids)` | ONE chunk pass in the workbench: tokens `[start, end)` of `ids`, `start % 4096 == 0`, `end - start <= 4096` | `StackPrefill.__call__(slot = workbench, start, end, ids)` (traced replay) |
| `copy_out(pairs)` | workbench frames -> pool frames (whole frames from `restart // 8192`) | `copy_out.set_pairs(...); copy_out()` |
| `copy_pool(pairs)` | frames inside the pool (a fork: a conversation that continues another one still in flight) | a third `KvCopy` (pool, pool) |
| `write_tables(tables)` | the two L1 frame tables (`store.tables()`), after bind / unbind / reserve changed them | `Engine.sync_tables()` |
| `decode_pass(steps)` | ONE pass over the bound rows; `steps` = `[(row, token, position)]` for the active rows; returns one token id per step | `fused/model` (the multi-layer step) + embedding in, head / LM head / sampling out |

Bookkeeping stays on the host and is the real `KvStore` / `PrefixIndex`: `begin`, `copy_in` / `copy_out` (the
frame pairs), `bind`, `unbind`, `tables`, `end(cached = prompt, trim = True)`. The engine never sees a key.

Decisions that keep the interface this small:
- The prefill is offered per PASS, not per request (as `kv_store/engine.py: Engine.begin` does it today), so the
  loop can put decode passes of other conversations between the chunk passes of a long prefill (README "Decode
  on the store" 4) and can take the workbench away from a long prefill at a chunk boundary
  (`copy_out` of what was written, later `copy_in` again): both are only sequences of the operations above.
- A decode pass takes the token and the position per row from the host and returns token ids: sampling is the
  engine's (greedy today). The host needs ids only (stop conditions, detokenising).
- Rows are bound by the host before a pass (`bind` + `write_tables`); a pass serves whatever rows are in `steps`.
  An idle row costs nothing in the emulation; the pass time is one parameter, independent of the active rows.

## 3. The emulated engine (`EmulatedEngine`)

Holds no device; every operation sleeps for its measured cost, every cost a field of `config.ServeConfig`
(one JSON file; defaults below). (M) measured on this Galaxy by the piece named, (E) estimate.

| parameter | default | source |
|---|---|---|
| `prefill_pass_s`, `prefill_per_token_s`, `prefill_per_context_token_s` | 0.4295 s + 29.8 us per real token + 0.2105 us per token of context before the chunk | (M) `agentx_model/prefill_fit_traced.json` (trace-mode runs `ax_tr_*`) |
| `decode_pass_s` | 0.043 | (M) 274 + 276 us per layer for 8 rows x 78 (DESIGN.md 24); 0.0263 is the model's estimate |
| `rows` | 8 | 16 later |
| `copy_in_s`, `copy_out_s` + `copy_per_frame_s` | 2.3 ms, 2.9 ms, +0.08 ms per frame beyond 10 | (M) `kv_store/README.md` (log `mk10_engine_replay_L78`): host-bound, 10 frames = 0.8 ms of device time |
| `table_write_s` | 3.6 ms | (M) same log: two L1 tensors, 32 chips, per binding change |
| `kv_tokens` | 6e6 | the pool (`KvStore.for_budget`) |
| `time_scale` | 1.0 | every sleep is multiplied by it (tests run at 0) |

The emulated decode returns ids of a fixed text in rotation: the CONTENT of an emulated run is meaningless.
Sleeps are absolute-deadline sleeps (the pass ends at `t0 + cost`, so Python overhead inside a pass does not
add to it; overhead BETWEEN passes is real and is counted as `host` time of the device thread).

## 4. Policies (`policy.py`): which pass next

State the policy sees: requests waiting for prefill (with the wait of the oldest and their remaining passes),
rows bound, rows free, requests prefilled and waiting for a row, decode passes since the last prefill pass.

- `prefill_first`: a prefill pass whenever a request waits for one (the simulator's baseline).
- `decode_first(max_wait_s)`: decode passes while a row is active; a prefill pass when no row is active or
  when the oldest waiting request has waited `max_wait_s`.
- `ratio(k)`: at most one prefill pass per `k` decode passes while rows are active.
- `fill_rows(k)`: prefill-first while a decode row is free and nothing prefilled waits for it; `ratio(k)`
  when the rows are full (a prefill then only produces a request that waits for a row).
Second dimension, the order of the prefill queue: `fifo` (the simulator), or `srpt` (fewest remaining passes
first; a long first-turn prefill, up to 185 passes = 100 s, is put aside at a chunk boundary: one copy-out and
later one copy-in more).
Third, decode rows when more requests are prefilled than there are rows: the simulator round-robins every pass
for free; on the store a change of binding is a table rewrite (3.6 ms). `row_quantum` = q passes: when every
row is taken and requests wait, rows are handed over (longest holder first, as many as requests wait), all
hand-overs of a round in ONE table write, and a round starts no sooner than q passes after the last table
write (0: a row is kept to the end of its request).

Added after the first runs with the client (RESULTS.md 4): `first_burst = b` (a request gets its first b tokens
as soon as it is prefilled, then rows stay with the oldest requests until they end) and `short_first = n` (requests
with at most n tokens left go first): the client counts only requests that complete, so who holds the rows
decides its throughput figure as much as its TTFT.

The same policy objects drive the trace simulator (`sim_policy.py`, a subclass of `agentx_model/sim.Sim` that
replaces its `_kick`), so a policy is compared in the simulator and under the real client with one code.

## 5. Host work per request (`prompt.py`)

Measured first (`bench_host.py`), then designed: JSON, template, tokenising, prefix search, detokenising, at
37K / 94K / 225K / 756K tokens. If the full tokenisation is not negligible against a 0.5 s pass: per
conversation keep the rendered text and its ids; a new prompt is rendered, compared with the stored text,
and only the part after the last turn-start token before the first difference is tokenised (special tokens
are not normalised and split the text before the BPE, so the ids before one do not depend on what follows it).
Verified against the full tokenisation on consecutive turns captured from the client (`tests/test_prompt.py`).
A whole tokenisation goes through `encode_batch_fast`, which releases the GIL (`encode` does not: it would stop
the device thread for 1.5 s at 700K tokens).

## 6. HTTP surface (`server.py`)

`POST /v1/chat/completions` (streaming with `stream_options.include_usage`, and non-streaming), `GET /v1/models`,
`GET /health`, `GET /metrics` (the scheduler's counters, JSON under `/stats`). Output length: section 2 of
`RESULTS.md` (the client sends the trace's recorded output length as `max_completion_tokens` with
`ignore_eos: true`; the server must produce exactly that many tokens).
