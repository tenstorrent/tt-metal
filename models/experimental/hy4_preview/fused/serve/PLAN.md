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

## 7. Decode-only serving (added 2026-11-23 15:30 UTC; sections 1 to 6 and their scheduler are left as they are)

State of sections 7 to 11: written after the code ran; every statement is marked (M) measured here on 2026-11-23 or
(I) inferred. CPU only: nothing of this opened the device.

For now there is no prefill stack in the loop. The device model is one object (`fused/model/decode_model.py`, being
built by another owner, not in this tree yet):

    rows: int             rows per pass (8)
    max_positions: int    tokens one row can hold (at least 16,384)
    reset_row(row)        the row's conversation starts empty; its next position is 0
    step(tokens, positions) -> list     len == rows, None = idle row; an active row runs its token at its position
                          (0 after reset_row, then +1 each call) and gets the greedy next-token id back

`decode_loop.py` (`DecodeLoop`, `DecodeRequest`, the `DecodeModel` protocol) is the loop on that object:

- ONE device-owner thread. It calls the model's factory, `reset_row` and `step`; nothing else touches the model
  (M: `tests/test_decode_loop.py::test_one_thread_owns_the_model`). HTTP, template and tokenising are on other threads.
- Per pass: cancelled requests give their rows back; waiting requests are admitted in arrival order onto free rows;
  every bound row contributes ONE token, the next token of its prompt or its last output; rows in their prompt and
  rows that generate share the pass. The output of a prompt token before the last one is ignored; the output of the
  last prompt token is the first generated token. A request therefore costs `prompt + generated - 1` passes of its row
  (M: `test_one_request`: 11 + 7 - 1 = 17).
- End of a request: an EOS id or one of the request's stop ids ("stop"; the id is counted, not handed out), or
  `max_new` tokens ("length"). `ignore_eos` as AgentX sends it runs to the length.
- Refusal: `prompt + max_new > max_positions` raises `PromptTooLong` at `submit` (nothing is emitted); exactly at the
  limit is served and no position reaches `max_positions`.
- A request that arrives during a pass waits for the next one (`submit` only appends under a lock).
- A failing `step` ends every request in flight and waiting with "error: ..." and the thread; no further pass is tried,
  later submits are refused. (The rule of RULES.md for a device failure: stop, do not retry.)
- Prefix reuse (optional in the brief; it is 12 lines): a released row keeps the tokens it holds. A new request whose
  prompt has those tokens as a PROPER prefix continues that row at that position without a reset; otherwise the row
  released longest ago is reset. What it does not cover: the interface cannot rewind a row, so a chat's next turn in
  the default reasoning mode never reuses (the template re-renders the earlier assistant turn without its reasoning:
  the row's tokens after the old prompt are not a prefix of the new one). It works for a continued raw completion and
  can work for `no_think` chats. See 11.3 for what would make it general.
- Sampling is the model's: greedy.

## 8. Stand-ins for the model, and what they prove

| file | what it is | used for |
|---|---|---|
| `scripted_model.py` `ScriptedModel` | a row's next token is a pure function (a hash) of the tokens the row holds; checks the interface's contract on every call (lengths, idle rows, a reset before position 0, positions growing by one, below `max_positions`) | the loop's unit tests: what a request must receive is computed without the loop |
| `scripted_model.py` `ScriptedChatModel` | the same with replies written as text through the checkpoint's tokenizer; `gpqa_reply` answers a four-option question with a letter that is a hash of the question, after a "reasoning" and the think-end token | the server's tests and the GPQA runner's (a run has a known score) |
| `host_model.py` `HostDecodeModel` | the pure-torch fp32 reference (`reference/`: `Hy4AttentionDecode.step` per layer with the indexer's selection, iHC, FFN / MoE, the head) on the first N layers of the REAL checkpoint, with the real embedding, head and LM head; `HY4_ROPE_PAIRING=interleaved` | the served ids against the reference's own generation |

Proofs (M, all on this host, logs `/mnt/data/zni/hy4/logs/serve_host_L2.log`, `serve_host_L3.log`):

- `tests/test_decode_loop.py`, 14 cases, 0.6 s: one request; three requests sharing passes; staggered starts (a row in
  its prompt while another generates); 20 requests on 4 rows in arrival order; EOS / stop ids / `ignore_eos`;
  cancellation in flight and while waiting; a request arriving during a pass (it is in the NEXT pass at position 0);
  refusals; prefix reuse; a failing model; a failing factory; the owner thread; stop; a soak of 300 requests with
  random arrivals, cancels and continuations (972 passes, 7.5 rows per pass; the 14 cases 60 times over on a loaded
  host without a failure).
- `tests/test_host_model.py` (`HY4_HOST_MODEL=1`; 3 cases; 2 layers 355 s, and `HY4_HOST_LAYERS=3` 654 s, whose third
  layer is a "shared" one that attends over the picks of the full layer below): three rows with
  different texts started at different passes give, at every position, the argmax of the reference's whole-sequence
  prefill form (`Hy4DecoderStack`: dense causal attention, no cache, no indexer) on that row's tokens; four requests
  served at once over HTTP (chat default reasoning, chat `no_think`, chat system + two turns streamed, a raw
  completion; 10 new tokens each) return exactly the ids of `reference_generate` (the whole sequence run again for
  every new token) for the same rendered prompt, and the text is those ids' text; a 48-token generation is the greedy
  path of one whole-sequence pass (smallest top-1 margin on the path 0.013 logits, median 0.50, with 2 layers;
  0.0026 and 0.97 with 3).
  The comparison shares the weights with the rows and nothing else: it is a different algorithm (no cache).
- What the host model is NOT: the model. 2 or 3 of 78 layers produce text without meaning ("部分是 bawploads..."). The
  whole reference runs at about 10 s per token on this host (REFERENCE_HEALTH.md: 3,865 s for 83 + 350 tokens), which
  a prompt fed one token per pass on 8 rows cannot afford; no answer of the real model was produced by this piece.
  The host model costs 1.4 s per pass at 2.65 rows (2 layers, 16 threads).

## 9. The server (`decode_server.py`, `serve_decode.sh`)

    serve_decode.sh scripted|host|device|module:callable [port] [--model-arg key=value ...] [--out dir] [--dump-bodies dir]

The model is taken from a factory (`--model module:callable`, called with the `--model-arg` values on the device-owner
thread). `device` is an alias of the device model's factory; `serve_decode.sh` takes no board lock and refuses `device`
without `HY4_DEVICE_OK=1`. (Corrected 2026-11-23 16:12 UTC: the device model's constructor takes an OPEN mesh, so the
alias now names `DecodeModel.open`, which does not exist yet, section 16; the board start is `serve_board.sh`,
section 14.)

- `POST /v1/chat/completions`, `POST /v1/completions` (prompt as text or token ids), streamed (SSE, `[DONE]`, a usage
  chunk with `stream_options.include_usage`) and not; `GET /v1/models` (`max_model_len` = `max_positions`),
  `/health` (503 while the model loads and after a model failure), `/stats`.
- `max_completion_tokens` (chat; it wins) / `max_tokens`; without either a request may use what is left of the row
  (vLLM's default). `stop` (string or list; the text before the match is the last given out, a possible beginning of a
  stop string is held back, the row is released at the match), `stop_token_ids`, `ignore_eos`, `return_token_ids`
  (vLLM's field: `prompt_token_ids` and per choice `token_ids`).
- `usage`: `prompt_tokens`, `completion_tokens` (an EOS that ended the text is counted: it cost a pass),
  `prompt_tokens_details.cached_tokens` (prefix reuse), chat: `completion_tokens_details.reasoning_tokens`.
- Refused with a 400 and an OpenAI error body, before anything reaches the loop: `logprobs` / `top_logprobs`, `n` > 1,
  `echo`, `suffix`, a bad `stop` / `max_tokens`, a prompt + `max_tokens` beyond `max_positions`
  (`code: context_length_exceeded`), a conversation the template refuses (e.g. `reasoning_effort: low`).
- Greedy only: `temperature`, `top_p`, `top_k`, `min_p`, `seed` and the penalties are accepted and ignored; every
  response carries `X-Hy4-Sampling: greedy` or `greedy; ignored=temperature,...`, and the first such request is logged.
- A client that goes away (streamed or not; `handler_cancellation`) cancels its request: the row is free before the
  next pass. A model failure: 500 for requests in flight, 503 afterwards.
- Tool calls are NOT parsed (the tools are rendered into the prompt by the template; a call arrives as text).

Chat template, special tokens, reasoning (where each was read; all (M) = read in the file named):

- Template: `/mnt/data/zni/models/Hy4-preview/chat_template.jinja`, compiled as transformers compiles it
  (`prompt.py compile_template`; `tests/test_prompt.py::test_template_is_what_transformers_renders` holds the rendering
  against transformers'). A turn is `<｜hy_start:opensource｜>ROLE<｜hy_middle:opensource｜>content<｜hy_end:opensource｜>`.
  Without a leading system message the template writes one that holds only `<｜reasoning_mode:opensource｜>
  reasoning_effort:high`; with one, that marker follows the system text. The generation prompt is
  `<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>`, and with `reasoning_effort: no_think`
  `...<think:opensource></think:opensource>`. Only `high` and `no_think` exist (anything else raises in the template).
  Earlier assistant turns are rendered with an empty think block unless tools are in use.
- Ids (`tokenizer.json`): `<｜hy_start:opensource｜>` 120000 = `bos_token`; `<｜hy_middle:opensource｜>` 120001;
  `<｜hy_pad:opensource｜>` 120002 = `pad_token`; `<｜hy_end:opensource｜>` 120025 = `eos_token` = `eos_token_id` of
  `generation_config.json`: the ONE stop token; `<think:opensource>` 120029, `</think:opensource>` 120030 (added
  tokens that are not "special": a detokeniser that skips special tokens prints them); `<｜reasoning_mode:opensource｜>`
  120039. The tokenizer's post-processor adds no BOS / EOS by itself (a raw completion's prompt is its text's ids).
- vLLM 0.31.0 (`/mnt/data/zni/mm/tt-metal/python_env/lib/python3.10/site-packages/vllm`): the model card's serve
  command is `--reasoning-parser hy_v4 --tool-call-parser hy_v4`; the chat goes through the tokenizer's own template.
  `vllm/reasoning/hy_v4_reasoning_parser.py`: thinking unless `chat_template_kwargs.reasoning_effort` (then the
  top-level `reasoning_effort`, default "high") is `no_think` (lines 266 to 273); the think-start token is in the
  prompt, so the output is reasoning up to the think-end token and content after it (lines 162 to 178, 228 to 239); a
  delta that is a lone think token is dropped (201 to 206); in `no_think` everything is content; reasoning tokens =
  ids before the think-end id (145 to 160). The field is `reasoning` (`entrypoints/generate/base/protocol.py:332`).
  The server does the same split on ids and gives the text also as `reasoning_content`; content is `null` when the
  text ended inside the think block. vLLM's `hy_v4` TOOL parser was not read and is not reproduced.
- `generation_config.json`: `do_sample` true, temperature 0.9, top_p 1; the card recommends the same. Greedy is this
  server's choice because the device model returns argmax ids, not the checkpoint's recommendation.

Proof (M): `tests/test_decode_server.py`, 25 cases over real HTTP on `ScriptedChatModel` (3.4 s): every item above,
24 different questions at once on 4 rows each getting its own answer, the ids the row was fed equal to the rendered
template's ids for a system + two-turn conversation.

## 10. GPQA (`gpqa/run_gpqa.py`, `run_gpqa.sh`, `crosscheck_inspect.sh`)

### 10.1 How the team runs it (read in `/mnt/data/zni/mm/tt-inference-server` at b0c4cfa0d and in `mm/metal-trim`)

Two protocols are in use (M):

- **`gpqa_diamond_openrouter`**, the one MiMo-V2.6-Flash (the other model of this board) is scored with:
  `reference_config/evals/eval_config.py` 3257 to 3284 (`eval_class="openbench"`, `use_chat_api`, `max_concurrent=16`,
  `model_kwargs={"epochs": "10"}`, thinking left on), run by `llm_module/openbench_eval.py` on
  `llm_module/openbench_tasks/gpqa_shuffled.py`; the same task file is tt-metal's
  `models/experimental/mimo_v2_6_flash/tests/evals/run_eval.sh gpqa_diamond`. It is inspect-ai 0.3.125 + openbench
  0.5.3 (`/mnt/data/zni/mm/evalenv`):
  - data `nmayorga7/gpqa_diamond`, split train, 198 questions, ids in dataset order;
  - the four options (`Correct Answer`, `Incorrect Answer 1..3`) shuffled per question by
    `random.Random(int.from_bytes(sha256(Question)[:8], "big"))`; the target is the letter of the correct one;
  - system message "You are a helpful assistant." (`openbench/utils/text.py` `SIMPLE_EVALS_SYSTEM_MESSAGE`), user
    message `MULTIPLE_CHOICE_PROMPT_TEMPLATE`: "Answer the following multiple choice question. The last line of your
    response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD." +
    question + "A) .. B) .. C) .. D) ..";
  - the request body is `{model, messages, temperature: 0.5}`: no `max_tokens`, no reasoning switch (M: bodies
    captured from inspect, below);
  - scoring: `openbench/scorers/mcq.py extract_mcq_answer` on the message CONTENT (inspect puts `reasoning` /
    `reasoning_content` into a separate block: `inspect_ai/model/_openai.py` 459 to 470); no letter found = incorrect;
  - 10 epochs, accuracy = mean over questions of the mean over epochs, stderr over the questions.
- **`r1_gpqa_diamond`** (lm-eval, `max_gen_toks` 32768, `exact_match`), the task of the text reasoning models
  (Granite, Kimi, Qwen3, Mistral-Small-4 ...). Its task file is not on this host (only one prompt of it,
  `models/demos/deepseek_v3/demo/gpqa_diamond_sample.json`: "What is the correct answer to this question: ...
  Choices: (A) .. Please reason step by step, and your final answer must be only (A,B,C or D) within \boxed"), so it
  is NOT implemented here: its answer filter would have been a guess. There is no Hy4 entry in `eval_config.py` or the
  model specs yet; which of the two the owner wants for Hy4 is open. This piece implements the MiMo one.

### 10.2 The runner

`gpqa/run_gpqa.sh --base-url http://HOST:PORT/v1 --out DIR [--data FILE] [--concurrency 8] [--epochs 1] [--limit N]
[--max-tokens N] [--reasoning-effort no_think]`, `run_gpqa.sh --diff DIR_A DIR_B`.

- The prompt template, the system message and the answer extraction are openbench's own objects, imported (the
  script runs with the eval environment's interpreter); the sample builder is 8 lines and is checked, for every
  question of every run, against the team's `record_to_mcq_sample` when that file is on the host
  (`config.json: samples_checked_against`).
- 8 requests at a time (the device's rows), not streamed, 2 h per request by default, retries for connection errors,
  5xx, 408, 429. One line per question and epoch in `records.jsonl` as each finishes (prompt, target, extracted
  answer, correct, content, reasoning, finish_reason, usage, latency, error, the server's sampling header);
  `config.json` (a resume with another protocol is refused), `summary.json` (accuracy, stderr, errors, questions
  without an answer, finish reasons, answer and target histograms, token distributions, and the decode-only cost of
  the measured lengths: row-passes, seconds at `--rows` / `--pass-ms` if the rows stay full).
- Resume = the same command: it asks only what has no record or an error record. `--diff` compares two runs question
  by question.
- Epochs default to 1: this server is greedy and ignores the 0.5, so the team's 10 epochs would be 10 identical runs
  (M on the scripted model: `test_epochs_and_csv`). Until the device samples, a number from here is "greedy, 1 epoch"
  next to the team's "temperature 0.5, 10 epochs": the same questions, prompts, key and scorer, another decoding
  rule (I: how much that moves the score for Hy4 is not known).
- The data comes from `--data` (jsonl / json / csv / parquet with the dataset's columns) or the Hugging Face cache
  under `HF_HOME`, OFFLINE.

Proofs (M):
- `tests/test_gpqa_runner.py`, 6 cases, 34 s, against the decode server on `ScriptedChatModel` with 24 made-up
  questions in the dataset's format: prompt and target equal to a second writing of the task in the test; the
  extracted answer is the letter the scripted model's hash gives; accuracy = the count; 8 requests in one pass; the
  request bodies are `{model, messages, temperature}`; resume asks exactly the missing 14 + 1 failed; another
  protocol into the same directory is refused; answers cut inside the think block score 0 with 24 "no answer";
  `--diff`; 2 epochs; csv; and with an empty cache and no `--data` the runner stops with the "missing" text and makes
  no `connect()` at all (strace).
- `gpqa/crosscheck_inspect.sh <questions> <dir>`: the team's task itself (inspect + `gpqa_shuffled.record_to_mcq_sample`
  + `MCQEval`, data from a local file) and the runner on the same 24 made-up questions against the same scripted
  server: the 24 request bodies are identical as sets (fields `messages`, `model`, `temperature`), 24 of 24 samples
  agree on prompt, target, extracted answer and score, accuracy 0.208333 +/- 0.084681 from both.
- Against the HOST model the runner was not run: a 2-layer cut cannot answer, the plumbing is the same as with the
  scripted model, and the questions were not used (10.4).

### 10.3 What a full run costs on the decode-only device (45 ms per pass, 8 rows)

A request costs `prompt + completion - 1` passes of its row; a run costs `sum(prompt + completion - 1) / 8` passes
while the rows stay full (8 concurrent requests keep them full until the tail).

- (M) The prompt's frame (system message, the reasoning marker, the task's preamble, the option letters, the
  generation prompt) is 83 tokens; the one GPQA-Diamond question that is in the tt-metal tree (`gpqa_diamond_sample.json`,
  30 tokens of question) makes a 117-token prompt in the task's format. The other 197 prompts were NOT measured (10.4).
- (M, the only output length of the real model on a GPQA-format question: REFERENCE_HEALTH.md, the fp32/BF16
  reference with the right RoPE pairing on an easy made-up question) 350 tokens were not enough to leave the think
  block. Hy4's output length on real GPQA questions has not been measured by anybody: it needs the 78-layer model at
  a usable speed, i.e. the device.
- (M, arithmetic) Hard upper bound with `max_positions` = 16,384: 198 x 16,384 / 8 x 45 ms = 18,248 s = 5.07 h per
  epoch. By output length, at a 117-token prompt (I for everything but the bound):

  | mean completion tokens | one request | 198 questions, rows full |
  |---|---|---|
  | 350 | 21 s | 8.7 min |
  | 1,000 | 50 s | 20.7 min |
  | 2,000 | 95 s | 39.3 min |
  | 4,000 | 185 s | 76.4 min |
  | 8,000 | 365 s | 2.5 h |
  | 16,267 (every answer cut at the row's end) | 737 s | 5.07 h |

  The prompt is a small term (117 of thousands). A request that reaches the end of its row is cut with
  `finish_reason: length`, usually inside the think block, and scores as wrong: with a model that "spends longer than
  necessary reasoning" (its card) 16,384 positions per row may itself cost accuracy; the summary counts those.
  The first real run's `summary.json` replaces this table with the measured cost (`decode_only_estimate`).

### 10.4 The dataset: what happened on 2026-11-23 15:19 UTC, and where things stand

- (M) Before 15:19 UTC the dataset was not on this host: no `*gpqa*` / `*diamond*` directory in the Hugging Face
  caches under `/mnt/data/zni` (`mm/agentx/hf`, `datasets/hf`) or `~/.cache/huggingface`; only the one prompt named
  in 10.3.
- (M) The first version of `run_gpqa.py` set `HF_HUB_OFFLINE` AFTER openbench had imported `huggingface_hub`, which
  reads it at import; its first start (through `run_gpqa.sh`, `HF_HOME=/mnt/data/zni/datasets/hf`, meant to show the
  "missing" message) therefore DOWNLOADED `nmayorga7/gpqa_diamond` from the Hub. This was not intended and not asked
  for. What went out: unauthenticated GETs for that public dataset repository (the library printed "You are sending
  unauthenticated requests"; no `HF_TOKEN` in the environment, no token file under that `HF_HOME`), with the
  libraries' user agent (library and Python versions and an `agent/<harness>` label that `huggingface_hub` derives
  from environment variable names); no credential, nothing naming the user or the project. What it wrote, outside
  this piece's directory: `/mnt/data/zni/datasets/hf/hub/datasets--nmayorga7--gpqa_diamond` (1.4 MB,
  `gpqa_diamond.csv`), `/mnt/data/zni/datasets/hf/datasets/nmayorga7___gpqa_diamond` (1.4 MB), their lock files, and
  `/mnt/data/zni/datasets/hf/.agent_harnesses.json` (the library's own cache file, rewritten).
- So (M): `nmayorga7/gpqa_diamond`, the copy the team's task reads, is a public re-upload that needs no login. The
  gated one is the original, `Idavidrein/gpqa`.
- Fixed: the three offline variables are set in the first lines of the script and exported by `run_gpqa.sh`; the load
  asserts `huggingface_hub.constants.HF_HUB_OFFLINE`; `test_missing_data_stops_without_a_connection` runs the script
  under strace with an empty cache: zero `connect()` calls.
- The downloaded copy was left where it landed and was NOT used: no question of it was read, tokenised or sent
  anywhere by this piece. Whether to keep and use it is the owner's decision. To use it: `gpqa/run_gpqa.sh
  --base-url ... --out ...` (its default `HF_HOME` is that cache). To remove it:
  `rm -r /mnt/data/zni/datasets/hf/hub/datasets--nmayorga7--gpqa_diamond /mnt/data/zni/datasets/hf/hub/.locks/datasets--nmayorga7--gpqa_diamond /mnt/data/zni/datasets/hf/datasets/nmayorga7___gpqa_diamond /mnt/data/zni/datasets/hf/datasets/_mnt_data_zni_datasets_hf_datasets_nmayorga7___gpqa_diamond_*.lock`.
- A second thing of the same kind, seen and stopped: inspect-ai / openbench (the team's harness, not this piece's
  runner) try to fetch files from `raw.githubusercontent.com` when `inspect eval` starts (openbench's task registry).
  In the cross-check they ran with `HTTP(S)_PROXY` pointed at a closed local port: 78 attempts, all refused locally,
  one DNS lookup of that host name through the local resolver, no TCP connection left the host (strace).
  `crosscheck_inspect.sh` keeps that guard. `run_gpqa.py` itself connects to the endpoint only (strace: 4 connections,
  all to the endpoint, in a 4-question run).

## 11. Hy4 as a vLLM plugin model class ("like MiMo"): what it needs from `DecodeModel`, and what is missing

Read (M; by a read-only search whose key citations were checked again by hand: `loader.py` 38 to 45,
`docs/MODEL_INTERFACE.md` 46 to 53, `docs/SCHEDULING.md` 27 to 29 and 90 to 97, `platform.py` 669 to 711 and 1356,
MiMo's `generator_vllm.py` 483 to 512; the rest, "no class on this host feeds a prompt through decode steps"
included, is that search's report and was not read a second time): `/mnt/data/zni/mm/plugin-dev` (`src/vllm_tt_plugin`, `docs/MODEL_*.md`),
MiMo's class `/mnt/data/zni/mm/tt-metal/models/experimental/mimo_v2_6_flash/tt/generator_vllm.py`
(`MiMoV2ForCausalLM`), the kit's `serve_text_eval.sh`. No class was written: it is not a thin wrapper (11.2).

### 11.1 What the plugin asks of a model class

- Found by architecture name: `TT` + `hf_config.architectures[0]`, i.e. `TTHYV4ForCausalLM`; a class outside the
  plugin's built-in table is named with `TT_MODEL_CLASS_OVERRIDES="TTHYV4ForCausalLM=module.path:Class"`.
- The PLUGIN opens the mesh (`worker.py` `_init_tt_device`: `MESH_DEVICE`, `trace_region_size`, `l1_small_size`,
  `worker_l1_size`, `dispatch_core_axis` from `--additional-config`, the class's `model_capabilities["fabric_config"]`)
  and hands it to `Class.initialize_vllm_model(hf_config, mesh_device, max_batch_size, max_seq_len=...,
  tt_data_parallel=..., optimizations=...)`; `max_batch_size` = `--max-num-seqs`, `max_seq_len` = `--max-model-len`.
- Minimum (`docs/MODEL_INTERFACE.md`): `initialize_vllm_model`, `prefill_forward`, `decode_forward`,
  `allocate_kv_cache` (or `_per_layer`; its result is opaque to the plugin), `warmup_model_prefill`,
  `warmup_model_decode`, and a `model_capabilities` dict on class and instance.
- `prefill_forward(tokens [B, T], start_pos [B], prompt_lens [B] (exclusive chunk ends), page_table, kv_cache,
  enable_trace, empty_slots (the slot of each row), ...)` returns host logits `[B, 1, V]` (or ids when the prefill is
  device-sampled). A new request ALWAYS arrives as a prefill row; there is no reset call in lane mode.
- `decode_forward(tokens [B, 1], start_pos [B] (-1 = idle row), page_table, kv_cache, sampling_params (only for
  device sampling), ..., enable_trace, read_from_device)` returns logits `[B, 1, V]` for host sampling or ids `[B]`.
- A TT step is all-prefill or all-decode, never mixed (`docs/SCHEDULING.md`).
- Sampling is decided per batch (`model_runner.py check_perform_device_sampling`): on device only with
  `supports_sample_on_device` and a `sample_on_device_mode`, and only for requests the declared limits cover; anything
  else (logprobs, structured output without a device grammar, penalties, min_p, logit_bias ...) needs LOGITS on the
  host. The plugin does not check that device-returned ids honoured a temperature.
- MiMo's serve line: `vllm serve ... --max-num-seqs 8 --max-model-len 1048576 --block-size 64 --enable-chunked-prefill
  --enable-prefix-caching --reasoning-parser mimo --tool-call-parser mimo --additional-config '{"tt": {"trace_mode":
  "decode_only", "sample_on_device_mode": "decode_only", ...}}'`, `VLLM_PLUGINS=tt,tt_model_registry`. Tokenizer and
  chat template come from the checkpoint; the parsers are vLLM's own. For Hy4 that is `--reasoning-parser hy_v4
  --tool-call-parser hy_v4`, both in vLLM 0.31.0 on this host, so reasoning split and tool calls come for free there.

### 11.2 A class over today's `DecodeModel`: possible, with these costs (I)

- `prefill_forward` = a loop of `step` calls over `tokens[i, start_pos[i]:prompt_lens[i]]` on slot `empty_slots[i]`
  (`reset_row` when `start_pos == 0`), the other rows idle. Because a TT step is never mixed, a prompt of N tokens
  holds EVERY generating row for N passes (117 tokens = 5.3 s at 45 ms; the decode-only loop of section 7 feeds
  prompts beside generating rows and has no such stall). No model class on this host feeds a prompt through decode
  steps (21 `generator_vllm.py` files searched).
- No logits: `step` returns ids. Either declare `supports_sample_on_device` and run `sample_on_device_mode="all"`
  (every request greedy, a temperature silently ignored, logprobs / structured output not servable), or fake one-hot
  logits on the host route (the host sampler then returns the id; logprobs meaningless).
- Rows: declare `folds_dp_into_lanes` so that slots are stable and `slot_remap` is the identity (the object cannot
  move a row's state). `supports_prefix_caching` and `supports_chunked_prefill` stay False (whole prompts from
  position 0). `allocate_kv_cache` returns a dummy; `get_max_tokens_all_users` returns `rows * max_positions`;
  `--max-model-len <= max_positions`, `--max-num-seqs <= rows`; warmups are no-ops unless the model traces there.
- A preempted request is prefilled again from 0 with prompt + generated tokens: with one pass per token that is the
  whole conversation once more.

### 11.3 What is missing in `DecodeModel` for the plugin (and for this loop)

1. The mesh from outside: the plugin opens the device; `DecodeModel` must be constructible on a given `mesh_device`
   (and say which `fabric_config`, trace region and L1 sizes it needs), not only open its own.
2. Logits, or a sampler: host logits `[rows, vocab]` (or the top-k candidates with their logits) for the host route,
   or temperature / top_k / top_p / seed per row on device. Without either the server is greedy only: the model card
   recommends temperature 0.9, and the team's GPQA protocol samples at 0.5 over 10 epochs (10.2).
3. A prefill entry: many tokens of one row in one call (`prefill(row, tokens, start)`), ideally the prefill stack's
   chunk passes writing the same KV the decode rows read. This is also what removes the one-pass-per-prompt-token
   cost here (a 94K-token AgentX prompt is 70 min of passes at 45 ms).
4. Idle rows are already there (`None`); the plugin's `start_pos = -1` maps onto them.
5. Rewind: `reset_row(row, keep=k)` (the row keeps its first k positions). It makes prefix reuse general (a chat's
   next turn shares everything up to the previous generation prompt), here and under the plugin's prefix caching.
6. Row state by handle, not by row index, if front-packed (non-lane) scheduling is ever wanted; not needed in lane mode.
7. Async / trace contract (`decode_input_update_contract = 1`, `read_decode_output`, `process_decode_output_host`) if
   the plugin's async decode is wanted; without it every decode step is synchronous, which matches `step` as it is.

## 12. What is left (2026-11-23)

- The device model behind `--model device`: the first real request. Nothing here has run on the device; the
  interface is taken from the brief, `decode_model.py` does not exist in this tree yet.
- A GPQA number: the device model, then `run_gpqa.sh` (the owner's word on the dataset copy first, 10.4, and on which
  protocol, 10.1). The reference on CPU cannot give one (10 s per token).
- Sampling (11.3 item 2), a prefill path (item 3), tool-call parsing in this server, the `r1_gpqa_diamond` form.
- A start wrapper that takes the board lock for a long-running server (`tools/run_in_ktree.sh` is for pytest jobs;
  `tools/` is not this piece's to edit).

## 13. The extended model interface and the Hy4 vLLM plugin class (added 2026-11-23 16:12 UTC)

Sections 11.2 and 11.3 said what a plugin class over the plain `DecodeModel` would lack. The lead's answer: extend the
interface and write the class. Both are done here on the stand-ins; the device model has to follow (section 16).

### 13.1 The extension (three things; `scripted_model.py` and `host_model.py` have them)

| | plain interface (section 7) | extended |
|---|---|---|
| construction | `Model(**kwargs)` | on a mesh the CALLER opened: the device model's `DecodeModel(mesh_device, ...)` is that already (M: read in `/mnt/data/zni/hy4/kernel/wt-model`, branch `hy4-kernel/model-full`); the stand-ins have `Model.on_mesh(mesh_device, **kwargs)` and keep the object as `.mesh` |
| `step` | `step(tokens, positions) -> ids` | `step(tokens, positions, want_logits=False)`: with `want_logits` it returns `(ids, logits)`, logits a HOST float tensor `[rows, vocab]` (idle rows: anything); attribute `supports_logits` |
| `reset_row` | `reset_row(row)` | `reset_row(row, keep=0)`: `keep = k > 0` leaves the row its first k positions, its next position is k; attribute `supports_rewind` |

What I changed against the lead's proposal, and why:
- Two capability attributes (`supports_logits`, `supports_rewind`) beside the two signatures: the plugin class and the
  loop must know before they call (a class-level capability dict is read by the plugin before any request), and a
  model built without its logits tensor (`keep_logits=False` on the device) has the signature but not the ability.
- `keep` is NOT what makes the plugin's prefix caching possible, so the class does not declare
  `supports_prefix_caching`: vLLM's prefix cache shares KV BLOCKS between requests in different slots through the page
  table, and this model keeps each row's cache to itself. A rewind serves (a) a prefill that restarts inside what its
  own row holds and (b) the decode-only loop of section 7, where it makes prefix reuse general (13.4).
- Nothing else had to be added for the plugin: slots are mapped to rows by a table in the class (`slot_remap` permutes
  the table, nothing moves on the device), idle rows exist already (`None`), and a "close" is not the plugin's to call
  (it closes the mesh itself; the class offers `release_persistent_capture` -> the model's `release_trace()`).

### 13.2 The class (`generator_vllm.py`, `HYV4ForCausalLM`)

Selected with `TT_MODEL_CLASS_OVERRIDES="HYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm:HYV4ForCausalLM"`
(the plugin resolves `TT` + the checkpoint's architecture; it is not in the plugin's built-in table, which is another
repository). The model behind it: `HY4_VLLM_MODEL` (`module:callable`, default the device model's `DecodeModel`),
called as `factory(mesh_device, max_positions=<--max-model-len>, **json(HY4_VLLM_MODEL_ARGS))`.

| plugin call (its docs/MODEL_*.md) | here |
|---|---|
| `initialize_vllm_model(hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel, optimizations)` | builds the model on the plugin's mesh; refuses `tt_data_parallel != 1`, `--max-num-seqs > rows`, `--max-model-len > max_positions` |
| `get_max_tokens_all_users(...)` | `max_model_len * max_num_seqs`: every row can hold a whole context, admission never waits for KV |
| `allocate_kv_cache(shape, dtype, num_layers)` | a placeholder; page tables are ignored |
| `prefill_forward(tokens [B, T], start_pos, prompt_lens, page_table, kv_cache, enable_trace, empty_slots, sampling_params?)` | a LOOP of `step` calls: pass k feeds token `start + k` of every submitted row that still has one, in the row of its slot (`empty_slots[i]`), the other rows idle; `start == 0` resets the row, a chunk that continues the row goes on, one that restarts inside it rewinds (`keep`), one beyond it is refused. Returns fp32 logits `[B, 1, V]` of each row's last token (`want_logits` only in the passes where a row ends), or int32 ids `[B]` for a device-sampled prefill |
| `decode_forward(tokens [B, 1], start_pos [B] (-1 idle), ..., slot_remap, sampling_params?, reload_inputs, reload_page_table, reload_sampling_params, reset_sampling_state)` | ONE `step`. With `sampling_params` (the plugin chose device sampling): int32 ids `[B]`; without: fp32 logits `[B, 1, V]`. A position that is not the row's next one, `reload_inputs=False`, `reset_batch`, or any speculative / deferred-sampling keyword raises |
| `warmup_model_prefill`, `warmup_model_decode` | prefill: nothing; decode: two passes of all rows on token 0 (a device model compiles in its first step and captures its trace in its second), the second with logits, rows left untouched |
| `release_persistent_capture()` | the model's `release_trace()` |
| `release_request(slot)`, `note_state_slots_moved(moves)` | nothing to do (a row is reset by the next prefill at 0; the move was applied by the decode that carried it) |

Declarations (`model_capabilities`, `decode_input_update_contract = 1`): `folds_dp_into_lanes` (one engine, stable
slots: the lane path, as MiMo), `supports_sample_on_device` with `max_device_top_k = 1`, no device penalties /
logprobs / grammar, no prefix caching, no chunked prefill, no async decode, `output_tokens_per_step = 1`.
`fabric_config` is NOT declared: the device model's owner has to say what its mesh needs (section 16).

Sampling, the point where the class does better than "greedy only": with `max_device_top_k = 1` the plugin's
`check_perform_device_sampling` (model_runner.py 4206 to 4315, read) keeps a step on the device only when every row
is greedy (temperature 0, or top_k 1) and otherwise asks the class for logits and samples them with vLLM's host
sampler: a temperature, top_p, penalties, logprobs, logit_bias are honoured, at the price of one logits read per pass
(on the device: 8 x 120,832 fp32 from DRAM). With `--additional-config '{"tt": {"sample_on_device_mode":
"decode_only"}}'` (MiMo's) the prefill's first token is always host-sampled, so the device model must be built with
its logits (`keep_logits=True`).

Accepted costs (the lead's decision): a prompt of N tokens is N passes during which every generating row stalls (the
plugin never mixes prefill and decode in one step); a preempted request is prefilled again from 0.

### 13.3 Proofs, and what is not proven

(M) `tests/test_generator_vllm.py`, 9 cases, 1.4 s, the class's methods called with the keywords the plugin's
documentation names, over `ScriptedModel`: built on the handed-in mesh object; prefill as lockstep passes with the
right rows / positions / idle rows and the last token's logits; decode ids or logits, idle rows zero; the refusals;
three requests coming and going with a prefill between the others' decode steps; `slot_remap`; chunks, a rewind,
a prefill beyond the row; a model without logits; warmup and shutdown. With `HY4_HOST_MODEL=1` a tenth case runs the
class over the torch reference (2 layers of the checkpoint): the prefill's logits against the reference's prefill
form (max relative difference 1.2e-6), and the ids of prefill + decode (alternating device ids and host logits)
against `reference_generate` (log `/mnt/data/zni/hy4/logs/serve_host_vllm_L2.log`: 13 passed in 553 s together with
the three cases of section 8 on the extended host model). The host model's rewind:
`test_host_model.py::test_a_rewound_row_is_the_row_fed_afresh` (after `keep=5` the row gives the prefill form's ids
and logits for another continuation, 1.2e-6).

(M) `tests/run_plugin_tests.sh` -> `tests/test_generator_vllm_plugin.py`, 6 cases, 9 s, the class driven by the
PLUGIN'S OWN CODE on the host: vLLM 0.31.0 and `vllm_tt_plugin` from `/mnt/data/zni/mm/plugin-dev` (4e5c377) with the
plugin's ttnn stub first on the path (the first test asserts it; no real ttnn is imported), run a second time against
`/mnt/data/zni/mm/vllm-tt-plugin` (5b0ad0c, the checkout the MiMo environment has installed): 6 passed on both.
- `register_tt_models()` with the override registers `TTHYV4ForCausalLM` and vLLM's registry loads this class.
- `TTPlatform.check_and_update_config` on a launch that asks for what MiMo's asks for (device sampling
  `decode_only`, traces, prefix caching, chunked prefill, async scheduling): admitted; prefix caching, chunked prefill
  and async scheduling are switched off by the platform (not declared), `max_num_batched_tokens` raised to
  `max_model_len`, the lane scheduler selected with one lane of 8.
- Requests through the lane path's real pieces (`TTLaneInputBatch.apply_step_plan` / `build_model_input`,
  `TTModelRunner.submit_prefill`, `TTAsyncDecodeController.submit_decode` / `finalize_decode`, the real
  `check_perform_device_sampling`, `_finish_lane_sync` with vLLM's `Sampler`; the harness follows the plugin's
  `tests/spec/test_spec_lane_e2e.py`): three greedy requests at slots 2, 0 and later 1, 26 tokens committed by the
  plugin, each the scripted model's own function of that request's history; prefill host-sampled from the class's
  logits, decode device-sampled (the class's ids). A request with temperature 1: every step goes to the host sampler
  and the tokens are drawn (190 steps on logits 10 / 9 / 0: top 144, runner-up 36, other 10; softmax says 0.708 /
  0.260 / 0.032); a greedy request in the same step still gets its argmax; temperature with top_k 1 stays on the
  device; logprobs and a repetition penalty go to the host.

NOT proven (nothing below has run):
- `vllm serve` itself with this class: the engine, vLLM's scheduler and the plugin's lane scheduler producing the
  plans (the harness builds the plans by hand), tokenizer / chat template / `--reasoning-parser hy_v4` end to end.
- The plugin's worker: the mesh opened with what the Hy4 model needs (fabric configuration, trace region, L1 sizes;
  `MESH_DEVICE` for the 8x4 Galaxy), KV sizing through `get_max_tokens_all_users`, the warmup order on a real model.
- Front-packed execution end to end (`slot_remap` is unit-tested only), preemption and resume, a prefill batch whose
  rows restart at different positions.
- Any device. And an ENVIRONMENT question nobody has answered: vLLM and the plugin are installed in the MiMo tree's
  environment (`/mnt/data/zni/mm/tt-metal/python_env`, built against that tree's ttnn); the Hy4 device model needs
  the Hy4 kernel tree's ttnn build, and the Hy4 environment has no vLLM (M: `import vllm` fails there).

A launch would look like this (I; never run; the values marked ? are the device model owner's):

    HY4_ROPE_PAIRING=interleaved VLLM_PLUGINS=tt,tt_model_registry MESH_DEVICE=?  \
    TT_MODEL_CLASS_OVERRIDES="HYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm:HYV4ForCausalLM" \
    HY4_VLLM_MODEL_ARGS='{"layers": 78, "trace": true, "keep_logits": true}' \
    vllm serve /mnt/data/zni/models/Hy4-preview --served-model-name tencent/Hy4-preview --max-num-seqs 8 \
        --max-model-len 16384 --reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice \
        --additional-config '{"tt": {"trace_mode": "decode_only", "sample_on_device_mode": "decode_only", "trace_region_size": ?, ...}}' \
        --override-generation-config '{"max_new_tokens": null}'

### 13.4 The loop with a rewinding model

`decode_loop.py`: when the model has `supports_rewind`, a free row is chosen by the longest common beginning of its
tokens and the new prompt (at most prompt - 1) and cut back with `reset_row(row, keep=k)`. A chat's next turn then
reuses the whole previous prompt: the template renders the earlier assistant turn with an empty think block, so the
new prompt goes on with the think-end token where the row went on with the reasoning.
(M) `test_decode_loop.py::test_prefix_reuse_with_a_rewinding_model`; over HTTP
`test_decode_server.py::test_a_chats_next_turn_reuses_the_row_when_the_model_can_rewind` (`usage.prompt_tokens_details.
cached_tokens` = the first prompt's length; one rewind, one reset). Without `supports_rewind` nothing changed.

## 14. `serve_board.sh`: the server as a long-running board job (added 2026-11-23 16:12 UTC)

`serve_board.sh <log-name> <model> [port] [decode_server.py arguments]`. Not started with `device` by this piece.

1. The environment of a board job, from `/mnt/data/zni/hy4/tools/run_in_ktree.sh` (read): `TT_METAL_HOME` =
   `TT_METAL_RUNTIME_ROOT` = the kernel tree's build (`HY4_KBUILD`), `PYTHONPATH=<tree>:<build>/ttnn:<build>/tools`,
   `TT_METAL_CACHE`, `HY4_HF_MODEL`, the two weight-cache variables, `TT_METAL_OPERATION_TIMEOUT_SECONDS` (default
   120), the mock variable unset. One addition of mine: `HY4_ROPE_PAIRING=interleaved` unless set (the device model
   refuses anything else, and a server that answers requests must not run the other pairing).
2. The lock of every Hy4 device job: `/mnt/data/zni/hy4/logs/galaxy.lock`, `flock` on fd 9; it waits when the lock is
   taken (`HY4_LOCK_WAIT=0`: exit 75).
3. Under the lock: `run_in_ktree.sh`'s check for another user's pytest / vllm / tt-smi / ttnn processes, then
   `/mnt/data/zni/hy4/kernel/board_quiet.sh <tree>`. Not quiet: exit 75, nothing started, nothing logged.
4. `exec` of the server with fd 9 open: the process that will own the device IS the lock holder for as long as it
   lives, and the pid the script prints is the server's.
5. The log: `/mnt/data/zni/hy4/logs/<log-name>.log`.

Clean stop (`decode_server.py`, `decode_loop.py`): the first SIGTERM / SIGINT starts the shutdown: the device thread
finishes the pass it is in (or the factory, when the model is still loading), ends every request ("error: the server
stopped"; streams are cut), calls `model.close()` when the model has one, and only then does the process leave; the
wait has no limit (a process must not exit while its thread is inside the device), a line is logged every 30 s.
Later signals are logged and change nothing: aiohttp's own handlers raise on every signal, also in the middle of the
cleanup, which would have ended the process with the device thread alive; the server installs its own.
`model.close()` is NEW in the interface (optional): the device model has to bring it (section 16).

(M) `tests/test_serve_board.py`, 6 cases, 17 s, on the scripted model with a lock file, log directory and quiet
check of the test's own (`HY4_LOCK`, `HY4_LOGS`, `HY4_QUIET_CMD`; the real `galaxy.lock` is never taken): the lock is
held while the server lives (the pid printed is the server's) and free after; SIGTERM with a 50,000-token request in
flight: exit 0 within seconds, the model closed once, by the server process, on the device-owner thread, after its
last pass, before "exit"; not quiet: exit 75, no process, no log, lock free; lock taken: waits (nothing starts), or
exit 75 with `HY4_LOCK_WAIT=0`; a second SIGTERM and a SIGINT during a 3 s close do not shorten it; SIGTERM while the
model is still being built: the build finishes, the model is closed, exit 0; the environment of the server process is
the board job's.
(M) Once with the REAL checks (a private lock, the scripted model, 15:53 UTC): `board_quiet.sh` answered "NOT QUIET
... (b) python pytest in /mnt/data/zni/hy4/kernel/wt-model" (the device model's own jobs) and the script exited 75
without starting anything. The real check took more than 8 s (a `sudo ls` per process).
(I) Not proven: a real device model under it. `decode_server.py --model device` needs `DecodeModel.open` and
`close` (section 16); a pass that is stuck in the device holds the shutdown for the operation timeout (120 s) and
then ends it through the failed pass.

## 15. GPQA dry run on the 198 questions (added 2026-11-23 16:12 UTC)

Decision relayed by the lead after section 10.4: the copy of `nmayorga7/gpqa_diamond` that the accidental download
left in `/mnt/data/zni/datasets/hf` stays and is what the runner reads, offline; the first figure will be "greedy,
1 epoch, thinking on".

(M) `gpqa/run_gpqa.sh --base-url http://127.0.0.1:18764/v1 --out /mnt/data/zni/hy4/serve_runs/gpqa_dryrun_scripted`
against `serve_decode.sh scripted` (no model answers: the scripted model's letter is a hash, its 25.25 % means
nothing): 198 questions from the cache (fingerprint 9fd2bfab611dce7c), every sample equal to the one the team's
`record_to_mcq_sample` builds, 198 records, 0 errors; strace: 8 `connect()` calls, all to the local endpoint.
- Targets after the per-question shuffle: A 57, B 43, C 46, D 52.
- **Prompt tokens with the real chat template (system message, reasoning marker, task preamble, generation prompt),
  as the server counted them: min 105, median 228, mean 258.9, p90 381, max 2,359, sum 51,254.** Six prompts are
  longer than 500 tokens, one longer than 2,048 (the 2,359 one: its row is the only one where the indexer's top-2048
  selection drops keys before generation even starts).
- On the decode-only device at 45 ms and 8 rows the prompts alone are 51,254 row-passes = 4.8 min of the run; the
  longest prompt needs 106 s before its first output token, the median one 10.3 s.

The cost table of 10.3 with the measured prompts (`(51,254 + 198 x (completion - 1)) / 8 x 45 ms`; the completion
length is still not measured by anybody, 10.3):

| mean completion tokens | 198 questions, rows full |
|---|---|
| 350 | 11.3 min |
| 1,000 | 23.3 min |
| 2,000 | 41.9 min |
| 4,000 | 79.0 min |
| 8,000 | 2.55 h |
| every row to its end (16,384 positions) | 5.07 h |

The device model's `max_positions` default is 65,536 (M: its constructor): with rows that long the last line becomes
20.3 h, so `--model-arg max_positions=16384` (or `--max-tokens`) is what bounds a run in which the model does not
stop. The real run's `summary.json` reports the measured cost.

## 16. For the device model's owner: what `fused/model/decode_model.py` has to add (2026-11-23 16:12 UTC)

Read (M) in `/mnt/data/zni/hy4/kernel/wt-model` at 4312b54141a + its working tree of 15:53 UTC: `DecodeModel(mesh_device,
layers=78, max_positions=65_536, trace=False, keep_logits=False, ...)`, `rows`, `max_positions`, `reset_row(row)`,
`step(tokens, positions)`, `read_logits()` (`[8, vocab]` fp32, needs `keep_logits=True`), `release_trace()`,
`next_position(row)`, `status()`. Needed on top, with the exact signatures this piece calls:

    class DecodeModel:
        supports_logits: bool            # True when the instance was built with keep_logits=True
        supports_rewind: bool = True

        def step(self, tokens, positions, want_logits: bool = False):
            """want_logits=False: the list of 8 ids as today.
            want_logits=True: (ids, logits) with logits = self.read_logits(): a host torch tensor [8, vocab],
            float; the entries of idle rows are not read by anybody."""

        def reset_row(self, row: int, keep: int = 0) -> None:
            """keep == 0: as today. 0 < keep <= next_position(row): the row keeps positions [0, keep) and its
            next position is keep."""

        @classmethod
        def open(cls, **kwargs) -> "DecodeModel":
            """For decode_server.py (--model device, serve_board.sh): open the 8x4 mesh the way the model's tests
            do (fabric configuration, trace region, L1 sizes), build the model on it, remember that the mesh is
            this object's to close."""

        def close(self) -> None:
            """release_trace(); close the mesh if open() opened it. Called once by the server's device-owner
            thread after the last pass (a clean stop, or a failed pass), never by the plugin."""

- `keep`: by the module's own description ("`reset_row` writes nothing: a row only ever reads positions below its
  own next position") a rewind is `self._next[row] = keep` (I, not checked on the device: whether a full-indexer
  layer's scan or the selection table can still see index keys or picks above `keep` from the row's earlier life is
  the owner's to confirm; a test: the same continuation after `reset_row(r, keep=k)` and after a fresh feed of the
  first k tokens).
- For the plugin, which opens the mesh itself (section 13): what the mesh must be opened with, as data the class can
  put into `model_capabilities["fabric_config"]` and a launch into `--additional-config '{"tt": {...}}'`: the
  `ttnn.set_fabric_config` keyword arguments, `trace_region_size`, `l1_small_size`, `worker_l1_size`, the dispatch
  core axis, and the `MESH_DEVICE` value of the 8x4 Galaxy. A module-level `mesh_requirements() -> dict` would do.
- `trace=True` under the class's warmup: the class runs two passes of all 8 rows on token 0 at positions 0 and 1
  (the second with `want_logits=True`) and then `reset_row` on every row; the first request's prefill starts at
  position 0. If the trace must be captured differently, say how.
- A failed pass must RAISE out of `step` (the loop then ends every request, closes the model and serves nothing
  more); `status()` being non-empty after a step is the model's own to turn into an exception.
- Not needed: anything about slots, page tables or sampling parameters; `max_positions` may stay rounded up to
  frames of 8,192 (the server and the class read the attribute).

## 17. What is left (2026-11-23 16:12 UTC; replaces section 12)

- The four additions of section 16, then the first real request: `serve_board.sh <log> device <port> --model-arg
  layers=78 --model-arg keep_logits=true --model-arg max_positions=16384`, then `gpqa/run_gpqa.sh --base-url ...
  --out ...` (greedy, 1 epoch, thinking on).
- The plugin class on the device: everything under "NOT proven" in 13.3, the environment question first.
- Tool-call parsing in `decode_server.py` (the plugin path gets vLLM's `hy_v4` parser for free), the
  `r1_gpqa_diamond` form (10.1), a sampler on the device (the class samples on the host from logits).

## 18. `vllm serve` with the plugin class: the environment, the host run, the stop, the board launcher (2026-11-23 19:18 UTC)

State: everything below ran on the host with the MOCK Galaxy (`TT_METAL_MOCK_CLUSTER_DESC_PATH`) and with the device
nodes hidden from the whole process tree (a private mount namespace with an empty tmpfs over `/dev/tenstorrent`);
no device was opened, the Galaxy lock was never taken. (M) measured, (I) inferred. This section replaces the "NOT
proven" list of 13.3 for everything but the device.

### 18.1 The environment (`vllm_env.sh`)

One process imports vLLM, the TT plugin and the Hy4 kernel build's ttnn with NO new environment:

- the interpreter of the MiMo tree's environment, `/mnt/data/zni/mm/tt-metal/python_env` (vLLM 0.31.0 "empty" build;
  `vllm_tt_plugin` editable from `/mnt/data/zni/mm/vllm-tt-plugin`, 5b0ad0c), used as it is, nothing in it changed;
- `PYTHONPATH=<tree>:/mnt/data/zni/hy4/kernel/tt-metal/ttnn:/mnt/data/zni/hy4/kernel/tt-metal/tools` and
  `TT_METAL_HOME` = `TT_METAL_RUNTIME_ROOT` = that build: `PYTHONPATH` comes before the environment's own editable
  ttnn (the MiMo tree's), so `import ttnn` is the kernel build's.

(M) In that process: `ttnn.__file__` = `/mnt/data/zni/hy4/kernel/tt-metal/ttnn/ttnn/__init__.py`; every Tenstorrent
library mapped is from `/mnt/data/zni/hy4/kernel/tt-metal/build_Release/lib` (`_ttnncpp.so`, `libtt_metal.so`,
`libtt-umd.so.0.9.16`, `libtt_stl.so`, `libtracy`) + `ttnn/_ttnn.so`; vLLM 0.31.0 and the plugin from the MiMo
environment; on the mock `ttnn.cluster.get_cluster_type()` = BLACKHOLE_GALAXY, 32 devices ("Currently using mock
cluster descriptor, all device driver calls will be mocked"). Why it works: both environments are the SAME
interpreter (uv's CPython 3.10.19) with the same torch 2.11.0+cpu, numpy 1.26.4, transformers 5.12.1.
(I) What it rests on: nobody changing the MiMo environment under it. Importing `generator_vllm.py` (it builds the
`fabric_config` capability from ttnn objects) does not touch the cluster (M: no "Opening user mode device driver").

### 18.2 What the class needed for the real engine (two things the unit harness of 13.3 could not show)

- vLLM's `ModelConfig` refused the launch ("This model does not support `--runner generate`"): the override
  registers the class under the checkpoint's own architecture name too, so vLLM's `is_text_generation_model`
  inspects THIS class, not upstream's torch `HYV4ForCausalLM`. Three never-called shims (`embed_input_ids`,
  `forward(input_ids, positions)`, `compute_logits`) and `**kwargs` on `__init__`, as tt-metal's Gemma4 class has.
- `model_capabilities["fabric_config"]`: `{config: FABRIC_2D_TORUS_XY, reliability_mode: RELAXED_INIT, router_config:
  max_packet_payload_size_bytes 12,352}`, which the plugin's worker passes to `ttnn.set_fabric_config` before it opens
  the mesh; with `MESH_DEVICE="(8,4)"` and `--additional-config {"tt": {"trace_mode": "decode_only",
  "sample_on_device_mode": "decode_only", "trace_region_size": 67108864, "l1_small_size": 32768,
  "dispatch_core_axis": "col"}}` that is `decode_model.mesh_requirements()`. (M, engine log on the mock: "Attempting to
  open mesh device with grid shape (8, 4)", "Setting fabric config: {'config': FabricConfig.FABRIC_2D_TORUS_XY,
  'reliability_mode': FabricReliabilityMode.RELAXED_INIT, 'router_config': ...}", "multidevice with 32 devices and grid
  (8, 4) is created".) When the model built is the device model the class asserts the payload and the mesh shape
  against `mesh_requirements()`.
- `release_persistent_capture()` now calls the model's `close()` when it has one (the device model's releases its
  trace and its host-write registry and leaves a mesh it did not open to the plugin).

### 18.3 Threads, and the stop

- (M, the class logs it; mock) The plugin calls the model in the ENGINE process's main thread throughout:
  "HYV4ForCausalLM built in pid N thread MainThread (the main thread)", the same for the first prefill pass, the first
  decode pass and the release. (M, source: vLLM `v1/engine/core.py` `run_engine_core` is the engine process's target:
  it builds `EngineCoreProc` (executor -> `TTWorker.init_device` -> `open_mesh_device`), runs `run_busy_loop()` and, in
  its `finally`, `engine_core.shutdown()` -> `TTWorker.shutdown` -> `release_persistent_capture`, `close_mesh_device`.)
  So the thread that opens the mesh is the one that closes it and the one the engine process exits in: the condition
  the lead found on the board for `decode_server.py` holds by construction (I for the device: the abort itself,
  "pthread_mutex_unlock failed() for mutex CHIP_IN_USE_n_PCIe", cannot occur on the mock, which takes no chip locks).
- **MiMo's runs on this host say nothing about a clean close** (M, `/home/ttuser/zni/mm/mm031/runs`, 72 engine logs):
  0 contain that abort, but all 58 engines that reached a shutdown were FORCE-KILLED ("Process manager: force killing
  remaining process EngineCore", in the same second as the SIGTERM); the only 2 logs in which a process closed the
  cluster itself are failed starts. The reason is vLLM's default `--shutdown-timeout 0`: the API server sends the
  engine SIGTERM and kills it at once (`v1/utils.py shutdown`: deadline = now + timeout).
- (M, mock, twice) With `--shutdown-timeout 0` and this class the engine is killed in the MIDDLE of its teardown:
  the class has released the model, the cluster is never closed. With `--shutdown-timeout N > 0`: "mode=drain",
  requests in flight run to their end, the engine leaves its loop, releases the model, closes the cluster
  ("Closing user mode device drivers ... Cluster destructor completed") and exits; no force kill. `vllm_env.sh` sets
  3600. The price: a stop waits for the requests in flight (a 250-token request was served to its end after the
  SIGTERM); if N runs out, the engine IS killed, so N must stay above the longest request (16,384 passes at 51 ms =
  14 min) and a hurried stop closes the client connections first.

### 18.4 `vllm serve` end to end on the host (`serve_vllm_host.sh scripted|host [port]`)

(M) `HY4_VLLM_SERVE=1 pytest tests/test_vllm_serve_host.py`: 9 cases, 60 s, the real engine (API server + engine
process, vLLM's scheduler under the plugin's lane coordinator, the tokenizer and chat template of the checkpoint,
`--reasoning-parser hy_v4`) over `ScriptedChatModel`, every answer held against `decode_server.py` on the same model:
- chat, greedy: the prompt ids (the chat template) and the generated ids are equal (vLLM lists the closing EOS,
  `decode_server.py` counts it), content and reasoning equal (the `hy_v4` parser splits where the server does),
  `finish_reason` stop, prompt / completion / reasoning token counts equal (41 + 34, 15 reasoning); `no_think`; a
  system message with an earlier turn; `max_tokens` (cut inside the think block: content null) and
  `max_completion_tokens`; streamed (reasoning and content deltas, the usage chunk); `/v1/completions`.
- 20 different questions at once on 8 rows: 20 of 20 id for id.
- A sampled request, temperature 0.5: the step goes to vLLM's host sampler on the class's logits (the class logs
  "first pass with logits for the host sampler"): over 6 seeds 25 of 198 ids are the scripted runner-up (expected
  0.119 x 198 = 24) and none is anything else; the same seed draws the same ids. NOTE: a request without a temperature
  is sampled at 0.9 under vLLM (the checkpoint's `generation_config.json`), where `decode_server.py` is greedy.
- `logprobs` / `top_logprobs` are served (from the logits), which `decode_server.py` refuses.
- `sample_on_device_mode: "all"` instead of MiMo's `"decode_only"`: a greedy request then never asks for logits (the
  prefill's token is the model's id too); a sampled one still does.
- SIGTERM: "mode=drain", released in the engine's main thread, cluster closed by the engine, exit 0.

(M) `HY4_VLLM_SERVE_HOST=1`: the same over `HostDecodeModel` (2 layers of the real checkpoint, 8 threads; log
`/mnt/data/zni/hy4/logs/serve_vllm_host_L2.log`): three requests at once (chat, `no_think`, completion; 8 tokens
each, served in 44 s) return exactly `reference_generate`'s ids for the prompt ids vLLM reports.

### 18.5 The board launcher (`serve_vllm_board.sh <log-name> [port]`), NOT started on the board

Lock (`galaxy.lock`, fd 9; waits, or exit 75 with `HY4_LOCK_WAIT=0`), then under the lock the other-user check and
`board_quiet.sh` (exit 75 when not quiet), the environment (`vllm_env.sh` + `TT_METAL_OPERATION_TIMEOUT_SECONDS`
120), `vllm serve` as a CHILD with its output in `/mnt/data/zni/hy4/logs/<log-name>.log`. The launcher keeps the lock
until the API server and every process it ever had as a child (the engine) are gone; SIGTERM / SIGINT to the launcher
sends ONE SIGTERM to the API server (later signals are logged and ignored); it never kills anything.

(M) `tests/test_serve_vllm_board.py` (3 cases, 65 s; `HY4_VLLM_DRY=scripted`: the same script on the mock with the
scripted model, a lock / log directory / quiet check of the test's own; a dry run refuses the real lock): the lock is
the launcher's while the server lives; SIGTERM with a 250-token request in flight (and a second SIGTERM half a second
later): the request is served to its end, no force kill, released in the engine's main thread, then the cluster
closed, then "the API server and every process it started are gone; the lock is released", exit 0, the engine pid
gone before the lock was free; not quiet: exit 75, nothing started; `--shutdown-timeout 0`: the engine is force-killed
(18.3) and the launcher still waits for it to be gone.

(M) `HY4_VLLM_DRY=device HY4_LAYERS=2`, by hand, pinned to 8 cores (log
`scratchpad/serve/dry_device/dev_mock.log`): the REAL `DecodeModel` built by the class on the mock mesh the PLUGIN
opened ("DecodeModel: 2 layers (2 full-indexer: [0, 1]), 16384 positions a row (2 frames) ... built in 86 s; L1 tensors
570688 B per core"), the plugin's warmup through the class 21 s (two passes: compile, capture), a greedy chat request
(22 prompt passes, 6 decode passes; ids 0: the mock executes nothing) and a temperature-0.5 one (logits from
`read_logits`, uniform on the mock), then SIGTERM: `close()` through `release_persistent_capture`, cluster closed,
exit 0 in 4 s. Kernels were JIT-compiled into the shared cache (`/mnt/data/zni/hy4/kernel/jit-cache`) for this
tree's path. What the mock does not show: anything a chip does.

### 18.6 What to run on the board (the lead; nothing of this was run)

First job, 6 layers (the board free, i.e. after the GPQA run; the script takes the lock and runs the quiet check):

    cd /mnt/data/zni/hy4/kernel/wt-serve          # or the integration tree once this branch is merged there
    HY4_LAYERS=6 models/experimental/hy4_preview/fused/serve/serve_vllm_board.sh vllm_dev_L6 18760 &
    # wait for "Application startup complete" in /mnt/data/zni/hy4/logs/vllm_dev_L6.log (model build + 2 warm-up passes)
    curl -s localhost:18760/v1/chat/completions -H 'content-type: application/json' -d '{"model": "tencent/Hy4-preview",
      "messages": [{"role": "user", "content": "<the prompt of your 6-layer decode_server.py job>"}],
      "temperature": 0, "max_tokens": 32, "return_token_ids": true}'
    #   expect: prompt_token_ids and token_ids equal to decode_server.py's for the same prompt at 6 layers
    curl ... the same with "temperature": 0.5, "seed": 1, "max_tokens": 16       # host sampling: one logits read a pass
    kill -TERM <the pid the script printed>       # then read the log's end

What to look for in the log, in order: "multidevice with 32 devices and grid (8, 4) is created"; "HYV4ForCausalLM built
in pid N thread MainThread (the main thread)"; "init engine (... warmup model) took"; per request the plugin's lines;
after the SIGTERM "mode=drain", "HYV4ForCausalLM released in ... (the main thread)", "Closing user mode device
drivers", "Cluster destructor completed", NO "force killing", NO "pthread_mutex_unlock failed", and the launcher's
"exit=0: ... the lock is released". This will be the first time on this host that a vLLM engine closes a real mesh
itself (18.3). Then the model: `serve_vllm_board.sh vllm_dev_L78 18760` (the default is 78 layers), and
`gpqa/run_gpqa.sh --base-url http://127.0.0.1:18760/v1 --out ...`: through vLLM the task's temperature 0.5 is
HONOURED (host sampling), so that is the team's protocol itself, at the price below.

Open for the device (I):
- **The cost of a pass with logits.** A sampled request reads `[8, 120832]` fp32 from the device every pass
  (`step(want_logits=True)` -> `read_logits()`); fused/model PLAN.md 59 measured a STATUS read at 0.42 to 0.48 s. If a
  logits read is of that order, sampled serving is some 10 times slower than the 51 ms greedy pass (a GPQA run at
  temperature 0.5 with 8,393 tokens a question: 198 x 8,393 / 8 passes at 0.45 s = 26 h against 2.9 h at 51 ms). Measure it in the first job (the two curls above).
  Greedy requests avoid it: `"sample_on_device_mode": "all"` (HY4_TT_CONFIG; 18.4) removes even the one read per
  request. A device sampler (top-k candidates per chip, as MiMo's) is what would make sampling cheap.
- A prompt of N tokens holds every generating row for N passes (13.2): with 8 GPQA rows in flight a new question's
  228-token prompt stalls the others for 12 s; `decode_server.py` does not have this.
- `DecodeModel`'s status read every `check_every` passes and its `slow_pass_s` rule run inside the plugin's step:
  a failed pass raises out of `prefill_forward` / `decode_forward`, the engine dies ("EngineCore encountered a fatal
  error"), and its `finally` still runs the shutdown above (I: not exercised).
- Nothing else is asked of the device model or of the lead's server change: the class uses `DecodeModel(mesh, ...)`,
  `step(..., want_logits)`, `reset_row(row, keep)`, `close()`, `mesh_requirements()` as they are.
