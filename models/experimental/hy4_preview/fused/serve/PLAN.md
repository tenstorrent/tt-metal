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
thread). `device` is the alias of `models.experimental.hy4_preview.fused.model.decode_model:DecodeModel`: when that
class exists, serving the device is `HY4_DEVICE_OK=1 serve_decode.sh device <port> --model-arg ...`. The script takes
no board lock and refuses `device` without `HY4_DEVICE_OK=1`; whoever starts it holds the board (I).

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
