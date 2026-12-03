# AgentX with 8 users: the launch of record

What starts and drives the AgentX runs of the serving form of record on one Blackhole Galaxy, through the standalone
server of this tree (`server.py --engine board`, not vLLM): "r30", the model-build switches of the runs of 2026-12-02
(every decode switch of that date, two prefill stacks, a context of up to 1,048,576 positions) with this tree's
defaults for the rest. The model-build switches of the form are set nowhere else in this tree, and all of them are
off by default: a launch from `serve_engine_board.sh` alone runs the decode pass of the defaults.

| life | run | per user (tokens/s) | E2E (tokens/s/user) | first token, p50 | decode, ms a pass | requests |
|---|---|---|---|---|---|---|
| r30 (2026-12-03, these files as they are, the plugin's loop) | `g50e_r30_a` | 78.29 | 52.82 | 0.81 s | 25.59 | 179 |
| | `g50e_r30_b` | 79.33 | 55.58 | 0.79 s | 25.70 | 175 |
| r29 (2026-12-02, 1,048,576 positions) | `g50e_r29_a` | 79.74 | 56.42 | 0.77 s | 25.49 | 176 |
| | `g50e_r29_b` | 78.33 | 54.65 | 0.79 s | 25.45 | 179 |
| r28 (2026-12-02, 786,432 positions) | `g50e_r28_a` | 79.07 | 54.90 | 0.78 s | 25.44 | 174 |
| | `g50e_r28_b` | 77.98 | 54.81 | 0.79 s | 25.28 | 180 |

Averages of the client's own table (`agentx/profile_export_console.txt`: "Output Token Throughput Per User", "E2E
Output Token Throughput", "Time to First Token"); the decode pass is the server's pass clock. AgentX starts every
conversation with a random id, so two runs never send the same texts: compare averages, not requests. The rounds
before them are in `../RESULTS.md`, section 17.

### What r29 literally ran, and what r30 changes
r28 and r29 are the history behind this directory, not runs of it. Against `serve_r30.sh` they differ in three
things:

| | r28, r29 | r30 (these files) |
|---|---|---|
| the serving loop (server, scheduler, policies, store) | the development tree's own, still beside the engine | the plugin's (tenstorrent/vllm-tt-plugin-hy4, `../_plugin.py`): what this tree holds. The lives through `vllm serve` ran it (`g50v3_L78_b`: 79.58 / 55.41 in r28's form) |
| the dispatch buffer of the prefill stack's sliced MoE | 4 entries a token: the default then, `HY4_SHARED_CAPACITY=4` now | the picks a token (8), the default now: no pass can overfill it. No switch in `r30.env` |
| the device's status read behind decode passes | `--engine-arg check_every=512` | `check_every=4096` |

The model-build switches are the same 35, and the scheduler's settings are the same values; r29 set them through
`/admin` before each run, `serve_r30.sh` gives them at the start ("What a run sets"). To run r29's form from here:
`EXTRA_ENV="HY4_SHARED_CAPACITY=4" serve_r30.sh <log-name> <port> --engine-arg check_every=512`.

**r30 is a run of these scripts on the board** (2026-12-03 01:15 to 02:21 UTC: `serve_r30.sh` with the plugin's loop, a driver that runs the checks and then what `run_r30.sh` does). Over the whole life: pool 314 frames, 89,388 decode passes at 25.73 ms, 1,750 prefill passes at 656.2 ms, a status read every 4,096 decode passes at 465 ms a read (0.11 ms a decode pass), the device walk's mismatches 0, the six GPQA questions 4 of 6 with every text equal to the earlier forms'. On full request durations the two runs are 78.06 / 52.68 and 79.12 / 55.45. A first start of the same life on the same day ended 4.5 minutes into its first run with the device time-out inside a prefill pass that is listed as an open fault of the stack; the board was reset and the life started again unchanged.

## Files
| file | what |
|---|---|
| `serve_r30.sh` | starts the server: the model-build switches, the engine arguments, the scheduler's settings |
| `r30.env` | the 35 model-build switches of the form, r29's (a 36th, `HY4_MLP2_PRE_TABLE`, is set by `serve_r30.sh`) |
| `run_r30.sh` | one run: the store cleared, the settings read back from `/stats` (set through `/admin` only where they differ), then the client |
| `agentx_client.sh` | the client command with every argument written out (no helper of another kit) |
| `prepare_mtp_shared.py` | writes the draft (MTP) layer's expert files in the shared order (needed) |
| `pre_table.pt`, `pre_table.py` | the pre-fetch guesses of the MLP half and how the file was made (optional) |

The files of the form of 2026-11-29 that were here on the branch `hy4-preview/agentx-repro` (`serve_r21.sh`,
`r21.env`, `run_r21.sh`) are replaced, not kept beside these: that form's site pads belong to the kernels of its
own tree, and it was not built again on this one. `r30.env`'s header lists what changed between the two sets.

## What has to be on the host
`serve_engine_board.sh` takes the work area from `HY4_HOST_ROOT`: the python environment
(`$HY4_HOST_ROOT/hy4/tt-metal/python_env`), a tt-metal build with this branch's ttnn changes (`HY4_KBUILD`, default
`$HY4_HOST_ROOT/hy4/kernel/tt-metal`), the checkpoint (`HY4_HF_MODEL`), the logs and the Galaxy lock. The serving
loop is the plugin's (tenstorrent/vllm-tt-plugin-hy4): `HY4_PLUGIN` names a checkout of it unless it is installed
or lies beside this tree.

### Files the build reads
Every one is read by the model with the default named in the file that reads it, and the build logs the directory
it loaded from ("weight sources", "shared experts", "token table", "pre table" in the server's log).
`serve_r30.sh` looks for the expert files and the token table under `$HY4_HOST_ROOT/hy4/kernel/weights` unless the
variable is set.

| variable | default directory | what the serving form reads there | made by |
|---|---|---|---|
| `HY4_HF_MODEL` | | the checkpoint: the decode side's attention, indexer, router, norm and head weights are converted from it at every build (no cache of converted decode weights is read) | |
| `HY4_MOE_STREAMS` | `moe` | the dense FFN of layer 0 only (`layer0/tp32`): with shared layers every MoE layer is read in the shared order | `fused/moe/prepare.py` |
| `HY4_SHARED_STREAMS` | `moe_shared` | every MoE layer (1 .. 77) in the shared order, gate \| up and down: layers 1 .. 45 once for both programs, 46 .. 77 for the decode side | `fused/moe/prepare.py --order shared --kinds gate_up down --split tp8g4` |
| `HY4_MTP_SHARED_STREAMS` | `moe_mtp_shared` | the draft layer's experts in the shared order (5.3 GB) | `prepare_mtp_shared.py` here |
| `HY4_MTP_TABLE_DIR` | `mtp` | the draft layer's token table, `mtp_token_table_bf16.v2.pt` (1.48 GB), with a stamp of the embedding and the layer it was made from | the build itself: made from the checkpoint when the file is missing or its stamp is another (about 15 s on 8 cores) |
| `HY4_MLP2_PRE_TABLE` | `pre_table.pt` here | the pick counts behind `HY4_MLP2_PRE=6` | `pre_table.py` here |
| `PREFILL_TTNN_CACHE` | `$HY4_HOST_ROOT/hy4/prefill-cache/weights` | the prefill stack's converted weights (`hy4_preview_bh_32dev/8x4_tp32` under it). The stack's MTP level (`HY4_PROMPT_ENTRIES=1`) keeps its own files BESIDE that root, in `hy4_mtp_ttnn_cache_mlafmt2` of the root's parent (`TT_GLM53_MTP_TTNN_CACHE` names another place), and writes them when they are missing: that place has to be writable | the prefill stack, at its first build |

Not read by this form, although older launchers set them: `HY4_DECODE_WEIGHT_CACHE` (the cache of the earlier
decode model in `tt/model.py`; the fused model has none) and `HY4_MTP_STREAMS` (the draft layer's files in the
other container: a model WITHOUT shared layers reads them).

The shared-order files of the draft layer are what a model with `draft_steps` and shared layers cannot be built
without (host only, the simulated mesh):

    TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml \
        python models/experimental/hy4_preview/fused/serve/agentx/prepare_mtp_shared.py \
        $HY4_HOST_ROOT/hy4/kernel/weights/moe_mtp_shared

`HY4_PROMPT_ENTRIES=1` (in `r30.env`) is a switch, not a file: the prefill stack also writes the draft layer's
entries of a prompt, so drafts are right from the first decode pass behind a prefill. Point `PREFILL_TTNN_CACHE` at
a root built with it.

### The pre-fetch table (optional)
`HY4_MLP2_PRE=6` lets every chip fetch 6 expert slots before the router has run; `pre_table.pt` says which experts
to guess (pick counts of three recorded texts, `[78, 256]`). A wrong guess costs time, never correctness. To run
without it, start with `EXTRA_ENV="HY4_MLP2_PRE=0"`.

### The client
AIPerf at the pin tt-inference-server uses for its agentic traces runs, in an environment of its own
(`AIPERF_PYTHON`). The arguments are those of tt-inference-server's AgentX configuration ("ci" shape: 900 s, 8
users), `--max-context-length 1048576` included: the kit's own value, which this form serves. The tokenizer
`tencent/Hy4-preview` and the public trace dataset are read through the caller's Hugging Face variables.

## Running
    export HY4_HOST_ROOT=<work area>
    S=models/experimental/hy4_preview/fused/serve/agentx
    DRY=1 $S/serve_r30.sh agentx_r30 18760                                      # prints the environment and the command
    setsid nohup $S/serve_r30.sh agentx_r30 18760 > serve_r30.out 2>&1 &      # its pid is the server's
    # wait for: curl -o /dev/null -w '%{http_code}' http://127.0.0.1:18760/health  -> 200
    # (watch the pid too: a failed build ends the process)
    AIPERF_PYTHON=<venv>/bin/python CPUS=24-31,56-63 $S/run_r30.sh agentx_r30_a 18760
    AIPERF_PYTHON=<venv>/bin/python CPUS=24-31,56-63 $S/run_r30.sh agentx_r30_b 18760
    kill -TERM <server pid>                                                    # once; never kill -9

A run takes about 22 minutes (warm-up, then 900 s). The server holds the Galaxy for its whole life.

What the server logged while it built in r29's life (`$HY4_HOST_ROOT/hy4/logs/<log-name>.log`):
`pool allocated: 314 frames`, `engine built in 373 s: pool 314 frames (2572288 positions), workbench 128 frames,
the longest context 1048576 positions`. A smaller pool means less free DRAM beside the programs than that host had.
The launcher writes the life's switches into the log's first lines (`switches: ...`), and the engine the plugin's
path and commit (`the serving loop that drives this engine: ...`).

## What a run sets
Every setting of the runs of record can be given when the server starts, and `serve_r30.sh` gives them there.
r29's life started with another policy (few rows 4 / 5 s, queue fifo, grid 4,096, no spin wait, no rows kept)
for its start-up checks and set the runs' values through `/admin` before each run; `/stats` of that life shows the
values below in force during the runs. Given at the start, they have run on the board through `vllm serve` (the
same engine arguments and `ServeConfig` fields, with `park_rows` 0), not through this script.

| setting | value | at the start (`serve_r30.sh`) | while serving (`run_r30.sh`, only when `/stats` differs) |
|---|---|---|---|
| layers, longest context | 78, 1,048,576 positions | `--engine-arg layers=78`, `max_positions=1048576` | |
| the device's status read | behind every 4,096th decode pass (r29: 512th) | `--engine-arg check_every=4096` | |
| shared expert layers | 1 .. 45 (one copy of the routed experts for both programs) | `--engine-arg shared_layers=[...]` | |
| drafts | 2 draft steps; verify blocks of up to 4 rows, rule "short" | `--engine-arg draft_steps=2`, `--set block_max=4 --set block_rule=short` | `/admin/block_max?value=4` |
| scheduler | policy guard: no prefill pass while an answer of at most 256 tokens decodes, or after 7 s; the shortest job's prefill first; at most 8 prefill passes in a row | `--set policy=guard --set policy_k=256 --set max_wait_s=7 --set queue=sjf --set prefill_cap=8` | `/admin/policy?name=guard&k=256&max_wait_s=7&queue=sjf` |
| prefill grid | 512 | `--engine-arg prefill_grid=512` | `/admin/model?prefill_grid=512` (takes force with a clear of the store) |
| rows for short answers | 5 rows, at most 256 tokens, 2 s | `--set park_rows=5 --set park_short=256 --set park_max_s=2` | `/admin/model?park_rows=5&park_short=256&park_max_s=2` (`PARK=0`: `park_rows=0`, a control run) |
| the host's wait for a pass | spin, share 0.9, margin 1.0 ms | `--engine-arg spin_wait=true` (these are its defaults) | `/admin/model?spin_wait=1&spin_share=0.9&spin_margin_ms=1.0` (`SPIN=1` only: `/stats` does not show it) |
| the store | empty before every run | | `/admin/clear_store` (always) |
| model build | `r30.env` | environment | |

Through `/admin` only: the clear of the store, another share or margin of the spin wait, the probes
(`probe_every`), and whatever a run changes against the start (the control run's `park_rows=0`).

## The four decode switches of 2026-12-02, and what ran with them
`HY4_SEL_ONE`, `HY4_DRAFT_HEAD_BFP8`, `HY4_P1_QA2` and `HY4_MLP_RELAY_PAUSE` are off by default and on in
`r30.env`, with the acceptance walk on the device (`HY4_DM_WALK=1`). Each was first gated alone against the tree
before it (6 layers on the board: ids, logits and committed tokens; 78 layers: the pass's time). What ran with all
four on together and the walk's switch:

| what | where | result |
|---|---|---|
| the serving form's regression, 90 tests (`g50d_reg_rp_on_mock`) | simulated mesh (programs compiled and checked, nothing executes) | 90 passed |
| the engine's golden and blocks stages at 6 layers, both prefill stacks, 2 draft steps, layers 1 and 2 shared (`g50d_eng6_rp_on`; `tests/test_board_engine.py`) | board | against the kept outputs of the same stages with the first two switches alone: ids equal 32 / 32 and 6 / 6, logits equal in every bit, the 8 fresh prompts equal; verify blocks: the committed tokens equal on 18 of 18 requests (558 tokens). The walk's switch was in the job's environment; the job's log has no line of the walk's own |
| the pass's time at 78 layers by layout (`g50d_cost78_rp`) | board | passed; 0.11 to 0.26 ms a pass below the tree without the fourth switch |
| server life `g50e_r28` (78 layers, standalone server, 786,432 positions): two AgentX runs, then six GPQA questions | board | 79.07 / 54.90 and 77.98 / 54.81; walk mismatch 0, fallback 0, faults 0; GPQA 4 of 6, every text equal in every character to the reference life's (`g50e_r23`, which answered 42 of 48) |
| server life `g50v3_L78_b` (78 layers, the same form through `vllm serve`) | board | run a 79.58 / 55.41; run b ended by a device time-out in a prefill pass |
| server life `g50e_r29` (78 layers, standalone server, 1,048,576 positions): two AgentX runs, then the six GPQA questions | board | 79.74 / 56.42 and 78.33 / 54.65; over the life 87,938 decode passes queued by the device and 1,122 written by the host, walk mismatch 0, fallback 0, faults 0; GPQA 4 of 6, texts equal to the reference life's |

Not run with them: the 48 GPQA questions in full (the six long ones stand for them since `g50e_r24`: their texts
are compared character by character), and anything on a second Galaxy.
All of these ran with the dispatch buffer at 4 entries a token and, the `vllm serve` life aside, with the
development tree's loop.

## How this directory was checked
- `bash -n` on the three scripts.
- `tests/test_agentx_launch.py` (CPU only): `DRY=1 serve_r30.sh` gives the 35 switches of `r30.env` and no
  `HY4_SHARED_CAPACITY`, the paths under `HY4_HOST_ROOT` and the arguments above; no file here names a path of a host; the server's command of the
  dry run, started on a stand-in engine (the emulated one behind `BoardEngine.open`: the plugin's server, HTTP
  thread and scheduler as on the board), shows the form's settings in `/stats` from the start; `run_r30.sh` against
  it with a stub in the client's place sends no `/admin` call but the store's clear, and the stub gets the client's
  arguments of record; `PARK=0` sends the one call `park_rows=0`.
- `r30.env` is the switch set the server of `g50v3_L78_b` wrote into its log (`serve_vllm.sh` logs its switches;
  `serve_engine_board.sh` did not until now), paths aside.
- A whole life off the board: `serve_r30.sh` with `HY4_SERVE_MOCK=1` (`serve_engine_board.sh` on the simulated
  mesh: no board, no lock) at 6 layers, behind the driver of the next life of record: the build, the start-up
  checks, two runs with a stand-in client, the stop on one SIGTERM. The simulated mesh executes nothing, so no text
  is judged there.
- Not checked: a build on the board from these scripts; the client itself (AIPerf was not started).

## Not carried over from r29's life
- Its driver ran checks between the server's start and the first run (a conversation crossing a frame boundary,
  retrieval requests, the same texts with and without verify blocks, the texts with rows parked, and a retrieval
  pair after the grid change) and the six GPQA questions behind the last run. They need scripts that are not in
  this tree; they do not change the server's state for the runs.
- That life's prefill weight cache was a root of its own, built with the draft layer's level
  (`HY4_PROMPT_ENTRIES=1`).
