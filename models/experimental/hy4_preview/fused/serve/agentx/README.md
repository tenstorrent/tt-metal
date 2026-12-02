# AgentX with 8 users: the run of record, to run again

What started and drove the AgentX runs of 2026-11-29 ("r21") on one Blackhole Galaxy, through the server of this
tree (`server.py --engine board`, not vLLM). The code of that run is in this tree; this folder adds the launch
configuration and the two inputs that were not in any branch.

| run | rows kept for short answers | per user (tokens/s) | E2E (tokens/s/user) | first token, p50 | requests |
|---|---|---|---|---|---|
| a | 5 rows, answers of at most 256 tokens, 2 s | 73.39 | 44.62 | 1.01 s | 163 |
| b (control, same server life) | off | 65.85 | 41.35 | 1.10 s | 165 |
| c | as a | 72.18 | 42.77 | 1.06 s | 159 |

Averages of the client's own table (`agentx/profile_export_console.txt`: "Output Token Throughput Per User", "E2E
Output Token Throughput", "Time to First Token"). AgentX starts every conversation with a random id, so two runs
never send the same texts: compare averages, not requests.

## Files
| file | what |
|---|---|
| `serve_r21.sh` | starts the server: the model-build switches, the engine arguments, the start policy |
| `r21.env` | the 25 model-build switches of that server life (the 26th, `HY4_MLP2_PRE_TABLE`, is set by `serve_r21.sh`) |
| `run_r21.sh` | one run: the store cleared, the scheduler's settings through `/admin`, then the client |
| `agentx_client.sh` | the client command with every argument written out (no helper of another kit) |
| `prepare_mtp_shared.py` | writes the draft (MTP) layer's expert files in the shared order (needed) |
| `pre_table.pt`, `pre_table.py` | the pre-fetch guesses of the MLP half and how the file was made (optional) |

## What has to be on the host
`serve_engine_board.sh` takes the work area from `HY4_HOST_ROOT`: the python environment
(`$HY4_HOST_ROOT/hy4/tt-metal/python_env`), a tt-metal build (`HY4_KBUILD`, default
`$HY4_HOST_ROOT/hy4/kernel/tt-metal`), the checkpoint (`HY4_HF_MODEL`), the decode and prefill weight caches
(`HY4_DECODE_WEIGHT_CACHE`, `PREFILL_TTNN_CACHE`), the logs and the Galaxy lock.

### Expert files
All host only (the simulated mesh, no board). `serve_r21.sh` looks for them under
`$HY4_HOST_ROOT/hy4/kernel/weights` unless the variable is set.

| variable | default directory | what | made by |
|---|---|---|---|
| `HY4_MOE_STREAMS` | `moe` | the routed experts' streams, format 1 | `fused/moe/prepare.py` |
| `HY4_SHARED_STREAMS` | `moe_shared` | every MoE layer (1 .. 77) in the shared order, gate \| up and down: with shared layers the decode side reads every layer in that order | `fused/moe/prepare.py --order shared --kinds gate_up down --split tp8g4` |
| `HY4_MTP_STREAMS` | `moe_mtp` | the draft layer's experts, format 1 | `python -m models.experimental.hy4_preview.fused.mtp.weights --split tp8g4` |
| `HY4_MTP_SHARED_STREAMS` | `moe_mtp_shared` | the draft layer's experts in the shared order (5.3 GB) | `prepare_mtp_shared.py` here |

The last one is what a model with `draft_steps` and shared layers cannot be built without:

    TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml \
        python models/experimental/hy4_preview/fused/serve/agentx/prepare_mtp_shared.py \
        $HY4_HOST_ROOT/hy4/kernel/weights/moe_mtp_shared

`HY4_PROMPT_ENTRIES=1` (in `r21.env`) is a switch, not a file: the prefill stack also writes the draft layer's
entries of a prompt, so drafts are right from the first decode pass behind a prefill.

### The pre-fetch table (optional)
`HY4_MLP2_PRE=6` lets every chip fetch 6 expert slots before the router has run; `pre_table.pt` says which experts
to guess (pick counts of three recorded texts, `[78, 256]`). A wrong guess costs time, never correctness. Measured
on the MLP half alone: 185.1 -> 171.7 us a call at 8 single rows, nothing for blocks of 2 or 4. To run without it,
start with `EXTRA_ENV="HY4_MLP2_PRE=0"`.

### The client
AIPerf at the pin tt-inference-server uses for its agentic traces runs, in an environment of its own
(`AIPERF_PYTHON`). The arguments are those of tt-inference-server's AgentX configuration ("ci" shape: 900 s, 8
users) with one change: `--max-context-length 786432`, the longest context this server takes (the kit's value is
1048576). The tokenizer `tencent/Hy4-preview` and the public trace dataset are read through the caller's Hugging
Face variables.

## Running
    export HY4_HOST_ROOT=<work area>
    S=models/experimental/hy4_preview/fused/serve/agentx
    setsid nohup $S/serve_r21.sh agentx_r21 18760 > serve_r21.out 2>&1 &      # its pid is the server's
    # wait for: curl -o /dev/null -w '%{http_code}' http://127.0.0.1:18760/health  -> 200  (about 18 minutes;
    # watch the pid too: a failed build ends the process)
    AIPERF_PYTHON=<venv>/bin/python CPUS=24-31,56-63 $S/run_r21.sh agentx_r21_a 18760
    PARK=0 AIPERF_PYTHON=<venv>/bin/python CPUS=24-31,56-63 $S/run_r21.sh agentx_r21_b 18760    # the control
    kill -TERM <server pid>                                                    # once; never kill -9

A run takes about 25 minutes (warm-up, then 900 s). The server holds the Galaxy for its whole life.

What the server should log while it builds (`$HY4_HOST_ROOT/hy4/logs/agentx_r21.log`), from the run of record:
`pool allocated: 374 frames`, `workbench 96 frames (786432 positions), pool 374 frames (3063808 positions)`,
`engine built in 593 s`. A smaller pool means less free DRAM beside the two programs than that host had.

## What a run sets (run a)
| setting | value | how |
|---|---|---|
| layers, longest context | 78, 786,432 positions | `--engine-arg` |
| shared expert layers | 1 .. 45 (one copy of the routed experts for both programs) | `--engine-arg shared_layers` |
| drafts | 2 draft steps, verify blocks of up to 4 rows, block rule "short" | `--engine-arg draft_steps=2`, `/admin/block_max?value=4` |
| scheduler | policy guard: no prefill pass while an answer of at most 256 tokens decodes, or after 7 s; shortest prefill first; at most 8 prefill passes in a row | `/admin/policy?name=guard&k=256&max_wait_s=7&queue=sjf`, `--set prefill_cap=8` |
| prefill grid | 512 | `/admin/model?prefill_grid=512` |
| rows for short answers | 5 rows, at most 256 tokens, 2 s | `/admin/model?park_rows=5&park_short=256&park_max_s=2` |
| the host's wait for a pass | spin, share 0.9, margin 1.0 ms | `/admin/model?spin_wait=1&spin_share=0.9&spin_margin_ms=1.0` |
| model build | `r21.env`, `HY4_DM_PACK=1` | environment |

## Not carried over from the run of record
- Its driver ran checks between the server's start and the first run (a conversation crossing a frame boundary,
  retrieval requests, the same texts with and without verify blocks, the texts with rows parked, and a retrieval
  pair after the grid change) and GPQA behind the last run. They need scripts that are not in this tree; they do
  not change the server's state for the runs.
- That life's prefill weight cache was a root of its own, built with the draft layer's level
  (`HY4_PROMPT_ENTRIES=1`). Point `PREFILL_TTNN_CACHE` at a root built with the same switches.
- The scripts here are a transcription of that life's launcher and driver; they were checked against a stub server
  and the simulated mesh, and have not themselves started a server on a board.
