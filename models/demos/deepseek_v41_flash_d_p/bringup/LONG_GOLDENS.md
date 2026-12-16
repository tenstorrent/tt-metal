# DeepSeek-V4.1-Flash: long-history CPU goldens (layers 0-2)

Owner 2026-12-16. Context for anyone running these goldens on another machine.

## Why

- The CPU golden (full-precision reference) exists only up to 56,320 tokens (`s56320_c5120`, all 40 layers). A full
  40-layer golden at 1M would take days of CPU.
- The model's long-history paths only switch on at long history:
  - **block top-k**: the indexer pre-selects key blocks above a key-count threshold that depends on the path
    (`BSEL_MIN_AUTO` in `tt/indexer.py`). Layer 2 compresses 2 tokens into a key, so:
    - single request: 262,144 keys = 524,288 tokens;
    - packed chunk: 196,608 keys, ~393k tokens;
  - **the gather engine**: the device-side history transfer. A packed chunk uses it when its longest request
    history is >= 393,216 tokens, or when >= 4 requests are each >= 229,376. A single 8192-token request uses it
    from 917,504.
  - **sparse attention over a long gathered history.**
- Until now these paths were checked only two ways, and neither is against the truth at a real long history:
  - forced on at 51k against the golden;
  - off-vs-on self-consistency at 262k and 1M.
- Layers 0-2 are enough to reach them: layer 2 is the first KV / index source. Its block top-k, its history
  transfers and its sparse attention over the whole history are exactly the long-history paths. Three layers cost
  about 3/40 of the full model a chunk, so a 512k golden takes hours, not days.

## What exists

| Item | Detail |
|---|---|
| Rung `s524288_l02` (spec ladder) | 512k history; layers 0, 1, 2; 64 chunks of 8192; text `agentic_cc` (38 real Claude Code sessions, 1,076,193 tokens; never a repeated text); `test_chunk: true` (8192 for this test rung only; `serving.max_chunk` stays 5120). Dumps: the last chunk's layer outputs (and layer 0's input), the final state of every layer. |
| Rung `s16384_l02` | The same form over 2 chunks: a smoke. |
| Golden tooling (`models/demos/common/bringup/reference/`) | `generate_golden.py`: a rung may set its own `layers`, its `text`, and `layer0_input: dumped` (saves ~54 GB at 512k). `drift.py`: for a plain layer range from 0, the accuracy margin is read from the official golden instead of a third CPU pass. |
| Script `bringup/ledgers/galaxy_8x4-full/results/GL.1_golden.sh` | Runs both passes concurrently, then `--set` (drift) and the node-local mirror sync. |
| Device test `tests/packed/test_long_golden_l02.py` | One request, single path (1x8k), layers 0-2. 64 chunks from 0 on the device, building its own history. Compares the last chunk's layer outputs and every state (window rings, layer 2's compressed KV, index keys, top-k ids over every position) with the golden, within calib x the official reference's drift. |

The two passes are:
- **native**: fp32, the target;
- **official**: bf16, the reference's shipped arithmetic, which gives the margin for the limits.

## How the device test checks the long paths

- **`LG_PATHS=forced` (default).** At 512k a single request does not reach the shipped thresholds: block top-k
  needs position 524,288 at layer 2's ratio, and the single gather engine needs 917,504. So the test forces block
  top-k on every eligible indexer call and the gather engine at every history, and asserts that both ran. Both are
  exact (block top-k up to score ties; the engine only moves data), so the golden judges them.
- **`LG_PATHS=served`** runs the gate's environment as is. At 1M the thresholds choose both paths.
- **Not covered: packed chunks (4x2k, 8x1k).** A 4x2k chunk at 512k a request takes the engine and block top-k
  without forcing (longest >= 393,216). Covering it needs a golden with four requests, each with its own 512k
  history: about 4x the CPU work, unless the requests share one history prefix. Not built yet.

## Running it

```
RUNG=s524288_l02 bash models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/GL.1_golden.sh
```

- **Threads: keep 16 per pass.** The reference's fp32 sums depend on the thread count (DS41-241), so every pass of
  one golden must run with the same count. A bigger machine helps by running more passes or rungs at once (e.g.
  512k and 1M, native and official: four 16-thread processes), not more threads a pass.
- **Core pinning.** The script pins the two passes with `taskset -c 0-15,32-47` and `16-31,48-63`. That is the
  32-core / 64-thread EPYC 9354P layout of the Galaxy hosts (physical core n has SMT sibling n+32). Adjust it to the
  machine's topology.
- **Inputs it needs:**
  - this repo at this commit, with `python_env`;
  - the HF checkpoint at revision `5254448103b6254fc646dacbca1cbbf20e9216c1` (`paths.art`/`hf_full`; only layers
    0-2 are read, but the loader opens the checkpoint);
  - the `agentic_cc` text (`reference/texts.py`; cached at `$ART/input/texts/agentic_cc.json`, built from
    nvidia/Open-SWE-Traces).
- **Output.** Under `paths.golden`: `s524288_c8192/` and `s524288_c8192-official/`. Copy both to the shared golden
  path that the Galaxy's mirror syncs from, then run
  `python -m models.demos.common.bringup.reference.golden sync --spec <spec> --rung s524288_l02` on the Galaxy.

Cost (Galaxy host, 2 x 16 threads, concurrent). The per-chunk time grows with the history (layer 2's indexer scores
every earlier key):

| Rung | CPU time | Basis | Disk |
|---|---|---|---|
| smoke | 83 s a chunk (native), 98 s (official) | measured | measured 2.8 + 1.4 GB |
| 512k | 2.23 h, both passes (native 8044 s, official 8030 s) | measured; the chunk time grows from 83-98 s at the start to 168-174 s near 500k | measured 4.3 + 2.7 GB |
| 1M (`s1040384`, 127 chunks; still to be added) | ~6 h, both passes | estimate: the 512k growth extended linearly to ~255 s a chunk at 1M | ~10.6 GB (estimate) |

Host RAM: about 20-30 GB a pass.

## Next

1. 512k: generate the golden (task GL.2), then run the device test (GL.3).
2. If 512k passes: a 1M rung of the same form.
3. Possibly a packed (4x2k) variant, so the shipped thresholds trigger the paths without forcing.
