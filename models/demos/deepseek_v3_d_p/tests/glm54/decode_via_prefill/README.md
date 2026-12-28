# GLM-5.4 decode via prefill on SC4

Run this manual correctness test from an allocated four-Galaxy quad. Use a built tt-metal checkout and an activated Python environment shared at the same paths on all four hosts. Configure Open MPI for the allocation and set `HOSTS` to the four comma-separated hostnames. The launching host needs HTTPS access to Hugging Face.

```bash
bash models/demos/deepseek_v3_d_p/tests/glm54/decode_via_prefill/run.sh
```

By default the script asks “What is the capital of Paris?” and prints the model’s answer and timings. Use `run.sh --all` for all four prompts: France, Japan, Paris and a prompt of about 12k tokens that asks for a number stated near its start. The one-word answers must be Paris, Tokyo and that number. The free-form Paris answer must mention France. The expected answers are checked only after inference.

Use `run.sh --long` for seven public needle-in-a-haystack prompts of about 31k to 125k tokens: two [BABILong](https://huggingface.co/datasets/RMT-team/babilong) `qa1` samples at each of 32k, 64k and 128k (“Where is Mary?”) and one [InfiniteBench](https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench) passkey. `fetch_needles.py` downloads them at pinned revisions. The model itself can miss a needle, so compare a wrong answer with the other placement before suspecting the implementation. All records are written before the run fails on it.

Add `--pingpong` to run the balanced eight-stage 4×4 placement instead of the four 8×4 stages.

## Timing

Each generated token costs one prefill of the whole prefix. The first reported time sums those passes for visible output tokens. The second includes the additional pass that produces the stop token. On SC4 a monotonic clock on rank 0 starts before the input is staged and stops at a barrier after rank 3 synchronizes final RMSNorm. On the ping-pong stages it stops when rank 0 reads the token, so it includes the host LM head. These times include device handoffs, eager dispatch and synchronization. They exclude checkpoint loading, model warmup, the host LM head and token feedback. The generation time additionally includes tokenization, CPU logits, feedback, stopping and detokenization.

These are serial, eager prefill times. SC4 performance CI measures traced, pipelined stage work with layer acknowledgments. The numbers are not directly comparable. Per-pass timings are in `evidence-0.jsonl` under `prefill`.

## Configuration

| Variable | Default |
| --- | --- |
| `GLM54_HF_MODEL` | `/mnt/weka/model-weights/llm/zai-org/GLM-5.4-BF16` |
| `PREFILL_TTNN_CACHE` | `/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-BF16-Cache/GLM-5.4-BF16-Cache-prefill` |
| `GLM54_OUTPUT` | `generated/glm54-capitals` in the checkout, writable and shared across all ranks |
| `PREFILL_TCP_INTERFACE` | `ens5f0np0` |

Use a published revision pinned in `prepare_reference.py` (BF16 or MXFP8) and its prepared 8×4 or 4×4 cache. Each run gets a fresh directory containing the log, per-rank records, saved first-step tensors, top-five logits per step, answers and `summary.json`. Keep this directory private. The runtime and the verifier rely on Python assertions.

## How it works

1. Render the released chat template with an empty thinking section. Tokenize the full prefix, split it into chunks (5,120 tokens on 8×4, 2,560 on 4×4) and pad the last one. The real length determines which logits to read.
2. Run the prefill runner eagerly with tracing and MTP disabled. Enable the full final layer. On SC4 four 8×4 meshes execute 26, 28, 28 and 24 layer passes, and the middle two hold one loop pass each. With `--pingpong` the runner's own streamed visit loop serves the chunks, including the loop return through host memory. Only the producer and the terminal output are replaced (`visits.py`).
3. Apply final RMSNorm on the last Galaxy. Take the final real token at position `n - 1` and project it through the released LM head in FP32 on the host.
4. Publish the greedy token ID through a shared file and synchronize the ranks. Append the ID and rerun the entire prefix from position zero. Stop on a configured end token. Hitting 80 steps without one fails the test. This exercises prefill correctness. It does not benchmark incremental decode or KV reuse across generation steps.

The launcher compares all 282 cache source hashes to Hugging Face metadata and independently downloads the two BF16 projections and biases. Each rank checks the checkpoint generation against the cache. Each rank compares the loaded projections and biases byte for byte against the download before generation. Calling either synthetic gate factory aborts the run. During generation the gates run entirely on device without reading their inputs or outputs back to the host. The verifier also checks all 106 layer completions of every chunk on every step and replays the first logits of each answer from the checkpoint.
