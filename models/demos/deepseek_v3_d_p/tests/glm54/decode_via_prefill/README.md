# GLM-5.4 decode via prefill on SC4

Run this manual correctness test from an allocated four-Galaxy quad. Use a built tt-metal checkout and an activated Python environment shared at the same paths on all four hosts. Configure Open MPI for the allocation and set `HOSTS` to the four comma-separated hostnames. The launching host needs HTTPS access to Hugging Face.

```bash
bash models/demos/deepseek_v3_d_p/tests/glm54/decode_via_prefill/run.sh
```

The script prints each answer as it finishes, then a readable transcript and `PASS` after verification. It asks for the capitals of France and Japan and then asks the literal question “What is the capital of Paris?” The first two answers must be Paris and Tokyo. The free-form third answer must mention France. The expected answers are checked only after inference.

## Configuration

| Variable | Default |
| --- | --- |
| `GLM54_HF_MODEL` | `/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-Cache/checkpoint-cd20088d` |
| `PREFILL_TTNN_CACHE` | `/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-Cache/GLM-5.4-Cache-prefill` |
| `GLM54_OUTPUT` | `generated/glm54-capitals` in the checkout, writable and shared across all ranks |
| `PREFILL_TCP_INTERFACE` | `ens5f0np0` |

Use the published revision pinned in `prepare_reference.py` and its prepared 8×4 cache. Each run gets a fresh directory containing the log, per-rank records, saved first-step tensors, top-five logits per step, answers and `summary.json`. Keep this directory private. The runtime and the verifier rely on Python assertions.

## How it works

1. Render the released chat template with an empty thinking section. Tokenize the full prefix and pad it to a single 5,120-token chunk. The real length determines which logits to read.
2. Run the prefill runner eagerly with tracing and MTP disabled. Enable the full final layer. Four 8×4 meshes execute 26, 28, 28 and 24 layer passes. The middle two stages run the loop twice with the normal device-to-device handoff.
3. Apply final RMSNorm on the last Galaxy. Take the final real token at position `n - 1` and project it through the released LM head in FP32 on the host.
4. Publish the greedy token ID through a shared file and synchronize the ranks. Append the ID and rerun the entire prefix from position zero. Stop on a configured end token. Hitting 80 steps without one fails the test. This exercises prefill correctness. It does not benchmark incremental decode or KV reuse across generation steps.

The launcher compares all 282 cache source hashes to Hugging Face metadata and independently downloads the two BF16 projections and biases. Each rank checks the checkpoint generation against the cache. Both synthetic factories raise during inference. The two middle stages capture live gate inputs and outputs. Across all real tokens, the maximum absolute β error against the release must be below 0.01 and the four tensor-parallel copies must agree. After inference a separate CPU process compares the saved first-step activations to the old seeded projections. The verifier also checks all 106 layer completions on every step and replays the first logits of each answer from the checkpoint.
