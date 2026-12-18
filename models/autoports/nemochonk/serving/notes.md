# Serving work log

All times UTC on 2026-12-18. All CPU runs disable the TT platform entry point. Parent agent owns device runs and commits.

| Work | Estimate (agent h) | Started | Actual (agent h) |
|---|---:|---|---:|
| Inspect contract and pinned stack | 0.10 | 01:12:30 | 0.03 |
| CPU config, tokenizer, registration and launch command | 0.25 | 01:14:02 | 0.07 |
| CPU random backend and protocol tests | 0.25 | 01:18:10 | 0.04 |
| Full vocabulary min_p routing in plugin and host tests | 0.30 | 01:20:35 | in progress |
| Full vocabulary sampler kernels, CPU and device probes | 2.5 | pending | pending |

Only token KV is visible to vLLM. The GDP recurrent and convolution states must move with the request, including host-sampling transitions. Keep prefix caching off until the model can restore a matching snapshot. Use preserve_prefill_state_slots, decode reload protocol v1, asynchronous decode and one attention KV group.

The card specifies temperature 1, top_p 1 and min_p 0.005. The pinned plugin routes active min_p to the host. The stock TT sampler cannot implement that distribution via top_k 32. Keep the recipe intact for scoring and measure host sampling. Greedy latency probes should explicitly request min_p 0.

The pinned Mistral config parser assumes shared experts imply Mistral Large 3 with llama_4_scaling. This model has shared experts and a null scaling field. Supply a separate text-only HF config for vLLM shape discovery, while loading the checkpoint and Mistral tokenizer from the original snapshot.

The config parser first rejects qscheme_act BLOCK. vLLM also calls get_config(tokenizer), even with --hf-config-path set. The final launcher creates a temporary directory with symlinks to text/config.json and the original tekken.json for both --model and --tokenizer. NEMO_MODEL_PATH still names the weight snapshot. The model_type llama entry is a schema for the generic text dimensions, never a weight loader or forward path. A bare architecture in TT_MODEL_CLASS_OVERRIDES registers it under both the bare and TT-prefixed names before vLLM inspects it. Registry inspection requires the vllm_config constructor keyword.

CPU check_stack passed at 01:18:04. It used actual vLLM engine config creation with TTPlatform explicitly set, automatic discovery disabled, and the real V15 tokenizer. Low, high and max encode distinct prompts. Chunked prefill was enabled with 2048 tokens and async scheduling was accepted. No device opened.

Run from the active tt-metal checkout with the pinned python_env. Both commands below use CPU only.

```
python -B -m models.autoports.nemochonk.serving.check_stack
python -B -m unittest models.autoports.nemochonk.serving.test_adapter -v
```

Four protocol tests passed, covering mixed masks and unaligned resume, discarded history, stale async input and a page-only change, readback after the next step, host sampling, full-width state compaction with padding, and seeded and unseeded streams. The model in standin.py is for scheduler checks only. Its random weights produce printable ASCII. No TT measurements are implied.

Run the next launch through the device job queue only. Even the CPU stand-in uses a real TT worker in vLLM. Run the probe once the server is healthy.

```
python -m models.autoports.nemochonk.serving.launch --standin --context 4096 --users 16 --kv-tokens 16384 --chunk 128 --port 8187 --stats /tmp/nemochonk-standin.jsonl
python -m models.autoports.nemochonk.serving.probe_standin
```

The --stats file appends one JSON object per forward. Filter step=decode and average host for the host sampling fraction. end_ns - start_ns is CPU call time, which excludes deferred device work. For prefill, sum ends minus starts to obtain actual processed token count.
