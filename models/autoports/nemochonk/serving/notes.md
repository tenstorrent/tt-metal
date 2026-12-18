# Serving work log

All times UTC on 2026-12-18. All CPU runs disable the TT platform entry point. Parent agent owns device runs and commits.

| Work | Estimate (agent h) | Started | Actual (agent h) |
|---|---:|---|---:|
| Inspect contract and pinned stack | 0.10 | 01:12:30 | 0.03 |
| CPU config, tokenizer, registration and launch command | 0.25 | 01:14:02 | 0.07 |
| CPU random backend and protocol tests | 0.25 | 01:18:10 | 0.04 |
| Full vocabulary min_p routing in plugin and host tests | 0.30 | 01:20:35 | 0.044 |
| Full vocabulary sampler kernels, CPU and device probes | 2.5 | 01:23:14 | in progress |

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

## Full vocabulary sampling

Plugin commit 40de5ec0aedd42e04a43142c5f3d6008f605cce7. Opt-in via the existing device_sampler_full_vocab flag. During decode it snapshots min_p by row from vLLM's processor after batch changes. It keeps host routing for other processors, bounded stochastic top_k or top_p, logprobs and unsupported penalties. All existing in-tree models lacked the flag. No extra plugin setting. Seven files changed under the plugin, including src/vllm_tt_plugin/{async_decode,input_batch,model_input,model_runner}.py, docs/MODEL_{CAPABILITIES,EXECUTION}.md and tests/test_decode_reload_contract.py.

Host tests used the plugin tests/host-stubs path. Pre-commit passed. 175 passed in decode reload, top-k routing, lane model runner, unbounded sampling, host temperature and seeded policy tests. An earlier overlapping run with test_model_runner.py saw 151 pass and 3 failures. All three structured decode lane tests fail at test_model_runner.py:631. Commit d542ea0 already calls TTLaneInputBatch(kernel_block_sizes=...) there but its input_batch.py:905 signature omits this argument. No changes made to those tests.

Parent-run serving.check_server validation at 0b4275bf3c (.work/1797557065-0b4275bf3c/output.log) passed all stand-in probes with 10 simultaneous users, page changes, 128-token chunking and async overlap. Registration appeared in API and EngineCore. Stats record 27 prefill calls and 372 decode calls of which 188 used the vLLM host sampler. The rest exercised the random model's CPU simulation of device feedback, not physical TT sampling. vLLM's default shutdown_timeout=0 force killed EngineCore. Set --shutdown-timeout 45 for clean teardown in future runs.

### Sampler design and bound

The device sampler removes a full vocabulary readback of 1,048,576 bytes per user per step, a CPU softmax, random sampling and input reload. Its isolated cost must be smaller than that gap. For a standalone sampler reading one FP32 logit per token from DRAM, TP4, the DRAM floor is 65,536 × 4 B / 512 GB/s = 0.512 µs per user (8.192 µs at B16), excluding small control reads. If LM-head output resides in L1 there is no logits DRAM term. Two global maxima are required when min_p is active. Exchanging two payloads of 8 bytes per row rounded up to 64-byte boundaries gives 128–256 B per source per step. The generic collective floor from the kit is approximately 6 µs per invocation, so try the in-program GPT-OSS sender approach to overlap connection setup and logits scans. No matmul work. Measure the residual synchronization and arithmetic via the replay probe, in particular when min_p keeps most logits.

Plan a single program with 64 workers each retaining 1,024 FP32 logits per row in L1. A separate reducer gathers the local argmax, sends it over the ring, then broadcasts the threshold via NoC. Every retained token gets an independent Philox2x32-10 draw keyed by request seed, absolute device position and global token ID. Maximize logit + temperature × Gumbel(draw). A second ring exchange merges winners and retires the first exchange's receive slots. Greedy requests bypass random draws. Ties choose the lowest global ID. The reducer writes persistent token slots and increments each live position, which serves as the counter. No host RNG on steady steps.
