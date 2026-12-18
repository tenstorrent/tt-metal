# Hours: serving setup agent

| item | start (UTC) | end (UTC) | note |
|---|---|---|---|
| read skills/plugin docs, install stack | 2026-12-18 02:26 | 02:35 | install script ran ~6 min (vllm sdist build) |
| stand-in selection (K2 failed, Llama via mirror) | 02:32 | 02:55 | K2 download 3 min + failed start; Llama weights 3 min |
| stub adapter, config adaptation, parsers, API tests on our tokenizer | 02:33 | 03:15 | device-free (fake ttnn) |
| bench / probe / serve scripts, README | 02:45 | 03:25 | |
| Llama stand-in device job (chat, 128/128, API tests) | queued 02:53, ran 03:12:35 | 03:20:46 | 8 min on the boards (waited 19 min on the lock); first attempt (K2) 02:32-02:35 failed |

Total: 02:26 - 03:26 UTC = about 1.0 agent-hour.

# Hours: serving-sampling agent (device sampling under the card setup), 2026-12-18
| commit | repo | start (UTC) | end (UTC) | note |
|---|---|---|---|---|
| `5a7f4920cf5` TTSampling min_p; generator grammar trace + split forward/sample; adapter device-grammar contract (decode + prefill), min_p, stats | tt-metal | 07:18 | 07:48 | read docs/plugin/vLLM parser first (07:18-07:32) |
| `8b578be` plugin: TTSamplingParams.min_p, supports_device_min_p, deferred structured prefill (supports_device_grammar_prefill), 15 tests, docs | vllm-tt-plugin | 07:33 | 07:52 | host suite before/after: 9 pre-existing failures both ways |
| `d92202e2f7b` stub mirrors the device sampler; semantics check; card_sampling_check; test_sampler_card; smoke_real sampling; serve.sh snapshot | tt-metal | 07:40 | 07:56 | stub runs 07:45-07:55 |
| (this commit) README section, evidence in results/sampling | tt-metal | 07:56 | 08:20 | device job sampling_real: queued 07:56, ran 08:06:29-08:13:39 |

Total: 07:18 - 08:20 UTC = about 1.0 agent-hour (estimate was 7.5 h).

# Hours: serving-sampling follow-up (lead decision 08:21: unset top_k + min_p on device, bound watch, prefix + grammar, GPQA probe)
| commit | repo | start (UTC) | end (UTC) | estimate | note |
|---|---|---|---|---|---|
| `dde6333` supports_device_min_p_unset_top_k + routing tests + docs | vllm-tt-plugin | 08:21 | 08:30 | 1.0 h (with the counter) | host suite: 9 pre-existing failures, 2562 pass |
| `cde5f67830e` TTSampling bound watch; adapter/stub stats; card/nominp modes; prefix_grammar_check; gpqa_minp_probe; device test | tt-metal | 08:30 | 08:55 | (above) | stub runs 08:45-08:52; job minp_prefix queued 08:27, ran 08:32-09:00 (counters void, salt bug) |
| `b82d5540ee1` watch live rows only; unique salts; single-allowed-token check | tt-metal | 09:00 | 09:08 | - | job minp_prefix2 09:09-09:28 (prefix + grammar PASS) |
| `d6636cdb368` watch flags past the batch zeroed; test reproduces the replay case | tt-metal | 09:28 | 09:33 | - | job sampler_card3 09:57 (found the test bug) |
| `56f93fc0147` test re-uploads logits before a new mask | tt-metal | 10:00 | 10:02 | - | jobs sampler_card4 + minp_watch3 10:26-10:45 (46/46; counters clean) |
| (this commit) README follow-up + outside-folder note, evidence | tt-metal | 10:42 | 10:50 | 0.2 h | |

Total: 08:21 - 10:50 UTC = about 2.5 h wall, about 1.2 agent-hours of work (estimate 2.5 h); the rest was device-lock queueing.
