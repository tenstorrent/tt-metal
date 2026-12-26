# Serving notes

Interface and decisions: `CONTRACT.md`.

## Start, check, stop

```
serve/launch_server.sh                      # the device model, inside tools/djob.sh (holds the device queue)
serve/launch_server.sh --fake               # the stand-in backend, host only, no board opened
serve/launch_server.sh --fake-device        # the stand-in, but the plugin opens the real mesh (through djob.sh)
serve/stop_server.sh --port 8000            # clean stop: the plugin closes the mesh, no reset
```

Every flag and environment variable is set in `serve/vllm_main.py` and printed at the top of the server log. Block size,
chunk size, slots and context come from the backend's plan. `--interleave P,D` sets prefill and decode steps while a
prompt waits. Every request and full reply is in the server log (`--enable-log-requests --enable-log-outputs`).

Run from the tt-metal root as `python -m models.autoports.tencent_hy4_1_flash.serve.checks.<name> --port N`:

| Check | Question |
|---|---|
| `identity` | tokenizer, template, stop id, default sampling and default thinking are the snapshot's |
| `tools` | the hy_v4 parsers and the forced-call grammar read what the template writes (no server needed) |
| `determinism` | alone = batched, session reuse = cold prefill; `--save` / `--against` an accepted run |
| `stress` | slot reuse, shared prefixes, preemption, aborts, host/device sampling switches |
| `speed` | 128/128 for one user; `--mode ttft` for cold time to first token by length |
| `mixed_load` | `--case arrivals` (headline) and `--case closed` |
| `penalties` | stand-in only: penalized greedy replies equal the definition, token for token |
| `accounting` | host-sampled share, cached tokens, preemptions, host gap over a run |
| `api_tests.sh` | the 22 API parameter tests, thinking off in the test requests only |

`tests/test_vllm_adapter.py`: the adapter without vLLM, and the stand-in catching deliberately broken rules.

## Things to know

- Importing the plugin (or vLLM with it) imports ttnn, and the real ttnn opens the boards. Host-only scripts must put
  `serve/host_ttnn` first on `sys.path`; `tools` and the adapter tests do so themselves.
- **One torch thread in the server** (`OMP_NUM_THREADS=1`, the launcher's default). Host time at a switch from prefill
  to decode, stand-in, 16 users, on this shared host: 7 ms with 1 or 2 threads, 13 with 4, 23 with 8. Full host sampling
  (top_p, 16 users) gains about 20% with 4 threads; the card's sampling never takes that path.
- **Stop only with `stop_server.sh`.** With vLLM's default `--shutdown-timeout 0` the engine is killed before the plugin
  closes the mesh, and djob.sh still sees rc 0. The timeout is now 100 s; vLLM then waits for running requests, so the
  script aborts them first (`/pause?mode=abort&clear_cache=false`; without `clear_cache=false` the call fails, because the
  plugin's worker has no `reset_encoder_cache`).
- vLLM treats `seed=-1` as no seed.
- With 16 slots taken, a new request waits; nothing preempts a running request to admit it.

## Stand-in results (what they do and do not show)

The stand-in's text is random words and its times are parameters, so its speeds say nothing about the model. It shows
that scheduling, prefix reuse, preemption, async decode and sampling routes keep the invariants of CONTRACT.md section 9.

API tests on the stand-in, two full runs: 21 of 22, then 19 of 22. All must pass on the real model; none is waived.

- `test_coherence_verbatim_echo` fails every time: it needs a model that can repeat a sentence.
- `test_penalties[repetition_penalty-1.5-*]` (two prompts) passes in some runs and fails in others with the same code.
  It compares word statistics of random text at temperature 0.1, and its unpenalized baseline changes from run to run
  because of the sampling route (next section). `checks/penalties.py` tests the penalties exactly instead: greedy replies
  equal the penalty's definition, token for token, alone and 16 at once.

## Known limit: a seeded reply can depend on the other users

One step has one sampler. If any row needs the host (a penalty, top_p, top_k, logprobs, forced grammar), the whole batch
is sampled on the host, and the host draws other random numbers than the device sampler. So a request with a seed and no
such setting gives the same reply alone or among similar requests, but another reply if a host-sampled request runs beside
it (measured on the stand-in: 5 of 5 seeds differ within 20 tokens). Greedy replies are not affected. The plugin's ways out:

- `device_seeded_companions`: seeded rows keep the device's draw during a host step. Needs more from the device backend.
- `seeded_sampling_policy: host`: seeded requests always on the host, which slows every user while one is running.

Neither is on.

## Plugin changes

None.
