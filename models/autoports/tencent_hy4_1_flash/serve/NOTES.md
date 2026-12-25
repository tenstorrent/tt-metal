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
| `accounting` | host-sampled share, cached tokens, preemptions, host gap over a run |
| `api_tests.sh` | the 22 API parameter tests, thinking off in the test requests only |

`tests/test_vllm_adapter.py`: the adapter without vLLM, and the stand-in catching deliberately broken rules.

## Things to know

- Importing the plugin (or vLLM with it) imports ttnn, and the real ttnn opens the boards. Host-only scripts must put
  `serve/host_ttnn` first on `sys.path`; `tools` and the adapter tests do so themselves.
- vLLM treats `seed=-1` as no seed.
- With 16 slots taken, a new request waits; nothing preempts a running request to admit it.

## Plugin changes

None.
