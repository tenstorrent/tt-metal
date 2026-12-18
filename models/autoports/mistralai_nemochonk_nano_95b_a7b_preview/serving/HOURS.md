# Hours: serving setup agent

| item | start (UTC) | end (UTC) | note |
|---|---|---|---|
| read skills/plugin docs, install stack | 2026-12-18 02:26 | 02:35 | install script ran ~6 min (vllm sdist build) |
| stand-in selection (K2 failed, Llama via mirror) | 02:32 | 02:55 | K2 download 3 min + failed start; Llama weights 3 min |
| stub adapter, config adaptation, parsers, API tests on our tokenizer | 02:33 | 03:15 | device-free (fake ttnn) |
| bench / probe / serve scripts, README | 02:45 | see end | |
| Llama stand-in device job (chat, 128/128, API tests) | queued 02:53 | see end | waited on the device lock behind other jobs |
