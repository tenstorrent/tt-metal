# GLM-5.4 chat on one Galaxy

This private demo serves a browser at `/` and implements the text-only subset of OpenAI Chat Completions. It runs the GLM-5.4 graph with GLM-5.3 FP8 weights and synthetic damp gates. Treat answers as experimental.

The browser sends the conversation on each turn. The local gateway formats the GLM prompt with thinking closed. For each new token it sends the entire token list to one resident worker over a private Unix socket. TT-DGen admits the request and the traced prefill runner executes both passes. After the forward, host RMSNorm and the LM head select the greedy token. The worker checks the slot, start, length and TT-DGen completion before returning the token. No TT-Blaze decoder or KV migration runs here.

The separate short-prompt serving test exercises 64-token prefix hits. Arbitrary conversations can outlive the 128-row window, so this demo disables prefix indexing and requires a zero start. That avoids rewinding to a prefix for which the required history is gone. Each token costs a new prefill.

## Connect

The gateway listens only on a mode 0600 Unix socket inside your mode 0700 directory. It has no web port on the Galaxy. The browser uses a local HTTP address. SSH encrypts the connection between your computer and the Galaxy. Keep the access key private.

On your computer, use the Galaxy SSH host whose host key you already verified. Replace the socket path below with the absolute path from your worker setup.

```bash
ssh -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8765:/absolute/path/to/private-directory/browser.sock <galaxy-host>
```

Keep that session open. In its remote shell, read the key with `cat /absolute/path/to/private-directory/api-key`. Open [the chat](http://127.0.0.1:8765/) in a private browser window on your computer. Use the username \`glm\` and the access key as the password. Decline password saving. Authentication covers the page, static files, health check and model APIs. **New chat** clears the conversation. Browsers can cache HTTP credentials, so close all private windows before exiting SSH. Keep the forward bound to 127.0.0.1.

| Request | Result |
| --- | --- |
| `GET /health` | Worker status over the private socket |
| `GET /v1/models` | Authenticated list containing `glm-5.4-preview` |
| `POST /v1/chat/completions` | Authenticated JSON or server-sent events ending in `[DONE]` |

Use `Authorization: Bearer <key>`. Send a list of text messages with system, user or assistant roles ending in a user message. Use `temperature=0`, `n=1`, `top_p=1` or omit these parameters. The default output budget is 96 tokens. Set either `max_tokens` or `max_completion_tokens` to 1–256. The conversation and reserved output must fit 5,120 tokens, 128 messages and a 64 KiB request. Use `stream=true` and optionally `stream_options={"include_usage":true}`. A concurrent generation gets HTTP 429. Retry after the first finishes.

For the command-line example on your computer, keep the same SSH session open. Install `openai` and `httpx`, then run `python client.py "What is the capital of France?"`. It prompts for the key or reads `GLM54_KEY`. The browser's **API** button also shows a Python example.

## Start the resident worker

Use a reserved 8×4 Blackhole Galaxy with the built tt-metal environment, cached weights, and the TT-DGen device binding required by `test_glm54_serving.py`. Check your reservation and device availability before starting. Run from the tt-metal root. Use an independent private state directory for this run and keep it outside the checkout.

```bash
umask 077
export GLM54_SERVER_DIR="$(mktemp -d "$HOME/.glm54-chat.XXXXXXXX")"
openssl rand -hex 32 > "$GLM54_SERVER_DIR/api-key"
echo "$GLM54_SERVER_DIR"

source python_env/bin/activate
export TT_METAL_HOME="$PWD" TT_METAL_RUNTIME_ROOT="$PWD" MESH_DEVICE=TG
export PYTHONPATH="$PWD:$PWD/ttnn:$PWD/tools:$PWD/tt_metal/tt-llk/tools/python"
export LD_LIBRARY_PATH="$PWD/build/lib:${LD_LIBRARY_PATH:-}"
export PREFILL_MODEL=glm_5_4 PREFILL_USE_TRACE=1 PREFILL_LAYER_ACK_D2H=1
export PREFILL_CHUNK_SIZE=5120 PREFILL_NUM_USERS=2 PREFILL_MAX_SEQ_LEN=40960
export TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0 TT_METAL_OPERATION_TIMEOUT_SECONDS=180
# Set GLM53_HF_MODEL to the checkpoint and DGEN_PYTHON to the interpreter with tt_engine.
# Set DGEN_ROOT for a binding built in place.
mpirun --bind-to none --mca btl self --mca oob_tcp_if_include lo -np 1 bash scripts/run_safe_pytest.sh --skip-if-busy --run-all \
  'models/demos/deepseek_v3_d_p/tests/glm54/test_glm54_serving.py::test_glm54_chat_server[blackhole-torus-xy-8x4]' -s -vv
```

The worker holds the device lock until stopped. It checks for Paris on startup and every 30 minutes between requests. Wait for `GLM54 worker ready`. Keep the worker under reservation supervision. Have that supervisor create the stop file when the allocation ends or the worker exits.

## Start the private gateway

In another terminal set the same `GLM54_SERVER_DIR` and `GLM53_HF_MODEL`. Leave `GLM54_BIND` unset. Run one gateway process. Use a separate Python 3.12 environment for its dependencies.

```bash
demo=models/demos/deepseek_v3_d_p/demo/glm54_chat
uv venv --python 3.12 "$GLM54_SERVER_DIR/api"
uv pip install --python "$GLM54_SERVER_DIR/api/bin/python" -r "$demo/requirements.txt"
"$GLM54_SERVER_DIR/api/bin/python" -I "$demo/server.py"
```

The gateway creates `browser.sock` next to the worker's `worker.sock`. This socket controls web access. MPI and profiling tools have their own sockets. Check their configuration independently and keep them loopback-only for this single-host setup. To revoke the key without reloading the model, atomically replace `api-key` with a fresh random value. A generation already admitted can finish.

Stop both processes with `touch "$GLM54_SERVER_DIR/stop"`. Allow the worker to finish its current forward and the safe pytest wrapper to release the device lock before releasing the reservation.
