# strands-decider-2B (StrandsAgents/strands-decider-2B-qwen3.5-v1-2610) on one Blackhole chip

## Run the e2e test
```bash
source python_env/bin/activate
export TT_METAL_HOME=$PWD ARCH_NAME=blackhole
export TT_CACHE_PATH=$HOME/tt_cache/strands_agent

# QB2 (P300x2) only: open one of its 4 chips as a single P150
export TT_VISIBLE_DEVICES=0
export TT_MESH_GRAPH_DESC_PATH=$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0

pytest -sv models/demos/strands_agent/demo/text_demo.py
```

## Perf
Prefill replayed from ttnn traces for the 128, 256, 512, 1024, 2048 and 4096-token buckets (other buckets run eager), p50 of 5 runs after 2 warmups. One Blackhole chip of a QB2 (P300x2), 1x1 mesh.
B=32: one question repeated 32 times in one call, split into forwards of at most 8192 padded tokens. Throughput is 32 / B=32 latency.

| Prompt tokens | 128 | 256 | 512 | 1024 | 2048 | 4000 |
|---|---|---|---|---|---|---|
| B=1 latency (ms) | 10.3 | 12.8 | 17.0 | 25.9 | 44.5 | 82.1 |
| B=32 latency (ms) | 78.6 | 143.6 | 290.8 | 585.7 | 1167.4 | 2440.4 |
| Batch throughput (questions/s) | 407.2 | 222.9 | 110.0 | 54.6 | 27.4 | 13.1 |

```bash
pytest -sv models/demos/strands_agent/tests/test_perf.py
```

## FastAPI server
`models/demos/strands_agent/serve/` serves the upstream `POST /v1/systemone` API on 127.0.0.1 only, on one chip.
One device worker process batches the questions of concurrent requests into shared forwards; tokenization runs in the server process.

1. Install the server packages into `python_env` (tested with fastapi 0.162.0 and uvicorn 0.54.0):
   ```bash
   uv pip install fastapi "uvicorn[standard]"
   ```
2. With the environment from [Run the e2e test](#run-the-e2e-test) set, start the server:
   ```bash
   python -m models.demos.strands_agent.serve.server --port 8000
   ```
   The defaults give the best measured performance; `--help` lists the other options.
   The first start downloads `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610` and `Qwen/Qwen3.5-2B-Base` from Hugging Face
   and converts the weights into `TT_CACHE_PATH`, so it takes longer. Later starts are ready in about 22 s.
   After the first download, `HF_HUB_OFFLINE=1` runs without network. `STRANDS_DECIDER_MODEL` and `HF_MODEL` select local checkpoint dirs.
3. Wait until the log prints `model ready after X s`. `GET /health` returns 503 `starting` until then, and 200 `"status": "ok"` after.
   ```bash
   curl -s localhost:8000/health
   ```
4. Send a request:
   ```bash
   curl -s localhost:8000/v1/systemone -H 'Content-Type: application/json' -d '{
     "state": "Help! My payouts have been failing for 3 days!",
     "questions": {"urgent": {"type": "noul", "instructions": "Does this convey urgency?"}}
   }'
   ```
5. Stop the server with Ctrl+C. It closes the device before it exits.

### Endpoints
- `POST /v1/systemone`: `state` (str, dict or list), `questions`, optional `model` (ignored), `images` (must be empty).
  Returns `model`, `answers`, `usage`, `latency_ms`. 422 for bad questions or a prompt over the window (`--max-seq-len`, at most 4096 tokens: state plus longest question; nothing is truncated), 503 while starting or after a worker failure.
- `GET /health`: status and settings.
- `GET /metrics?reset=false`: request counts, percentiles (latency, encode, queue wait, device), batch size histograms (one count per batch).

### Benchmark and tests
`client.py` checks the answers and measures latency and throughput. The server does not need it; any HTTP client works.
```bash
# quick check: send the example requests and save the answers
python -m models.demos.strands_agent.serve.client --wait-ready 900 --save /tmp/answers.json
# load test: 3000 requests of 128 tokens, 128 in flight over 4 client processes; prints latency percentiles and req/s
python -m models.demos.strands_agent.serve.client --load 3000 --concurrency 128 --route --tokens 128 --procs 4
# server, batcher and warmup unit tests (CPU only)
pytest -q models/demos/strands_agent/serve/
```
`client.py --help` lists the other options (open-loop `--rate`, `--questions` per request).
