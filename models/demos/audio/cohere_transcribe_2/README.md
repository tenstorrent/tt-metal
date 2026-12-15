# Cohere Transcribe 2 Nano on one Blackhole processor

This branch serves [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(speech to text) on one Tenstorrent Blackhole processor with a custom serving engine: its own small HTTP
server and a continuous-batching device loop, written against TT-NN with custom device kernels. It does not
use vLLM. Published result: 10,372x real time, with 128 long recordings sent at once.

Benchmark client, data preparation and the other configurations: see the `zni/cohere-transcribe-2` branch.

## Layout

```
models/demos/audio/cohere_transcribe_2/
  ct2/
    config.py        model configuration from config.json / generation_config.json
    weights.py       loads model.safetensors and checks every tensor against the configuration
    frontend.py      audio loading, chunking of long audio, log-mel features, prompt, tokenizer, joining of chunk texts
    model.py         encoder and decoder on the device, length buckets, traces
    tt/
      encoder.py     batched FastConformer encoder (traced)
      decoder.py     batched Transformer decoder with a paged cross-attention KV pool (traced)
      ops.py         device helpers (compute kernel configs, linear, RMSNorm)
      consume.py     hands each checkpoint tensor to the model exactly once
      kernels_op.py  Python wrappers that run the custom kernels through ttnn.generic_op
      kernels/       the custom device kernels (reader, compute and writer C++ sources)
  server/
    serve_card.sh    launcher
    card_server.py   HTTP server, frontend workers and device loop
```

The engine also depends on changes to the tt-metal library on this branch (`tt_metal/` and `ttnn/`: SiLU and
sigmoid approximations, matmul with fused GLU activation, SDPA and SDPA decode, binary_ng, and a switch for
the real-time profiler), so build tt-metal from this branch.

## Build tt-metal

Set up the machine (driver, firmware, hugepages) and the build dependencies as described in
[INSTALLING.md](../../../../INSTALLING.md), then build this branch from source:

```sh
git clone https://github.com/tenstorrent/tt-metal.git --recurse-submodules
cd tt-metal
git checkout zni/cohere-transcribe-2-nano-custom
git submodule update --init --recursive
./build_metal.sh
./create_venv.sh          # creates ./python_env (Python 3.12 on Ubuntu 24.04)
```

The launcher activates `$TT_METAL_HOME/python_env`, so keep the environment at that default location.

## Get the model

```sh
source python_env/bin/activate
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir /path/to/cohere-transcribe-2.0-nano
```

The engine reads `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json` and
`model.safetensors` from that directory. The server runs with `HF_HUB_OFFLINE=1` and never downloads anything.

## Start the server

From the root of the tt-metal checkout:

```sh
bash models/demos/audio/cohere_transcribe_2/server/serve_card.sh \
    --port 8000 --weights /path/to/cohere-transcribe-2.0-nano
```

| Variable | Default | Meaning |
|---|---|---|
| `TT_METAL_HOME` | root of this checkout | built tt-metal tree with `python_env/` |
| `PORT`, `MODEL_DIR` | `8000`, none | same as `--port` and `--weights` |
| `HOST` | `127.0.0.1` | address the HTTP server binds (`0.0.0.0` for all interfaces) |
| `CT2_MESH` | `1x1` | mesh shape opened by the server; the model runs on one Blackhole processor |
| `TT_CACHE_PATH` | unset | if set, compiled device kernels are cached in `$TT_CACHE_PATH/kernels` (`TT_METAL_CACHE`) |
| `CT2_RUN_DIR` | a new temporary directory | working directory of the server (tt-metal writes `generated/` there) |

At startup the server opens the device with two command queues and a 128 MiB trace region, loads the
weights, compiles the device programs and captures the traces for the three encoder length buckets and the
decoder, then prints `warmup done in ...s` and `READY listening on HOST:PORT`. The first start also
compiles all device kernels; later starts reuse the kernel cache. Until the model is ready, `GET /health`
answers 503 (`{"status": "loading"}`) or the connection is refused; after, it answers 200 (`{"status": "ok"}`). SIGTERM or Ctrl-C stops
the server and closes the device.

The engine uses the full 11x10 compute grid of the processor. Processes: the main process owns the device and
runs the single-threaded device loop; one forked gateway process runs the HTTP server, tokenizer decoding and
joining of chunk texts; four forked frontend worker processes load the audio, cut it into chunks and compute
log-mel features. The log-mel computation is a C++ AVX-512 kernel that the first worker compiles at startup
with `clang++` or `g++` (cached under the system temporary directory); without a compiler or AVX-512 the
workers fall back to PyTorch. No process is pinned to a CPU.

The published number was measured on one processor of a board that carries two, with the server limited to
that processor's device node and to four CPU threads (two cores), and with
`TT_MESH_GRAPH_DESC_PATH=$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto`
set so that tt-metal opens a single processor.

## Transcribe

`POST /v1/audio/transcriptions` with a multipart form, OpenAI style:

```sh
curl -s http://127.0.0.1:8000/v1/audio/transcriptions \
    -F file=@recording.wav -F language=en -F response_format=json
# {"text": "..."}
```

| Field | Values |
|---|---|
| `file` | the audio file (read with soundfile, mixed to mono, resampled to 16 kHz if needed); long audio is cut into chunks at quiet points and the chunk transcripts are joined |
| `language` | a language code from the model's `processor_config.json`; omitted: automatic |
| `transcript_mode` | `verbatim` (default) or `clean` |
| `response_format` | `json` (default, `{"text": ...}`), `text`, or `verbose_json` (`task`, `language`, `duration`, `text`, empty `segments`) |
| `stream` | `true`: server-sent events `transcript.text.delta` and `transcript.text.done`, then `[DONE]` (with `response_format=json` only) |

Other fields (such as `model` and `temperature`) are ignored; decoding is greedy.
