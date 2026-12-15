# Cohere Transcribe 2 Nano on one Blackhole processor, served through vLLM

This branch serves the speech-to-text model
[`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
on one Tenstorrent Blackhole processor through vLLM (`vllm serve --omni`, with
vLLM-Omni and the Tenstorrent plugin `vllm-tt-plugin`), behind vLLM's
OpenAI-compatible transcription endpoint. The published result of this
configuration: 10,389x real time on 128 long recordings at once.

Benchmark client, data preparation and the other configurations: see the
`zni/cohere-transcribe-2` branch.

## Layout

```
models/demos/audio/cohere_transcribe_2/
  ct2/                        the model
    frontend.py               audio loading, chunking of long audio, log-mel features, prompt, tokenizer
    config.py, weights.py     checkpoint configuration and weights
    model.py                  FastModel: batched encoder and decoder with captured traces
    tt/                       the encoder and decoder on the device (ttnn)
    generator_vllm.py         the vLLM model class (CohereAsrV2ForConditionalGeneration)
  deploy/
    tt_cohere_asr_v2.yaml     vLLM-Omni deploy config (one stage, engine settings)
    serve.env                 environment of the server
  serve.sh                    starts the server
  serving/
    install_serving.sh        installs vLLM, vLLM-Omni and the plugin into tt-metal's Python environment
    vllm-0.32.0.patch         changes to vLLM 0.32.0
    vllm-omni-01-*.patch      changes to vLLM-Omni, applied in this order
    vllm-omni-02-*.patch
    vllm-overrides.txt        dependency overrides for the install
```

Elsewhere in the tree:

- `ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/`: the fused device
  ops of the model, bound with the `nlp_create_qkv_heads` ops.
- `tt_stl/tt_stl/llvm/llvm_small_vector.cpp`: an x86-64 AVX-512 routine for the
  STFT and log-mel features of the host front end, exported from
  `libtt_stl.so` as `ct2_stft512_logmel_avx512`.
- `tt_metal/distributed/distributed.cpp`, `tt_metal/impl/dispatch/system_memory_manager.cpp`:
  host waits on the device yield, then sleep, instead of spinning.
- `tt_metal/distributed/realtime_profiler_manager.cpp`: `CT2_DISABLE_RT_PROFILER=1`
  turns the realtime profiler off (the plugin sets it).

## Run it

### 1. Build tt-metal from this branch

Install the system dependencies as in [INSTALLING.md](../../../../INSTALLING.md), then:

```bash
git clone --recurse-submodules -b zni/cohere-transcribe-2-nano-vllm https://github.com/tenstorrent/tt-metal.git
cd tt-metal
./build_metal.sh
./create_venv.sh
export TT_METAL_HOME=$(pwd)
```

`vllm-tt-plugin` needs Python 3.11 to 3.13. `create_venv.sh` picks Python 3.12 on
Ubuntu 24.04 and 3.10 elsewhere; elsewhere run `./create_venv.sh --python-version 3.12`.

The front end loads its AVX-512 routine from `$TT_METAL_HOME/build_Release/lib/libtt_stl.so`
(the default build of `build_metal.sh`). It calls it without a CPU feature check,
so the host CPU must support AVX-512.

### 2. Get the plugin

```bash
git clone -b zni/cohere-transcribe-2-nano https://github.com/tenstorrent/vllm-tt-plugin.git
```

### 3. Install the serving stack

```bash
VLLM_TT_PLUGIN_DIR=/path/to/vllm-tt-plugin \
  bash $TT_METAL_HOME/models/demos/audio/cohere_transcribe_2/serving/install_serving.sh
```

This downloads vLLM 0.32.0 (the PyPI source package, checksum-verified) and
vLLM-Omni at commit `72c000388f525debb8187f510a4f7b3c63f0cd43` of
<https://github.com/cleonidouTT/vllm-omni>, unpacks them under `$TT_METAL_HOME/serving`,
applies the patches of `serving/`, and installs them, their dependencies and the
plugin into `$TT_METAL_HOME/python_env`. Settings (`PYTHON_ENV_DIR`, `SERVING_DIR`, ...)
are listed at the top of the script.

### 4. Fetch the model

The server reads a local checkpoint directory (it runs with `HF_HUB_OFFLINE=1`):
`config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`
and `model.safetensors` are used.

```bash
source $TT_METAL_HOME/python_env/bin/activate
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir /path/to/cohere-transcribe-2.0-nano
```

### 5. Start the server

```bash
bash $TT_METAL_HOME/models/demos/audio/cohere_transcribe_2/serve.sh \
  --port 8000 --weights /path/to/cohere-transcribe-2.0-nano
```

`serve.sh` activates `$TT_METAL_HOME/python_env` and runs
`vllm serve <weights> --omni --deploy-config deploy/tt_cohere_asr_v2.yaml`
on `0.0.0.0:<port>` with the served model name `CohereLabs/cohere-transcribe-2.0-nano`.
At start the model compiles its kernels and captures its traces; the server is
ready when `GET /health` returns 200 (`serve.sh` then prints `serve.sh: ready on port 8000`).
Optional environment:

| Variable | Effect |
|---|---|
| `TT_METAL_HOME` | the tt-metal checkout; by default the tree `serve.sh` is in |
| `PYTHON_ENV_DIR` | the Python environment; by default `$TT_METAL_HOME/python_env` |
| `TT_CACHE_PATH` | compiled kernels are kept in `$TT_CACHE_PATH/kernels`, so later starts reuse them |

`deploy/serve.env` sets the rest (one thread each for OpenMP, MKL and torch, glibc
malloc tuning, two audio preprocessing workers). The audio features of each
request pass to the engine through files in `/dev/shm`; in a container, give
`/dev/shm` room (for example `docker run --shm-size 8g`).

The published number was measured on one processor of a board that carries two,
with the server limited to that processor's device node and to four CPU threads
(two cores), `MESH_DEVICE=P150` (the default of `serve.sh`), and
`TT_MESH_GRAPH_DESC_PATH=$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto`
set so that tt-metal opens a single processor.

### 6. Transcribe

`POST /v1/audio/transcriptions` takes one whole recording per request:

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@recording.wav \
  -F model=CohereLabs/cohere-transcribe-2.0-nano \
  -F language=en
```

The server splits long audio into chunks and decodes them greedily in batches
across requests. `language` is one of `ar de el en es fr it ja ko nl pl pt vi zh`,
or left out to let the model detect it. `response_format` is `json` (default),
`text` or `verbose_json` (no segments); streaming and timestamps are not supported.
vLLM's metrics are at `GET /metrics`.
