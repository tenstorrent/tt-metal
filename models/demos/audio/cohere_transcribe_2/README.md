# Cohere Transcribe 2 on two Blackhole processors, served through vLLM

This branch serves Cohere Transcribe 2 (`CohereLabs/cohere-transcribe-2.0`, the
2B-parameter speech-to-text model) on two Tenstorrent Blackhole processors with
`vllm serve --omni` (vLLM and vLLM-Omni) and the Tenstorrent vLLM plugin. It is the
code behind the published result of 5,302x real time on 128 long recordings
transcribed at once.

Each of the two Blackhole processors holds one full replica of the model
(encoder, decoder and their caches): the plugin opens both as a 1x2 mesh and
`ct2/generator_vllm.py` splits it into two 1x1 submeshes, then spreads the audio
chunks of all requests over the two replicas. Encoder, prompt prefill and decode
run as traced, batched programs (up to 330 decoder slots per processor with the
settings in `deploy/`).

## Layout

```text
models/demos/audio/cohere_transcribe_2/
+-- serve.sh                   # starts the server
+-- deploy/
|   +-- tt_cohere_asr_v2.yaml  # vLLM-Omni deploy config (one stage, batching, trace settings)
|   +-- serve.env              # extra environment for the server
+-- ct2/
|   +-- generator_vllm.py      # the model class vLLM loads (through the plugin)
|   +-- model.py               # one replica per Blackhole processor
|   +-- frontend.py            # audio loading, chunking, log-mel features, prompt, tokenizer
|   +-- config.py, weights.py  # checkpoint config and weight loading
|   +-- tt/                    # ttnn encoder and decoder, host preprocessing workers
+-- serving/
    +-- install_serving.sh     # installs vLLM, vLLM-Omni and the plugin into python_env
    +-- vllm-0.32.0.patch
    +-- vllm-omni-01-host-frontend-route.patch
    +-- vllm-omni-02-cohere-transcribe.patch
    +-- vllm-overrides.txt
```

The model also uses new TTNN operations of this branch
(`ttnn/cpp/ttnn/operations/experimental/cnn/ct2_*`, exposed as
`ttnn.experimental.ct2_*`) and changes to the matmul and SDPA kernels.

## 1. Build tt-metal

Python 3.11 to 3.13 is needed (the plugin and vLLM 0.32.0 require it); the
results were measured with Python 3.12.

```bash
git clone https://github.com/tenstorrent/tt-metal.git --recurse-submodules \
    -b zni/cohere-transcribe-2-2b-vllm
cd tt-metal
./build_metal.sh
./create_venv.sh --python-version 3.12
export TT_METAL_HOME=$(pwd)
```

## 2. Install the serving stack

`serving/install_serving.sh` downloads vLLM 0.32.0 (the PyPI sdist, checksum
verified) and vLLM-Omni (`cleonidouTT/vllm-omni` at commit `72c0003`), applies
the patches in this directory, and installs both, their dependencies and the
Tenstorrent vLLM plugin into `$TT_METAL_HOME/python_env`. It needs `uv` and
network access to PyPI, download.pytorch.org and GitHub.

```bash
git clone https://github.com/tenstorrent/vllm-tt-plugin.git -b zni/cohere-transcribe-2-2b
VLLM_TT_PLUGIN_DIR=$(pwd)/vllm-tt-plugin \
    bash $TT_METAL_HOME/models/demos/audio/cohere_transcribe_2/serving/install_serving.sh
```

The source trees go to `$TT_METAL_HOME/serving/` (set `SERVING_DIR` to change
that). The last step prints the installed versions.

## 3. Get the model

The server reads a local checkpoint directory (it runs with `HF_HUB_OFFLINE=1`):
`config.json`, `generation_config.json`, `processor_config.json`,
`tokenizer.json` and `model.safetensors`.

```bash
source $TT_METAL_HOME/python_env/bin/activate
hf download CohereLabs/cohere-transcribe-2.0 --local-dir $HOME/models/cohere-transcribe-2.0
```

## 4. Start the server

```bash
cd $TT_METAL_HOME/models/demos/audio/cohere_transcribe_2
MESH_DEVICE=P300 CT2_SERVED_MODEL_NAME=CohereLabs/cohere-transcribe-2.0 \
    ./serve.sh --port 8000 --weights $HOME/models/cohere-transcribe-2.0
```

- `MESH_DEVICE=P300` opens the two Blackhole processors as a 1x2 mesh
  (`serve.sh` defaults to `MESH_DEVICE=P150`, one processor).
- `CT2_SERVED_MODEL_NAME` is the model name of the API.
- Optional: `TT_CACHE_PATH` (compiled kernels are kept in `$TT_CACHE_PATH/kernels`),
  `TT_METAL_HOME` (default: the root of this checkout), more settings in
  `deploy/serve.env`.

The server listens on `0.0.0.0:<port>`. The first start compiles kernels and
captures traces; `serve.sh` prints `serve.sh: ready on port 8000` once
`GET /health` answers 200. Stop it with SIGTERM or Ctrl-C.

The server keeps uploaded audio and its features in `/dev/shm` (rings of about
4.8 GiB in total); in a container, give it a large `--shm-size` (for example
`8g`). With three or more physical cores in the server's CPU set, the stage
engine process pins itself to the first one and the API server and its
preprocessing workers use the others.

## 5. Transcribe

One request is one whole recording (uploads up to 128 MiB); the server cuts it
into chunks at quiet places and joins the chunk transcripts:

```bash
curl http://localhost:8000/v1/audio/transcriptions \
    -F file=@recording.wav \
    -F model=CohereLabs/cohere-transcribe-2.0 \
    -F language=en \
    -F response_format=json \
    -F temperature=0
```

The reply is `{"text": "..."}`, the transcript of the whole recording
(`response_format` may also be `text` or `verbose_json`). Decoding is greedy.
vLLM's metrics are at `GET /metrics`.

Benchmark client, data preparation and the other configurations: see the
`zni/cohere-transcribe-2` branch.
