# Cohere Transcribe 2 on two Blackhole processors (custom serving engine)

This branch serves Cohere Transcribe 2 (`CohereLabs/cohere-transcribe-2.0`, the two-billion-parameter
speech-to-text model) on two Tenstorrent Blackhole processors with a custom serving engine: a small
HTTP server of its own, without vLLM. Published result: 6,320x real time with 128 long recordings
transcribed at once.

Benchmark client, data preparation and the other configurations: see the `zni/cohere-transcribe-2` branch.

## What is in this branch

```
models/demos/audio/cohere_transcribe_2/
  ct2/config.py          model configuration, read from the checkpoint's config.json
  ct2/frontend.py        audio loading, long-audio chunking, log-mel features, prompt, tokenizer, joining of chunk texts
  ct2/weights.py         checkpoint loading and tensor-name mapping
  ct2/model.py           scheduler: batched encoding and continuous-batched decoding on both processors
  ct2/tt/encoder.py      encoder (subsampler + conformer blocks) on the device
  ct2/tt/decoder.py      decoder on the device
  ct2/tt/ops.py          mesh helpers and matmul configurations
  ct2/tt/consume.py      checks that every checkpoint tensor is used exactly once
  server/card_server.py  HTTP server
  server/serve_card.sh   launcher
```

The model needs changes to the tt-metal library, also in this branch:

- new fused operators for the encoder and decoder, bound to Python in
  `ttnn/cpp/ttnn/operations/conv/conv1d/` with their device kernels in
  `ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/*_fused_*.cpp`;
- changes to `ttnn/cpp/ttnn/operations/experimental/minimal_matmul/` and
  `ttnn/cpp/ttnn/operations/transformer/sdpa/`.

These are C++ changes, so tt-metal has to be built from this branch.

## Build tt-metal

Set up the machine as described in [INSTALLING.md](../../../../INSTALLING.md), then build this branch
from source (section "Source" there):

```sh
git clone https://github.com/tenstorrent/tt-metal.git --recurse-submodules -b zni/cohere-transcribe-2-2b-custom
cd tt-metal
./build_metal.sh
./create_venv.sh          # creates ./python_env, which the launcher activates
```

## Get the model

The server reads a local directory that holds `config.json`, `processor_config.json`, `tokenizer.json`,
`model.safetensors` and, if present, `generation_config.json`. Download it from Hugging Face:

```sh
source python_env/bin/activate
hf download CohereLabs/cohere-transcribe-2.0 --local-dir /path/to/cohere-transcribe-2.0
```

## Start the server

From the tt-metal directory:

```sh
bash models/demos/audio/cohere_transcribe_2/server/serve_card.sh --port 8000 --weights /path/to/cohere-transcribe-2.0
```

The launcher activates `$TT_METAL_HOME/python_env`, sets `PYTHONPATH`, and runs `server/card_server.py`
in a fresh temporary working directory (tt-metal writes `generated/` there).

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` (or `--port`) | `8000` | port to listen on |
| `MODEL_DIR` (or `--weights`) | none, required | model directory (with `config.json`) |
| `HOST` | `127.0.0.1` | address to listen on; set `HOST=0.0.0.0` to accept remote clients |
| `CT2_MESH` | `1x2` | shape of the device mesh the server opens |
| `TT_METAL_HOME` | the tt-metal tree that contains the launcher | tt-metal checkout to use |
| `TT_CACHE_PATH` | unset | if set, compiled kernels are cached in `$TT_CACHE_PATH/kernels` |
| `CT2_RUN_DIR` | a new directory under `$TMPDIR` (or `/tmp`) | working directory of the server |

On start the server loads the weights onto both processors, compiles the device kernels and captures
the encoder and decoder traces. When it is ready it prints `READY listening on HOST:PORT`, and
`GET /health` answers `200 {"status": "ok"}`. The first start compiles every kernel; later starts reuse
the compiled kernels. SIGTERM or Ctrl-C stops the server and closes the device.

## Send requests

`POST /v1/audio/transcriptions`, a multipart form (OpenAI audio transcription style):

| Field | Meaning |
| --- | --- |
| `file` | the audio file, required (read with `soundfile`; resampled to the model's rate if needed) |
| `language` | a language code listed in the checkpoint's `processor_config.json`, for example `en`; omitted: automatic |
| `transcript_mode` | `verbatim` (default) or `clean` |
| `response_format` | `json` (default): `{"text": "..."}`; `text`: plain text; `verbose_json`: adds `language` and `duration` |
| `stream` | `true`: server-sent events (`transcript.text.delta`, `transcript.text.done`, then `[DONE]`); `json` only |

Other fields (such as `model` or `temperature`) are ignored; decoding is greedy.

```sh
curl -s http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@recording.wav -F language=en -F response_format=json
```

A request carries one whole recording. Long audio is cut into chunks at quiet points (the longest chunk
is set by `max_audio_clip_s` in `processor_config.json`), the chunks are transcribed together with the
chunks of all other requests in flight, and their texts are joined into one transcript.

## How it runs

- One server process. Before it opens the device it forks four front-end worker processes that decode
  the uploaded audio, cut it into chunks and compute log-mel features. Uploads and features are passed
  through shared memory (12 upload slots of 64 MB; larger uploads take a slower copying path).
- The two Blackhole processors are opened as one 1x2 mesh with two command queues. Each processor holds
  a full copy of the weights and works on its own share of the chunks.
- A single device thread schedules the work: the encoder runs in batches of 55 chunks per processor,
  grouped by length (batches of 11 when work starts and at the tail), and the decoder keeps up to 550 sequences per processor in flight, starting new
  ones as others finish. Both run as captured traces; feature uploads for the next encoder batch go
  over the second command queue while the decoder runs.
