# Cohere Transcribe 2 on Tenstorrent Blackhole

Code behind the published throughput numbers of
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and
[Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
on Tenstorrent Blackhole processors: the serving engines, how to start each
server, and the client that reproduces the load.

## Results

128 whole earnings calls (40.83 hours of audio) sent to the server at once.
RTFx is seconds of audio transcribed per second of wall time.

| Model | Serving | Blackhole processors | RTFx | Code |
|---|---|---|---|---|
| Transcribe 2 Nano | vLLM | 1 | 10,389 | [`zni/cohere-transcribe-2-nano-vllm`](https://github.com/tenstorrent/tt-metal/tree/zni/cohere-transcribe-2-nano-vllm/models/demos/audio/cohere_transcribe_2) |
| Transcribe 2 Nano | custom engine | 1 | 10,372 | [`zni/cohere-transcribe-2-nano-custom`](https://github.com/tenstorrent/tt-metal/tree/zni/cohere-transcribe-2-nano-custom/models/demos/audio/cohere_transcribe_2) |
| Transcribe 2 | custom engine | 2 | 6,320 | [`zni/cohere-transcribe-2-2b-custom`](https://github.com/tenstorrent/tt-metal/tree/zni/cohere-transcribe-2-2b-custom/models/demos/audio/cohere_transcribe_2) |
| Transcribe 2 | vLLM | 2 | 5,302 | [`zni/cohere-transcribe-2-2b-vllm`](https://github.com/tenstorrent/tt-metal/tree/zni/cohere-transcribe-2-2b-vllm/models/demos/audio/cohere_transcribe_2) |

"vLLM" is `vllm serve --omni` with vLLM-Omni and the Tenstorrent vLLM plugin.
"Custom engine" is a small HTTP server of its own, written against TT-NN,
with no vLLM. Every server answers `POST /v1/audio/transcriptions` in the
OpenAI style, one whole recording per request.

## Where the code is

Each configuration has its own branch of tt-metal, because each one carries
its own changes to the tt-metal library (new device operations and kernels)
and is built separately. On every branch the model is in
`models/demos/audio/cohere_transcribe_2/`, with a README that covers the
build, the model download, the start command and the API.

The two vLLM configurations also need a branch of
[vllm-tt-plugin](https://github.com/tenstorrent/vllm-tt-plugin):

| Configuration | tt-metal branch | vllm-tt-plugin branch |
|---|---|---|
| Nano, vLLM | `zni/cohere-transcribe-2-nano-vllm` | [`zni/cohere-transcribe-2-nano`](https://github.com/tenstorrent/vllm-tt-plugin/tree/zni/cohere-transcribe-2-nano) |
| Nano, custom engine | `zni/cohere-transcribe-2-nano-custom` | none |
| Transcribe 2, custom engine | `zni/cohere-transcribe-2-2b-custom` | none |
| Transcribe 2, vLLM | `zni/cohere-transcribe-2-2b-vllm` | [`zni/cohere-transcribe-2-2b`](https://github.com/tenstorrent/vllm-tt-plugin/tree/zni/cohere-transcribe-2-2b) |

This branch holds this README and the benchmark client in [`bench/`](bench/).
All tt-metal branches start from tt-metal commit `04ff550d35b`.

## Start a server

The full steps are in the README of each branch. In short:

1. Build tt-metal from the branch of the configuration (`./build_metal.sh`,
   then `./create_venv.sh`; the vLLM configurations need Python 3.11 to 3.13).
2. vLLM configurations only: clone the vllm-tt-plugin branch and run
   `models/demos/audio/cohere_transcribe_2/serving/install_serving.sh`, which
   installs vLLM 0.32.0, vLLM-Omni and the plugin, with the patches of that
   directory, into tt-metal's Python environment.
3. Download the model to a local directory:
   `hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir DIR`
   (or `CohereLabs/cohere-transcribe-2.0`).
4. Start the server from the root of the tt-metal checkout:

| Configuration | Start command |
|---|---|
| Nano, vLLM | `bash models/demos/audio/cohere_transcribe_2/serve.sh --port 8000 --weights DIR` |
| Nano, custom engine | `bash models/demos/audio/cohere_transcribe_2/server/serve_card.sh --port 8000 --weights DIR` |
| Transcribe 2, custom engine | `bash models/demos/audio/cohere_transcribe_2/server/serve_card.sh --port 8000 --weights DIR` |
| Transcribe 2, vLLM | `MESH_DEVICE=P300 CT2_SERVED_MODEL_NAME=CohereLabs/cohere-transcribe-2.0 bash models/demos/audio/cohere_transcribe_2/serve.sh --port 8000 --weights DIR` |

A start compiles the device kernels (the first one only) and captures the
traces; the server is ready when `GET /health` answers 200.

## Reproduce the numbers

[`bench/`](bench/) has the two scripts and their own README:

```bash
cd models/demos/audio/cohere_transcribe_2/bench

# once: download the six recordings and write the 128 request files (about 4.8 GB)
python3 prepare_data.py --out ~/ct2-bench-data

# with the server running: one untimed warm-up pass, then three timed passes
python3 measure.py --data ~/ct2-bench-data --url http://127.0.0.1:8000 \
    --model CohereLabs/cohere-transcribe-2.0-nano --repeat 3 --out results.json
```

Use `--model CohereLabs/cohere-transcribe-2.0` for Transcribe 2.

The load follows the serving benchmark of Cohere's Transcribe 2.0 technical
report: the six earnings calls of
[`ArtificialAnalysis/Earnings22-Cleaned-AA`](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA),
each about 15 to 22 minutes long, repeated to 128 requests with a different
low-level noise added to every copy, so that no two requests carry the same
bytes. All 128 requests are released at the same moment, each on its own
connection, and a pass is timed from that moment to the last reply.

How the published numbers were measured:

| | Nano | Transcribe 2 |
|---|---|---|
| Blackhole processors given to the server | 1 | 2 |
| CPU threads given to the server | 4 (2 cores) | 8 (4 cores) |
| Client | on the same host | on the same host |

The Nano runs used one processor of a board that carries two; the README of
each Nano branch says how the server was limited to it.

## Accuracy

`measure.py` does not score transcripts; `--save-transcripts` writes what the
server answered, for scoring with other tools. The word error rates we
publish are computed with the normalizer and scoring code of the
[Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard)
on seven of its public test sets.
