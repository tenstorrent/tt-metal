# Long-audio throughput benchmark

Two scripts that reproduce the load behind the published throughput numbers
of Cohere Transcribe 2 and Transcribe 2 Nano on Blackhole: 128 whole earnings
calls of about 19 minutes each, 40.83 hours of audio in all, sent at once to
the server's transcription endpoint. The metric is RTFx, seconds of audio
transcribed per second of wall time. The load follows the serving benchmark
of Cohere's Transcribe 2.0 technical report (section 3.3 and appendix B).

The published numbers were measured with an internal load generator.
`measure.py` is a standalone client that follows it: the same recordings,
the same requests, all of them released at the same moment, and the same
definitions of wall time, RTFx, requests per second and latency.

| File | What it does |
|---|---|
| `prepare_data.py` | downloads the six recordings and writes the 128 request files |
| `measure.py` | sends them to a running server and prints the numbers |

## Requirements

- Python 3.8 or later. `measure.py` uses the standard library only.
- `prepare_data.py` also needs numpy, ffmpeg on `PATH`, and network access
  to the Hugging Face hub.
- About 4.8 GB of disk for the request files. `measure.py` holds every
  request file in memory during a pass, about 4.7 GB.

## 1. Prepare the data

```bash
python3 prepare_data.py --out ~/ct2-bench-data
```

The recordings are the six earnings calls of the Hugging Face dataset
[`ArtificialAnalysis/Earnings22-Cleaned-AA`](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA),
a subset of the English Earnings-22 test set with corrected transcripts.
The dataset card states the Apache-2.0 licence; Earnings-22, the corpus it
is taken from, is CC BY-SA 4.0. Check both before you use the data. If the
hub asks for authentication, set `HF_TOKEN` (the dataset is public and
needed none when this was written).

The script downloads the dataset's index file and audio into
`~/ct2-bench-data/source` (or reads a copy you already have, with
`--source DIR --offline`). Then it:

1. decodes each recording with ffmpeg, mixes it to mono and resamples it to
   16 kHz 16-bit PCM;
2. repeats the six recordings in the order below until there are 128
   requests: request *k* is copy *k* // 6 of recording *k* % 6;
3. adds to every copy, the first one too, Gaussian noise with a standard
   deviation of 2e-4 of full scale (6.55 steps of 16-bit PCM, inaudible),
   from numpy's default generator seeded with (22, 0, recording index, copy
   index). No two requests have the same bytes.

| Order | Recording | Length | Copies |
|---|---|---|---|
| 0 | `4483046` | 1,193.0 s | 22 |
| 1 | `4474955` | 874.7 s | 22 |
| 2 | `4468919_trimmed` | 985.0 s | 21 |
| 3 | `4482968` | 1,343.9 s | 21 |
| 4 | `4471586` | 1,259.6 s | 21 |
| 5 | `4475604` | 1,244.6 s | 21 |
| | **128 requests** | **146,987.4 s = 40.83 h** | |

The script downloads revision `5999936` of the dataset by default, the one
the published load was made from (`--revision` picks another). A recording
is matched to its row by its decoded length, and the script stops if one of
these six is missing. It writes:

```
~/ct2-bench-data/audio/4483046-c000.wav ...   the 128 requests, 16 kHz mono 16-bit WAV
~/ct2-bench-data/workload.json                the requests in the order they are sent
~/ct2-bench-data/reference.json               each request's transcript, as the dataset releases it
~/ct2-bench-data/MANIFEST.sha256              checksums of the files above
~/ct2-bench-data/prepare.json                 parameters, tool versions, source checksums
```

The same audio, ffmpeg version and numpy version give the same bytes. The
request files behind the published numbers were made with ffmpeg 8.1.1 and
numpy 2.5.5. Other versions may differ in the last bits of the samples,
which does not change the load.

## 2. Start the server

Start the transcription server you want to measure, as the README of its
branch describes (the branches are listed in the README one directory up).
It must accept `POST /v1/audio/transcriptions` and
answer `GET /health` with 200 once the model is ready. Requests carry whole
recordings of up to 43 MB, so the server's upload limit must allow that.

## 3. Measure

```bash
python3 measure.py --data ~/ct2-bench-data --url http://127.0.0.1:8000 \
    --model CohereLabs/cohere-transcribe-2.0-nano \
    --repeat 3 --out results.json --save-transcripts transcripts/
```

Use `--model CohereLabs/cohere-transcribe-2.0` for the 2B model. vLLM checks
this field against the name it serves the model under.

By default `measure.py` sends one untimed warm-up pass of the same 128
requests, then `--repeat` timed passes one after another on the same server.
Each pass works like this:

- **Before the clock.** Every request body is built and every WAV file is
  read into memory, so neither disk reads nor body building are timed.
- **The release.** One thread per request waits at a barrier. When the
  barrier opens, the clock starts and every thread opens its own connection
  and sends its whole recording. Nothing is streamed.
- **The end.** The clock stops when the last reply has arrived. Every
  request of the pass is waited for.

A request is `multipart/form-data` with the text fields `model`,
`response_format=json`, `temperature=0` and `language=en`, in that order,
then the recording as the part `file` with the file name `audio.wav` and
type `audio/wav`. The reply must be a JSON object with a string `text`, the
transcript of the whole recording. A request fails when the reply has a
status other than 2xx, is not such an object or is longer than 4 MiB, or
when connecting, sending and the reply together take longer than
`--timeout` (900 s).

| Option | Default | Meaning |
|---|---|---|
| `--concurrency N` | 128 | recordings sent at once: the first N of the workload, in order |
| `--repeat R` | 1 | timed passes; the mean of each number over them is printed and saved |
| `--warmup W` | 1 | untimed passes before the timed ones |
| `--warmup-data DIR` | `--data` | recordings for the warm-up passes |
| `--timeout S` | 900 | the most one request may take, connection to reply |
| `--out FILE` | | every pass, every request and the means as JSON |
| `--save-transcripts DIR` | | the transcripts of every timed pass |

## What the numbers mean

| Printed | Meaning |
|---|---|
| audio | seconds of audio in the requests that succeeded, from the WAV headers (frames / sample rate) |
| wall | seconds from the release of the requests to the last reply |
| RTFx | audio / wall |
| requests/s | requests that succeeded / wall |
| latency p50, p95 | percentiles of the time of each request, from just before its connection opens to the end of its reply, failed requests included; linear interpolation between ranks |
| failed | requests that got no valid reply |
| all uploads sent after | when the last request body had been sent, from the release: a check that the client is not what limits the pass |

A failed request adds nothing to audio, RTFx or requests/s. The JSON file
also has the mean and p99 latency, and the mean and p95 of each request's
time divided by its recording's length (RTF). With every request in flight
from the start, a request's latency is close to the wall time of the pass.

## Accuracy

`measure.py` does not compute word error rates and does not normalize text.
`--save-transcripts DIR` writes `DIR/pass-<k>.jsonl`, one line per request
of timed pass *k* in the order sent: `id`, `audio`, `audio_s` and either the
server's `transcript`, exactly as it came, or the `error`. `reference.json`
in the data directory has the dataset's transcript for every request. Score
them with the normalizer and WER code of the
[Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard).
Score every request, not one per recording: a copy that was cut short or
skipped shows up only in its own transcript.

## Notes

- Run the client on the same host as the server, as for the published
  numbers, or on one with a network fast enough to move 4.7 GB in a small
  fraction of the pass. "all uploads sent after" shows how long that took.
- `measure.py` starts no server: you start it, and `--warmup` sends the
  untimed passes that come before the timed ones.
