# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare the long-audio load: 128 copies of six Earnings-22 earnings calls.

The recordings are the six calls of the Hugging Face dataset
ArtificialAnalysis/Earnings22-Cleaned-AA (a cleaned subset of the English
Earnings-22 test set; 875 to 1,344 s each), in the order of its index file
earnings22_cleaned_aa_v1.jsonl. Each is decoded, mixed to mono and resampled
to 16 kHz 16-bit PCM by ffmpeg. The load is the six repeated until it has 128
requests: request k is copy k // 6 of recording k % 6, so the first two
recordings have 22 copies and the other four 21. Every copy, the first one
too, is the recording plus Gaussian noise of standard deviation 2e-4 of full
scale (6.55 steps of 16-bit PCM, inaudible) from its own seed, rounded and
clipped to 16 bits, so that no two requests have the same bytes. In all
146,987.4 s, 40.83 hours of audio, about 4.8 GB of WAV files.

    python3 prepare_data.py --out DATA_DIR

downloads the index file and the six audio files into DATA_DIR/source (or
reads them from --source), and writes

    DATA_DIR/audio/<id>-c000.wav ...   the 128 requests, 16 kHz mono 16-bit PCM WAV
    DATA_DIR/workload.json             the requests in the order they are sent
    DATA_DIR/reference.json            each request's transcript, as the dataset releases it
    DATA_DIR/MANIFEST.sha256           sha256sum lines of the files above
    DATA_DIR/prepare.json              parameters, tool versions, sources and their hashes

Needs numpy and ffmpeg on PATH; the download needs network access to the
Hugging Face hub (set HF_TOKEN if your account needs a token for it). The
noise comes from numpy's default generator seeded with (seed, 0, recording
index, copy index): the same audio decoded by the same ffmpeg and the same
numpy version give the same bytes.
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

DATASET = "ArtificialAnalysis/Earnings22-Cleaned-AA"
INDEX = "earnings22_cleaned_aa_v1.jsonl"
RATE = 16000
# The six recordings of the load in their order, with their length in seconds
# after decoding to 16 kHz (ffmpeg 8.1.1). These are the ids the request files
# are named after; a recording of the dataset is matched to its entry here by
# its decoded length, which tells the six apart (they differ by 15 s or more).
RECORDINGS = [
    ("4483046", 1193.01225),
    ("4474955", 874.728),
    ("4468919_trimmed", 985.001375),
    ("4482968", 1343.916),
    ("4471586", 1259.64),
    ("4475604", 1244.64),
]
LENGTH_TOLERANCE_S = 1.0
SET_SEED = 0  # the second number of every copy's seed


def fail(message):
    raise SystemExit(f"prepare_data: {message}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- the source files -------------------------------------------------------------


def download(url, dest):
    """`url` to `dest` through a temporary file; HF_TOKEN, when set, is sent as a bearer token."""
    request = urllib.request.Request(url)
    if os.environ.get("HF_TOKEN"):
        request.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(request, timeout=120) as resp, open(part, "wb") as f:
        shutil.copyfileobj(resp, f, 1 << 20)
    part.replace(dest)


def candidates(file_name):
    """Where an audio file of the index may be in the dataset repository."""
    name = file_name.lstrip("/")
    return [name] if name.startswith("audio/") else [name, f"audio/{name}"]


def source_files(source, revision, offline):
    """The rows of the index file in order, each with the local path of its audio."""
    base = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/"
    index = source / INDEX
    if not index.is_file():
        if offline:
            fail(f"no {INDEX} in {source}")
        print(f"downloading {DATASET} ({revision}) into {source}", flush=True)
        download(base + INDEX, index)
    rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        if not row.get("file_name") or not isinstance(row.get("transcript"), str):
            fail(f"{index}: a row without file_name or transcript: {sorted(row)}")
        local = next((source / c for c in candidates(row["file_name"]) if (source / c).is_file()), None)
        if local is None:
            if offline:
                fail(f"{source} has no audio file for {row['file_name']}")
            for c in candidates(row["file_name"]):
                try:
                    download(base + c, source / c)
                    local = source / c
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        fail(f"downloading {base + c}: {e}")
            if local is None:
                fail(f"{DATASET} has no file {row['file_name']} (tried {', '.join(candidates(row['file_name']))})")
        row["_path"] = local
    return rows


# --- audio --------------------------------------------------------------------------


def decode(path):
    """The recording as int16 mono at 16 kHz (a numpy array): ffmpeg decodes,
    mixes to mono and resamples."""
    import numpy as np

    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
        capture_output=True,
    )
    if done.returncode != 0 or not done.stdout:
        fail(f"ffmpeg could not decode {path}: {done.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(done.stdout[: len(done.stdout) // 2 * 2], dtype="<i2").copy()


def seconds(samples):
    return samples.shape[0] / RATE


def noisy(samples, sd, seed):
    """`samples` plus Gaussian noise of standard deviation `sd` (of full scale), as int16."""
    import numpy as np

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(samples.shape[0], dtype=np.float32) * np.float32(sd * 32768.0)
    return np.clip(np.rint(samples.astype(np.float32) + noise), -32768, 32767).astype("<i2")


def write_wav(path, samples):
    """A 44-byte PCM header and the samples: 16 kHz, mono, 16-bit."""
    data = samples.tobytes()
    header = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, RATE, RATE * 2, 2, 16)
        + b"data"
        + struct.pack("<I", len(data))
    )
    path.write_bytes(header + data)


def match(rows, decoded):
    """Each recording of RECORDINGS with the index row whose decoded length is its own."""
    out, used = [], set()
    for rid, length in RECORDINGS:
        found = [i for i, s in enumerate(decoded) if abs(seconds(s) - length) <= LENGTH_TOLERANCE_S and i not in used]
        if len(found) != 1:
            lengths = ", ".join(f"{r.get('id')} {seconds(s):.3f} s" for r, s in zip(rows, decoded))
            fail(
                f"recording {rid} ({length} s) is not in the dataset as downloaded (decoded: {lengths}). The dataset may have changed since the load was defined: pick its revision with --revision."
            )
        used.add(found[0])
        out.append((rid, rows[found[0]], decoded[found[0]]))
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("--out", required=True, help="the data directory to write (its audio/ must not exist yet)")
    parser.add_argument(
        "--source",
        help="a local copy of the dataset: its index file and audio (default: OUT/source, downloaded when missing)",
    )
    parser.add_argument(
        "--revision",
        default="5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276",
        help="the dataset revision to download (default %(default)s, the one the published load was made from)",
    )
    parser.add_argument("--offline", action="store_true", help="never download; everything must be in --source")
    parser.add_argument(
        "--requests",
        type=int,
        default=128,
        help="requests in the load: the six recordings repeated to this many (default %(default)s)",
    )
    parser.add_argument(
        "--noise-sd",
        type=float,
        default=2e-4,
        help="standard deviation of the noise of a copy, of full scale (default %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=22, help="first number of every copy's seed (default %(default)s)")
    parser.add_argument(
        "--language", default="en", help="language of every request in workload.json (default %(default)s)"
    )
    args = parser.parse_args()
    if args.requests < 1 or not args.noise_sd > 0:
        fail(
            "--requests must be 1 or more and --noise-sd above 0 (without noise the copies of a recording are the same bytes)"
        )
    try:
        import numpy
    except ImportError:
        fail("numpy is needed: the noise of every copy comes from its generator")
    if shutil.which("ffmpeg") is None:
        fail("ffmpeg is needed on PATH to decode the recordings")
    out = Path(args.out)
    source = Path(args.source) if args.source else out / "source"
    if (out / "audio").exists():
        fail(f"{out / 'audio'} exists: write into a new directory")

    rows = source_files(source, args.revision, args.offline)
    decoded = [decode(row["_path"]) for row in rows]
    recordings = match(rows, decoded)

    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True)
    clips, reference, sources, total = [], {}, [], 0.0
    for index, (rid, row, _) in enumerate(recordings):
        if str(row.get("id")) != rid:
            print(f"note: recording {rid} is the dataset's {row.get('id')!r} ({row['file_name']})")
        sources.append(
            {
                "id": rid,
                "index": index,
                "dataset_id": row.get("id"),
                "file_name": row["file_name"],
                "source_sha256": sha256(row["_path"]),
                "seconds": seconds(recordings[index][2]),
                "copies": 0,
            }
        )
    for k in range(args.requests):
        index, copy = k % len(recordings), k // len(recordings)
        rid, row, samples = recordings[index]
        clip = f"{rid}-c{copy:03d}"
        write_wav(audio_dir / f"{clip}.wav", noisy(samples, args.noise_sd, [args.seed, SET_SEED, index, copy]))
        clips.append({"id": clip, "audio": f"audio/{clip}.wav", "language": args.language})
        reference[clip] = row["transcript"]
        sources[index]["copies"] += 1
        total += sources[index]["seconds"]
        if (k + 1) % 16 == 0 or k + 1 == args.requests:
            print(f"wrote {k + 1} of {args.requests} requests", flush=True)
    (out / "workload.json").write_text(json.dumps({"clips": clips}, indent=1) + "\n")
    (out / "reference.json").write_text(json.dumps(reference, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    files = sorted(audio_dir.glob("*.wav")) + [out / "workload.json", out / "reference.json"]
    lines = [f"{sha256(p)}  {p.relative_to(out).as_posix()}" for p in files]
    digests = [line.split()[0] for line in lines if line.endswith(".wav")]
    if len(set(digests)) != len(digests):
        fail("two requests have the same bytes")
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()
    (out / "prepare.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "revision": args.revision,
                "index_file": INDEX,
                "ffmpeg": ffmpeg[0] if ffmpeg else None,
                "numpy": numpy.__version__,
                "sample_rate": RATE,
                "noise_sd": args.noise_sd,
                "seed": args.seed,
                "copy_seed": f"numpy.random.default_rng([seed, {SET_SEED}, recording index, copy index])",
                "requests": args.requests,
                "audio_seconds": total,
                "audio_hours": total / 3600.0,
                "recordings": sources,
            },
            indent=1,
        )
        + "\n"
    )
    print(
        f"{args.requests} requests of {len(recordings)} recordings, {total:.1f} s = {total / 3600:.2f} hours of audio, in {out}"
    )


if __name__ == "__main__":
    sys.exit(main())
