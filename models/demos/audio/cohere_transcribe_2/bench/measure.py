# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Long-audio transcription throughput: many whole recordings in flight at once.

Sends N recordings of a prepared workload (see prepare_data.py) to an
OpenAI-compatible transcription server, all N at the same moment, each on its
own connection, and waits for every reply. A pass is timed from the moment
the N requests are released to the last reply. Prints the audio seconds of
the pass, its wall time, RTFx (audio seconds / wall seconds), requests per
second, latency percentiles and the number of failed requests.

    python3 measure.py --data DATA_DIR --url http://127.0.0.1:8000 \\
        --model CohereLabs/cohere-transcribe-2.0-nano --repeat 3 --out results.json

Every request body is built before the clock starts: the WAV files are read
into memory first (about 4.8 GB for the 128 requests of the default load).
One thread per request, each with its own connection, all released by one
barrier; a request is timed from just before its connection is opened to the
end of its reply.

Accuracy is not computed here. --save-transcripts writes what the server
answered, verbatim, for scoring with other tools.

Standard library only.
"""

import argparse
import errno
import http.client
import json
import math
import secrets
import struct
import sys
import threading
import time
import urllib.parse
from pathlib import Path

TRANSCRIPTIONS = "/v1/audio/transcriptions"
# The most read of one reply; a longer reply is a failed request.
MAX_REPLY_BYTES = 4 * 1024 * 1024
# The most handed to the kernel in one write of a request body.
SEND_SLICE = 1 << 20
METRICS = ("rtfx", "qps", "latency_mean_s", "latency_p50_s", "latency_p95_s", "latency_p99_s", "rtf_mean", "rtf_p95")


def fail(message):
    raise SystemExit(f"measure: {message}")


# --- the workload ---------------------------------------------------------------


def wav_seconds(wav):
    """Seconds of a RIFF WAVE file held in memory: whole frames of its data
    chunk over its sample rate, as stated by its header."""
    if len(wav) < 12 or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        raise ValueError("not a RIFF WAVE file")
    fmt, data_len, at = None, None, 12
    while at < len(wav):
        if len(wav) - at < 8:
            raise ValueError("the file ends inside a chunk header")
        chunk, size = wav[at : at + 4], struct.unpack_from("<I", wav, at + 4)[0]
        body = at + 8
        if body + size > len(wav):
            raise ValueError(f"the {chunk!r} chunk runs past the end of the file")
        if chunk == b"fmt ":
            if size < 16:
                raise ValueError("the fmt chunk is shorter than 16 bytes")
            _tag, channels, rate, _byte_rate, block_align, bits = struct.unpack_from("<HHIIHH", wav, body)
            fmt = (channels, rate, block_align, bits)
        elif chunk == b"data":
            data_len = size
        at = body + size + (size & 1)  # chunks are padded to an even length
    if fmt is None or data_len is None:
        raise ValueError("no fmt or no data chunk")
    channels, rate, block_align, bits = fmt
    if not channels or not rate or not block_align or block_align != channels * (bits // 8):
        raise ValueError(f"the header states {channels} channel(s), {rate} Hz, {bits} bits, block align {block_align}")
    if data_len % block_align:
        raise ValueError(f"{data_len} data bytes are not a whole number of {block_align}-byte frames")
    seconds = (data_len // block_align) / rate
    if seconds <= 0:
        raise ValueError("the clip has no duration")
    return seconds


class Clip:
    """One recording, held in memory with its length."""

    __slots__ = ("id", "path", "language", "wav", "seconds")

    def __init__(self, clip_id, path, language):
        self.id, self.path, self.language = clip_id, path, language
        try:
            self.wav = path.read_bytes()
            self.seconds = wav_seconds(self.wav)
        except (OSError, ValueError) as e:
            fail(f"{path}: {e}")


def workload(data_dir):
    """[(id, audio path, language)] in the order of the workload: workload.json
    when the directory has one, else its *.wav files sorted by name."""
    data_dir = Path(data_dir)
    listing = data_dir / "workload.json"
    if listing.is_file():
        try:
            clips = json.loads(listing.read_text())["clips"]
            items = [(str(c["id"]), data_dir / c["audio"], c.get("language")) for c in clips]
        except (OSError, ValueError, KeyError, TypeError) as e:
            fail(
                f'{listing}: {e} (expected {{"clips": [{{"id": ..., "audio": "<file relative to it>", "language": ...}}]}})'
            )
    else:
        items = [(p.stem, p, None) for p in sorted(data_dir.glob("*.wav"))]
    if not items:
        fail(f"{data_dir} has no workload.json and no .wav files")
    return items


def pass_clips(items, n):
    """The first n recordings of the workload, in its order; a workload with
    fewer goes round again. Each file is read once."""
    loaded, out = {}, []
    for k in range(n):
        clip_id, path, language = items[k % len(items)]
        key = (clip_id, path, language)
        if key not in loaded:
            loaded[key] = Clip(clip_id, path, language)
        out.append(loaded[key])
    return out


# --- one request ----------------------------------------------------------------


class Target:
    """Where the requests go: scheme, host, port and the two paths."""

    def __init__(self, url):
        parsed = urllib.parse.urlsplit(url if "://" in url else f"http://{url}")
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            fail(f"--url {url!r} is not an http:// or https:// URL")
        prefix = parsed.path.rstrip("/")
        if prefix.endswith(TRANSCRIPTIONS):
            prefix = prefix[: -len(TRANSCRIPTIONS)]
        self.https = parsed.scheme == "https"
        self.host, self.port = parsed.hostname, parsed.port
        self.path, self.health_path = prefix + TRANSCRIPTIONS, prefix + "/health"
        self.url = f"{parsed.scheme}://{parsed.netloc}{self.path}"

    def connection(self, timeout):
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout)


class Request:
    """A request body built before the clock: the multipart head, the WAV file
    as it is and the closing boundary, sent as one body of known length."""

    __slots__ = ("clip", "content_type", "head", "tail", "length")

    def __init__(self, clip, model, language):
        # Text fields in order, then the file. The file name is always
        # audio.wav: nothing about a recording but its bytes reaches the server.
        fields = [("model", model), ("response_format", "json"), ("temperature", "0")]
        language = clip.language or language
        if language:
            fields.append(("language", language))
        while True:
            boundary = "bench-" + secrets.token_hex(16)
            if boundary.encode() not in clip.wav and not any(boundary in value for _, value in fields):
                break
        head = "".join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
            for name, value in fields
        )
        head += f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n'
        self.clip = clip
        self.content_type = f"multipart/form-data; boundary={boundary}"
        self.head, self.tail = head.encode("utf-8"), f"\r\n--{boundary}--\r\n".encode("utf-8")
        self.length = len(self.head) + len(clip.wav) + len(self.tail)


def remaining(deadline, timeout):
    left = deadline - time.perf_counter()
    if left <= 0:
        raise TimeoutError(f"no reply within {timeout:g} s")
    return left


def send_all(sock, data, deadline, timeout):
    """Write `data` in slices of SEND_SLICE bytes. A kernel out of socket
    buffers (ENOBUFS, seen on macOS with 128 uploads at once) is waited out
    rather than failing the request: the bytes still go out whole and in order."""
    view = memoryview(data)
    while view:
        sock.settimeout(remaining(deadline, timeout))
        try:
            sent = sock.send(view[:SEND_SLICE])
        except OSError as e:
            if e.errno != errno.ENOBUFS:
                raise
            time.sleep(0.005)
            continue
        view = view[sent:]


def post(target, req, timeout):
    """Send one request and read its reply. `timeout` is the most the whole
    exchange may take: connecting, sending and the reply together."""
    result = {
        "id": req.clip.id,
        "audio": str(req.clip.path),
        "audio_s": req.clip.seconds,
        "latency_s": None,
        "upload_s": None,
        "transcript": None,
        "error": None,
    }
    start = time.perf_counter()
    deadline = start + timeout
    conn = target.connection(timeout)
    try:
        conn.connect()
        conn.putrequest("POST", target.path, skip_accept_encoding=True)
        conn.putheader("Content-Type", req.content_type)
        conn.putheader("Content-Length", str(req.length))
        conn.endheaders()
        for part in (req.head, req.clip.wav, req.tail):
            send_all(conn.sock, part, deadline, timeout)
        result["upload_s"] = time.perf_counter() - start
        conn.sock.settimeout(remaining(deadline, timeout))
        resp = conn.getresponse()
        raw = resp.read(MAX_REPLY_BYTES + 1)
        remaining(deadline, timeout)
        if not 200 <= resp.status < 300:
            raise ValueError(f"HTTP {resp.status}: {raw[:300].decode('utf-8', 'replace')}")
        if len(raw) > MAX_REPLY_BYTES:
            raise ValueError(f"the reply is longer than {MAX_REPLY_BYTES} bytes")
        reply = json.loads(raw)
        text = reply.get("text") if isinstance(reply, dict) else None
        if not isinstance(text, str):
            raise ValueError('the reply is not a JSON object with a string "text"')
        result["transcript"] = text
    except Exception as e:  # any failure is recorded against the request
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        conn.close()
    result["latency_s"] = time.perf_counter() - start
    return result


# --- one pass -------------------------------------------------------------------


def run_pass(target, requests, timeout):
    """Every request in flight from the start until its reply. All threads
    wait at one barrier; the clock starts when it releases them and stops at
    the last reply. Returns (wall seconds, results in the order sent)."""
    results = [None] * len(requests)
    go = threading.Barrier(len(requests) + 1)

    def worker(i):
        try:
            go.wait()
        except threading.BrokenBarrierError:
            return
        results[i] = post(target, requests[i], timeout)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(len(requests))]
    try:
        for t in threads:
            t.start()
    except RuntimeError as e:
        go.abort()
        fail(f"could not start {len(requests)} threads: {e}")
    go.wait()
    start = time.perf_counter()
    for t in threads:
        t.join()
    return time.perf_counter() - start, results


def mean(values):
    return sum(values) / len(values) if values else None


def percentile(values, pct):
    """Linear interpolation between ranks; None when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    pos = pct / 100.0 * (len(ordered) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarize(wall_s, results):
    """The numbers of one pass. A failed request adds nothing to the audio
    seconds, RTFx, requests per second or RTF; latency is over all requests."""
    done = [r for r in results if r["error"] is None]
    latencies = [r["latency_s"] for r in results]
    rtfs = [r["latency_s"] / r["audio_s"] for r in done if r["audio_s"] > 0]
    uploads = [r["upload_s"] for r in results if r["upload_s"] is not None]
    audio_s = sum(r["audio_s"] for r in done)
    return {
        "wall_s": wall_s,
        "requests": len(results),
        "audio_s": audio_s,
        "errors": len(results) - len(done),
        "rtfx": audio_s / wall_s,
        "qps": len(done) / wall_s,
        "latency_mean_s": mean(latencies),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "latency_p99_s": percentile(latencies, 99),
        "rtf_mean": mean(rtfs),
        "rtf_p95": percentile(rtfs, 95),
        "uploads_done_s": max(uploads) if uploads else None,
    }


def fmt_s(x):
    return "-" if x is None else f"{x:.2f} s"


def report(label, s):
    print(f"{label}: {s['requests']} requests, {s['errors']} failed")
    print(f"  audio       {s['audio_s']:12.1f} s ({s['audio_s'] / 3600:.2f} h)")
    print(f"  wall        {s['wall_s']:12.2f} s")
    print(f"  RTFx        {s['rtfx']:12.1f}")
    print(f"  requests/s  {s['qps']:12.3f}")
    print(f"  latency     p50 {fmt_s(s['latency_p50_s'])}   p95 {fmt_s(s['latency_p95_s'])}")
    print(f"  all uploads sent after {fmt_s(s['uploads_done_s'])}", flush=True)


def save_transcripts(directory, number, results):
    """One JSON line per request, in the order sent, with the server's text as it came."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"pass-{number}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            row = {"id": r["id"], "audio": r["audio"], "audio_s": r["audio_s"]}
            row.update({"error": r["error"]} if r["error"] is not None else {"transcript": r["transcript"]})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def health(target):
    """The status of GET /health, or the reason there is none."""
    conn = target.connection(10)
    try:
        conn.request("GET", target.health_path)
        resp = conn.getresponse()
        resp.read()
        return resp.status
    except OSError as e:
        return f"{type(e).__name__}: {e}"
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument(
        "--data",
        required=True,
        help="directory written by prepare_data.py (workload.json and audio/), or a directory of .wav files",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="the server; requests go to <url>/v1/audio/transcriptions (default %(default)s)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="the model field of every request, e.g. CohereLabs/cohere-transcribe-2.0-nano or CohereLabs/cohere-transcribe-2.0",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=128,
        help="recordings sent at once in a pass: the first N of the workload (default %(default)s)",
    )
    parser.add_argument(
        "--repeat", type=int, default=1, help="timed passes, one after another on the same server (default %(default)s)"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="untimed passes of the same shape before the timed ones (default %(default)s)",
    )
    parser.add_argument("--warmup-data", help="recordings for the warm-up passes (default: those of --data)")
    parser.add_argument(
        "--language",
        default="en",
        help="language field for recordings whose workload entry names none; empty to send none (default %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help="seconds one request may take from connecting to the end of its reply (default %(default)s)",
    )
    parser.add_argument("--out", help="write every pass, every request and the means to this JSON file")
    parser.add_argument(
        "--save-transcripts",
        metavar="DIR",
        help="write DIR/pass-<k>.jsonl: one line per request of timed pass k with the server's transcript",
    )
    parser.add_argument("--no-health-check", action="store_true", help="do not ask GET /health for 200 first")
    args = parser.parse_args()
    if args.concurrency < 1 or args.repeat < 1 or args.warmup < 0 or not args.timeout > 0:
        fail("--concurrency and --repeat must be 1 or more, --warmup 0 or more, --timeout above 0")

    target = Target(args.url)
    if not args.no_health_check:
        status = health(target)
        if status != 200:
            fail(
                f"GET {target.health_path} on {target.host} answered {status}, not 200: is the server up and ready? (--no-health-check skips this)"
            )

    items = workload(args.data)
    if args.concurrency > len(items):
        print(
            f"note: the workload has {len(items)} recordings and a pass {args.concurrency}: it goes round again, so some requests repeat a file byte for byte",
            file=sys.stderr,
        )
    t = time.perf_counter()
    timed = [Request(c, args.model, args.language) for c in pass_clips(items, args.concurrency)]
    warm = timed
    if args.warmup and args.warmup_data:
        warm = [Request(c, args.model, args.language) for c in pass_clips(workload(args.warmup_data), args.concurrency)]
    held = sum(len(c.wav) for c in {id(r.clip): r.clip for r in timed + warm}.values())
    print(
        f"{len(timed)} requests to {target.url}, {sum(r.clip.seconds for r in timed):.1f} s of audio; {held / 1e9:.2f} GB of WAV read in {time.perf_counter() - t:.1f} s",
        flush=True,
    )

    out = {
        "url": target.url,
        "model": args.model,
        "data": str(Path(args.data).resolve()),
        "warmup_data": str(Path(args.warmup_data).resolve()) if args.warmup and args.warmup_data else None,
        "concurrency": args.concurrency,
        "timeout_s": args.timeout,
        "language": args.language or None,
        "warmup": [],
        "passes": [],
    }
    for k in range(1, args.warmup + 1):
        wall_s, results = run_pass(target, warm, args.timeout)
        s = summarize(wall_s, results)
        out["warmup"].append(s)
        print(
            f"warm-up {k} of {args.warmup} (untimed): {s['requests']} requests, {s['errors']} failed, wall {s['wall_s']:.2f} s, RTFx {s['rtfx']:.1f}",
            flush=True,
        )
    for k in range(1, args.repeat + 1):
        wall_s, results = run_pass(target, timed, args.timeout)
        s = summarize(wall_s, results)
        report(f"pass {k} of {args.repeat}", s)
        failed = [r for r in results if r["error"] is not None]
        for r in failed[:10]:
            print(f"  failed: {r['id']}: {r['error']}", file=sys.stderr)
        if len(failed) > 10:
            print(f"  ... and {len(failed) - 10} more failed requests (all in --out)", file=sys.stderr)
        if args.save_transcripts:
            print(f"  transcripts: {save_transcripts(Path(args.save_transcripts), k, results)}", flush=True)
        s["results"] = [
            {key: r[key] for key in ("id", "audio", "audio_s", "latency_s", "upload_s", "error")} for r in results
        ]
        out["passes"].append(s)

    # Arithmetic mean of each number over the timed passes.
    keys = ("wall_s", "audio_s", "errors") + METRICS
    out["mean"] = {
        key: mean([p[key] for p in out["passes"]]) for key in keys if all(p[key] is not None for p in out["passes"])
    }
    if args.repeat > 1:
        m = out["mean"]
        print(
            f"mean of {args.repeat} passes: RTFx {m['rtfx']:.1f}, wall {m['wall_s']:.2f} s, requests/s {m['qps']:.3f}, failed {m['errors']:g} per pass"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
        print(f"results: {args.out}")
    return 1 if any(p["errors"] for p in out["passes"]) else 0


if __name__ == "__main__":
    sys.exit(main())
