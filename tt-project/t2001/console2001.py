"""Task 2001: the mallow clip from TT Console, with ONE job request.

cd /home/smarton/fasth3/tt-metal && tt-project/harness/bin/ttp secret env tt-cloud -- \
    /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t2001/console2001.py <outdir>      (--check first: no request at all)

POST <base>/v1/video/jobs (model, prompt, duration 10, seed 42, image + last_image as JPEG quality 95 data URLs), poll
GET <base>/v1/video/jobs/<id> every 5 s, fetch video_url WITHOUT the key. <base> = OPENAI_BASE_URL less a trailing /v1, key =
OPENAI_API_KEY; the key goes only to console.tenstorrent.com over https, redirects are not followed with it, it is never printed.

Never a second POST: the script posts only if <outdir> has none of job.json, post-sent.json, post-failed.json.
  post-sent.json    written (exclusive create) just before the POST: a run that died in the POST is not repeated
  job.json          written directly after a 2xx answer with a job id; a later run only polls this id
  post-failed.json  the POST failed (status code, first 500 characters of the body); no later run posts
Polling stops 200 s after the script's start with exit 75: run it again to go on polling.
On completed: clip-console-s42.mp4 (through clip-console-s42.part.mp4) and done-console-s42.json. Exit 1: failed, see the output.
"""
import base64
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

IN = Path("/home/smarton/fasth3/data/t2001/in")
MODEL = "tenstorrent/minimax-h3-fl2va-lightx2v"
SEED, DURATION, ARM = 42, 10, "console"
HOST = "console.tenstorrent.com"
AGENT = "fasth3-t2001-console2001/1.0"
POLL_S, BUDGET_S = 5, 200
T0 = time.time()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A request that carries the key is never redirected: urllib would copy the Authorization header to the new host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


KEYED = urllib.request.build_opener(NoRedirect)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stamp(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def say(text):
    print("console2001: " + text, flush=True)


def write_json(path, obj):
    tmp = path.with_name("." + path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def host_path(url):
    u = urllib.parse.urlsplit(url)
    return f"{u.scheme}://{u.hostname}{u.path}"


def no_query(v):
    """The answer's fields, a URL with a query string cut to host and path (the query may carry a signature)."""
    if isinstance(v, dict):
        return {k: no_query(x) for k, x in v.items()}
    if isinstance(v, list):
        return [no_query(x) for x in v]
    if isinstance(v, str) and v.startswith("data:"):
        return f"<data URL, {len(v)} characters>"
    if isinstance(v, str) and "://" in v[:12] and "?" in v:
        return host_path(v) + " <query string not kept>"
    return v


def keyed(method, url, key, body=None, timeout=60):
    """One request with the key. Returns (status, body text); an HTTP error status is returned, not raised."""
    head = {"Authorization": "Bearer " + key, "User-Agent": AGENT, "Accept": "application/json"}
    if body is not None:
        head["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=head, method=method)
    try:
        with KEYED.open(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def clean(text, key):
    return text.replace(key, "<key>") if key else text


def inner(a):
    return a["job"] if isinstance(a, dict) and isinstance(a.get("job"), dict) else a


def find_video(a):
    if isinstance(a, dict):
        for k in ("video_url", "url"):
            if isinstance(a.get(k), str) and a[k]:
                return a[k]
        for v in a.values():
            u = find_video(v)
            if u:
                return u
    if isinstance(a, list):
        for v in a:
            u = find_video(v)
            if u:
                return u
    return None


def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    check = "--check" in sys.argv[1:]
    if len(args) != 1:
        sys.exit(__doc__)
    out = Path(args[0])
    clip, done = out / f"clip-{ARM}-s{SEED}.mp4", out / f"done-{ARM}-s{SEED}.json"
    if clip.is_file() and done.is_file():
        say(f"already done: {clip}")
        return 0

    base = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    u = urllib.parse.urlsplit(base)
    if not base or not key:
        sys.exit("console2001: OPENAI_BASE_URL or OPENAI_API_KEY is not set (run under: ttp secret env tt-cloud -- ...)")
    if u.scheme != "https" or u.hostname != HOST or u.username or u.query or u.fragment:
        sys.exit(f"console2001: the base URL is not https://{HOST}: stop, nothing sent")
    jobs = base + "/v1/video/jobs"

    prompt_raw = (IN / "prompt.txt").read_bytes()
    prompt = prompt_raw.decode("utf-8").strip()
    pics, urls = {}, {}
    from PIL import Image

    for n in ("first", "last"):
        raw = (IN / f"{n}.png").read_bytes()
        im = Image.open(io.BytesIO(raw))
        if im.size != (1344, 768):
            sys.exit(f"console2001: {n}.png is {im.size}, not 1344x768: stop, nothing sent")
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=95)
        pics[n] = {"png_sha256": sha(raw), "jpeg_sha256": sha(buf.getvalue()), "jpeg_bytes": buf.tell()}
        urls[n] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    body = json.dumps({"model": MODEL, "prompt": prompt, "duration": DURATION, "seed": SEED, "image": urls["first"],
                       "last_image": urls["last"]}).encode("utf-8")
    state = {n: (out / n).is_file() for n in ("job.json", "post-sent.json", "post-failed.json")}
    if check:
        say(f"check only, nothing sent. POST would go to {host_path(jobs)}; body {len(body)} bytes; prompt {len(prompt)} characters; "
            f"jpeg {pics['first']['jpeg_bytes']} + {pics['last']['jpeg_bytes']} bytes; key set: {bool(key)}; in {out}: {state}")
        return 0
    out.mkdir(parents=True, exist_ok=True)

    if state["job.json"]:
        job = json.loads((out / "job.json").read_text())
        say(f"job.json is there: no POST, polling job {job['id']}")
    elif state["post-failed.json"]:
        sys.exit(f"console2001: {out}/post-failed.json is there: the one POST failed, no second POST")
    else:
        try:
            fd = os.open(out / "post-sent.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            sys.exit(f"console2001: {out}/post-sent.json is there without job.json: a POST went out and its answer was not kept; no second POST")
        sent = time.time()
        os.write(fd, (json.dumps({"sent_at": stamp(sent), "sent_at_epoch": sent, "to": host_path(jobs), "body_bytes": len(body)}) + "\n").encode())
        os.close(fd)
        say(f"POST {host_path(jobs)} ({len(body)} bytes)")
        try:
            code, text = keyed("POST", jobs, key, body, timeout=60)
        except Exception as e:  # noqa: BLE001 - any failure of the one POST is recorded, never retried
            write_json(out / "post-failed.json", {"status": None, "error": f"{type(e).__name__}: {clean(str(e), key)[:300]}", "body": "", "at": stamp()})
            sys.exit(f"console2001: POST failed: {type(e).__name__}: {clean(str(e), key)[:300]}")
        answered = time.time()
        jid, ans = None, None
        try:
            ans = json.loads(text)
            jid = ans.get("id") or ans.get("job_id") or (ans.get("job") or {}).get("id")
        except (ValueError, AttributeError):
            pass
        if not 200 <= code < 300 or not jid:
            write_json(out / "post-failed.json", {"status": code, "body": clean(text, key)[:500], "at": stamp(answered)})
            sys.exit(f"console2001: POST failed: HTTP {code}: {clean(text, key)[:500]}")
        job = {"id": str(jid), "model": MODEL, "seed": SEED, "duration": DURATION, "http_status": code, "prompt_file_sha256": sha(prompt_raw),
               "prompt_sent_sha256": sha(prompt.encode("utf-8")), "first_png_sha256": pics["first"]["png_sha256"],
               "last_png_sha256": pics["last"]["png_sha256"], "first_jpeg_sha256": pics["first"]["jpeg_sha256"],
               "last_jpeg_sha256": pics["last"]["jpeg_sha256"], "posted_at": stamp(sent), "posted_at_epoch": sent,
               "answered_at_epoch": answered, "post_answer": no_query(ans)}
        write_json(out / "job.json", job)
        say(f"POST answered HTTP {code}, job {job['id']}; {out}/job.json written")

    one = f"{jobs}/{urllib.parse.quote(job['id'], safe='')}"
    last = None
    while True:
        try:
            code, text = keyed("GET", one, key, timeout=30)
        except (urllib.error.URLError, OSError) as e:
            code, text = None, f"{type(e).__name__}: {clean(str(e), key)[:200]}"
        ans = None
        if code is not None and 200 <= code < 300:
            try:
                ans = json.loads(text)
            except ValueError:
                pass
        if ans is None and code is not None and 400 <= code < 500 and code != 429:
            sys.exit(f"console2001: GET job {job['id']}: HTTP {code}: {clean(text, key)[:300]}")
        status = str(inner(ans).get("status")) if isinstance(ans, dict) else f"no answer (HTTP {code}: {clean(text, key)[:120]})"
        if status != last:
            say(f"{time.time() - T0:.0f} s: job {job['id']}: {status}")
            last = status
        if isinstance(ans, dict) and status.lower() in ("completed", "succeeded", "failed", "error", "cancelled", "canceled"):
            break
        if time.time() - T0 + POLL_S > BUDGET_S:
            say(f"still {status} after {BUDGET_S} s: run again to go on polling (no POST)")
            return 75
        time.sleep(POLL_S)
    seen = time.time()
    kept = no_query(ans)
    if status.lower() not in ("completed", "succeeded"):
        write_json(out / f"failed-{ARM}-s{SEED}.json", {"job": job["id"], "model": MODEL, "status": status, "answer": kept, "at": stamp(seen)})
        say(f"job {job['id']} ended as {status}: " + json.dumps(kept)[:500])
        return 1
    video = find_video(ans)
    if not video:
        write_json(out / f"failed-{ARM}-s{SEED}.json", {"job": job["id"], "model": MODEL, "status": status, "answer": kept, "at": stamp(seen),
                                                       "why": "no video_url in the answer"})
        say("completed, but the answer has no video_url: " + json.dumps(kept)[:500])
        return 1
    video = urllib.parse.urljoin(base + "/", video)
    say(f"fetching {host_path(video)} (no key)")
    part = out / f"clip-{ARM}-s{SEED}.part.mp4"
    h, size = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(urllib.request.Request(video, headers={"User-Agent": AGENT}), timeout=60) as r, open(part, "wb") as f:
            ctype = r.headers.get("Content-Type")
            for b in iter(lambda: r.read(1 << 20), b""):
                f.write(b)
                h.update(b)
                size += len(b)
    except urllib.error.HTTPError as e:
        say(f"the fetch failed: HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]} (run again: no POST, it polls and fetches)")
        return 1
    except (urllib.error.URLError, OSError) as e:
        say(f"the fetch failed: {type(e).__name__}: {str(e)[:200]} (run again: no POST, it polls and fetches)")
        return 1
    if size < 10000 or part.read_bytes()[4:8] != b"ftyp":
        say(f"the fetched file is not an mp4 ({size} bytes, content type {ctype}): kept as {part}")
        return 1
    os.replace(part, clip)
    took = round(seen - job["posted_at_epoch"], 1)
    write_json(done, {"job": job["id"], "model": MODEL, "status": status, "seed": SEED, "duration": DURATION, "requests": 1,
                      "post_to_completed_s": took,
                      "post_to_completed_note": "wall seconds from sending the POST to the first poll (every 5 s) that read this status"
                                                + ("" if job.get("answered_at_epoch", 0) >= T0 else "; the poll was taken up again by a later run"),
                      "at": stamp(seen), "answer": kept, "video_from": host_path(video), "content_type": ctype,
                      "file": clip.name, "bytes": size, "sha256": h.hexdigest()})
    say(f"job {job['id']} {status}, {took} s from the POST; {clip} {size} bytes sha256 {h.hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
