#!/usr/bin/env python3
"""console1739.py OUT_ROOT TOKEN...: task 1739 copy of t1745/console1745.py, seeds 45-47 added to the token check, nothing else changed. Task 1745's requests on TT Console's LightX2V through the public video job call
(the call of /home/smarton/chat-run/ttc.py, ttc2.py and ttc3_text.py, which are read only). One token is one clip:
  mos-t-s44   text alone, task 1712's `mo` prompt        ex4s-t-s44  text alone, the hedgehog ex4 prompt
  ex4s-a-s44  start picture (hedgehog ex4)               ex4s-e-s44  start + last picture (hedgehog ex4)
  a trailing `r2` (ex4s-a-s44r2) is the same request again, to see whether the service honours the seed.
The prompts are task 1712's (tt-project/t1526/cases1526.json), the pictures the 1344x768 PNGs its rows were given.
The key is read from the projects' secret file inside this process and goes only to console.tenstorrent.com; it is
never printed, logged, copied or moved. Each clip is saved in a new folder OUT_ROOT/clips/<name>/ with record.json.
No device job. The poll ends after 600 s."""
import base64, hashlib, io, json, os, re, subprocess, sys, time, urllib.error, urllib.request

ROOT = "/home/smarton/fasth3/tt-metal/tt-project"
CASES = json.load(open(ROOT + "/t1526/cases1526.json"))
PIC = "/home/smarton/fasth3/data/t1431/frames/ex4-first.png"
LAST = "/home/smarton/fasth3/data/t1431/frames/ex4-last.png"
MODELS = ("tenstorrent/minimax-h3-fl2va-lightx2v", "tenstorrent/MiniMax-H3-FL2VA-LightX2V", "MiniMaxAI/MiniMax-H3-FL2VA-LightX2V", "MiniMax-H3-FL2VA-LightX2V")
BASE = "https://console.tenstorrent.com"
TOKEN = re.compile(r"(mo|ex4)s-(t|a|e)-s(42|43|44|45|46|47)(r2)?$")


def find(x):
    if isinstance(x, dict):
        if any("console.tenstorrent.com" in str(v) for v in x.values() if isinstance(v, str)):
            return x
        for v in x.values():
            r = find(v)
            if r:
                return r
    elif isinstance(x, list):
        for v in x:
            r = find(v)
            if r:
                return r


KEY = find(json.load(open("/home/smarton/.tt-project/secrets.json")))["key"]


def clean(s):
    return str(s).replace(KEY, "<key>")


def call(method, path, body=None, raw=False, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    url = path if path.startswith("http") else BASE + path
    headers = {"Content-Type": "application/json", "Accept": "*/*" if raw else "application/json"}
    if url.startswith(BASE + "/"):  # the key goes to the console only, never to a storage host a video URL names
        headers["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read()
            return r.status, (b if raw else b.decode(errors="replace"))
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:800].decode(errors="replace")
    except Exception as e:  # a timeout or a dropped connection: reported, the caller decides
        return 0, type(e).__name__


def data_url(path, kind):
    b = open(path, "rb").read()
    if kind == "png":
        return "data:image/png;base64," + base64.b64encode(b).decode()
    from PIL import Image

    buf = io.BytesIO()
    Image.open(io.BytesIO(b)).convert("RGB").save(buf, "JPEG", quality=95, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def urls(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from urls(v)
    elif isinstance(x, list):
        for v in x:
            yield from urls(v)
    elif isinstance(x, str) and (x.startswith("http") or x.startswith("/v1/")):
        if any(k in x for k in ("mp4", "content", "video", "output", "download")):
            yield x


def short(j):
    """The job's answer without the request echo and without signed query strings."""
    if isinstance(j, dict):
        return {k: short(v) for k, v in j.items() if k not in ("prompt", "image", "last_image", "input")}
    if isinstance(j, list):
        return [short(v) for v in j]
    if isinstance(j, str):
        s = j.split("?")[0] if j.startswith("http") else j
        return clean(s if len(s) < 300 else s[:200] + "...")
    return j


def one(out_root, token):
    m = TOKEN.match(token)
    assert m, token
    scene, mode, seed, again = m.group(1), m.group(2), int(m.group(3)), bool(m.group(4))
    assert (scene == "mo") <= (mode == "t"), token
    name = f"ttc-lx-{token}"
    folder = os.path.join(out_root, "clips", name)
    if os.path.exists(os.path.join(folder, "record.json")):
        print("have", name, flush=True)
        return True
    os.makedirs(folder, exist_ok=False)
    prompt = CASES[scene]["video_prompt"]
    rec = {
        "clip": name,
        "service": "TT Console (console.tenstorrent.com), POST /v1/video/jobs",
        "mode": {"t": "text alone", "a": "start picture (image)", "e": "start + last picture (image, last_image)"}[mode],
        "scene": scene,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "seed": seed,
        "duration_asked_s": 10,
        "repeat": again,
        "tries": [],
    }
    j, code, raw = {}, 0, ""
    for kind in ("png", "jpeg") if mode != "t" else ("none",):
        for model in MODELS:
            body = {"model": model, "prompt": prompt, "duration": 10, "seed": seed}
            if mode in "ae":
                body["image"] = data_url(PIC, kind)
            if mode == "e":
                body["last_image"] = data_url(LAST, kind)
            t0 = time.time()
            code, raw = call("POST", "/v1/video/jobs", body)
            rec["tries"].append({"model": model, "picture_sent_as": kind, "code": code, "answer": clean(raw[:300])})
            print("submit", name, model, kind, code, clean(raw[:200]).replace("\n", " "), flush=True)
            if code != 404:
                break
        if code in (200, 201, 202):
            rec.update(model=model, picture_sent_as=kind, picture=PIC if mode in "ae" else None, last_picture=LAST if mode == "e" else None)
            break
    if code not in (200, 201, 202):
        rec["result"] = "refused"
        json.dump(rec, open(os.path.join(folder, "record.json"), "w"), indent=1)
        return False
    job = json.loads(raw)
    jid = job.get("id") or job.get("job_id") or (job.get("job") or {}).get("id")
    rec["submit_answer"] = short(job)
    last, states = None, []
    while time.time() - t0 < 600:
        time.sleep(3)
        code, raw = call("GET", "/v1/video/jobs/%s" % jid)
        j = json.loads(raw) if code == 200 else {}
        st = j.get("status") or (j.get("job") or {}).get("status")
        if st != last:
            states.append([round(time.time() - t0, 1), code, st])
            print("%.0fs" % (time.time() - t0), name, code, st, flush=True)
            last = st
        if st in ("completed", "succeeded", "failed", "error", "cancelled", "canceled"):
            break
    rec["states_seen_s"] = states
    rec["wall_submit_to_final_s"] = round(time.time() - t0, 1)
    rec["final_answer"] = short(j)
    rec["result"] = last
    path = os.path.join(folder, name + ".mp4")
    for u in urls(j):
        code, data = call("GET", u, raw=True, timeout=300)
        if code == 200 and isinstance(data, bytes) and len(data) > 100000:
            open(path, "wb").write(data)
            rec.update(file=path, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), wall_submit_to_file_s=round(time.time() - t0, 1))
            break
        print("download", name, code, u.split("?")[0][:90], flush=True)
    if "file" in rec:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
             "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames,bit_rate,color_range:format=duration",
             "-of", "json", path], capture_output=True, text=True, timeout=120)  # fmt: skip
        try:
            rec["ffprobe"] = json.loads(p.stdout)
        except Exception:
            rec["ffprobe"] = {"error": p.stderr[:300]}
    json.dump(rec, open(os.path.join(folder, "record.json"), "w"), indent=1)
    print("saved" if "file" in rec else "no file", name, rec.get("bytes"), rec.get("sha256", "")[:12], rec["wall_submit_to_final_s"], flush=True)
    return "file" in rec


if __name__ == "__main__":
    ok = [one(sys.argv[1], t) for t in sys.argv[2:]]
    print("done", sum(ok), "of", len(ok), flush=True)
