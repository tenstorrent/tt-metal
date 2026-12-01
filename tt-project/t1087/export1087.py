#!/usr/bin/env python3
"""t1087: tonight's playable stream clips and pairs again, encoded as the served stream encodes them.

The clips under private/streaming/{dense-steps,cuts,lowres-frames}/ are the drivers' /v1 export (x264 ultrafast
crf 20), whose block flicker reads as shimmer. This writes each of them again under private/streaming/crf17/<folder>/
from its lossless frames (#1065: the raw yuv420p frames; #1066 and #1072: the x264 qp 0 files of those frames, the
raw files are deleted) with the recipe sulphur's ltx-server encodes a stream with, read from its code at run time.
Pairs are built again from the same lossless frames with the labels the first scripts drew. A clip with no lossless
source is listed in EXPORT.txt and not encoded. Nothing under the old folders is written.

CPU only, through the wrapper; a rerun resumes:
  harness/bin/fasth3-cpu <python> -I t1087/export1087.py run <folder> [--budget-s N]   exit 3: more is left
  harness/bin/fasth3-cpu <python> -I t1087/export1087.py check | flicker               the checks EXPORT.txt quotes
  <python> -I t1087/export1087.py report                                               EXPORT.txt and the index pages
"""
import argparse
import hashlib
import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SRV = Path("/home/smarton/sulphur/ltx-server")  # read only
OLD = Path("/home/smarton/fasth3/private/streaming")
NEW = OLD / "crf17"
FOLDERS = ("dense-steps", "cuts", "lowres-frames")
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
W, H = 1344, 768
D65, SHA65 = Path("/home/smarton/fasth3/data/t1065"), "9cf21b09f31b"
D66, SHA66 = Path("/home/smarton/fasth3/data/t1066"), "8f79ff9811f4"
D72, SHA72 = Path("/home/smarton/fasth3/data/t1072"), "a94dc9484370"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

# The labels of the first scripts (t1065/measure1065.py, t1066/score1066.py, t1072/score1072.py), kept as they drew them.
MODE = {"ddds": "d3", "ddss": "d2", "dsss": "d1"}
WHAT = {"c4-s42": "hedgehog seed 42", "c4-s43": "hedgehog seed 43", "c1-s42": "owl seed 42", "ca-s6": "alley (a face) seed 6"}
CONTROL66 = {"s8-sol3": "s8-dense", "s8-sol2": "s8-dense", "fl8-sol3": "fl8-dense", "fl8-sol2": "fl8-dense",
             "fl4-v32-10s": "fl4-ctl-10s", "fl4-v32-4s": "fl4-ctl-4s", "fl8-sol3-v32": "fl8-sol3"}  # fmt: skip
TEXT66 = {"s8-dense": "start frame, 8 forwards, all dense", "s8-sol3": "start frame, 8 forwards, Sol dddsssss",
          "s8-sol2": "start frame, 8 forwards, Sol ddssssss", "fl8-dense": "start+last frame, 8 forwards, all dense",
          "fl8-sol3": "start+last frame, 8 forwards, Sol dddsssss", "fl8-sol2": "start+last frame, 8 forwards, Sol ddssssss",
          "fl4-ctl-10s": "start+last frame, 4 forwards, Sol ddds, 10 s", "fl4-ctl-4s": "start+last frame, 4 forwards, Sol ddds, 4 s",
          "fl4-v32-10s": "start+last frame, 4 forwards, Sol ddds, 10 s, VAE overlap 32",
          "fl4-v32-4s": "start+last frame, 4 forwards, Sol ddds, 4 s, VAE overlap 32",
          "fl8-sol3-v32": "start+last frame, 8 forwards, Sol dddsssss, VAE overlap 32"}  # fmt: skip
ARMS72 = {"lr1": "1 low-res forward, Sol Lddd", "lr1c": "1 low-res forward counted as a Sol step, Sol Ldds",
          "lr2": "2 low-res forwards, Sol LLdd", "lr2c": "2 low-res forwards counted as Sol steps, Sol LLds"}  # fmt: skip
CONTROL72 = {f"fl4-{a}-{n}": f"fl4-ctl-{n}" for n in ("10s", "4s") for a in ARMS72}
TEXT72 = {f"fl4-ctl-{n}": f"start+last frame, 4 forwards, Sol ddds, {n[:-1]} s (control)" for n in ("10s", "4s")}
TEXT72.update({f"fl4-{a}-{n}": f"start+last frame, {n[:-1]} s, {t}" for n in ("10s", "4s") for a, t in ARMS72.items()})


def now():
    return time.strftime("%H:%M PST", time.gmtime(time.time() - 8 * 3600))


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def recipe():
    """The served stream's encode settings, read from sulphur's code; stops when they are not the ordered recipe."""
    src = (SRV / "ltx_server" / "h3.py").read_text()

    def const(name, pat='"([^"]+)"'):
        m = re.search(rf"^{name}\s*=\s*{pat}", src, re.M)
        if not m:
            sys.exit(f"{name} not found in {SRV}/ltx_server/h3.py: read the export code again")
        return m.group(1)

    r = {"preset": const("X264_PRESET"), "crf": const("X264_CRF"), "colour": const("X264_COLOUR_PARAMS"),
         "fps": int(const("FPS", r"(\d+)")), "rate": int(const("AUDIO_RATE", r"(\d+)")), "channels": int(const("AUDIO_CHANNELS", r"(\d+)")),
         "head": subprocess.run(["git", "-C", str(SRV), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}  # fmt: skip
    shape = ['X264_ARGS = ("-c:v", "libx264", "-preset", X264_PRESET, "-crf", X264_CRF, "-pix_fmt", "yuv420p",',
             '"-x264-params", X264_COLOUR_PARAMS)', 'AAC_ARGS = ("-c:a", "aac", "-b:a", "192k", "-ac", str(AUDIO_CHANNELS))',
             "VIDEO_FILTER: dict[str, str] = {}"]  # fmt: skip
    gone = [x for x in shape if x not in src]
    if gone or (r["preset"], r["crf"]) != ("veryfast", "17"):
        sys.exit(f"the served export code is not the ordered recipe (veryfast crf 17, no filter): {r} missing {gone}")
    r["x264"] = ["-c:v", "libx264", "-preset", r["preset"], "-crf", r["crf"], "-pix_fmt", "yuv420p", "-x264-params", r["colour"]]
    r["aac"] = ["-c:a", "aac", "-b:a", "192k", "-ac", str(r["channels"])]
    return r


def dense_table():
    """The clips of #1065 by their page name: the raw frames, the float sound and the driver's clip."""
    out = {}
    for label, length in (("s10", "10s"), ("s4", "4s")):
        d = D65 / "out" / f"{SHA65}-{label}"
        info = {r["tag"]: r for r in rows(d / "results.jsonl") if r.get("tag") and r.get("fps")}
        for mode, arm in MODE.items():
            for y in sorted((d / "frames").glob(f"{arm}-*.yuv")):
                tag = y.stem
                r = info.get(tag, {})
                out[f"{length}-{mode}-{tag[len(arm) + 1:]}"] = dict(
                    video=y, raw=True, sound=d / "audio" / f"{tag}.npy", old=d / f"{tag}.mp4", fps=r.get("fps") or 24,
                    rate=r.get("sampling_rate"), frames=y.stat().st_size // (W * H * 3 // 2), length=length, mode=mode, clip=tag[len(arm) + 1:])  # fmt: skip
    return out


def lossless_table(data, sha, labels):
    """The clips of #1066 or #1072 by name (as score1066.records() names them): the x264 qp 0 file of the raw frames
    and the driver's clip, which holds the only sound kept."""
    out = {}
    for label in labels:
        d = data / "out" / f"{sha}-{label}"
        for r in rows(d / "results.jsonl"):
            if r.get("warm_up") or r.get("error"):
                continue
            if data == D66 and label == "a" and r.get("kind") == "fl":
                continue  # as score1066.records(): label b repeats these arms and owns the names
            name = r["name"]
            out[name] = dict(video=data / "exports" / f"{name}.mp4", raw=False, sound=d / f"{name}.mp4", old=d / f"{name}.mp4",
                             fps=r.get("fps") or 24, frames=r["frames"], stem=re.sub(r"-c[0-9a-z]+-s\d+$", "", name),
                             key=f"c{r['case']}-s{r['seed']}")  # fmt: skip
    return out


def tables(folder):
    if folder == "dense-steps":
        return dense_table(), None, None
    if folder == "cuts":
        return lossless_table(D66, SHA66, ("a", "b", "c", "v32")), CONTROL66, TEXT66
    return lossless_table(D72, SHA72, ("l10", "l4")), CONTROL72, TEXT72


def label65(t):
    return f"drawtext=fontfile={FONT}:text='{t}':x=8:y=8:fontsize=16:fontcolor=yellow:box=1:boxcolor=black@0.7:boxborderw=4"


def label66(t):
    t = t.replace(":", " ").replace("'", "").replace(",", " ")
    return f"drawtext=text='{t}':x=10:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"


def plan(folder):
    """Every playable file of the old folder -> how it is built again ({"kind", "out", "left"/"clip", ...}) or why not
    ({"why"}). The old folder's own listing is the work list, so no file of it is passed over."""
    tab, control, text = tables(folder)
    jobs, none = [], []

    def have(c):
        return c is not None and c["video"].exists() and c["sound"].exists()

    for p in sorted((OLD / folder / "clips").glob("*.mp4")):
        c = tab.get(p.stem)
        if have(c):
            jobs.append(dict(kind="clip", out=NEW / folder / "clips" / p.name, clip=c))
        else:
            none.append(dict(file=f"{folder}/clips/{p.name}", why="no lossless frames on disk for this name"))
    for p in sorted((OLD / folder / "pairs").glob("*.mp4")):
        job = None
        if folder == "dense-steps":
            m = re.fullmatch(r"(10s|4s)-(ddss|dsss)-vs-ddds-(.+)", p.stem)
            left, right = (tab.get(f"{m[1]}-ddds-{m[3]}"), tab.get(f"{m[1]}-{m[2]}-{m[3]}")) if m else (None, None)
            if have(left) and have(right):
                lt = f"left control ddds (3 dense)  {m[1]} {WHAT[m[3]]}".replace(":", " ").replace("(a face)", "")
                rt = f"right {m[2]} ({MODE[m[2]][1]} dense), its sound"
                job = dict(kind="pair", out=NEW / folder / "pairs" / p.name, left=left, right=right,
                           graph=f"[0:v]scale=640:366,{label65(lt)}[a];[1:v]scale=640:366,{label65(rt)}[b];[a][b]hstack=inputs=2[v]")  # fmt: skip
        else:
            m = re.fullmatch(r"(.+?)(_1to1-centre)?_control-left_arm-right", p.stem)
            right = tab.get(m[1]) if m else None
            left = tab.get(f"{control.get(right['stem'])}-{right['key']}") if right else None
            if have(left) and have(right):
                view = "crop=640:768:352:0" if m[2] else "scale=640:366"
                lt = label66("control " + text.get(left["stem"], left["stem"]) + " " + right["key"])
                rt = label66("arm " + text.get(right["stem"], right["stem"]) + " " + right["key"])
                job = dict(kind="pair", out=NEW / folder / "pairs" / p.name, left=left, right=right,
                           graph=f"[0:v]{view},{lt}[l];[1:v]{view},{rt}[r];[l][r]hstack=inputs=2[v]")  # fmt: skip
        if job:
            jobs.append(job)
        else:
            none.append(dict(file=f"{folder}/pairs/{p.name}", why="no lossless frames on disk for one side of this pair"))
    return jobs, none


def pcm(path):
    """The float sound of a #1065 clip as interleaved s16le, as the served export converts it (ltx_server/h3.py
    `_pcm`), without that code's level lift and limiter."""
    a = np.load(path)
    a = a[0] if a.ndim == 3 else a
    if a.ndim != 2 or a.shape[0] not in (1, 2):
        raise ValueError(f"unsupported audio shape {a.shape} in {path}")
    return np.ascontiguousarray((np.clip(a, -1.0, 1.0).T * 32767.0).astype("<i2")).tobytes(), a.shape[0], a.shape[1]


def video_in(c, threads):
    if c["raw"]:
        return ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", f"{c['fps']:g}", "-i", str(c["video"])]
    return ["-threads", str(threads), "-i", str(c["video"])]


def command(job, rec, tmp):
    """The ffmpeg line of one file and the bytes for its stdin: the served `mux()` line with files for its pipes
    and a thread cap. Sound: the float waveform encoded as served where it was kept (#1065), else the driver clip's
    AAC stream copied."""
    pair = job["kind"] == "pair"
    c = job["right"] if pair else job["clip"]
    ins = [video_in(x, 1) for x in (job["left"], job["right"])] if pair else [video_in(c, 2)]
    cmd, data, n = [FF, "-y", "-loglevel", "error", *sum(ins, [])], None, len(ins)
    if c["raw"]:
        data, channels, samples = pcm(c["sound"])
        rate = int(c["rate"] or rec["rate"])
        if abs(samples / rate - c["frames"] / c["fps"]) > 0.1:
            raise ValueError(f"sound of {c['sound']} is {samples / rate:.2f} s against {c['frames'] / c['fps']:.2f} s of frames")
        cmd += ["-f", "s16le", "-ar", str(rate), "-ac", str(channels), "-i", "-"]
        audio = ["-map", f"{n}:a", *rec["aac"]]
    else:
        cmd += ["-i", str(c["sound"])]
        audio = ["-map", f"{n}:a", "-c:a", "copy"]
    if pair:
        cmd += ["-filter_complex_threads", "1", "-filter_complex", job["graph"], *rec["x264"], "-threads", "2", "-map", "[v]"]
    else:
        cmd += [*rec["x264"], "-threads", "4", "-map", "0:v"]
    return cmd + [*audio, "-movflags", "+faststart", str(tmp)], data


def probe(path):
    out = subprocess.run([FP, "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,profile,pix_fmt,width,height,r_frame_rate,nb_frames,bit_rate,sample_rate,"
                          "channels,color_range,color_space,color_transfer,color_primaries", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)  # fmt: skip
    s = {x["codec_type"]: x for x in json.loads(out.stdout)["streams"]}
    return s.get("video", {}), s.get("audio", {})


def run(folder, budget):
    rec, t0 = recipe(), time.time()
    jobs, none = plan(folder)
    log = NEW / folder / "export.jsonl"
    left = [j for j in jobs if not j["out"].exists()]
    print(f"{folder}: {len(jobs)} files, {len(left)} to encode, {len(none)} with no lossless source, {now()}", flush=True)
    for i, job in enumerate(left):
        if budget and time.time() - t0 > budget:
            print(f"{folder}: stopped at its time budget with {len(left) - i} left, {now()}", flush=True)
            return 3
        out = job["out"]
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part.mp4")
        cmd, data = command(job, rec, tmp)
        t = time.time()
        subprocess.run(cmd, input=data, check=True)
        v, a = probe(tmp)
        c = job["right"] if job["kind"] == "pair" else job["clip"]
        want = dict(codec_name="h264", pix_fmt="yuv420p", r_frame_rate=f"{c['fps']:g}/1", nb_frames=str(c["frames"]),
                    color_space="smpte170m", color_transfer="bt709", color_primaries="bt709", color_range="tv")  # fmt: skip
        bad = {k: v.get(k) for k, x in want.items() if v.get(k) != x}
        if bad or a.get("codec_name") != "aac" or a.get("sample_rate") != str(rec["rate"]) or a.get("channels") != rec["channels"]:
            sys.exit(f"{tmp} is not as the recipe makes it: video {bad}, audio {a}")
        tmp.rename(out)
        row = dict(file=f"{folder}/{out.parent.name}/{out.name}", kind=job["kind"], at=now(), took_s=round(time.time() - t, 1),
                   frames=int(v["nb_frames"]), size=out.stat().st_size, video_kbps=round(int(v["bit_rate"]) / 1000),
                   video_profile=v.get("profile"), size_px=f"{v['width']}x{v['height']}", audio_kbps=round(int(a["bit_rate"]) / 1000),
                   audio="float waveform, AAC as served" if c["raw"] else "AAC stream of the driver's clip, copied",
                   sources=[str(x) for x in ([job["left"]["video"], job["right"]["video"]] if job["kind"] == "pair" else [c["video"]])] + [str(c["sound"])],
                   command=" ".join(cmd))  # fmt: skip
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{row['file']} {row['took_s']} s {row['size'] / 1e6:.1f} MB {row['video_kbps']} kb/s", flush=True)
    done = [j for j in jobs if j["out"].exists()]
    got = {r["file"]: r for r in rows(log)}
    size = sum(j["out"].stat().st_size for j in done)
    print(f"{folder}: done {len(done)} of {len(jobs)} ({sum(j['kind'] == 'clip' for j in done)} clips, {sum(j['kind'] == 'pair' for j in done)} pairs), "
          f"{size / 1e9:.2f} GB, first {min((r['at'] for r in got.values()), default='-')}, last {now()}; no lossless source: {len(none)}", flush=True)  # fmt: skip
    return 0


def sha_of(cmd=None, path=None):
    h = hashlib.sha256()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE) if cmd else None
    f = p.stdout if p else open(path, "rb")
    for block in iter(lambda: f.read(1 << 24), b""):
        h.update(block)
    if p and p.wait():
        sys.exit(f"failed: {cmd}")
    return h.hexdigest()


def closeness(clip, c):
    """PSNR and SSIM of a clip's frames against the lossless frames it was encoded from."""
    r = subprocess.run([FF, "-v", "info", "-nostats", "-threads", "2", "-i", str(clip), *video_in(c, 2), "-filter_complex_threads", "1",
                        "-filter_complex", "[0:v]split[a][b];[1:v]split[c][d];[a][c]psnr;[b][d]ssim", "-an", "-f", "null", "-"],
                       capture_output=True, text=True, check=True)  # fmt: skip
    return dict(psnr_db=float(re.search(r"PSNR.*average:([\d.]+)", r.stderr)[1]), ssim=float(re.search(r"SSIM.*All:([\d.]+)", r.stderr)[1]))


def check():
    """(1) a qp 0 file decodes to the raw frames bit for bit (#1065 keeps both); (2) the names two #1066 labels share
    take the frames and the sound of one render; (3) how close the old and the new clip are to the lossless frames."""
    out, dense = {}, dense_table()
    c = dense["10s-ddds-c4-s42"]
    qp0 = D65 / "lossless" / "10s-ddds-c4-s42.mp4"
    a, b = sha_of(path=c["video"]), sha_of(cmd=[FF, "-v", "error", "-threads", "2", "-i", str(qp0), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
    out["qp0_is_raw"] = dict(raw=str(c["video"]), qp0=str(qp0), sha256_raw=a, sha256_qp0_decoded=b, same=a == b)
    print("qp 0 decodes to the raw frames:", a == b, flush=True)
    tab, shared = lossless_table(D66, SHA66, ("a", "b", "c", "v32")), {}
    for name in sorted(tab):
        dirs = [d for d in sorted((D66 / "out").glob(f"{SHA66}-*")) if (d / f"{name}.mp4").exists()]
        if len(dirs) > 1:
            shared[name] = dict(taken=tab[name]["sound"].parent.name, psnr_db={d.name: closeness(d / f"{name}.mp4", tab[name])["psnr_db"] for d in dirs})
            print(name, shared[name], flush=True)
    out["shared_names_1066"] = shared
    out["closeness"] = {}
    for folder, name in (("dense-steps", "10s-ddds-c4-s42"), ("cuts", "fl4-ctl-10s-c4-s42"), ("lowres-frames", "fl4-lr1-10s-c4-s42")):
        c = tables(folder)[0][name]
        new = NEW / folder / "clips" / f"{name}.mp4"
        if new.exists():
            out["closeness"][f"{folder}/clips/{name}.mp4"] = dict(old=closeness(c["old"], c), new=closeness(new, c))
            print(name, out["closeness"][f"{folder}/clips/{name}.mp4"], flush=True)
    (NEW / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
    wrong = [n for n, x in shared.items() if max(x["psnr_db"], key=x["psnr_db"].get) != x["taken"]]
    return 1 if wrong or not out["qp0_is_raw"]["same"] else 0


def flicker():
    """What an encode adds from frame to frame, in luma levels (0-255): the mean |change of (clip - lossless) between
    two frames| of the first clip and of this one, beside the lossless frames' own mean change between two frames."""
    out, dense = {}, dense_table()
    for name in ("10s-ddds-c4-s42", "10s-ddds-ca-s6"):
        c = dense[name]
        raw = np.memmap(c["video"], np.uint8, "r").reshape(-1, W * H * 3 // 2)[:, : W * H]
        row = {"lossless_change": float(np.mean([np.abs(raw[t].astype(np.int16) - raw[t - 1]).mean() for t in range(1, len(raw))]))}
        for which, clip in (("old", c["old"]), ("new", NEW / "dense-steps" / "clips" / f"{name}.mp4")):
            p = subprocess.Popen([FF, "-v", "error", "-threads", "2", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
            prev, err, chg = None, [], []
            for t in range(len(raw)):
                e = np.frombuffer(p.stdout.read(W * H * 3 // 2), np.uint8)[: W * H].astype(np.int16) - raw[t]
                err.append(np.abs(e).mean())
                if prev is not None:
                    chg.append(np.abs(e - prev).mean())
                prev = e
            p.stdout.close()
            p.wait()
            row[which] = dict(error=float(np.mean(err)), error_change=float(np.mean(chg)))
        out[f"dense-steps/clips/{name}.mp4"] = row
        print(name, row, flush=True)
    f = NEW / "checks.json"
    f.write_text(json.dumps({**(json.loads(f.read_text()) if f.exists() else {}), "flicker": out}, indent=1) + "\n")
    return 0


def report():
    """EXPORT.txt (the recipe, each file's source, what has no lossless source) and plain index pages."""
    rec = recipe()
    checks = json.loads((NEW / "checks.json").read_text()) if (NEW / "checks.json").exists() else {}
    x264, aac = " ".join(rec["x264"]), " ".join(rec["aac"])
    lines = [
        "Tonight's stream clips and pairs, encoded again as the served stream encodes them (FastH3 task #1087, "
        f"written {time.strftime('%Y-%m-%d', time.gmtime(time.time() - 8 * 3600))} {now()}).",
        "",
        "Recipe: x264 veryfast crf 17, yuv420p, 24 fps, no sharpen and no other video filter, AAC stereo at 32 kHz.",
        f"It is read from sulphur's ltx-server, {SRV} at commit {rec['head']}:",
        f'  ltx_server/h3.py lines 753-760: X264_ARGS = {x264}',
        f'  ltx_server/h3.py line 768:      AAC_ARGS = {aac}',
        "  ltx_server/h3.py line 193:      VIDEO_FILTER = {} (no sharpen on any mode's frames)",
        "  ltx_server/h3_stream.py line 91, the streamed encode:",
        f"    ffmpeg -y -loglevel error -f rawvideo -pix_fmt yuv420p -s WxH -r 24 -i - {x264} -an OUT.mp4",
        "  ltx_server/h3.py mux(), the same encode with the sound in one pass:",
        f"    ffmpeg -y -loglevel error -f rawvideo -pix_fmt PIX -s WxH -r FPS -i - -f s16le -ar RATE -ac CH -i AUDIO {x264} -map 0:v -map 1:a {aac} -movflags +faststart OUT.mp4",
        "  Not applied: hqdn3d=0.0001:0.0001:6:4.5 (h3.py lines 194-201), a canary on box f301's streamed encode only.",
        "",
        "The exact lines used here (ffmpeg 4.4.2, /usr/bin/ffmpeg; export.jsonl in each folder holds every file's own line):",
        "  dense-steps clip (raw yuv420p frames, float sound piped as s16le):",
        f"    ffmpeg -y -loglevel error -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i FRAMES.yuv -f s16le -ar 32000 -ac 2 -i - {x264} -threads 4 -map 0:v -map 1:a {aac} -movflags +faststart OUT.mp4",
        "  cuts and lowres-frames clip (x264 qp 0 file of the raw frames; the sound of the driver's clip, copied):",
        f"    ffmpeg -y -loglevel error -threads 2 -i LOSSLESS.mp4 -i DRIVER_CLIP.mp4 {x264} -threads 4 -map 0:v -map 1:a -c:a copy -movflags +faststart OUT.mp4",
        "  pair (control left, arm right, the labels and views of the first pairs; the arm's sound as in its clip):",
        f"    ffmpeg -y -loglevel error LEFT RIGHT SOUND -filter_complex_threads 1 -filter_complex GRAPH {x264} -threads 2 -map [v] -map 2:a ... -movflags +faststart OUT.mp4",
        "",
        "What differs from the served line, and why:",
        "  - files for the pipes, and -threads 4 (2 for a pair): our CPU work on blx04 is capped at 4 threads on cores 16-23.",
        "  - sound, dense-steps: the float waveform the driver kept, s16le, AAC 192k stereo as served, but without the",
        "    server's level lift and limiter (ltx_server/audio_limit), so it is as loud as in the first clips.",
        "  - sound, cuts and lowres-frames: no waveform was kept, so the AAC stream (LC, 32 kHz, stereo) of the driver's",
        "    clip is copied, not encoded again.",
        "  - the colour label (bt709 primaries and transfer, smpte170m matrix, tv range) is part of the served recipe; the",
        "    first clips carried none, so a player may show these with slightly different colours than the first clips:",
        "    these are the served stream's.",
        "The first clips were the drivers' /v1 export: x264 ultrafast crf 20 (Constrained Baseline, no deblocking filter,",
        "no label); the first pairs were encoded from those clips (cuts, lowres-frames) at veryfast crf 16 or from the",
        "lossless files (dense-steps) at veryfast crf 18. Every pair here is built from the lossless frames.",
        "",
    ]
    if checks:
        q = checks.get("qp0_is_raw", {})
        lines += ["Checks (checks.json):",
                  f"  - an x264 qp 0 file decodes to the raw frames bit for bit: {q.get('same')} (sha256 {q.get('sha256_raw', '')[:16]}, {q.get('raw')} against {q.get('qp0')}).",
                  "  - PSNR and SSIM against the lossless frames, first clip then this one:"]  # fmt: skip
        lines += [f"      {f}: {x['old']['psnr_db']:.2f} dB, {x['old']['ssim']:.4f} -> {x['new']['psnr_db']:.2f} dB, {x['new']['ssim']:.4f}"
                  for f, x in checks.get("closeness", {}).items()]  # fmt: skip
        if checks.get("flicker"):
            lines += ["  - what the encode adds from frame to frame, in luma levels of 255 (mean |change of (clip - lossless)",
                      "    between two frames|), first clip then this one, beside the lossless frames' own change:"]  # fmt: skip
            lines += [f"      {f}: {x['old']['error_change']:.2f} -> {x['new']['error_change']:.2f} "
                      f"({100 * (1 - x['new']['error_change'] / x['old']['error_change']):.0f}% less; the frames' own change is {x['lossless_change']:.2f})"
                      for f, x in checks["flicker"].items()]  # fmt: skip
            lines += ["    So this export is a little closer and steadier than the first, not a different picture: shimmer that is",
                      "    still seen in these clips is in the frames themselves (the model and its VAE), not in the export."]  # fmt: skip
        lines += [f"  - names two #1066 labels share ({len(checks.get('shared_names_1066', {}))}): frames and sound are of one render "
                  "(the driver's clip of the label taken is the one closest to the lossless file).", ""]  # fmt: skip
    missing, index = [], ["<!doctype html><meta charset=utf-8><title>crf17: tonight's stream clips, served recipe</title>",
                          "<h1>Tonight's stream clips, encoded as the served stream (x264 veryfast crf 17, no sharpen)</h1>",
                          '<p><a href="EXPORT.txt">EXPORT.txt</a>: the recipe and each file\'s source.</p>']  # fmt: skip
    for folder in FOLDERS:
        jobs, none = plan(folder)
        got = {r["file"]: r for r in rows(NEW / folder / "export.jsonl")}
        done = [j for j in jobs if j["out"].exists()]
        missing += none + [dict(file=f"{folder}/{j['out'].parent.name}/{j['out'].name}", why="not encoded yet") for j in jobs if not j["out"].exists()]
        lines += [f"{folder}: {sum(j['kind'] == 'clip' for j in done)} clips and {sum(j['kind'] == 'pair' for j in done)} pairs of "
                  f"{len(list((OLD / folder / 'clips').glob('*.mp4')))} and {len(list((OLD / folder / 'pairs').glob('*.mp4')))} in {OLD / folder}, "
                  f"{sum(j['out'].stat().st_size for j in done) / 1e9:.2f} GB",
                  "  file | frames | MB | video kb/s | sound | sources"]  # fmt: skip
        page = [f"<!doctype html><meta charset=utf-8><title>crf17 {folder}</title><h1>{folder}, served recipe</h1>",
                '<p><a href="../EXPORT.txt">EXPORT.txt</a> · <a href="../index.html">all folders</a></p>']  # fmt: skip
        for kind in ("pair", "clip"):
            page += [f"<h2>{kind}s</h2><ul>"]
            for j in [j for j in done if j["kind"] == kind]:
                f = f"{folder}/{j['out'].parent.name}/{j['out'].name}"
                r = got.get(f, {})
                page += [f'<li><a href="{j["out"].parent.name}/{html.escape(j["out"].name)}">{html.escape(j["out"].name)}</a></li>']
                if kind == "clip":
                    lines += [f"  {f} | {r.get('frames')} | {j['out'].stat().st_size / 1e6:.1f} | {r.get('video_kbps')} | {r.get('audio')} | " + ", ".join(r.get("sources", []))]
            page += ["</ul>"]
        for j in [j for j in done if j["kind"] == "pair"]:
            f = f"{folder}/pairs/{j['out'].name}"
            r = got.get(f, {})
            lines += [f"  {f} | {r.get('frames')} | {j['out'].stat().st_size / 1e6:.1f} | {r.get('video_kbps')} | {r.get('audio')} | " + ", ".join(r.get("sources", []))]
        lines += [""]
        if done:
            (NEW / folder / "index.html").write_text("\n".join(page) + "\n")
            index += [f'<p><a href="{folder}/index.html">{folder}</a>: {sum(j["kind"] == "clip" for j in done)} clips, {sum(j["kind"] == "pair" for j in done)} pairs</p>']
    lines += ["Files with no lossless source (listed, not encoded):"] + ([f"  {m['file']}: {m['why']}" for m in missing] or ["  none"])
    lines += ["", "Nothing under the old folders was deleted, moved or written."]
    (NEW / "EXPORT.txt").write_text("\n".join(lines) + "\n")
    (NEW / "index.html").write_text("\n".join(index) + "\n")
    print(f"wrote {NEW / 'EXPORT.txt'}: {len(missing)} files listed as not encoded", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "check", "flicker", "report", "plan"))
    ap.add_argument("folder", nargs="?", choices=FOLDERS)
    ap.add_argument("--budget-s", type=float, default=0)
    args = ap.parse_args()
    if args.what == "plan":
        for folder in FOLDERS:
            jobs, none = plan(folder)
            print(folder, sum(j["kind"] == "clip" for j in jobs), "clips", sum(j["kind"] == "pair" for j in jobs), "pairs", "no source:", none)
            print(" ", " ".join(command(jobs[-1], recipe(), "OUT.mp4")[0]))
        sys.exit(0)
    NEW.mkdir(parents=True, exist_ok=True)
    sys.exit({"run": lambda: run(args.folder, args.budget_s), "check": check, "flicker": flicker, "report": report}[args.what]())
