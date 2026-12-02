"""beside1123.py OUT.txt: the list of the beside-arms the chat agent rendered through serving on 12-02 (read only).

Task #1123 renders none of these again (coordinator update of 03:10 PST 12-02). Each row is read from the chat
agent's own records: hf/page/meta.json (file time, render seconds, box), hf/lane-*.txt (serving mode, forwards, seed,
start input) and ffprobe (size, frames, length). The release is the one the coordinator's update names for the mode's
box; no file of the chat agent records it. Run: python -I beside1123.py OUT.txt
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys
import zoneinfo

HF = "/home/smarton/chat-run/hf"
PST = zoneinfo.ZoneInfo("America/Los_Angeles")
# the coordinator's update: 585a80615 carries full attention on the 4 and 8 step ErosMax and Mystic modes
RELEASE = {"om-f3-gbh01": "585a80615", "om-f1-gbh02": "67bad3cb6"}
MODEL = {
    "h3-10eros-max": "ErosMax low-step file (v1t)", "h3-10eros-max-mystic": "ErosMax low-step file + Mystic 0.25 (v1tm025)",
    "h3-10eros-max-nt": "ErosMax full steps (v1n)", "h3-10eros-max-mystic-nt": "ErosMax + Mystic 0.25 full steps (v1nm025)",
    "h3-fast": "base H3 + LightX2V (4 forwards)", "h3-hyperflow": "base H3 + HyperFlow (8 forwards)", "h3": "base H3 full steps",
}
LIVE = {"live/lx-ex4-i2v-10s-s44.mp4": ("h3-fast", "-", "44", "first"), "live/hf-ex4-i2v-10s-s44.mp4": ("h3-hyperflow", "-", "44", "first")}


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_read_packets", "-of", "json", path], capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    fps = int(num) / int(den)
    return f"{s['width']}x{s['height']}", int(s["nb_read_packets"]), fps


def main(out):
    lanes = dict(LIVE)
    for lane in "bef":
        for line in open(f"{HF}/lane-{lane}.txt"):
            p = line.split()
            if len(p) == 5:
                lanes[p[0]] = tuple(p[1:])
    meta = {v["src"]: v for v in json.load(open(f"{HF}/page/meta.json")).values()}
    rows = []
    for rel in sorted(lanes):
        path = f"{HF}/{rel}"
        if not os.path.exists(path):
            rows.append((rel, None))
            continue
        mode, forwards, seed, start = lanes[rel]
        size, frames, fps = probe(path)
        m = meta.get(path, {})
        when = datetime.datetime.fromtimestamp(os.path.getmtime(path), PST).strftime("%m-%d %H:%M PST")
        box = m.get("box") or "not recorded"
        rows.append((rel, {
            "case": "hedgehog ex4 start frame" if start == "first" else "alley text", "seed": seed, "mode": mode, "model": MODEL[mode],
            "forwards": forwards if forwards != "-" else {"h3-fast": "4", "h3-hyperflow": "8"}.get(mode, "49 (50 steps)"),
            "size": size, "frames": frames, "seconds": round(frames / fps, 3), "box": box,
            "release": RELEASE.get(box, "67bad3cb6 (the update's word for this mode)"), "render_s": m.get("render_s"),
            "written": when, "bytes": os.path.getsize(path), "path": path,
        }))
    lines, seen = [], {}
    for rel, r in rows:
        if r is not None:  # a byte copy of another listed clip is no arm of its own
            digest = hashlib.sha256(open(r["path"], "rb").read()).hexdigest()
            if digest in seen:
                lines.append(f"{r['path']}: the same bytes as {seen[digest]}, not a clip of its own")
                continue
            seen[digest] = r["path"]
        if r is None:
            lines.append(f"{rel}: named in a lane file, no clip on disk")
            continue
        lines.append(f"{r['path']}\n    {r['case']}, seed {r['seed']}, {r['model']} (serving mode {r['mode']}), {r['forwards']} forwards, "
                     f"{r['size']}, {r['frames']} frames = {r['seconds']} s\n    release {r['release']}, box {r['box']}, "
                     f"render {r['render_s'] if r['render_s'] is not None else 'not recorded'} s, written {r['written']}, {r['bytes']} bytes")
    text = "\n".join(lines) + "\n"
    with open(out + ".tmp", "w") as f:
        f.write(text)
    os.replace(out + ".tmp", out)
    print(text)
    print(f"BESIDE1123 {sum(1 for _, r in rows if r)} clips, {sum(1 for _, r in rows if r is None)} named without a file")


if __name__ == "__main__":
    main(sys.argv[1])
