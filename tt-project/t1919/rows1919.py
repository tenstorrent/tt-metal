"""Task 1919: the table of the voice-split job and its look sheets. Reads only.
  fasth3-cpu python rows1919.py [L=/home/smarton/fasth3/data/t1918] [tag=vs-f6-x483329]
In:  <L>/out/<tag>/rows.jsonl (the driver's rows), <L>/t1919/dense.json (dense1918.py as it is, on the new clips and
     on task 1918's served-job clip), the mp4 clips.
Out: <L>/t1919/rows.md, rows.json; look-<clip>.png (frames 0, 16, 40, 60, 80, 120, 3 x 2) and look-all.png (one line
     a clip, served-job first). The row words and their limits are RULE.txt's (2), written before the job was sent.
"""
import json
import sys

import av
from PIL import Image, ImageDraw

L = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1918"
TAG = sys.argv[2] if len(sys.argv) > 2 else "vs-f6-x483329"
D = f"{L}/t1919"
SERVED = f"{L}/out/sc-f6-x483329"
LOOK = (0, 16, 40, 60, 80, 120)
FAR, NEAR = 46.5, 26.6  # RULE.txt (2): 70 % and 40 % of served-job's 66.4


def _rows(path):
    try:
        return [json.loads(x) for x in open(path) if x.strip()]
    except FileNotFoundError:
        return []


def _word(d120):
    if d120 >= FAR:
        return "ends as far from the start as served-job"
    return "stays near the start" if d120 <= NEAR else "partly"


def _frames(mp4):
    keep = {}
    with av.open(mp4) as c:
        for n, fr in enumerate(c.decode(c.streams.video[0])):
            if n in LOOK:
                keep[n] = Image.fromarray(fr.to_ndarray(format="rgb24"))
            if n >= max(LOOK):
                break
    return keep


def _sheet(tiles, w, h, cols, path):
    rows_ = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, (h + 14) * rows_), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(tiles):
        x, y = w * (i % cols), (h + 14) * (i // cols)
        sheet.paste(im.resize((w, h), Image.LANCZOS), (x, y + 14))
        draw.text((x + 3, y + 1), label, fill=(255, 255, 255))
    sheet.save(path)


def main():
    dense = {r["clip"]: r for r in _rows_json(f"{D}/dense.json")}
    drv = {r["name"]: r for r in _rows(f"{SERVED}/rows.jsonl") if r.get("kind") == "clip" and r["clip"] == "served-job"}
    other = [r for r in _rows(f"{L}/out/{TAG}/rows.jsonl")]
    drv.update({r["name"]: r for r in other if r.get("kind") == "clip"})
    ref_video = drv["served-job-f6"]["noise"]["video"]
    ref_cond = drv["served-job-f6"]["noise"]["cond_first"]
    table, tiles_all = [], []
    for name, r in drv.items():
        d = dense.get(name)
        nz = r.get("noise") or {}
        row = {"clip": r["clip"], "seed": r["seed"], "refs": r["refs"], "voice": (r.get("voice") or {}),
               "packed": r.get("seq"), "hooked": nz.get("hooked"), "noise_video": str(nz.get("video"))[:16],
               "noise_cond_first": str(nz.get("cond_first"))[:16], "wall_s_not_a_speed_row": r.get("wall_s_not_a_speed_row"),
               "mp4_sha256": str(r.get("mp4_sha256"))[:16]}
        if int(r["seed"]) == 42:
            row["like_for_like_noise"] = bool(nz.get("hooked")) and nz.get("video") == ref_video and nz.get("cond_first") == ref_cond
        else:
            row["like_for_like_noise"] = "another seed: " + ("hooked" if nz.get("hooked") else "NOT hooked")
        if d:
            row.update({"d0": d["d0"], "run_step_ge_4": d["frames_with_step_ge_4"], "peak_step": d["max_step_1_120"],
                        "step_every_8": d["grey_step_every_8"], "d_to_120": d["d_to_120"], "row_word": _word(d["d0"]["120"])})
        else:
            row["dense"] = "not read"
        table.append(row)
        mp4 = f"{SERVED if r['clip'] == 'served-job' else L + '/out/' + TAG}/{name}.mp4"
        try:
            fr = _frames(mp4)
        except Exception as exc:  # a clip that is not there is said, not fatal
            row["look"] = f"no frames: {type(exc).__name__}"
            continue
        _sheet([(f"frame {n}  {r['clip']}", fr[n]) for n in LOOK if n in fr], 448, 256, 3, f"{D}/look-{r['clip']}.png")
        tiles_all += [(f"{n} {r['clip']}", fr[n]) for n in LOOK if n in fr]
    if tiles_all:
        _sheet(tiles_all, 224, 128, len(LOOK), f"{D}/look-all.png")
    extra = [r for r in other if r.get("kind") != "clip"]
    json.dump({"rows": table, "other_rows": extra}, open(f"{D}/rows.json", "w"), indent=1)
    out = ["| clip | seed | references | packed | noise like for like | frame 0 against 22 / 40 / 80 / 120 | frames with step >= 4 | peak step (frame) | row word |",
           "|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        if "d0" not in t:
            out.append(f"| {t['clip']} | {t['seed']} | {t['refs']} | {t['packed']} | {t['like_for_like_noise']} | not read | | | |")
            continue
        d0, run, pk = t["d0"], t["run_step_ge_4"], t["peak_step"]
        runs = f"{run[0]}-{run[1]} ({run[2]} frames)" if run else "none"
        out.append(f"| {t['clip']} | {t['seed']} | {', '.join(t['refs'])} | {t['packed'][0]} -> {t['packed'][1]} | {t['like_for_like_noise']} | "
                   f"{d0['22']} / {d0['40']} / {d0['80']} / {d0['120']} | {runs} | {pk[0]} ({pk[1]}) | {t['row_word']} |")
    for e in extra:
        out.append(f"\nother row: {json.dumps(e)[:400]}")
    open(f"{D}/rows.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def _rows_json(path):
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return []


if __name__ == "__main__":
    main()
