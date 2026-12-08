# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""post1463.py: task #1463, the numbers and sheets of arms A, M-dev, M-host and M-dev2 that need no tool of another
task: the latent PCC and per-channel level shift against A, the mean luma of every frame from the lossless frames,
the last frame's luma PSNR between arms, and one sheet a frame (rows: arms; columns: the frame at half size, two
crops at 2x). post1463.py <out dir> <name=yuv=rows.npy> ... ; the first arm is the reference. CPU only.
post1463.py pairs ... : clip against clip, frame for frame; post1463.py summary ... : jobs 2's one-screen summary."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
FRAME = W * H * 3 // 2
SHEET_FRAMES = (0, 8, 24, 120, 242)
CROPS = ((504, 288), (96, 96), (912, 432))  # x, y of 336 x 192 crops shown at 2x


def frames(path):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    assert data.size % FRAME == 0, f"{path}: {data.size} bytes is no whole number of frames"
    return data.reshape(-1, FRAME)


def rgb(frame):
    y = frame[: W * H].reshape(H, W)
    u = frame[W * H : W * H + W * H // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1)
    v = frame[W * H + W * H // 4 :].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1)
    return Image.merge("YCbCr", [Image.fromarray(np.ascontiguousarray(p)) for p in (y, u, v)]).convert("RGB")


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else round(float(10 * np.log10(255.0**2 / mse)), 2)


def main():
    out = Path(sys.argv[1])
    arms = [a.split("=") for a in sys.argv[2:]]
    names = [a[0] for a in arms]
    vids = {n: frames(y) for n, y, _ in arms}
    lats = {n: np.load(r).astype(np.float64) for n, _, r in arms}
    ref = names[0]
    luma = {n: [round(float(v[i, : W * H].mean()), 3) for i in range(v.shape[0])] for n, v in vids.items()}
    rec = {"frames": {n: int(v.shape[0]) for n, v in vids.items()}, "luma": luma, "latent": {}, "pairs": {}}
    for n in names:
        rec["latent"][n] = {
            "shape": list(lats[n].shape),
            "mean": round(float(lats[n].mean()), 5),
            "std": round(float(lats[n].std()), 5),
        }
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pair = {}
            if lats[a].shape == lats[b].shape:
                pair["latent_pcc"] = round(float(np.corrcoef(lats[a].ravel(), lats[b].ravel())[0, 1]), 5)
                diff = (lats[b] - lats[a]).reshape(-1, lats[a].shape[-1]).mean(axis=0)
                pair["latent_channel_shift_max_abs"] = round(float(np.abs(diff).max()), 4)
                pair["latent_mean_shift"] = round(float((lats[b] - lats[a]).mean()), 5)
            k = min(vids[a].shape[0], vids[b].shape[0])
            pair["luma_diff_b_minus_a"] = {
                str(f): round(luma[b][f] - luma[a][f], 2) for f in (0, 8, 24, 60, 120, 180, 242) if f < k
            }
            pair["luma_diff_mean_frames_1_on"] = round(
                float(np.mean([luma[b][f] - luma[a][f] for f in range(1, k)])), 3
            )
            pair["luma_psnr"] = {
                str(f): psnr(vids[a][f, : W * H], vids[b][f, : W * H]) for f in (0, 8, 24, 120, 242) if f < k
            }
            rec["pairs"][f"{b}-vs-{a}"] = pair
    (out / "measure.json").write_text(json.dumps(rec) + "\n")
    short = {k: {x: y for x, y in v.items()} for k, v in rec["pairs"].items()}
    print(
        json.dumps(
            {
                "luma_8_24_120": {n: [luma[n][f] for f in (8, 24, 120) if f < len(luma[n])] for n in names},
                "pairs": short,
            }
        )
    )
    sheets = out / "sheets"
    sheets.mkdir(exist_ok=True)
    for f in SHEET_FRAMES:
        if any(f >= v.shape[0] for v in vids.values()):
            continue
        sheet = Image.new("RGB", (672 * (1 + len(CROPS)), 384 * len(names)))
        for row, n in enumerate(names):
            im = rgb(np.asarray(vids[n][f]))
            sheet.paste(im.resize((672, 384), Image.LANCZOS), (0, 384 * row))
            for col, (x, y) in enumerate(CROPS):
                sheet.paste(
                    im.crop((x, y, x + 336, y + 192)).resize((672, 384), Image.NEAREST), (672 * (col + 1), 384 * row)
                )
            ImageDraw.Draw(sheet).text((6, 384 * row + 4), f"{n} f{f} Y {luma[n][f]:.1f}", fill=(255, 255, 0))
        sheet.save(sheets / f"f{f:03d}.jpg", quality=92)
    # one strip of the difference to the reference, 8x gain, for the frames of the rows
    for f in (24, 120):
        strip = Image.new("L", (672 * (len(names) - 1), 384))
        for col, n in enumerate(names[1:]):
            d = vids[n][f, : W * H].astype(np.int16).reshape(H, W) - vids[ref][f, : W * H].astype(np.int16).reshape(
                H, W
            )
            strip.paste(
                Image.fromarray(np.clip(128 + 8 * d, 0, 255).astype(np.uint8)).resize((672, 384), Image.BILINEAR),
                (672 * col, 0),
            )
        strip.save(sheets / f"diff-vs-{ref}-f{f:03d}.jpg", quality=90)


def pairs():
    """post1463.py pairs <out json> <name>=<a.yuv>=<b.yuv>[=<a.rows.npy>=<b.rows.npy>] ...: is clip a clip b, frame
    for frame (lossless frames), and are their denoised latents the same."""
    out, rec = Path(sys.argv[2]), {}
    for spec in sys.argv[3:]:
        name, *p = spec.split("=")
        r = {"a": p[0], "b": p[1]}
        missing = [x for x in p[:2] if not Path(x).is_file()]
        if missing:
            r.update(identical=None, missing=missing)
        else:
            a, b = (np.memmap(x, dtype=np.uint8, mode="r") for x in p[:2])
            r["bytes"] = [int(a.size), int(b.size)]
            if a.size != b.size or a.size % FRAME:
                r.update(identical=False, max_abs_diff=None)
            else:
                worst, differing = 0, 0
                for i in range(0, a.size, FRAME):
                    m = int(np.abs(a[i : i + FRAME].astype(np.int16) - b[i : i + FRAME].astype(np.int16)).max())
                    worst, differing = max(worst, m), differing + int(m > 0)
                r.update(identical=worst == 0, max_abs_diff=worst, frames=a.size // FRAME, frames_differing=differing)
        if len(p) >= 4 and all(Path(x).is_file() for x in p[2:4]):
            la, lb = (np.load(x).astype(np.float64) for x in p[2:4])
            same = la.shape == lb.shape
            r["latent_identical"] = bool(same and np.array_equal(la, lb))
            r["latent_max_abs_diff"] = float(np.abs(la - lb).max()) if same else None
        rec[name] = r
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001 - a missing part is a line of the summary, not an error
        return None


def _cut(v, n=260):
    return (v if isinstance(v, str) else json.dumps(v))[:n]


def _top(e):
    return max(e["max_rel"])


def summary():
    """post1463.py summary <post2 dir> <out root> <chain files prefix> <frames note>: one screen of verdicts."""
    post, out, chain, frames_note = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
    wa, wx, e2 = out / "flashw2a", out / "flashx2b", out / "e2e2b"
    done, jobs = Path(chain + ".done"), []
    try:
        for row in Path(chain + ".state").read_text().splitlines():
            f = row.split("\t")
            if len(f) >= 5 and f[1] == "end":
                jobs.append(f"{f[0]} job {f[2]} {f[3]} exit {f[4]}")
    except OSError:
        pass
    rc = done.read_text().strip() if done.exists() else "not ended"
    lines = [f"t1463 jobs 2, chain {Path(chain).name}: rc {rc}; " + "; ".join(jobs)]
    way, wayx = _json(wa / "wayback.json") or {}, _json(wx / "wayback.json") or {}
    lines.append(
        f"tree: {sorted({str(v.get('tree'))[:12] for v in (*way.values(), *wayx.values())}) or 'no wayback.json'}"
    )
    made = _json(post / "pairs.json") or {}

    def same(name):
        r = made.get(name)
        if r is None:
            return f"{name}: not compared"
        if r.get("identical") is None:
            return f"{name}: clip missing ({[Path(x).name for x in r.get('missing', [])]})"
        return (
            f"{name}: identical: {str(r['identical']).lower()} (max abs difference {r.get('max_abs_diff')}, "
            f"{r.get('frames_differing')} of {r.get('frames')} frames differ; latent identical: {str(r.get('latent_identical')).lower()}, "
            f"latent max abs difference {r.get('latent_max_abs_diff')})"
        )

    def checks(recs, to):
        got = [v for k, v in sorted(recs.items()) if v.get("to") == to and not k.startswith("load")]
        if not got:
            return f"no check of a swap to {to}"
        return "; ".join(
            f"swap {v['swap']} after {v['checked_after']}: {'ok' if v['ok'] else 'NOT ok ' + _cut(v['problems'], 220)}"
            for v in got
        )

    lines.append("W1 way back to the 8-step HyperFlow: " + checks(way, "hyperflow"))
    lines.append("W1 " + same("H1-vs-H0"))
    lines.append("5.6 Flash after each adopt: " + checks(way, "flash"))
    lines.append("5.6 " + same("F2-vs-F1"))
    lines.append("row Y twin " + same("F1-vs-mhost1"))
    lines.append(
        "W2 single-file model (built and loaded only, no render): "
        + checks(wayx, "file")
        + "; Flash: "
        + checks(wayx, "flash")
    )
    lines.append("W2 " + same("F3-vs-F1"))
    m = _json(post / "measure.json") or {}
    pair = m.get("pairs", {}).get("F1-vs-A")
    if pair:
        lines.append(
            f"row Y, F1 minus A: luma at frames {_cut(pair.get('luma_diff_b_minus_a'))}; mean after frame 0 "
            f"{pair.get('luma_diff_mean_frames_1_on')}; latent PCC {pair.get('latent_pcc')}"
        )
        luma = m.get("luma", {})
        lines.append(
            "  mean luma at frames 8/24/120: "
            + "; ".join(f"{n} {[luma[n][f] for f in (8, 24, 120) if f < len(luma[n])]}" for n in luma)
        )
    else:
        lines.append("row Y, F1 against A: no row in measure.json")
    st = _json(post / "steps" / "F1-vs-A.json")
    keys = ("psnr_last_vs_last_picture", "psnr_first_vs_start_picture", "pcc_vs_S", "psnr_vs_S_mean")
    lines.append(
        "  last frame against the last picture (steps/F1-vs-A.json): "
        + (_cut({k: st[k] for k in keys if k in st}, 320) if st else "missing")
    )
    for n in ("A", "F1", "F2"):
        try:
            y = next(
                row for row in (post / "dark" / f"{n}.txt").read_text(errors="replace").splitlines() if "mean Y" in row
            )
        except (OSError, StopIteration):
            y = "missing"
        lines.append(f"  dark.py {n}: {y[:200]}")
    e = _json(e2 / "e2e.json")
    lines.append(
        "device test: "
        + (f"{e['verdict']} ({e['test']}; {e['summary'][:120]}); log {e['log']}" if e else "no e2e.json")
    )
    rb = _json(wa / "readback_hyperflow.json")
    if rb and "mix_accumulated" in rb:
        local = {x: {s: _top(v) for s, v in rb["local"][x].items()} for x in ("t", "r")}
        lines.append(
            f"read-back 8-step HyperFlow (gate {rb.get('gate')}, {len(rb.get('rows', []))} rows; error over the row's top value): "
            f"mix against host float64 {_top(rb['mix_accumulated'])}, the whole call {_top(rb['whole_vs_host64'])}; "
            f"cancellation up to {max(rb['cancellation'])}; op-local {_cut(local, 300)}"
        )
    else:
        lines.append(
            "read-back 8-step HyperFlow: " + _cut(rb or _json(wa / "readback_hyperflow.error.json") or "missing", 320)
        )
    tb = _json(wa / "readback_turbo.json")
    lines.append(
        "read-back Turbo (LightX2V, 4 forwards): "
        + (_cut({k: tb[k] for k in ("applicable", "why", "error") if k in tb}, 420) if tb else "missing")
    )
    ends = []
    for arm in (wa, e2, wx):
        try:
            tail = [
                row
                for row in (arm / "run.last.log").read_text(errors="replace").splitlines()
                if row.startswith("=") and " in " in row
            ][-1:]
        except OSError:
            tail = []
        ends.append(f"{arm.name}: {(tail[0].strip('= ') if tail else 'no end line')[:70]}")
    lines.append("last run of each arm: " + "; ".join(ends))
    lines.append(f"lossless frames folders: {frames_note}")
    lines.append(f"files: {post}/ measure.out measure.json pairs.json dark/ steps/ sheets/f024.jpg sheets/f120.jpg")
    print("\n".join(lines))


def _sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def summary3():
    """post1463.py summary3 <post3 dir> <out root> <chain files prefix> <frames note>: one screen of verdicts of the one
    job on the head after the release() fix (arms e2e3c and flashw3c), beside job 748 on the head before it."""
    post, out, chain, frames_note = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
    wc, old, e2 = out / "flashw3c", out / "flashw2a", out / "e2e3c"
    done, jobs = Path(chain + ".done"), []
    try:
        for row in Path(chain + ".state").read_text().splitlines():
            f = row.split("\t")
            if len(f) >= 5 and f[1] == "end":
                jobs.append(f"{f[0]} job {f[2]} {f[3]} exit {f[4]}")
    except OSError:
        pass
    rc = done.read_text().strip() if done.exists() else "not ended"
    lines = [f"t1463 job 3, chain {Path(chain).name}: rc {rc}; " + "; ".join(jobs)]
    way, was = _json(wc / "wayback.json") or {}, _json(old / "wayback.json") or {}
    lines.append(
        f"tree: {sorted({str(v.get('tree'))[:12] for v in way.values()}) or 'no wayback.json'}; "
        f"job 748 before the fix: {sorted({str(v.get('tree'))[:12] for v in was.values()})}"
    )
    made = _json(post / "pairs.json") or {}

    def same(name):
        r = made.get(name)
        if r is None:
            return f"{name}: not compared"
        if r.get("identical") is None:
            return f"{name}: clip missing ({[Path(x).name for x in r.get('missing', [])]})"
        return (
            f"{name}: identical: {str(r['identical']).lower()} (max abs difference {r.get('max_abs_diff')}, "
            f"{r.get('frames_differing')} of {r.get('frames')} frames differ; latent identical: {str(r.get('latent_identical')).lower()}, "
            f"latent max abs difference {r.get('latent_max_abs_diff')})"
        )

    def checks(to):
        got = [v for k, v in sorted(way.items()) if v.get("to") == to and not k.startswith("load")]
        if not got:
            return f"no check of a swap to {to}"
        return "; ".join(
            f"swap {v['swap']} after {v['checked_after']}: {'ok' if v['ok'] else 'NOT ok ' + _cut(v['problems'], 220)}"
            f" (two_time {_cut(v['now'].get('two_time'), 40)}, temb_from_host {v['now'].get('temb_from_host')})"
            for v in got
        )

    def before(name, stem):
        new, was_ = wc / f"flashw3c-{stem}.mp4", old / f"flashw2a-{stem}.mp4"
        a, b = _sha(new), _sha(was_)
        r = made.get(f"{name}-vs-job748") or {}
        return (
            f"{name}: latent identical: {str(r.get('latent_identical')).lower()} (max abs difference {r.get('latent_max_abs_diff')}); "
            f"mp4 sha256 {a} against {b}: {'same' if a and a == b else 'DIFFERENT' if a and b else 'missing'}"
        )

    swaps = []
    try:
        for row in (wc / "setup.jsonl").read_text().splitlines():
            r = json.loads(row)
            if r.get("kind") == "swap":
                swaps.append(f"to {r['to']} by {r['how']} {r['seconds']} s")
    except (OSError, ValueError):
        pass
    lines.append(
        "swaps (the rig calls adopt and release only, no hand step after release): "
        + ("; ".join(swaps) or "none recorded")
    )
    lines.append("W1 way back to the 8-step HyperFlow: " + checks("hyperflow"))
    lines.append("W1 " + same("H1-vs-H0"))
    lines.append("5.6 Flash after each adopt: " + checks("flash"))
    lines.append("5.6 " + same("F2-vs-F1"))
    f, h = "ex4s-n243-f6-e-s44", "hex4s-n243-f8-e-s44"
    lines.append(
        "this head against the head before the fix (job 748; its lossless frames are deleted, so latents and mp4):"
    )
    for name, stem in (("F1", f"{f}-F1"), ("F2", f"{f}-F2"), ("H0", f"{h}-H0"), ("H1", f"{h}-H1")):
        lines.append("  " + before(name, stem))
    e = _json(e2 / "e2e.json")
    lines.append(
        "device test: "
        + (
            f"{e['verdict']} ({e['test']}; {e['summary'][:120]}); tree {str(e.get('tree'))[:12]}; log {e['log']}"
            if e
            else "no e2e.json"
        )
    )
    rb = _json(wc / "readback_hyperflow.json")
    if rb and "mix_accumulated" in rb:
        lines.append(
            f"read-back 8-step HyperFlow (gate {rb.get('gate')}): mix against host float64 {_top(rb['mix_accumulated'])}"
        )
    ends = []
    for arm in (e2, wc):
        try:
            tail = [
                row
                for row in (arm / "run.last.log").read_text(errors="replace").splitlines()
                if row.startswith("=") and " in " in row
            ][-1:]
        except OSError:
            tail = []
        ends.append(f"{arm.name}: {(tail[0].strip('= ') if tail else 'no end line')[:70]}")
    lines.append("last run of each arm: " + "; ".join(ends))
    lines.append(f"lossless frames: {frames_note}")
    lines.append(f"files: {post}/pairs.json, {wc}/wayback.json, {e2}/e2e.json")
    print("\n".join(lines))


if __name__ == "__main__":
    {"pairs": pairs, "summary": summary, "summary3": summary3}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
