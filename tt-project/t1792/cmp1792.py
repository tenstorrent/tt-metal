"""task 1792: our device Flash against the authors' CPU reference (dense attention, fp32), forward by forward.

  /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I tt-project/t1792/cmp1792.py \
      --dev /home/smarton/fasth3/data/flash-authors-ref/dev-text-s42 --ref <folder with forwardNN.pt> \
      --case text --out <rows.jsonl>

Device side (drive1792.py, one folder per arm, <dev>/<case>-<arm>/, float32 .npy in row form):
  fNN-x, fNN-xa      forward NN's input latent (video, audio), target rows only, NN from 00
  fNN-v, fNN-va      forward NN's output (the velocity), target rows only
  start-video/-audio the host rows handed to the denoise, final-video/-audio what it returns (condition rows first)
Reference side (tt-project/t1517/ref1517.py): forwardNN.pt with x, v (condition rows first), xa, va, timestep
  (1 - sigma: video, audio), r (the step's end point, 1 - next sigma). Its latent after forward NN is
  x + (r - timestep) * v on the target rows (checked here against forwardNN+1's x where both files exist), so no
  sigma table is needed and the final latent is the step of forward 05. final-latents.pt / final-audio-latents.pt
  are in the decoder's form (5-D, unpacked) and are not compared.

Per (case, arm) and forward 1..6, against the reference: Pearson correlation (PCC), cosine and relative error
(|ours - ref| / |ref|) of the video velocity and of the video latent after the step, the audio likewise; "final" is
the latent after forward 6. Also: forward 1's input against the start noise (--noise, the folder the reference was
given), and each sparse arm against our own dense arm (device only, no reference needed).
Reference forwards that are missing (the render still runs) print as "-"; the rest is compared.
Printed first per arm:   text dense: PCC f1..f6 0.xxxx ... | final 0.xxxx | rel err % ... | final ...
(PCC and rel err of the video velocity per forward; final = the video latent after forward 6). Every number goes to
--out as one json line. Reads only; .pt files are loaded with weights_only=True.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ARMS = ("dense", "t2", "nv")
N = 6
DATA = "/home/smarton/fasth3/data/flash-authors-ref"


def stats(a, b):
    """a against b (b is the reference): Pearson correlation, cosine, relative error |a-b| / |b|."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.shape != b.shape:
        return {"error": f"sizes differ: ours {a.size}, reference {b.size}"}
    d = a - b
    ac, bc = a - a.mean(), b - b.mean()
    nb = np.linalg.norm(b)
    return {
        "pcc": round(float(ac @ bc / (np.linalg.norm(ac) * np.linalg.norm(bc) + 1e-30)), 6),
        "cos": round(float(a @ b / (np.linalg.norm(a) * nb + 1e-30)), 6),
        "rel": round(float(np.linalg.norm(d) / (nb + 1e-30)), 9),
        "max_abs": round(float(np.abs(d).max()), 6),
        "rms_ours": round(float(np.sqrt(np.mean(a * a))), 6),
        "rms_ref": round(float(np.sqrt(np.mean(b * b))), 6),
    }


def rows2d(a):
    a = np.asarray(a)
    return a.reshape(-1, a.shape[-1])


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def pt_rows(t):
    return rows2d(t.detach().float().numpy())


def npy(path):
    """A dump file as float32 rows, or None when it is not there."""
    path = Path(path)
    if not path.is_file():
        return None
    return rows2d(np.load(path, allow_pickle=False).astype(np.float32))


def tail(a, n):
    """The n target rows: the rows after the condition rows (the condition rows come first)."""
    if a is None:
        return None
    if a.shape[0] < n:
        raise ValueError(f"{a.shape[0]} rows, {n} target rows wanted")
    return a[a.shape[0] - n :]


def tail_or_none(a, n):
    """tail() for a device file: None when the file is missing or has fewer rows than asked."""
    return None if a is None or a.shape[0] < n else a[a.shape[0] - n :]


def head(a, n):
    """The condition rows before the n target rows (None when there are none)."""
    if a is None or a.shape[0] <= n:
        return None
    return a[: a.shape[0] - n]


def ref_forward(folder, i, notes):
    """forwardNN.pt as row arrays, or None when it is missing or not whole yet."""
    p = Path(folder) / f"forward{i:02d}.pt"
    if not p.is_file():
        return None
    try:
        f = load_pt(p)
        return {
            "x": pt_rows(f["x"]),
            "v": pt_rows(f["v"]),
            "xa": pt_rows(f["xa"]),
            "va": pt_rows(f["va"]),
            "t": [float(s) for s in f["timestep"].flatten().double()],
            "r": [float(s) for s in f["r"].flatten().double()],
            "seconds": float(f["seconds"]) if "seconds" in f else None,
        }
    except Exception as e:  # noqa: BLE001 - a file the render is still writing counts as missing, and is said
        notes.append(f"{p.name} could not be read ({type(e).__name__}: {str(e)[:120]}): counted as missing")
        return None


def ref_after(ref, kind, n):
    """The reference's latent after this forward's step, target rows: x + (r - timestep) * v."""
    j, kx, kv = (0, "x", "v") if kind == "video" else (1, "xa", "va")
    c = ref["r"][min(j, len(ref["r"]) - 1)] - ref["t"][min(j, len(ref["t"]) - 1)]
    return tail(ref[kx], n).astype(np.float64) + c * tail(ref[kv], n).astype(np.float64)


def last_rows(path):
    """rows.jsonl of the device job: the last line of each arm."""
    out = {}
    path = Path(path)
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                out[r["arm"]] = r
            except Exception:  # noqa: BLE001 - a cut line
                continue
    return out


def cell(s, key, scale=1.0, digits=4):
    if not s or key not in s:
        return "-"
    return f"{s[key] * scale:.{digits}f}"


def line(vals, key, scale=1.0, digits=4):
    return " ".join(cell(s, key, scale, digits) for s in vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", required=True, help="the fetched device folder (holds <case>-<arm>/ and rows.jsonl)")
    ap.add_argument("--ref", required=True, help="the reference render's folder (forwardNN.pt)")
    ap.add_argument("--case", required=True, choices=("text", "fl"))
    ap.add_argument("--out", required=True, help="jsonl file, written anew")
    ap.add_argument(
        "--noise", default=None, help=f"the start noise given to the reference (default {DATA}/noise-<case>-s42)"
    )
    ap.add_argument("--arms", default=None, help="default dense,t2,nv; with --forwards 4: dense,s23,s24")
    ap.add_argument("--forwards", type=int, default=6, choices=(4, 6), help="4: the card's 4-step grid (order o885)")
    a = ap.parse_args()
    global N
    N = a.forwards
    if a.arms is None:
        a.arms = ",".join(ARMS) if N == 6 else "dense,s23,s24"
    dev, ref, case = Path(a.dev), Path(a.ref), a.case
    noise = Path(a.noise) if a.noise else Path(DATA) / f"noise-{case}-s42"
    arms = [x for x in a.arms.split(",") if x]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows_out = []

    def emit(arm, against, kind, forward, s, **more):
        rows_out.append(
            {
                "task": 1792,
                "case": case,
                "arm": arm,
                "against": against,
                "kind": kind,
                "forward": forward,
                **(s or {}),
                **more,
            }
        )

    notes = []
    refs = [ref_forward(ref, i, notes) for i in range(N)]
    present = [i + 1 for i in range(N) if refs[i] is not None]
    print(f"{case}: reference {ref}: forwards present {present or 'none'} of 1..{N}")
    for n in notes:
        print(f"{case}: note: {n}")
    nz = {}
    for name in ("video", "audio", "condition"):
        p = noise / f"rows-{name}.pt"
        if p.is_file():
            nz[name] = pt_rows(load_pt(p))
    if "video" not in nz:
        print(f"{case}: note: no start noise in {noise} (rows-video.pt): the start checks are skipped")

    # the reference by itself: its start is the given noise, its steps are x + (r - timestep) * v
    if refs[0] is not None and "video" in nz and refs[0]["x"].shape[0] < nz["video"].shape[0]:
        print(f"{case}: note: the reference's forward 1 has fewer video rows than the noise: start check skipped")
    elif refs[0] is not None and "video" in nz:
        nv, na = nz["video"].shape[0], nz["audio"].shape[0] if "audio" in nz else 0
        na = na if refs[0]["xa"].shape[0] >= na else 0
        s = stats(tail(refs[0]["x"], nv), nz["video"])
        emit("reference", "start noise", "video input of forward 1", 1, s)
        txt = f"reference start against the noise: video rel err {cell(s, 'rel', 100, 4)} %"
        if na:
            s = stats(tail(refs[0]["xa"], na), nz["audio"])
            emit("reference", "start noise", "audio input of forward 1", 1, s)
            txt += f", audio {cell(s, 'rel', 100, 4)} %"
        hc = head(refs[0]["x"], nv)
        if hc is not None and "condition" in nz:
            s = stats(hc, nz["condition"])
            emit("reference", "condition rows of the noise folder", "video condition rows", 1, s)
            txt += f", condition rows ({hc.shape[0]}) {cell(s, 'rel', 100, 4)} %"
        print(f"{case}: {txt}")
    # the target row counts: the noise's, else the first device arm's
    count = {k: nz[k].shape[0] for k in ("video", "audio") if k in nz}
    for arm in a.arms.split(","):
        for kind, name in (("video", "f00-v.npy"), ("audio", "f00-va.npy")):
            f = dev / f"{case}-{arm}" / name
            if kind not in count and f.is_file():
                count[kind] = npy(f).shape[0]
    worst = None
    for i in range(N - 1):
        if refs[i] is None or refs[i + 1] is None:
            continue
        for kind, kx in (("video", "x"), ("audio", "xa")):
            n = count.get(kind)
            if not n or min(refs[j][k].shape[0] for j in (i, i + 1) for k in (kx, "v" if kx == "x" else "va")) < n:
                continue
            s = stats(ref_after(refs[i], kind, n), tail(refs[i + 1][kx], n))
            emit("reference", "its own next forward", f"{kind} latent after the step (x + (r - t) * v)", i + 1, s)
            worst = max(worst or 0.0, s.get("rel", 0.0))
    if worst is not None:
        print(
            f"{case}: reference step rule x + (r - timestep) * v against its next forward's input: worst rel err {worst * 100:.5f} %"
        )
    sig_ref = [None if r is None else [1.0 - r["t"][0], 1.0 - r["t"][min(1, len(r["t"]) - 1)]] for r in refs]

    dev_rows = last_rows(dev / "rows.jsonl")
    dense_dir = dev / f"{case}-dense"
    for arm in arms:
        d = dev / f"{case}-{arm}"
        if not d.is_dir():
            print(f"{case} {arm}: no dump folder {d}")
            continue
        v0, va0 = npy(d / "f00-v.npy"), npy(d / "f00-va.npy")
        if v0 is None or va0 is None:
            print(f"{case} {arm}: no f00-v.npy / f00-va.npy in {d}")
            continue
        nv, na = v0.shape[0], va0.shape[0]
        row = dev_rows.get(arm) or {}
        info = (
            f"rows.jsonl ok={row.get('ok')}, dense forwards {row.get('dense_flags')}, prompt rows {row.get('prompt_rows')}"
            if row
            else "no line in rows.jsonl"
        )
        print(
            f"{case} {arm}: {nv} video rows, {na} audio rows; {info}; DONE file {'yes' if (d / 'DONE').exists() else 'NO'}"
        )

        # the time grid: the device's sigmas against the reference's 1 - timestep
        den = [x for x in (row.get("denoise") or []) if isinstance(x, dict) and x.get("video_sigmas")]
        if den:
            sv, sa = den[0]["video_sigmas"], den[0].get("audio_sigmas") or []
            gaps = [abs(sv[i] - sig_ref[i][0]) for i in range(min(N, len(sv))) if sig_ref[i] is not None]
            gaps += [abs(sa[i] - sig_ref[i][1]) for i in range(min(N, len(sa))) if sig_ref[i] is not None]
            if gaps:
                emit(
                    arm,
                    "reference",
                    "sigma grid, largest gap",
                    None,
                    {"max_abs": round(max(gaps), 7)},
                    video_sigmas=sv,
                    audio_sigmas=sa,
                )
                print(
                    f"{case} {arm}: sigma grid against the reference's 1 - timestep: largest gap {max(gaps):.6f}"
                    + ("  <-- NOT the same grid" if max(gaps) > 2e-3 else "")
                )

        # forward 1's input: the start noise, the device's copy of it, the reference's
        sv_host, sa_host = npy(d / "start-video.npy"), npy(d / "start-audio.npy")
        x0, xa0 = npy(d / "f00-x.npy"), npy(d / "f00-xa.npy")
        parts = []
        try:
            for label, ours, key, n in (
                ("host start rows", tail_or_none(sv_host, nv), "video", nv),
                ("device input of forward 1 (bf16)", x0, "video", nv),
                ("host start rows", tail_or_none(sa_host, na), "audio", na),
                ("device input of forward 1 (bf16)", xa0, "audio", na),
            ):
                if ours is None or key not in nz:
                    continue
                s = stats(ours, nz[key])
                emit(arm, "start noise", f"{key} {label}", 1, s)
                parts.append(f"{key} {label} {cell(s, 'rel', 100, 4)} %")
            hc = head(sv_host, nv)
            if hc is not None:
                for against, other in (
                    ("condition rows of the noise folder", nz.get("condition")),
                    ("reference condition rows", None if refs[0] is None else head(refs[0]["x"], nv)),
                ):
                    if other is None:
                        continue
                    s = stats(hc, other)
                    emit(arm, against, "video condition rows", 1, s)
                    parts.append(
                        f"{hc.shape[0]} condition rows against the {against}: PCC {cell(s, 'pcc')}, {cell(s, 'rel', 100, 2)} %"
                    )
        except ValueError as e:
            parts.append(f"start check failed: {e}")
        if parts:
            print(f"{case} {arm}: start, rel err against the noise: " + "; ".join(parts))

        sv_, sx_, sva_, sxa_ = (
            [],
            [],
            [],
            [],
        )  # per forward: video velocity, video latent after, audio velocity, audio latent after
        dv_, dx_ = [], []  # the same against our own dense arm
        for i in range(N):
            v, va = npy(d / f"f{i:02d}-v.npy"), npy(d / f"f{i:02d}-va.npy")
            if i < N - 1:
                xn, xan = npy(d / f"f{i + 1:02d}-x.npy"), npy(d / f"f{i + 1:02d}-xa.npy")
            else:
                xn, xan = tail_or_none(npy(d / "final-video.npy"), nv), tail_or_none(npy(d / "final-audio.npy"), na)
            r = refs[i]
            res = [None, None, None, None]
            if r is not None:
                try:
                    pairs = (
                        (v, lambda: tail(r["v"], nv), "video velocity"),
                        (xn, lambda: ref_after(r, "video", nv), "video latent after the step"),
                        (va, lambda: tail(r["va"], na), "audio velocity"),
                        (xan, lambda: ref_after(r, "audio", na), "audio latent after the step"),
                    )
                    for k, (ours, theirs, kind) in enumerate(pairs):
                        if ours is None:
                            continue
                        res[k] = stats(ours, theirs())
                        emit(arm, "reference", kind, i + 1, res[k])
                except ValueError as e:
                    print(f"{case} {arm}: forward {i + 1}: {e}")
            for lst, s in zip((sv_, sx_, sva_, sxa_), res):
                lst.append(s)
            own = [None, None]
            if arm != "dense" and dense_dir.is_dir():
                dv = npy(dense_dir / f"f{i:02d}-v.npy")
                dxn = (
                    npy(dense_dir / f"f{i + 1:02d}-x.npy")
                    if i < N - 1
                    else tail_or_none(npy(dense_dir / "final-video.npy"), nv)
                )
                if v is not None and dv is not None:
                    own[0] = stats(v, dv)
                    emit(arm, "device dense arm", "video velocity", i + 1, own[0])
                if xn is not None and dxn is not None:
                    own[1] = stats(xn, dxn)
                    emit(arm, "device dense arm", "video latent after the step", i + 1, own[1])
            dv_.append(own[0])
            dx_.append(own[1])

        print(
            f"{case} {arm}: PCC f1..f{N} {line(sv_, 'pcc')} | final {cell(sx_[-1], 'pcc')} | rel err % {line(sv_, 'rel', 100, 2)} | final {cell(sx_[-1], 'rel', 100, 2)}"
        )
        print(
            f"{case} {arm}: video latent after f1..f{N}: PCC {line(sx_, 'pcc')} | cosine {line(sx_, 'cos')} | rel err % {line(sx_, 'rel', 100, 2)}"
        )
        print(f"{case} {arm}: video velocity cosine f1..f{N} {line(sv_, 'cos')}")
        print(
            f"{case} {arm}: audio velocity PCC f1..f{N} {line(sva_, 'pcc')} | final latent {cell(sxa_[-1], 'pcc')} | rel err % {line(sva_, 'rel', 100, 2)} | final {cell(sxa_[-1], 'rel', 100, 2)}"
        )
        if arm != "dense" and any(dv_ + dx_):
            print(
                f"{case} {arm} against our own dense arm: velocity PCC f1..f{N} {line(dv_, 'pcc')} | latent after f1..f{N} PCC {line(dx_, 'pcc')} | latent rel err % {line(dx_, 'rel', 100, 2)}"
            )

    with open(out, "w") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    print(f"{case}: {len(rows_out)} lines in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
