#!/usr/bin/env python3
"""t1200: the latents after every forward, compared on CPU. Run with -I.

  Use cmp8_1200.py for the ranking against the authors' run: this script builds the authors' state after a
  forward with the wrong sign of the step and leaves forward 8 out (found 12-03; TABLE.txt's section 5 block).

  cmp1200.py --out DIR [--ref REFDIR --twm DIR --two DIR] [--ffm DIR --ffo DIR]

  --ref REFDIR  the authors' CPU run (ref1200.py): noise-video.npy, noise-audio.npy, forward<NN>-x/xa/v/va.npy
                (NN 00..07: the transformer's input and output of that forward), record.json (the sigmas)
  --twm, --two  the device twins' folders (drive_tw1200.py): <NAME>.fwd<NN>.npy and .afwd<NN>.npy (NN 01..08: the
                latents after that forward) and <NAME>.json; tt-metal main and our branch
  --ffm, --ffo  the same from the 1344x768 pair of the first-forward compare

It writes DIR/authors-vs-device.txt and .json (each device leg against the authors' state after the same forward:
PCC, relative error = |device - authors| / |authors|; the state after forward 1 is the only one where both legs had
the authors' own input), and DIR/main-vs-ours-states-<tw|ff>.txt and .json (main against ours after every forward,
and by latent frame after forwards 1 and 8). A part whose inputs are not there is left out and named.
Only .npy files are read, allow_pickle off, and the JSON records. No time is read or written anywhere.
Exit: 0 written, 4 the authors' layout was not found (shapes printed), 3 nothing to compare.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

DEV = (0, 2, 4, 6, 1, 3, 5, 7)  # the tree's packing.py patchify_video_latents: rows by frame, channel first in a row
PERMS = {"channel first": DEV, "channel last": (0, 2, 4, 6, 3, 5, 7, 1)}


def load(path):
    return np.load(path, allow_pickle=False).astype(np.float32, copy=False)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()[:16]


def patchify(a5, patch, perm=DEV):
    b, c, t, h, w = a5.shape
    pt, ph, pw = patch
    return a5.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw).transpose(perm).reshape(-1, c * pt * ph * pw)


def unpatchify(rows, shape5, patch, perm):
    b, c, t, h, w = shape5
    pt, ph, pw = patch
    dims = (b, c, t // pt, pt, h // ph, ph, w // pw, pw)
    return rows.reshape([dims[i] for i in perm]).transpose(np.argsort(perm)).reshape(shape5)


def rel(d, r):
    d = d.astype(np.float64).ravel()
    r = r.astype(np.float64).ravel()
    return float(np.linalg.norm(d - r) / max(np.linalg.norm(r), 1e-30))


def stats(d, r):
    d64 = d.astype(np.float64).ravel()
    r64 = r.astype(np.float64).ravel()
    return {"pcc": float(np.corrcoef(d64, r64)[0, 1]), "rel": rel(d, r), "max_abs": float(np.abs(d64 - r64).max())}


def record_of(folder):
    """(NAME, record or {}) of a device leg's folder; None when it holds no states."""
    first = sorted(Path(folder).glob("*.fwd01.npy"))
    if len(first) != 1:
        return None
    name = first[0].name[: -len(".fwd01.npy")]
    rec = Path(folder) / f"{name}.json"
    return name, (json.loads(rec.read_text()) if rec.exists() else {})


def patch_of(rec):
    p = (rec.get("geometry") or {}).get("patch_size")
    if isinstance(p, (list, tuple)) and len(p) == 3:
        return tuple(int(x) for x in p)
    if isinstance(p, int):
        return (1, p, p)
    return (1, 2, 2)


def device_states(folder, name, kind, rows, width):
    """{forward: (rows, width) array} of the real rows, for the forwards whose file is there."""
    out = {}
    for k in range(1, 9):
        f = Path(folder) / f"{name}.{kind}{k:02d}.npy"
        if not f.exists():
            continue
        a = load(f)
        if a.shape[-1] != width or a.size < rows * width:
            raise SystemExit(f"cmp1200: {f} has shape {a.shape}, not {rows} rows of {width}")
        out[k] = a.reshape(-1, width)[:rows]
    return out


class Video:
    """How the authors' hidden_states hold the video latents: found by locating the saved noise in forward 0's input."""

    def __init__(self, noise5, x0, patch):
        self.shape5, self.patch = noise5.shape, patch
        self.t = noise5.shape[2]
        self.rows = patchify(noise5, patch).shape[0]
        self.kind = self.off = self.perm = self.found_rel = None
        self.shape = x0.shape
        if x0.ndim == 5 and x0.shape[:2] == noise5.shape[:2] and x0.shape[3:] == noise5.shape[3:]:
            for off in range(x0.shape[2] - self.t + 1):
                e = rel(x0[:, :, off : off + self.t], noise5)
                if e < 0.01:
                    self.kind, self.off, self.found_rel = "latents", off, e
                    return
        elif x0.ndim in (2, 3, 4):
            flat = x0.reshape(-1, x0.shape[-1])
            per_frame = self.rows // (self.t // patch[0])
            for label, perm in PERMS.items():
                want = patchify(noise5, patch, perm)
                if want.shape[1] != flat.shape[1]:
                    continue
                for off in range(0, flat.shape[0] - self.rows + 1, per_frame):
                    e = rel(flat[off : off + self.rows], want)
                    if e < 0.01:
                        self.kind, self.off, self.perm, self.found_rel = "rows", off, label, e
                        return

    def say(self):
        if self.kind is None:
            return f"not found: forward 0's input has shape {list(self.shape)}, the noise {list(self.shape5)}"
        where = f"latent frames {self.off}..{self.off + self.t - 1}" if self.kind == "latents" else f"rows from {self.off}, {self.perm} in a row"
        return f"{self.kind} of shape {list(self.shape)}, the video at {where} (forward 0's input against the saved noise: relative error {self.found_rel:.2e})"

    def device_rows(self, a):
        """The authors' array as the device's video rows."""
        if self.kind == "latents" and a.ndim == 5:
            if a.shape[2] == self.t:
                return patchify(a, self.patch)
            return patchify(a[:, :, self.off : self.off + self.t], self.patch)
        flat = a.reshape(-1, a.shape[-1])
        off = 0 if flat.shape[0] == self.rows else self.off
        rows = flat[off : off + self.rows]
        if self.perm in (None, "channel first"):
            return rows
        return patchify(unpatchify(rows, self.shape5, self.patch, PERMS[self.perm]), self.patch)


def authors_states(ref, to_rows, x_name, v_name, sigmas):
    """{k: state after forward k} for k = 1..8 from the saved inputs; 8 from the Euler step when the first seven
    follow it. Returns (states, note)."""
    xs = {k: to_rows(load(ref / f"forward{k:02d}-{x_name}.npy")) for k in range(8) if (ref / f"forward{k:02d}-{x_name}.npy").exists()}
    states = {k: xs[k] for k in range(1, 8) if k in xs}
    worst, shown = None, 0
    for k in range(7):
        vf = ref / f"forward{k:02d}-{v_name}.npy"
        if k in xs and k + 1 in xs and vf.exists():
            v = to_rows(load(vf))
            if v.shape == xs[k].shape:
                e = rel(xs[k] + (sigmas[k + 1] - sigmas[k]) * v, xs[k + 1])
                worst, shown = max(worst or 0.0, e), shown + 1
    note = {"euler_checked_forwards": shown, "euler_worst_relative_error": worst}
    vf = ref / f"forward07-{v_name}.npy"
    if 7 in xs and vf.exists() and worst is not None and worst < 1e-3:
        v = to_rows(load(vf))
        if v.shape == xs[7].shape:
            states[8] = xs[7] + (sigmas[8] - sigmas[7]) * v
            note["state_8"] = "the Euler step from forward 8's input and output (the first seven saved states follow that step)"
    if 8 not in states:
        note["state_8"] = "not made: the saved states do not follow a plain Euler step, or forward 8's files are missing"
    return states, note


def table(title, legs, ref_states, sigmas):
    """legs: {label: {k: rows}}. Returns (lines, rows of the JSON)."""
    lines = [title, "forward  sigma after  " + "  ".join(f"{label:>26}" for label in legs) + "  closer"]
    lines.append("                     " + "  ".join(f"{'PCC':>12} {'rel. error':>13}" for _ in legs))
    out = []
    for k in range(1, 9):
        if k not in ref_states:
            continue
        row = {"forward": k, "sigma_after": sigmas[k] if sigmas else None}
        cells = []
        for label, states in legs.items():
            if k in states:
                row[label] = stats(states[k], ref_states[k])
                cells.append(f"{row[label]['pcc']:12.6f} {row[label]['rel']:13.5f}")
            else:
                cells.append(f"{'-':>12} {'-':>13}")
        have = [label for label in legs if label in row]
        row["closer"] = min(have, key=lambda label: row[label]["rel"]) if len(have) == 2 else None
        sigma = f"{sigmas[k]:11.4f}" if sigmas else f"{'-':>11}"
        lines.append(f"{k:7d}  {sigma}  " + "  ".join(cells) + f"  {row['closer'] or '-'}")
        out.append(row)
    return lines, out


def authors_part(args, out):
    ref = Path(args.ref)
    need = [ref / "noise-video.npy", ref / "forward00-x.npy", ref / "record.json"]
    if not all(p.exists() for p in need):
        return [f"authors' code against the device legs: left out, missing {[p.name for p in need if not p.exists()]} in {ref}"], None
    legs = {}
    for label, folder in (("main", args.twm), ("ours", args.two)):
        found = record_of(folder) if folder else None
        if found:
            legs[label] = (Path(folder), *found)
    if not legs:
        return ["authors' code against the device legs: left out, no device leg has states"], None
    rec = json.loads((ref / "record.json").read_text())
    vs, as_ = [float(s) for s in rec["video_sigmas"]], [float(s) for s in rec["audio_sigmas"]]
    patch = patch_of(next(iter(legs.values()))[2])
    noise5 = load(ref / "noise-video.npy")
    layout = Video(noise5, load(ref / "forward00-x.npy"), patch)
    head = [
        "The authors' code on CPU (fp32) against the two device legs, from one start noise: the latents after every forward.",
        f"reference: {ref}; complete: {'yes' if (ref / 'DONE').exists() else 'NO (no DONE file)'}",
        f"authors' layout: {layout.say()}",
    ]
    if layout.kind is None:
        print("\n".join(head))
        sys.exit(4)
    result = {"reference": str(ref), "layout": layout.say(), "patch": list(patch), "legs": {}, "video_sigmas": vs, "audio_sigmas": as_}
    dev_noise = sha(patchify(noise5, patch))
    video_legs, audio_legs = {}, {}
    na = load(ref / "noise-audio.npy") if (ref / "noise-audio.npy").exists() else None
    for label, (folder, name, r) in legs.items():
        noise = r.get("noise") or {}
        same = noise.get("ref_video") == dev_noise
        result["legs"][label] = {"folder": str(folder), "name": name, "noise": noise.get("result"), "rows_hash_matches_this_script": same, "tree": r.get("tree"), "job": r.get("job")}
        head.append(f"{label}: {folder}/{name}; start noise {noise.get('result', 'not in the record')}; this script's rows of the noise {'equal' if same else 'DO NOT equal'} the driver's ({dev_noise} / {noise.get('ref_video')})")
        video_legs[label] = device_states(folder, name, "fwd", layout.rows, noise5.shape[1] * patch[0] * patch[1] * patch[2])
        if na is not None:
            try:
                audio_legs[label] = device_states(folder, name, "afwd", na.reshape(-1, na.shape[-1]).shape[0], na.shape[-1])
            except SystemExit as e:
                head.append(f"{label}: audio states left out ({e})")
    ref_video, note = authors_states(ref, layout.device_rows, "x", "v", vs)
    result["video_note"] = note
    head.append(f"authors' states: after forward k = the saved input of forward k+1; after forward 8: {note['state_8']} (Euler check over {note['euler_checked_forwards']} forwards, worst relative error {note['euler_worst_relative_error']})")
    lines, result["video"] = table("\nVIDEO latents (real rows only)", video_legs, ref_video, vs)
    head += lines
    if na is not None and audio_legs:
        rows_a, width_a = na.reshape(-1, na.shape[-1]).shape
        xa0 = load(ref / "forward00-xa.npy")
        if xa0.size == na.size and rel(xa0.reshape(-1, width_a), na.reshape(-1, width_a)) < 0.01:
            ref_audio, anote = authors_states(ref, lambda a: a.reshape(-1, width_a)[:rows_a], "xa", "va", as_)
            result["audio_note"] = anote
            lines, result["audio"] = table(f"\nAUDIO latents ({rows_a} rows of {width_a}; state 8: {anote['state_8']})", audio_legs, ref_audio, as_)
            head += lines
        else:
            head.append(f"\nAUDIO: left out, forward 0's audio input (shape {list(xa0.shape)}) is not the saved audio noise (shape {list(na.shape)})")
    both = [row for row in result["video"] if row.get("closer")]
    if both:
        wins = {label: sum(1 for row in both if row["closer"] == label) for label in video_legs}
        last = both[-1]
        result["closer"] = {"by_forward": wins, "after_forward": last["forward"], "closer_at_last": last["closer"], "after_forward_1": both[0]["closer"] if both[0]["forward"] == 1 else None}
        head.append("")
        head.append(f"closer to the authors' video states: " + ", ".join(f"{label} at {n} of {len(both)} forwards" for label, n in wins.items()) + f"; after forward {last['forward']}: {last['closer']}"
                    + (f"; after forward 1 (the one compare from the authors' own input): {both[0]['closer']}" if both[0]["forward"] == 1 else ""))
    head.append("First pass only (numbers on latents, not on pictures): what the clips show is judged on the pictures.")
    (out / "authors-vs-device.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "authors-vs-device.txt").write_text("\n".join(head) + "\n")
    return head, result


def pair_part(tag, main_dir, ours_dir, out):
    what = {"tw": "448x256, 22 frames, the authors' start noise", "ff": "1344x768, 243 frames, job 226's start noise"}[tag]
    a, b = (record_of(main_dir) if main_dir else None), (record_of(ours_dir) if ours_dir else None)
    if not a or not b:
        return [f"main against ours ({what}): left out, {'main' if not a else 'ours'} has no states"]
    (name_a, rec_a), (name_b, rec_b) = a, b
    f0 = load(Path(main_dir) / f"{name_a}.fwd01.npy")
    width = f0.shape[-1]
    geo = rec_a.get("geometry") or rec_b.get("geometry") or {}
    try:
        frames = int(geo["num_latent_frames"])
        rows = frames * int(geo["latent_height"]) * int(geo["latent_width"]) * int(geo["latent_channels"]) // width
    except (KeyError, TypeError, ValueError):
        frames, rows = None, f0.reshape(-1, width).shape[0]
    sa, sb = device_states(main_dir, name_a, "fwd", rows, width), device_states(ours_dir, name_b, "fwd", rows, width)
    sigmas = rec_a.get("video_sigmas")
    na, nb = (rec_a.get("noise_sha256") or [{}])[0], (rec_b.get("noise_sha256") or [{}])[0]
    lines = [
        f"tt-metal main against our branch, the video latents after every forward ({what}; {rows} real rows of {width}).",
        f"main: {main_dir}/{name_a} (commit {str(rec_a.get('tree'))[:12]}, job {rec_a.get('job')}); ours: {ours_dir}/{name_b} (commit {str(rec_b.get('tree'))[:12]}, job {rec_b.get('job')})",
        f"start noise (first 16 of sha256, video / audio): main {na.get('video')} / {na.get('audio')}; ours {nb.get('video')} / {nb.get('audio')}; equal: {'yes' if na and na == nb else 'NO'}",
        f"ours' switches: {rec_b.get('switches')}",
        "forward  sigma after           PCC    rel. error  largest difference",
    ]
    result = {"main": f"{main_dir}/{name_a}", "ours": f"{ours_dir}/{name_b}", "rows": rows, "forwards": [], "same_noise": bool(na and na == nb)}
    for k in sorted(set(sa) & set(sb)):
        s = stats(sb[k], sa[k])
        result["forwards"].append({"forward": k, **s})
        sigma = f"{float(sigmas[k]):11.4f}" if sigmas and len(sigmas) > k else f"{'-':>11}"
        lines.append(f"{k:7d}  {sigma}  {s['pcc']:12.6f}  {s['rel']:12.5f}  {s['max_abs']:18.4f}")
    if frames and rows % frames == 0:
        per = rows // frames
        for k in (1, 8):
            if k in sa and k in sb:
                by = [rel(sb[k][i * per : (i + 1) * per], sa[k][i * per : (i + 1) * per]) for i in range(frames)]
                result[f"by_latent_frame_after_forward_{k}"] = by
                lines.append(f"relative error by latent frame after forward {k} (frame 0 first; one latent frame is about 8 picture frames): " + " ".join(f"{x:.3f}" for x in by))
    lines.append("First pass only (numbers on latents): a difference after forward 1 is the two trees' transformer on one input; later ones add what each tree made of its own earlier states.")
    (out / f"main-vs-ours-states-{tag}.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / f"main-vs-ours-states-{tag}.txt").write_text("\n".join(lines) + "\n")
    return lines


def main():
    ap = argparse.ArgumentParser()
    for name in ("out", "ref", "twm", "two", "ffm", "ffo"):
        ap.add_argument(f"--{name}", required=name == "out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wrote = 0
    if args.ref:
        lines, result = authors_part(args, out)
        print("\n".join(lines))
        wrote += result is not None
    for tag, m, o in (("tw", args.twm, args.two), ("ff", args.ffm, args.ffo)):
        if m or o:
            lines = pair_part(tag, m, o, out)
            print("\n" + "\n".join(lines))
            wrote += len(lines) > 1
    sys.exit(0 if wrote else 3)


if __name__ == "__main__":
    main()
