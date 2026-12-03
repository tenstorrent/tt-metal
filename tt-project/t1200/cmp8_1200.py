#!/usr/bin/env python3
"""t1200: the authors' state after forward 8, which cmp1200.py left out, and RULE.txt section 5 over all 8 forwards.
Run with -I, through fasth3-cpu.

  cmp8_1200.py --out DIR --ref REFDIR --twm DIR --two DIR

cmp1200.py made the authors' state after forward 8 from x7 + (sigma8 - sigma7) * v7 and dropped it, because the saved
states do not follow that step. They follow the step with the other sign, x[k+1] = x[k] - (sigma[k+1] - sigma[k]) * v[k]
(the saved transformer output has the other sign). This script checks that over forwards 1-7, makes state 8 with it
only if the check holds (worst relative error under 1e-4), checks state 8 against the decode's saved input
(final-latents.npy; a scale and a shift per latent channel fitted, since the decode step de-normalizes), and writes
DIR/authors-vs-device-f8.txt and .json: each device leg against the authors' state after every forward (cmp1200.py's
own functions), and section 5's reading by its own words. Only .npy (allow_pickle off) and JSON records are read. No
time is read or written.
Exit: 0 written, 5 the step check or the decode-input check failed (nothing written).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cmp1200", HERE / "cmp1200.py")
c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c)


def states(ref, to_rows, x_name, v_name, sigmas):
    """({k: state after forward k}, worst relative error of the step over forwards 1-7)."""
    xs = {k: to_rows(c.load(ref / f"forward{k:02d}-{x_name}.npy")) for k in range(8)}
    vs = {k: to_rows(c.load(ref / f"forward{k:02d}-{v_name}.npy")) for k in range(8)}
    worst = max(c.rel(xs[k] - (sigmas[k + 1] - sigmas[k]) * vs[k], xs[k + 1]) for k in range(7))
    out = {k: xs[k] for k in range(1, 8)}
    out[8] = xs[7] - (sigmas[8] - sigmas[7]) * vs[7]
    return out, worst


def decode_input_check(state8, final5, patch):
    """Relative error of state 8 against the decode's input after a scale and a shift per latent channel."""
    f = c.patchify(final5, patch).astype(np.float64)
    ch = final5.shape[1]
    s = state8.astype(np.float64).reshape(state8.shape[0], ch, -1)
    f = f.reshape(f.shape[0], ch, -1)
    fit = np.empty_like(s)
    for i in range(ch):
        a = np.stack([s[:, i].ravel(), np.ones(s[:, i].size)], 1)
        sol = np.linalg.lstsq(a, f[:, i].ravel(), rcond=None)[0]
        fit[:, i] = s[:, i] * sol[0] + sol[1]
    return float(np.linalg.norm(fit - f) / np.linalg.norm(f))


def section5(rows):
    """RULE.txt section 5 by its words. 'same' is read strictly: the larger rel is at most 1.2 times the smaller."""
    lower = {"main": [r["forward"] for r in rows if r["main"]["rel"] < r["ours"]["rel"]],
             "ours": [r["forward"] for r in rows if r["ours"]["rel"] < r["main"]["rel"]]}
    last = rows[-1]
    ratio = {r["forward"]: max(r["main"]["rel"], r["ours"]["rel"]) / min(r["main"]["rel"], r["ours"]["rel"]) for r in rows}
    verdict = "mixed"
    for leg, other in (("main", "ours"), ("ours", "main")):
        if len(lower[leg]) >= 6 and last["forward"] in lower[leg] and last[leg]["rel"] <= 0.8 * last[other]["rel"]:
            verdict = f"nearer: {leg}"
    if verdict == "mixed" and all(v <= 1.2 for v in ratio.values()):
        verdict = "same"
    return {"verdict": verdict, "lower_rel_at": lower, "larger_over_smaller": ratio,
            "last_forward": {"main": last["main"]["rel"], "ours": last["ours"]["rel"],
                             "ours_over_main": last["ours"]["rel"] / last["main"]["rel"]}}


def main():
    ap = argparse.ArgumentParser()
    for name in ("out", "ref", "twm", "two"):
        ap.add_argument("--" + name, required=True)
    args = ap.parse_args()
    ref, out = Path(args.ref), Path(args.out)
    rec = json.loads((ref / "record.json").read_text())
    vs, as_ = [float(s) for s in rec["video_sigmas"]], [float(s) for s in rec["audio_sigmas"]]
    legs = {label: (Path(folder), *c.record_of(folder)) for label, folder in (("main", args.twm), ("ours", args.two))}
    patch = c.patch_of(legs["main"][2])
    noise5 = c.load(ref / "noise-video.npy")
    layout = c.Video(noise5, c.load(ref / "forward00-x.npy"), patch)
    ref_video, worst = states(ref, layout.device_rows, "x", "v", vs)
    fit = decode_input_check(ref_video[8], c.load(ref / "final-latents.npy"), patch)
    head = [
        "The authors' code on CPU (fp32) against the two device legs after every forward, 1 to 8 (adds forward 8 to authors-vs-device.txt).",
        f"reference: {ref}; complete: {'yes' if (ref / 'DONE').exists() else 'NO (no DONE file)'}",
        f"authors' layout: {layout.say()}",
        f"authors' states: after forward k = the saved input of forward k+1; they follow x[k+1] = x[k] - (sigma[k+1] - sigma[k]) * v[k] (forwards 1-7, worst relative error {worst:.2e}); after forward 8: that step from forward 8's input and output",
        f"check of state 8: against the decode's saved input (final-latents.npy), a scale and a shift per latent channel fitted: relative error {fit:.2e}",
    ]
    if worst > 1e-4 or fit > 1e-3:
        print("\n".join(head) + "\ncmp8_1200: the step check or the decode-input check failed; nothing written")
        sys.exit(5)
    result = {"reference": str(ref), "step_worst_relative_error": worst, "state8_against_decode_input": fit, "legs": {}, "video_sigmas": vs, "audio_sigmas": as_}
    video_legs, audio_legs = {}, {}
    na = c.load(ref / "noise-audio.npy")
    rows_a, width_a = na.reshape(-1, na.shape[-1]).shape
    dev_noise = c.sha(c.patchify(noise5, patch))
    for label, (folder, name, r) in legs.items():
        noise = r.get("noise") or {}
        result["legs"][label] = {"folder": str(folder), "name": name, "noise": noise.get("result"), "tree": r.get("tree"), "job": r.get("job")}
        head.append(f"{label}: {folder}/{name}; start noise {noise.get('result', 'not in the record')}; this script's rows of the noise {'equal' if noise.get('ref_video') == dev_noise else 'DO NOT equal'} the driver's")
        video_legs[label] = c.device_states(folder, name, "fwd", layout.rows, noise5.shape[1] * patch[0] * patch[1] * patch[2])
        audio_legs[label] = c.device_states(folder, name, "afwd", rows_a, width_a)
    lines, result["video"] = c.table("\nVIDEO latents (real rows only)", video_legs, ref_video, vs)
    head += lines
    ref_audio, worst_a = states(ref, lambda a: a.reshape(-1, width_a)[:rows_a], "xa", "va", as_)
    result["audio_step_worst_relative_error"] = worst_a
    if worst_a <= 1e-4:
        lines, result["audio"] = c.table(f"\nAUDIO latents ({rows_a} rows of {width_a}; the same step, worst relative error {worst_a:.2e}); not section 5's measure", audio_legs, ref_audio, as_)
        head += lines
    else:
        head.append(f"\nAUDIO: left out, the saved audio states do not follow the step (worst relative error {worst_a:.2e})")
    s5 = section5(result["video"])
    result["section5"] = s5
    head += [
        "",
        f"RULE.txt section 5, video tokens: lower rel: main at forwards {s5['lower_rel_at']['main']}, ours at forwards {s5['lower_rel_at']['ours']};",
        f"  after forward 8: main {s5['last_forward']['main']:.5f}, ours {s5['last_forward']['ours']:.5f} (ours is {s5['last_forward']['ours_over_main']:.3f} times main's);",
        "  larger rel over smaller, by forward: " + " ".join(f"{k}:{v:.3f}" for k, v in s5["larger_over_smaller"].items()) + ";",
        f"  reading: '{s5['verdict']}' ('nearer' needs the lower rel at 6 or more of the 8 forwards, the last among them, and at most 0.8 times the other's at the last; 'same' needs the two within 20% at every forward, read here as larger over smaller at most 1.2)",
        "First pass only (numbers on latents, not on pictures). The ours leg has dynamic length off, the attention matmuls accurate and the matmul fidelities at HiFi4 together: this does not say which of them moves it.",
        "A 22-frame clip at 448x256 has no frames 112-128: this does not show which banner the authors' code paints at 10 s.",
    ]
    (out / "authors-vs-device-f8.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "authors-vs-device-f8.txt").write_text("\n".join(head) + "\n")
    print("\n".join(head))


if __name__ == "__main__":
    main()
