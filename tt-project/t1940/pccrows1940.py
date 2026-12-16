#!/usr/bin/env python3
"""Task 1940: the PCC lines of pcc1940.py as one short ROWS note (under 900 characters), for prog1940.sh.
  pccrows1940.py <output file of pcc1940.py> fwd1|fwd2|small|final
Prints the note and exits 0 when the row the kind is about is in the file, else prints nothing and exits 1."""
import json
import sys

rows = {}
for line in open(sys.argv[1]):
    if line.startswith("PCC {"):
        d = json.loads(line[4:])
        rows[d["stage"]] = d


def pick(prefix):
    return next((d for k, d in rows.items() if k.startswith(prefix)), None)


def cell(label, prefix, short=False):
    d = pick(prefix)
    if d is None:
        return None
    if short:
        return f"{label} {d['pcc']:.4f} / {100 * d['rms_diff_over_ref']:.1f} %"
    t = f", last 9 latent frames {d['pcc_tail9']:.4f}" if "pcc_tail9" in d else ""
    return (f"{label}: correlation (PCC) {d['pcc']:.4f} (worst channel {d['pcc_chan_min']:.4f}{t}), "
            f"rms difference {100 * d['rms_diff_over_ref']:.1f} % of the reference's spread")


HEAD = "ROWS task 1940, ErosMax fast seed 42, device against the authors' code on CPU from the same noise"
FWD = "denoised prediction of forward %d"
kind = sys.argv[2]
if kind in ("fwd1", "fwd2"):
    n = int(kind[3])
    main = cell(FWD % n, FWD % n)
    before = [cell("forward %d" % i, FWD % i, True) for i in range(1, n)]
    parts = [main] + (["before it (PCC / rms): " + ", ".join(b for b in before if b)] if any(before) else [])
    tail = "Next: the small-pass end and the learned upscale, when forward 3 is done."
elif kind == "small":
    main = cell("after the learned upscale (into the full-size forward)", "after the learned upscale")
    f = [cell("forward %d" % i, FWD % i, True) for i in (1, 2, 3)]
    parts = [cell("small pass end (the upscale's input)", "small pass end"), main,
             "denoised predictions of the small forwards (PCC / rms): " + ", ".join(x for x in f if x)]
    tail = "Next: the final latents of the full-size forward, then the decode of the reference's own latents."
elif kind == "final":
    main = cell("final latents (after the full-size forward)", "final latents")
    parts = [main, cell("into that forward (after the upscale)", "after the learned upscale", True)]
    tail = "Next: the reference VAE decode of the reference's latents (end pose first), rows beside the device's."
else:
    sys.exit(2)
if main is None:
    sys.exit(1)
print(HEAD + ": " + "; ".join(p for p in parts if p) + ". " + tail + " Sent by the task's watcher on blx04.")
