#!/usr/bin/env python3
# t1843: the scalar inputs of one forward, the authors' recorder folder (A) against our device dump (B).
#   cmpscal1843.py A/blocks-fN B/blocks-fN
# Prints one line a point: SCAL {json}. Points: the step values (t and r of each stream), the time embedding
# (temb, one row a slot), the row-to-slot map (timestep_indices), token_tags, position_ids, the prompt rows.
import json
import sys
from pathlib import Path

import torch


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def stat(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    d = a - b
    den = float(a.norm()) or 1.0
    ca, cb = a - a.mean(), b - b.mean()
    pcc = float((ca * cb).sum() / ((ca.norm() * cb.norm()) or 1.0))
    return {"pcc": round(pcc, 7), "rel_l2": float(d.norm() / den), "max_abs": float(d.abs().max()),
            "a_norm": den, "n": a.numel()}


def main():
    A, B = Path(sys.argv[1]), Path(sys.argv[2])
    ia, ib = load(A / "inputs.pt"), load(B / "inputs.pt")
    sb = json.loads((B / "scalars.json").read_text()) if (B / "scalars.json").exists() else {}
    at = [float(x) for x in ia["timestep"].flatten()]
    ar = [float(x) for x in ia["endpoint_timestep"].flatten()] if "endpoint_timestep" in ia else None
    ours_t = [sb.get("video", {}).get("timestep"), sb.get("audio", {}).get("timestep")]
    ours_r = [sb.get("video", {}).get("r"), sb.get("audio", {}).get("r")]
    print("SCAL", json.dumps({"point": "step values [video, audio]", "authors_t": at, "ours_t": ours_t, "authors_r": ar,
                              "ours_r": ours_r, "ours_sigma": [sb.get("video", {}).get("sigma"),
                                                               sb.get("audio", {}).get("sigma")],
                              "ours_slot_roles": sb.get("slot_roles"), "ours_slot_levels": sb.get("slot_levels_rule"),
                              "adaln_route": sb.get("adaln_route"), "x_source": sb.get("x_source")}))
    ta, tb = load(A / "temb.pt"), load(B / "temb.pt")
    if isinstance(tb, dict):
        print("SCAL", json.dumps({"point": "temb keys of ours", "keys": {k: (list(v.shape) if torch.is_tensor(v) else str(v)[:80])
                                                                           for k, v in tb.items()}}))
        tb = next(v for v in tb.values() if torch.is_tensor(v))
    ta2, tb2 = ta.float().reshape(-1, ta.shape[-1]), tb.float().reshape(-1, tb.shape[-1])
    row = {"point": "temb", "authors_shape": list(ta.shape), "ours_shape": list(tb.shape)}
    if ta2.shape == tb2.shape:
        row.update(stat(ta2, tb2))
        row["by_slot"] = [stat(ta2[k], tb2[k]) for k in range(ta2.shape[0])]
        if ta2.shape[0] == 2:
            row["swapped_slots_rel_l2"] = stat(ta2, tb2.flip(0))["rel_l2"]
    else:  # ours has one row a slot of its own (a third, unused one in a text job) and a padded width
        n, w = min(ta2.shape[0], tb2.shape[0]), min(ta2.shape[1], tb2.shape[1])
        row["note"] = f"shapes differ: the first {n} rows and {w} columns are compared"
        row.update(stat(ta2[:n, :w], tb2[:n, :w]))
        row["by_slot"] = [stat(ta2[k, :w], tb2[k, :w]) for k in range(n)]
        if n == 2:
            row["swapped_slots_rel_l2"] = stat(ta2[:2, :w], tb2[:2, :w].flip(0))["rel_l2"]
        row["ours_columns_past_authors_max_abs"] = float(tb2[:n, w:].abs().max()) if tb2.shape[1] > w else 0.0
        row["authors_columns_past_ours_max_abs"] = float(ta2[:n, w:].abs().max()) if ta2.shape[1] > w else 0.0
    print("SCAL", json.dumps(row))
    for key in ("timestep_indices", "token_tags", "position_ids", "text_indices", "audio_indices", "video_indices"):
        if key in ia and key in ib:
            a, b = ia[key], ib[key]
            row = {"point": key, "authors_shape": list(a.shape), "ours_shape": list(b.shape)}
            if a.shape == b.shape:
                d = (a.double() - b.double()).abs()
                row.update(equal=bool((d == 0).all()), max_abs=float(d.max()), rows_differ=int((d.reshape(a.shape[0], -1).max(1).values > 0).sum()))
                if key == "timestep_indices":
                    row["authors_counts"] = {str(int(k)): int(c) for k, c in zip(*a.unique(return_counts=True))}
                    row["ours_counts"] = {str(int(k)): int(c) for k, c in zip(*b.unique(return_counts=True))}
            print("SCAL", json.dumps(row))
        else:
            print("SCAL", json.dumps({"point": key, "authors": key in ia, "ours": key in ib}))
    if "encoder_hidden_states" in ia and "encoder_hidden_states" in ib:
        a, b = ia["encoder_hidden_states"].float(), ib["encoder_hidden_states"].float()
        n = min(a.shape[-2], b.shape[-2])
        print("SCAL", json.dumps({"point": "prompt rows (encoder_hidden_states)", "authors_shape": list(a.shape),
                                  "ours_shape": list(b.shape), **stat(a.reshape(-1, a.shape[-1])[:n], b.reshape(-1, b.shape[-1])[:n])}))


if __name__ == "__main__":
    main()
