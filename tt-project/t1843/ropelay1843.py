#!/usr/bin/env python3
"""Task 1843: how the authors' RoPE table columns and ours are laid out (reads only). Run with -I on the box."""
import json
from pathlib import Path

import torch

Q = Path("/mnt/raid/smarton/fasth3-t1843")
th = [torch.load(Q / f"blk-text-s42-fp32/blocks-f1/rope.{k}.pt", map_location="cpu", weights_only=False).float() for k in range(2)]
ours = [torch.load(Q / f"dev-b0in/blocks-f1/block00.in.{n}.pt", map_location="cpu", weights_only=False) for n in ("rope_cos", "rope_sin")]
ours = [o.reshape(-1, o.shape[-1]).float() for o in ours]
for k, nm in enumerate(("cos", "sin")):
    t, o = th[k], ours[k]
    rec = {"table": nm, "theirs": list(t.shape), "ours": list(o.shape)}
    rec["theirs_first_half_eq_second_half"] = bool(torch.equal(t[:, :48], t[:, 48:]))
    rec["theirs_even_eq_odd"] = bool(torch.equal(t[:, 0::2], t[:, 1::2]))
    rec["ours_even_eq_odd_first96"] = bool(torch.equal(o[:, 0:96:2], o[:, 1:96:2]))
    rec["ours_even_first96_eq_theirs_first48"] = bool(torch.equal(o[:, 0:96:2], t[:, :48]))
    rec["ours_first96_eq_theirs"] = bool(torch.equal(o[:, :96], t))
    rec["ours_even_first96_eq_theirs_even"] = bool(torch.equal(o[:, 0:96:2], t[:, 0::2]))
    d = torch.cdist(t[::37].double().T.contiguous(), o[::37, :96].double().T.contiguous())
    rec["their_column_to_our_first_column"] = d.argmin(1).tolist()
    rec["their_column_nearest_dist_max"] = float(d.min(1).values.max())
    rec["ours_last32_min_max"] = [float(o[:, 96:].min()), float(o[:, 96:].max())]
    print("ROPELAY", json.dumps(rec), flush=True)
