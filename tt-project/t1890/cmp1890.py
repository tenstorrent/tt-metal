#!/usr/bin/env python3
"""Task 1890, part C on the device: the v6s capture (text + sound sink, rig patch) beside the v6 capture (prefix sink).

Same clip, seed, forward 3 and block 2; forwards 1-2 and blocks 0-1 run dense in both, so the block's Q and K means
should be the same up to run-to-run device arithmetic, and the mask words should differ only through the sink.
Usage: cmp1890.py <v6 folder> <v6s folder>
"""
import json
import sys

import numpy as np

S, H, B = 8, 56, 64
a, b = sys.argv[1], sys.argv[2]
ld = lambda d, n: np.load(f"{d}/f3-k002-{n}")  # noqa: E731
out = {}
for name in ("qbar.u16.npy", "kc.u16.npy"):
    x, y = ld(a, name), ld(b, name)
    fx, fy = ((z.astype(np.uint32) << 16).view(np.float32) for z in (x, y))
    out[name] = {"elements": int(x.size), "differ": int((x != y).sum()), "max_abs": float(np.abs(fx - fy).max())}
ma, mb = (np.unpackbits(ld(d, "mask.bits.npy"), axis=-1).astype(bool) for d in (a, b))  # [S, H, nbp, nbg]
nbp = ma.shape[2]
lay = {k: np.load(f"{a}/layout-{k}.npy") for k in ("text_indices", "audio_indices", "token_tags")}
nb = int(json.load(open(f"{a}/meta.json"))["requests"][0]["request"][0]) // B
n_real = -(-int(lay["token_tags"].shape[0]) // B)
video_start = int(json.load(open(f"{a}/meta.json"))["requests"][0]["request"][2])
g = np.arange(n_real)
real = np.zeros((S, nbp), bool)
real[g // nb, g % nb] = True
ta = np.zeros((S, nbp), bool)
t = np.unique(np.concatenate([lay["text_indices"], lay["audio_indices"]]) // B)
ta[t // nb, t % nb] = True
prefix = np.zeros((S, nbp), bool)
p = g[g * B < video_start]
prefix[p // nb, p % nb] = True
gone = prefix & ~ta
d = ma ^ mb
q_gone = gone[:, None, :, None]  # query block left the sink
k_gone = gone.reshape(-1)[None, None, None, :]  # key block left the sink
q_real = real[:, None, :, None]
out["mask"] = {
    "words": int(ma.size), "differ": int(d.sum()), "only_prefix_run_keeps": int((ma & ~mb).sum()),
    "only_text_audio_run_keeps": int((mb & ~ma).sum()),
    "differ_at_leaving_query_blocks": int((d & q_gone).sum()),
    "differ_at_leaving_key_blocks_other_queries": int((d & ~q_gone & k_gone).sum()),
    "differ_elsewhere": int((d & ~q_gone & ~k_gone).sum()),
    "differ_elsewhere_real_query_blocks": int((d & ~q_gone & ~k_gone & q_real).sum()),
    "only_text_audio_run_keeps_elsewhere": int((mb & ~ma & ~q_gone & ~k_gone).sum()),
    "leaving_blocks": int(gone.sum()), "kept_pct_prefix_run": round(100.0 * float(ma.mean()), 5),
    "kept_pct_text_audio_run": round(100.0 * float(mb.mean()), 5),
}
json.dump(out, sys.stdout, indent=1)
print()
