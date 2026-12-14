# task 1876: the position tables on the kept rows, device (block00.in.rope_cos/sin, 128 wide) against the authors'
# (rope.0 / rope.1, 96 wide). Columns of the device table that are cos 1 / sin 0 on every row are taken as padding.
import sys, json, torch
torch.set_num_threads(2)
dev, ref = sys.argv[1], sys.argv[2]
dc, ds = torch.load(f"{dev}/block00.in.rope_cos.pt"), torch.load(f"{dev}/block00.in.rope_sin.pt")
rc, rs = torch.load(f"{ref}/rope.0.pt"), torch.load(f"{ref}/rope.1.pt")
out = {}
for s in ("video", "audio", "text"):
    c, si = dc[s].double(), ds[s].double()
    pad = ((c - 1).abs().amax(0) < 1e-6) & (si.abs().amax(0) < 1e-6)
    allpad = ((dc["video"].double() - 1).abs().amax(0) < 1e-6) & (ds["video"].double().abs().amax(0) < 1e-6)
    keep = ~allpad if int((~allpad).sum()) == rc[s].shape[1] else ~pad
    c, si = c[:, keep], si[:, keep]
    r = {"device_cols": int(dc[s].shape[1]), "pad_cols_video": int(allpad.sum()), "kept_cols": int(keep.sum()), "ref_cols": int(rc[s].shape[1])}
    if c.shape == rc[s].shape:
        a, b = rc[s].double(), rs[s].double()
        r["cos_rel_pct"] = float(100 * (c - a).norm() / a.norm())
        r["sin_rel_pct"] = float(100 * (si - b).norm() / b.norm().clamp_min(1e-30))
        r["cos_max_abs"] = float((c - a).abs().max()); r["sin_max_abs"] = float((si - b).abs().max())
        row = ((c - a) ** 2 + (si - b) ** 2).sum(1).sqrt()
        n = row.numel()
        r["row_err_first_mid_last"] = [float(row[: n // 3].max()), float(row[n // 3: 2 * n // 3].max()), float(row[2 * n // 3:].max())]
    out[s] = r
print("ROPECMP1876", json.dumps(out))
