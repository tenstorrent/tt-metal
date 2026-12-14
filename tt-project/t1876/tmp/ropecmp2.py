# task 1876: same tables, each row's values sorted first (tests a pure column reorder), and the best matching ref row per device row
import sys, json, torch
torch.set_num_threads(2)
dev, ref = sys.argv[1], sys.argv[2]
dc = torch.load(f"{dev}/block00.in.rope_cos.pt"); rc = torch.load(f"{ref}/rope.0.pt")
allpad = ((dc["video"].double() - 1).abs().amax(0) < 1e-6)
out = {}
for s in ("video", "audio", "text"):
    c = dc[s].double()[:, ~allpad].sort(1).values; a = rc[s].double().sort(1).values
    d = torch.cdist(c, a)
    best = d.argmin(1)
    out[s] = {"sorted_rel_pct": float(100 * (c - a).norm() / a.norm()), "rows_whose_best_match_is_same_index": int((best == torch.arange(len(best))).sum()), "rows": len(best),
              "best_dist_median": float(d.min(1).values.median()), "same_index_dist_median": float(d.diag().median())}
print("ROPECMP2", json.dumps(out))
