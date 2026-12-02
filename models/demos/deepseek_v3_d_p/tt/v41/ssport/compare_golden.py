"""compare_golden.py BLOB GOLDEN_DIR (ssport, 12-02): the rows the remote prefill handed off (an EngineClient blob saved with
torch.save) against model.py's prefill state of the same prompt (a dsv41_golden prefill_trace dir: cache.pt layers[L] =
window_kv_cache [1, 128, 512] (slot q % 128), compress_kv_cache [1, S / ratio, 512], index_k_cache [1, S / ratio, 128]).
The ring's contract IS that state laid out its way (tests/pcc/test_v41_kv_export.py _expected), so a per-layer PCC here is
the format + numerics check of the hand-off. Prints one line per tensor: PCC, max |diff|, rows compared; exits 1 below
--min-pcc (default 0.97, the export test's bar)."""
import argparse
import sys

import torch


def pcc(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    if a.numel() == 0:
        return float("nan")
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else (1.0 if torch.equal(a, b) else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("blob")
    ap.add_argument("golden")
    ap.add_argument("--min-pcc", type=float, default=0.97)
    a = ap.parse_args()
    blob = torch.load(a.blob, weights_only=True)
    g = torch.load(f"{a.golden}/cache.pt", map_location="cpu", weights_only=False)
    S, layers = int(g["end_pos"]), g["layers"]
    lo, E = int(blob["lo"]), int(blob["hi"])
    assert E == S, f"blob ends at {E}, golden at {S}"
    worst, lines = 1.0, []
    win = blob["win"]
    for L in range(win.shape[0]):
        if L not in layers or "window_kv_cache" not in layers[L]:
            continue
        w = layers[L]["window_kv_cache"][0]
        ref = torch.stack([w[q % 128] for q in range(S - 128, S)])
        p = pcc(win[L], ref)
        worst = min(worst, p)
        lines.append(
            f"win  L{L:2d}  pcc {p:.5f}  max|d| {float((win[L].float() - ref.float()).abs().max()):.4f}  rows 128"
        )
    for L, ratio in ((2, 2), (8, 2), (14, 2), (20, 1)):
        if f"ent{L}" not in blob:
            lines.append(f"ent  L{L:2d}  MISSING from blob")
            worst = 0.0
            continue
        e0 = lo // ratio
        for name, gk in ((f"ent{L}", "compress_kv_cache"), (f"key{L}", "index_k_cache")):
            got = blob[name].float()
            ref = layers[L][gk][0].float()[e0 : e0 + got.shape[0]]
            n = min(got.shape[0], ref.shape[0])
            p = pcc(got[:n], ref[:n])
            worst = min(worst, p)
            lines.append(
                f"{name[:3]}  L{L:2d}  pcc {p:.5f}  max|d| {float((got[:n] - ref[:n]).abs().max()):.4f}  rows {n} (from {e0})"
            )
    print("\n".join(lines))
    print(
        f"WORST pcc {worst:.5f} ({'PASS' if worst >= a.min_pcc else 'FAIL'} at {a.min_pcc}); blob timing {blob.get('timing')}"
    )
    sys.exit(0 if worst >= a.min_pcc else 1)


if __name__ == "__main__":
    main()
