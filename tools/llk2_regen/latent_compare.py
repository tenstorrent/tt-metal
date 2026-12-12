# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# CI-ONLY (LLK 2.0 regen checkpoint branch, not for merge).
# usage: latent_compare.py REF.pt TEST.pt LABEL
#   REF and TEST are files the Wan perf test writes with WAN_SAVE_LATENT (the timed run's final latent and its decoded
#   uint8 frames). Prints one LATENT_COMPARE line for the latent and one for the frames, TEST against REF:
#   pcc, max_abs, mean_abs, max_rel (|d| / max(|ref|, 0.01 * rms(ref))), rel_rmse (rms(d) / rms(ref)), the share of
#   bit-identical elements and the non-finite counts; frames also give PSNR in dB.
# Reporting only: it always exits 0, so it never gates a job. A missing or unreadable file prints LATENT_COMPARE_MISSING.
import math
import sys

import torch


def stats(ref: torch.Tensor, test: torch.Tensor) -> dict:
    a, b = ref.double().flatten(), test.double().flatten()
    out = {
        "bit_exact": f"{(ref == test).double().mean().item():.6f}",
        "nonfinite_ref": int((~torch.isfinite(a)).sum()),
        "nonfinite_test": int((~torch.isfinite(b)).sum()),
    }
    ok = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[ok], b[ok]
    d = b - a
    rms_a = a.pow(2).mean().sqrt().item() if a.numel() else 0.0
    am, bm = a - a.mean(), b - b.mean()
    den = (am.pow(2).sum() * bm.pow(2).sum()).sqrt().item()
    out["pcc"] = f"{(am * bm).sum().item() / den:.10f}" if den > 0 else ("1" if torch.equal(a, b) else "nan")
    out["max_abs"] = f"{d.abs().max().item():.6g}" if d.numel() else "nan"
    out["mean_abs"] = f"{d.abs().mean().item():.6g}" if d.numel() else "nan"
    floor = max(0.01 * rms_a, 1e-30)
    out["max_rel"] = f"{(d.abs() / a.abs().clamp(min=floor)).max().item():.6g}" if d.numel() else "nan"
    out["rel_rmse"] = f"{d.pow(2).mean().sqrt().item() / rms_a:.6g}" if rms_a > 0 else "nan"
    return out


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: latent_compare.py REF.pt TEST.pt LABEL", file=sys.stderr)
        return 0
    ref_path, test_path, label = sys.argv[1:]
    try:
        ref = torch.load(ref_path, map_location="cpu", weights_only=False)
        test = torch.load(test_path, map_location="cpu", weights_only=False)
    except Exception as e:  # reporting only: never fail the job
        print(f"LATENT_COMPARE_MISSING {label} {type(e).__name__}: {e}")
        return 0
    seeds = f"seed_ref={ref.get('seed')} seed_test={test.get('seed')}"
    for key in ("latent", "frames"):
        r, t = ref.get(key), test.get(key)
        if r is None or t is None or tuple(r.shape) != tuple(t.shape):
            print(
                f"LATENT_COMPARE_MISSING {label} {key}: shapes {getattr(r, 'shape', None)} vs {getattr(t, 'shape', None)}"
            )
            continue
        s = stats(r, t)
        if key == "frames":
            mse = (t.double() - r.double()).pow(2).mean().item()
            s["psnr_db"] = "inf" if mse == 0 else f"{10 * math.log10(255.0**2 / mse):.3f}"
        fields = " ".join(f"{k}={v}" for k, v in s.items())
        print(f"LATENT_COMPARE {label} {key} shape={list(r.shape)} dtype={r.dtype} {seeds} {fields}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
