# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Metrics of a 2.0 output (B) against its 1.0 reference (A), and the verdict against a tolerance dict.

Usage: imported by compare.py and timing.py; `python cmp_metrics.py` runs the offline self-test.

Definitions (all over the elements where both A and B are finite, unless noted):
- pcc: Pearson correlation in float64. Both constant and equal -> 1.0; one constant, not equal -> 0.0.
- max_abs: max |B - A|.
- max_rel: max |B - A| / max(|A|, floor), floor = rel_floor_frac * rms(A) (default rel_floor_frac 0.01).
  Near zero the denominator is held at 1% of the reference's RMS, so an element whose reference cancels to ~0 is
  judged against the typical magnitude of the output, not against its own tiny value. rel_floor is reported.
  max_rel_unfloored (|A| > 0 only) is reported for information and never judged.
- ulp_max / ulp_mean: distance in units in the last place for bfloat16 and float32 outputs (both sides must have
  the same storage dtype): floats are mapped to an ordered integer line (+0 and -0 both map to 0) and the
  distance is |ord(A) - ord(B)|, over the elements with |A| >= rel_floor (near zero, and across a sign change,
  a tiny error is thousands of ULPs; max_rel judges those elements). ulp_max_all is over every finite element. Not defined for block-float outputs (bfp8_b/bfp4_b, shared exponent): null.
- nonfinite: per side, counts of NaN, +inf, -inf (all elements). nonfinite_mismatch counts the elements whose
  class (finite, NaN, +inf, -inf) differs between A and B; this is what the `nonfinite` tolerance limits.
- bit_exact: the raw bits of A and B are identical (NaN payloads included).

Tolerance dict keys (run.yaml form): pcc (min), max_abs (max), max_rel (max), ulp (max ulp_max), nonfinite (max
nonfinite_mismatch), bit_exact (true -> required). A key that is absent is not checked; `ulp` on a format without
ULP is reported as skipped, not failed.
"""
from __future__ import annotations

import math

import torch

TOL_KEYS = ("pcc", "max_abs", "max_rel", "ulp", "nonfinite", "bit_exact")
DEFAULT_REL_FLOOR_FRAC = 0.01
# Contract defaults (docs/contracts.md); the run freezes its own in run.yaml `tolerances`.
DEFAULT_TOLERANCES = {
    "op": {"pcc": 0.9999, "max_rel": 0.01, "nonfinite": 0},
    "kernel": {"pcc": 0.999, "max_rel": 0.02, "nonfinite": 0},
}


def _bits(x: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """Integer view of the raw storage and the sign mask, for formats that have ULPs."""
    if x.dtype == torch.bfloat16:
        return x.contiguous().view(torch.int16).to(torch.int64), 0x7FFF
    if x.dtype == torch.float32:
        return x.contiguous().view(torch.int32).to(torch.int64), 0x7FFFFFFF
    if x.dtype == torch.float16:
        return x.contiguous().view(torch.int16).to(torch.int64), 0x7FFF
    return None


def _ordered(bits: torch.Tensor, mag_mask: int) -> torch.Tensor:
    mag = bits & mag_mask
    return torch.where(bits < 0, -mag, mag)


def _classes(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    c = torch.zeros(x.shape, dtype=torch.int8)
    c[torch.isnan(xf)] = 1
    c[torch.isposinf(xf)] = 2
    c[torch.isneginf(xf)] = 3
    return c


def _nonfinite_counts(x: torch.Tensor) -> dict:
    xf = x.float()
    return {
        "nan": int(torch.isnan(xf).sum()),
        "posinf": int(torch.isposinf(xf).sum()),
        "neginf": int(torch.isneginf(xf).sum()),
    }


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.double().flatten()
    b = b.double().flatten()
    if a.numel() == 0:
        return 1.0
    if torch.equal(a, b):
        return 1.0
    da, db = a - a.mean(), b - b.mean()
    na, nb = da.norm(), db.norm()
    if na == 0 or nb == 0:
        return 0.0
    return float((da @ db) / (na * nb))


def compute_metrics(a: torch.Tensor, b: torch.Tensor, rel_floor_frac: float = DEFAULT_REL_FLOOR_FRAC) -> dict:
    """a = reference (1.0), b = candidate (2.0). Same shape required."""
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError(f"shape mismatch: A {tuple(a.shape)} vs B {tuple(b.shape)}")
    m: dict = {
        "numel": a.numel(),
        "dtype_a": str(a.dtype).replace("torch.", ""),
        "dtype_b": str(b.dtype).replace("torch.", ""),
    }
    ba, bb = _bits(a), _bits(b)
    if a.dtype == b.dtype and ba is not None:
        m["bit_exact"] = bool(torch.equal(ba[0], bb[0]))
    else:
        m["bit_exact"] = bool(a.dtype == b.dtype and torch.equal(a, b) and not torch.isnan(a.float()).any())
    ca, cb = _classes(a), _classes(b)
    m["nonfinite_a"] = _nonfinite_counts(a)
    m["nonfinite_b"] = _nonfinite_counts(b)
    m["nonfinite_mismatch"] = int((ca != cb).sum())
    both = (ca == 0) & (cb == 0)
    m["finite_both"] = int(both.sum())
    af = a.double()[both]
    bf = b.double()[both]
    if af.numel() == 0:
        m.update(
            pcc=None,
            max_abs=None,
            mean_abs=None,
            max_rel=None,
            rel_floor=None,
            max_rel_unfloored=None,
            rmse_over_rms=None,
            ulp_max=None,
            ulp_mean=None,
            ulp_note="no finite elements",
        )
        return m
    diff = (bf - af).abs()
    rms = float(af.pow(2).mean().sqrt())
    floor = rel_floor_frac * rms if rms > 0 else 1e-30
    m["pcc"] = pcc(af, bf)
    m["max_abs"] = float(diff.max())
    m["mean_abs"] = float(diff.mean())
    m["rms_a"] = rms
    m["rel_floor_frac"] = rel_floor_frac
    m["rel_floor"] = floor
    m["max_rel"] = float((diff / af.abs().clamp_min(floor)).max())
    nz = af != 0
    m["max_rel_unfloored"] = float((diff[nz] / af[nz].abs()).max()) if nz.any() else None
    m["rmse_over_rms"] = float(diff.pow(2).mean().sqrt() / rms) if rms > 0 else None
    if a.dtype == b.dtype and ba is not None:
        oa = _ordered(ba[0], ba[1])[both]
        ob = _ordered(bb[0], bb[1])[both]
        u = (oa - ob).abs()
        # Judged over |A| >= rel_floor only: near zero (and across a sign change) the ULP count explodes while the
        # error is tiny; those elements are judged by max_rel. ulp_max_all covers every finite element.
        big = af.abs() >= floor
        ub = u[big]
        m["ulp_max"] = int(ub.max()) if ub.numel() else 0
        m["ulp_mean"] = float(ub.double().mean()) if ub.numel() else 0.0
        m["ulp_gt1"] = int((ub > 1).sum())
        m["ulp_max_all"] = int(u.max())
        m["ulp_note"] = f"{m['dtype_a']} storage; ulp_max/mean over |A| >= rel_floor ({int(big.sum())} elements)"
    else:
        m["ulp_max"] = None
        m["ulp_mean"] = None
        m["ulp_note"] = (
            f"no ULP for {m['dtype_a']} vs {m['dtype_b']} (only bfloat16/float32 with equal dtypes; "
            "block-float outputs share an exponent)"
        )
    return m


def verdict(metrics: dict, tol: dict) -> tuple[bool, dict]:
    """Checks every key of tol; returns (passed, checks)."""
    bad = set(tol) - set(TOL_KEYS)
    if bad:
        raise ValueError(f"unknown tolerance keys {sorted(bad)}; allowed {TOL_KEYS}")
    checks: dict = {}

    def chk(name, value, limit, ok):
        checks[name] = {"value": value, "limit": limit, "ok": bool(ok)}

    for key, limit in tol.items():
        if limit is None:
            continue
        if key == "pcc":
            v = metrics.get("pcc")
            chk(key, v, limit, v is not None and v >= limit)
        elif key == "max_abs":
            v = metrics.get("max_abs")
            chk(key, v, limit, v is not None and v <= limit)
        elif key == "max_rel":
            v = metrics.get("max_rel")
            chk(key, v, limit, v is not None and v <= limit)
        elif key == "ulp":
            v = metrics.get("ulp_max")
            if v is None:
                checks[key] = {"value": None, "limit": limit, "ok": True, "skipped": metrics.get("ulp_note")}
            else:
                chk(key, v, limit, v <= limit)
        elif key == "nonfinite":
            v = metrics.get("nonfinite_mismatch")
            chk(key, v, limit, v is not None and v <= limit)
        elif key == "bit_exact":
            v = metrics.get("bit_exact")
            chk(key, v, bool(limit), (not limit) or v)
    return all(c["ok"] for c in checks.values()), checks


def _selftest() -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.randn(64, 64, generator=g).to(torch.bfloat16)
    m = compute_metrics(a, a.clone())
    assert m["bit_exact"] and m["pcc"] == 1.0 and m["max_abs"] == 0 and m["ulp_max"] == 0, m
    ok, _ = verdict(m, {"bit_exact": True, "pcc": 0.9999, "ulp": 0, "nonfinite": 0})
    assert ok
    # one ULP up on every element
    b = (a.view(torch.int16) + torch.where(a.view(torch.int16) >= 0, 1, -1).to(torch.int16)).view(torch.bfloat16)
    m = compute_metrics(a, b)
    assert m["ulp_max"] == 1 and not m["bit_exact"], m
    # +0 vs -0 is 0 ULP apart, not bit exact
    z = torch.zeros(4, dtype=torch.float32)
    m = compute_metrics(z, -z)
    assert m["ulp_max"] == 0 and not m["bit_exact"], m
    # sign flip on a - b vs b - a must fail pcc
    x, y = torch.randn(1000, generator=g), torch.randn(1000, generator=g)
    m = compute_metrics(x - y, y - x)
    ok, checks = verdict(m, DEFAULT_TOLERANCES["op"])
    assert not ok and checks["pcc"]["value"] < -0.99, checks
    # non-finite mismatch
    p = torch.ones(8)
    q = p.clone()
    q[3] = float("nan")
    m = compute_metrics(p, q)
    assert m["nonfinite_mismatch"] == 1 and m["nonfinite_b"]["nan"] == 1
    assert not verdict(m, {"nonfinite": 0})[0]
    # near-zero reference: floored relative error stays sane
    r = torch.tensor([1.0, -1.0, 1e-6, 2.0])
    s = r + torch.tensor([0.0, 0.0, 1e-3, 0.0])
    m = compute_metrics(r, s)
    assert m["max_rel"] < 0.1 < m["max_rel_unfloored"], m
    # block float: no ULP, ulp tolerance skipped
    m = compute_metrics(torch.ones(4, dtype=torch.bfloat16), torch.ones(4))
    assert m["ulp_max"] is None and verdict(m, {"ulp": 0})[0]
    print("cmp_metrics self-test OK")


if __name__ == "__main__":
    _selftest()
