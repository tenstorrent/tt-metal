#!/usr/bin/env python3
"""Final latent of the landing commit's default clip (v1tl, arm 2e, key unset) against task 1449's const clip (v1th, arm ec):
max abs difference, share of entries that differ, and the same against the as-served twin for scale. CPU only (fasth3-cpu)."""
import json, sys
import numpy as np

HEAD = "/home/smarton/fasth3/data/t1482/out/v1tl/v1tl-%s.lat.npy"
for tok, twin in [
    ("ex4fl-10-f3r1-2e-s44", "/home/smarton/fasth3/data/t1449/out/v1th/v1th-ex4fl-10-f3r1-ec-s44.lat.npy"),
    ("ex4fl-10-f3r1-2e-s42", "/home/smarton/fasth3/data/t1449/out/v1th/v1th-ex4fl-10-f3r1-ec-s42.lat.npy"),
    ("ex4fl-10-f3r1-2e-s43", "/home/smarton/fasth3/data/t1449/out/v1th/v1th-ex4fl-10-f3r1-ec-s43.lat.npy"),
    ("ex2fl-10-f3r1-2e-s44", "/home/smarton/fasth3/data/t1482/out/v1th/v1th-ex2fl-10-f3r1-ec-s44.lat.npy"),
]:
    a = np.load(HEAD % tok).astype(np.float64)
    b = np.load(twin).astype(np.float64)
    served = np.load(twin.replace("-ec-", "-2e-")).astype(np.float64)
    d = np.abs(a - b)
    print(
        json.dumps(
            {
                "clip": tok,
                "dtype": str(np.load(twin, mmap_mode="r").dtype),
                "entries": int(a.size),
                "max_abs_diff": float(d.max()),
                "share_differing": round(float((d > 0).mean()), 4),
                "latent_std": round(float(b.std()), 4),
                "max_abs_diff_ec_vs_as_served": round(float(np.abs(b - served).max()), 4),
            }
        )
    )
