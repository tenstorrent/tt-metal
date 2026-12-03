# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dnij port (DS41F-0183) T1 / T2 comparison helpers -- pure torch, no ttnn (runs anywhere, also as a CLI).

A DUMP is what ``test_dnij_port_device.py`` (DNIJ_DUMP) and our ``tests/pcc/test_v41_kv_export.py`` (V41_TEST_DUMP) save:
{"<group>:<layer>": rows} of slot 0 read through the KV chunk table in table order, for a prompt whose migrated prefix is
``end`` tokens. Both runs must use the same layout (V41_EXPORT_CP2 unset: plain contract order, windows at p % 256, entries
at 256 + w). Only rows the ring uses at ``end`` are compared: the window ring's last carry [end - 128, end) (the other 128 ring
rows hold an older carry) and every entry / key row.

    python dnij_compare.py A.pt B.pt --end 20352 [--min-pcc 0.999]
"""

from __future__ import annotations

import argparse
import sys

import torch

RING = 256


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation of the flattened values (1.0 for two equal constant tensors, as their kv_contract._pcc)."""
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a @ b) / den) if den > 0 else float(torch.equal(a, b))


def used_rows(key: str, n_rows: int, end: int) -> torch.Tensor:
    """Row indices of a dumped block ``key`` ("group:layer", plain order) that the ring reads after a prompt of ``end``."""
    group = key.split(":")[0]
    carry = torch.tensor(sorted({p % RING for p in range(max(0, end - 128), end)}), dtype=torch.int64)
    if group == "swa_window":
        return carry
    if group == "csa_unified":
        return torch.cat([carry, torch.arange(RING, n_rows)])
    return torch.arange(n_rows)


def compare_dumps(a: dict, b: dict, end: int) -> dict:
    """{key: (pcc, max |a - b|, rows)} over the rows the ring uses (``used_rows``), every key of both dumps."""
    if set(a) != set(b):
        raise KeyError(f"the dumps hold different blocks: {sorted(set(a) ^ set(b))[:8]}")
    out = {}
    for k in sorted(a, key=lambda s: (int(s.split(":")[1]), s)):
        x, y = a[k].float(), b[k].float()
        if x.shape != y.shape:
            raise ValueError(f"{k}: {tuple(x.shape)} vs {tuple(y.shape)}")
        r = used_rows(k, x.shape[0], end)
        x, y = x[r], y[r]
        out[k] = (pcc(x, y), float((x - y).abs().max()) if len(r) else 0.0, int(len(r)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--end", type=int, required=True, help="the migrated prefix S' both dumps were taken at")
    ap.add_argument("--min-pcc", type=float, default=None, help="exit 1 if any block's PCC is below it")
    args = ap.parse_args(argv)
    res = compare_dumps(torch.load(args.a), torch.load(args.b), args.end)
    worst = min(res.items(), key=lambda kv: kv[1][0])
    for k, (p, d, n) in res.items():
        print(f"{k:18s} rows {n:7d}  PCC {p:.6f}  max|diff| {d:.4g}")
    print(f"worst: {worst[0]} PCC {worst[1][0]:.6f} over {len(res)} blocks")
    return 1 if args.min_pcc is not None and worst[1][0] < args.min_pcc else 0


if __name__ == "__main__":
    sys.exit(main())
