# SPDX-License-Identifier: Apache-2.0
"""Attention-stage timeline inside the traced 48-layer decode chain.

Runs tests/test_decode_sweep.py with GEMMA4_TS=1 and ATTN_CHAIN_DBG=1 (each layer's attention stage stamps into its
own debug slot of the arena) and, next to every ts_chain_b*_c*.pt it saves, saves attn_chain_b*_c*.pt ([48, N, 32]
stamps of the chunk cores). Then prints, per layer kind, the median over layers of each attention phase in us after
the layer's last QKV tile (M writer stamp 32), with SEM_ATTN (M stamp 29: attention output arrived; stamp 33 is the
next M step, the wo partials gathered) for reference.

  python -m models.autoports.google_gemma_4_12b_it.tests.attn_chain_probe --points 1:4096 1:32768
  python -m models.autoports.google_gemma_4_12b_it.tests.attn_chain_probe --show <attn_chain .pt>
"""
import os
import sys

import torch

PHASES = dict(
    start=0, hin=1, hout=2, hmc=7, q=3, qrd=13, c_q=18, c_qk=19, c_exp=20, c_pv=21, c_fin=22, part=4, rin=5,
    c_rtil=23, c_rend=24, rfirst=11, rsent=12, rout=6, rstart=8, kv=9, r_patch=25, r_flush=26, rend=10,
    wend=30, cend=28,
)  # fmt: skip


def show(apath):
    A = torch.load(apath)  # [48, N, 32]
    T = torch.load(apath.replace("attn_chain", "ts_chain"))  # [49, cores, words]
    rel = lambda v, ref: (((v - ref + (1 << 31)) % (1 << 32)) - (1 << 31)) / 1350.0
    for kind, sel in (
        ("sliding", [i for i in range(1, 48) if i % 6 != 5]),
        ("full", [i for i in range(48) if i % 6 == 5]),
    ):
        rows = {}
        for i in sel:
            ref = int(T[i, :16, 32].max())
            prog = int(T[i, :16, 31].min())
            rows.setdefault("prog_start", []).append(rel(prog, ref))
            rows.setdefault("SEM_ATTN", []).append(rel(int(T[i, :16, 29].max()), ref))  # M writer: attention arrived
            rows.setdefault("M_wo_gath", []).append(rel(int(T[i, :16, 33].max()), ref))  # next M stamp: wo partials in
            rows.setdefault("M_end", []).append(rel(int(T[i, :16, 47].max()), ref))
            if i + 1 < 48:
                rows.setdefault("next_start", []).append(rel(int(T[i + 1, :16, 31].min()), ref))
            for k, w in PHASES.items():
                v = A[i, :, w]
                m = v != 0
                if not m.any():
                    continue
                r = torch.tensor([rel(int(x), ref) for x in v[m]])
                rows.setdefault(k, []).append((r.min().item(), r.median().item(), r.max().item()))
        print(f"{kind} ({len(sel)} layers), us after the last QKV tile (median over layers of min/med/max over cores):")
        for k, v in rows.items():
            if isinstance(v[0], tuple):
                t = torch.tensor(v).median(dim=0).values.tolist()
                print(f"  {k:10s} {t[0]:8.1f} {t[1]:8.1f} {t[2]:8.1f}")
            else:
                print(f"  {k:10s} {torch.tensor(v).median().item():8.1f}")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--show":
        show(sys.argv[2])
        return
    os.environ["GEMMA4_TS"] = "1"
    os.environ["ATTN_CHAIN_DBG"] = "1"
    from ..tt.attn_stage import AttnStage
    from . import test_decode_sweep

    save = torch.save
    saved = []

    def patched(obj, path, *a, **k):
        save(obj, path, *a, **k)
        p = str(path)
        if "ts_chain_b" in p and getattr(AttnStage, "last", None) is not None:
            st = AttnStage.last
            sh = st._arena_shards()
            A = torch.stack([st.read_dbg(s, sh) for s in range(48)])
            ap = p.replace("ts_chain", "attn_chain")
            save(A, ap)
            saved.append(ap)

    torch.save = patched
    try:
        test_decode_sweep.main()
    finally:
        torch.save = save
    for ap in saved:
        print("==", ap)
        show(ap)


if __name__ == "__main__":
    main()
