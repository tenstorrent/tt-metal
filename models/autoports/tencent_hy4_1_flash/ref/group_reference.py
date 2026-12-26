# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The groups that layer 41, the last sparse one, chooses in fp32, for a golden text that has no stored stages of it: this one layer
from its stored fp32 input. Two checks against the layer's stored output: relative error over the whole text at most 1e-5 (mixed4k FAILS: 6.4e-4,
all of it from position 3743, where the 511th and the 512th group's scores are the same to 2e-7 and the stored run took the other one); and
beside it position by position, at most 1e-5, without the positions where these two scores are the same to 1e-6. The second decides whether the
file is written; the first is kept in it, is shown by the test that uses it, and makes this script end with 1.

  python group_reference.py mixed4k [--threads 4]     -> <work>/spec/own/<text>_sel41.npz: sel [T, 511] prior groups, -1 padded; tie [T], positions whose choice is not decided (tests/test_spec.py groups)"""
import argparse

import numpy as np
import torch

import hy_ref
from goldens import Golden
from spec_own import DIR

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("text")
    a.add_argument("--threads", type=int, default=4)
    a = a.parse_args()
    torch.set_num_threads(a.threads)
    g, got = Golden(a.text), {}
    ref = hy_ref.HyRef(hy_ref.Checkpoint(), hy_ref.load_cfg())
    sq = hy_ref.Seq(g.tokens, cap=lambda l, n, t: got.__setitem__(n, t.clone()) if n in ("index_selected", "index_scores") else None, stages=[41])
    with torch.no_grad():
        sq.x = g.resid_in(41).float()
        ref.layer(41, [sq])
    want, sel, sc = g.resid_out(41).float(), got["index_selected"], got["index_scores"]
    err = ((sq.x - want).flatten(1).norm(dim=1) / want.flatten(1).norm(dim=1)).numpy()
    tie = np.zeros(len(err), bool)
    for t in range(2048, len(err)):
        n = t // 4
        if n > 511:
            v = sc[t, :n].topk(512).values
            tie[t] = float(v[510] - v[511]) < 1e-6 * float(sc[t, :n].abs().max())
    bad = np.flatnonzero((err > 1e-5) & ~tie)
    print(f"layer 41 of {a.text} against its stored output, {len(err)} positions: relative error median {np.median(err):.1e}, largest without a tie {err[~tie].max():.1e}; ties at the cut {[(int(t), float(f'{err[t]:.1e}')) for t in np.flatnonzero(tie)]}")
    assert not len(bad), f"not the reference's layer at positions {bad[:12]}: nothing written"
    whole, worst = float((sq.x - want).norm() / want.norm()), int(err.argmax())
    np.savez(f"{DIR}/{a.text}_sel41.npz", sel=sel.numpy().astype(np.int32), tie=tie, err=err, whole=whole)
    print(f"relative error over the whole text {whole:.1e}, at most 1e-5: {'ok' if whole < 1e-5 else 'FAILS'}; largest at position {worst}: {err[worst]:.1e}{', a tie at the cut' if tie[worst] else ''}")
    raise SystemExit(whole >= 1e-5)
