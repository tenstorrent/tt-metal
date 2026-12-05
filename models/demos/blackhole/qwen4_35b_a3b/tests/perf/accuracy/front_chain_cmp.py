# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-moeblock: the fused moe_front vs the stock chain on the real-text lockstep device chain (run_acc_device.py segments of one setting each).

    python front_chain_cmp.py --off off_0_17.pt off_17_28.pt off_28_40.pt --on on_0_17.pt on_17_28.pt on_28_40.pt [--oracle-chain chain_dev.pt]

Per layer: PCC of the residual after the layer (front on vs off; each chain feeds its own segments), fraction of (position, user) tokens whose device top-8 set differs
(the two chains see different inputs from the first flip on, so this is NOT the router-only difference: that is ``front_compare.py dual``), final hidden PCC
on vs off and, with ``--oracle-chain`` (b5's free-running oracle chain on device-format weights), the PCC of each setting's final residual against it.
CPU only; reads the saved tap files.
"""

import argparse
import json

import torch


def pcc(a, b) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


def load(files):
    taps = {"R_out": {}, "route_idx": {}, "hidden": None}
    for f in files:
        d = torch.load(f, weights_only=False)
        for k in ("R_out", "route_idx"):
            taps[k].update(d[k])
        if "hidden" in d:
            taps["hidden"] = d["hidden"]
        del d
    return taps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", nargs="+", required=True)
    ap.add_argument("--on", nargs="+", required=True)
    ap.add_argument("--oracle-chain", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    off, on = load(a.off), load(a.on)
    rows = []
    for i in sorted(off["R_out"]):
        p = pcc(off["R_out"][i], on["R_out"][i])
        same = torch.tensor(
            [
                set(x.tolist()) == set(y.tolist())
                for s in range(off["route_idx"][i].shape[0])
                for x, y in zip(off["route_idx"][i][s], on["route_idx"][i][s])
            ]
        )
        rows.append(dict(layer=i, residual_pcc=round(p, 6), top8_differ_frac=round(float((~same).float().mean()), 4)))
        print(json.dumps(rows[-1]), flush=True)
    out = dict(layers=rows)
    if off["hidden"] is not None:
        out["hidden_pcc_on_vs_off"] = round(pcc(off["hidden"], on["hidden"]), 6)
    if a.oracle_chain:
        h = torch.load(a.oracle_chain, weights_only=False)["h"]  # [32, S, 8192] bf16 after layer 39
        last = max(off["R_out"])
        to_h = lambda R: R.permute(2, 0, 1, 3).reshape(32, R.shape[0], -1)  # noqa: E731
        out["final_residual_pcc_vs_oracle_chain"] = dict(
            off=round(pcc(to_h(off["R_out"][last]), h), 6), on=round(pcc(to_h(on["R_out"][last]), h), 6)
        )
    print(json.dumps({k: v for k, v in out.items() if k != "layers"}))
    if a.out:
        json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
