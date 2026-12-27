# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced isolation of inherited million-row TT state errors."""

import argparse
from pathlib import Path

import torch

from ..tt.max_attention import logical
from .goldens import Checkpoint
from .max_key_drift import flash
from .max_later import ROWS, TOTAL, emit, valid
from .max_mamba import propagate, rel
from .max_reconstruct import load

ATTENTION = (5, 12, 19, 26, 33, 42)


class Inputs:
    def __init__(self, a):
        self.a = a
        self.tree = a.directory / "max-diag"
        self.model = Checkpoint(a.weights)
        self.gold = load(a.directory / "max.pt")
        assert torch.equal(self.gold["positions"], torch.arange(TOTAL - 385, TOTAL))
        assert self.gold["score_mask"].sum() == 351
        self.active = self.gold["score_mask"]
        self.positions = self.gold["positions"][self.active]
        self.rows = self.positions - TOTAL
        self.types = self.model.config.layers_block_type
        assert tuple(i for i, kind in enumerate(self.types) if kind == "full_attention") == ATTENTION

    def hidden(self, i):
        if i < 5 or i >= 42:
            p = self.tree / "exact" / f"{i}.pt"
        elif i < 19:
            p = self.tree / "middle" / f"{i}.pt"
        else:
            p = self.a.later / f"residual-{i}.pt"
        data = load(p)[-ROWS:]
        assert data.shape == (ROWS, 2688) and data.dtype == torch.float32 and valid(data)
        return data

    def teacher_kv(self, i):
        if i == 5:
            data = {name: load(self.tree / "exact" / f"{name}5.pt") for name in ("k", "v")}
        elif i == 12:
            data = load(self.tree / "suf52" / "teacher-12.pt")
            assert data["weights"] == str(self.a.weights.resolve()) and torch.equal(data["x"], self.hidden(i - 1))
        else:
            data = load(self.a.later / f"kv-{i}.pt")
        for name in ("k", "v"):
            assert data[name].shape == (TOTAL, 2, 128) and data[name].dtype == torch.float32
        return data["k"], data["v"]

    def capture(self, i):
        z = load(self.a.captures / f"attn-{i}.pt")
        assert z["start"] == TOTAL - ROWS
        return z

    def device_kv(self, i, k, v):
        z = self.capture(i)
        table = z["table"].long().flatten()
        assert table.shape == (TOTAL // 128,)

        def make(name, ref):
            y = logical(z[name], table).float()
            if name + "_low" in z:
                y.add_(logical(z[name + "_low"], table))
            y = y.transpose(0, 1)
            y[-ROWS:].copy_(ref[-ROWS:])
            return y

        return make("k", k), make("v", v)

    def state(self, i):
        pair = load(self.a.boundaries / f"boundary-{i}.pt")
        assert pair["count"] == ROWS and pair["history"].shape == (1, 6144, 3)
        assert pair["state"].shape == (1, 64, 64, 128)
        return pair["history"], pair["state"]

    def state_effect(self, layer, x, i):
        y, _, _, d = propagate(layer, x, *self.state(i))
        keep = d.double().sum(0).exp()
        self.measure(i, "state", x, y[self.rows], peak_keep=float(keep.max()), retained=int((keep > 0.35).sum()))

    def measure(self, i, mode, x, actual, **extra):
        target = self.hidden(i)[self.rows]
        diff = actual - target
        ratios = diff.norm(dim=1) / target.norm(dim=1)
        assert torch.isfinite(ratios).all()
        emit(
            "local",
            layer=i,
            mode=mode,
            residual=rel(diff, target),
            branch=rel(diff, target - x[self.rows]),
            p95=float(ratios.quantile(0.95)),
            maximum=float(ratios.max()),
            pos=int(self.positions[ratios.argmax()]),
            **extra,
        )

    def kv_effect(self, layer, x, i):
        a = layer.mixer
        norm = layer.norm(x)
        q = a.q_proj(norm).view(ROWS, 32, 128)[self.rows]
        k, v = self.teacher_kv(i)
        for name, ref in (("k", k), ("v", v)):
            same = getattr(a, f"{name}_proj")(norm).view(ROWS, 2, 128)
            assert rel(same - ref[-ROWS:], ref[-ROWS:]) < 1e-5
        dk, dv = self.device_kv(i, k, v)
        for mode, keys, values in (("teacher", k, v), ("k", dk, v), ("v", k, dv), ("kv", dk, dv)):
            m = flash(q, keys, values, self.positions, a.scaling)
            y = x[self.rows] + a.o_proj(m.flatten(1))
            if mode == "teacher":
                truth = m
                target = self.hidden(i)[self.rows]
                assert rel(y - target, target) < 1e-5
            heads = (m - truth).norm(dim=(0, 2)) / truth.norm(dim=(0, 2)).clamp_min(1e-10)
            self.measure(i, mode, x, y, largest_head=int(heads.argmax()), head=float(heads.max()))

    def local(self, layers):
        for i in layers:
            layer = self.model.block(i)
            x = self.hidden(i - 1)
            if self.types[i] == "linear_attention":
                self.state_effect(layer, x, i)
            else:
                assert i in ATTENTION
                self.kv_effect(layer, x, i)
            del layer


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    Inputs(a).local(a.layers)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("later", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("boundaries", type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    return p.parse_args()


if __name__ == "__main__":
    run(arguments())
