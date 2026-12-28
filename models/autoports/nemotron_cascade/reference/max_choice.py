# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Probe sensitivity to discrete expert changes on the 1M suffix, using the same earlier KV and state."""

import argparse
from pathlib import Path

import torch

from .max_history import Reconstruction
from .max_later import ROWS, emit
from .max_reconstruct import load

ARMS = {"natural": (), "early": range(19), "late": range(19, 52), "all": range(52)}


def compare_routes(a, b):
    assert a.shape == b.shape == (ROWS, 6)
    return a.sort(1).values.ne(b.sort(1).values).any(1)


class ObservedLayers:
    def __init__(self, d, arm):
        self.model = d.model
        self.d = d
        self.arm = arm
        self.changed = torch.zeros(ROWS, dtype=torch.int32)

    def weight(self, key):
        return self.model.weight(key)

    def logits(self, x):
        scored = self.changed[self.d.rows]
        emit(
            "route_summary",
            arm=self.arm,
            total=int(self.changed.sum()),
            scored=int(scored.sum()),
            affected=int((scored > 0).sum()),
            peak=int(scored.max()),
        )
        return self.model.logits(x)

    def block(self, i):
        layer = self.model.block(i)
        if layer.block_type != "moe":
            return layer
        gate = layer.mixer.gate
        assert gate.top_k == 6 and gate.norm_topk_prob
        target = gate(layer.norm(self.d.hidden(i - 1)))[2]
        # FP32 scoring of the device's residual is an input-drift diagnostic.
        # It does not purport to read the actual selected IDs from the device.
        actual = load(self.d.a.captures / f"residual-{i-1}.pt")
        inherited = compare_routes(gate(layer.norm(actual))[2], target)
        force = i in ARMS[self.arm]

        def observe(module, args, result):
            raw, mix, ids = result
            diff = compare_routes(ids, target)
            self.changed.add_(diff)
            emit(
                "routes",
                layer=i,
                force=force,
                inherited=int(inherited.sum()),
                inherited_scored=int(inherited[self.d.rows].sum()),
                changed=int(diff.sum()),
                scored=int(diff[self.d.rows].sum()),
            )
            if force and diff.any():
                ids = ids.clone()
                mix = mix.clone()
                ids[diff] = target[diff]
                scores = raw[diff].sigmoid().gather(1, ids[diff])
                mix[diff] = scores / (scores.sum(-1, keepdim=True) + 1e-20) * module.routed_scaling_factor
                assert not compare_routes(ids, target).any()
                return raw, mix, ids
            return result

        gate.register_forward_hook(observe)
        return layer


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.exact_key, a.exact_value, a.exact_kv, a.exact_state = (), (), (), ()
    a.after = -1
    a.save_as = None
    for arm in a.arms:
        emit("begin", name=arm)
        d = Reconstruction(a)
        d.model = ObservedLayers(d, arm)
        d.run()
        emit("end", name=arm)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("later", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("boundaries", type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    p.add_argument("--arms", choices=list(ARMS), nargs="+", default=list(ARMS))
    run(p.parse_args())
