# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure sensitivity to the magnitude and depth of earlier context errors."""

import argparse
from pathlib import Path

import torch

from .max_choice import ObservedLayers
from .max_context import ATTENTION
from .max_history import Reconstruction
from .max_later import ROWS, emit
from .max_reconstruct import load


class Scaled(Reconstruction):
    """Conditional CPU diagnostic. No suffix activations or expert choices are replaced."""

    def mix(self, i, original, teacher):
        assert i <= self.a.through and len(original) == len(teacher) == 2
        self.changed.add(i)
        result = []
        for before, target in zip(original, teacher, strict=True):
            assert before.shape == target.shape and before.dtype == target.dtype == torch.float32
            # Bypass arithmetic on the endpoints so the two controls are exact.
            if self.a.retain == 0:
                y = target
            elif self.a.retain == 1:
                y = before
            else:
                y = torch.lerp(target, before, self.a.retain)
            result.append(y)
        return tuple(result)

    def override(self, i):
        if i > self.a.through:
            return None
        target = self.teacher_kv(i)
        prior = self.device_kv(i, *target)
        k, v = self.mix(i, prior, target)
        # Earlier rows only. The suffix keys/values are projected anew by attention().
        assert torch.equal(k[-ROWS:], target[0][-ROWS:]) and torch.equal(v[-ROWS:], target[1][-ROWS:])
        return dict(k=k, v=v)

    def carry(self, i):
        prior = self.state(i)
        if i > self.a.through:
            return prior
        exact = load(self.a.later / f"boundary-{i}.pt")
        assert exact["count"] == ROWS
        return self.mix(i, prior, (exact["history"], exact["state"]))


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.exact_key, a.exact_value, a.exact_kv, a.exact_state = (), (), (), ()
    a.after = -1
    a.save_as = None
    d = Scaled(a)
    d.changed = set()
    d.model = ObservedLayers(d, "natural")
    emit("scale", through=a.through, retain=a.retain)
    d.run()
    expected = {i for i, t in enumerate(d.types) if i <= a.through and (t == "linear_attention" or i in ATTENTION)}
    assert d.changed == expected
    emit("complete", through=a.through, retain=a.retain, layers=sorted(d.changed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "directory", "later", "captures", "boundaries"):
        p.add_argument(name, type=Path)
    p.add_argument("--through", type=int, choices=range(52), default=51)
    p.add_argument("--retain", type=float, required=True, choices=(0, 0.125, 0.25, 0.5, 0.75, 1))
    p.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    run(p.parse_args())
