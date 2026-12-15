# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Hands checkpoint tensors (from ct2.weights.load_weights) to the device modules and checks that each is taken
exactly once with the expected shape; check_all_taken() proves no tensor of the transcript path is left over."""


class Consumer:
    def __init__(self, sd):
        self.sd = sd
        self.taken = {}

    def __call__(self, name, shape=None):
        assert name in self.sd, f"missing weight {name}"
        assert name not in self.taken, f"weight {name} taken twice"
        t = self.sd[name]
        if shape is not None:
            assert tuple(t.shape) == tuple(shape), f"{name}: shape {tuple(t.shape)} != expected {tuple(shape)}"
        self.taken[name] = tuple(t.shape)
        return t.float()

    def check_all_taken(self, prefixes=None):
        left = [k for k in self.sd if k not in self.taken and (prefixes is None or k.startswith(tuple(prefixes)))]
        assert not left, f"{len(left)} weights not consumed, e.g. {left[:5]}"
        return len(self.taken)
