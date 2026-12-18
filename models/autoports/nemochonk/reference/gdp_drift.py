# SPDX-License-Identifier: Apache-2.0
"""Fixed 512-row layers repeated to isolate long-context GDP state propagation."""

import torch
import torch.nn.functional as F

from .fp32 import recurrence


class Repeat:
    """Cache the projections and convolution for a repeated prompt.

    After the initial prompt, only the incoming state changes. All state
    updates go through the primary serial fp32 CPU recurrence.
    """

    def __init__(self, w, packed):
        assert packed.shape[1:] == (24, 784) and len(packed) >= 4
        self.weights = (w("wo.weight"), w("o_norm.weight"))
        self.gate = F.silu(packed[..., 708:772])
        self.fresh = self.inputs(w, packed, False)
        self.warm = self.inputs(w, packed, True)
        self.state = None
        self.count = 0

    @staticmethod
    def project(w, x):
        components = [F.linear(x, w(n + ".weight")) for n in ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate")]
        return F.pad(torch.cat([v.view(len(x), 24, -1) for v in components], -1), (0, 12))

    @staticmethod
    def inputs(w, p, warm):
        conv = []
        for name, values in zip("qkv", p[..., :704].split([128, 384, 192], -1)):
            taps = w(name + "_conv1d.weight").view(24, -1, 4)
            z = values * taps[..., 3]
            for lag in range(1, 4):
                z[lag:].addcmul_(values[:-lag], taps[..., 3 - lag])
                if warm:
                    z[:lag].addcmul_(values[-lag:], taps[..., 3 - lag])
            conv.append(F.silu(z))

        def normalize(x):
            return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

        q = normalize(conv[0]) * (128**-0.5)
        k = normalize(conv[1].view(-1, 24, 3, 128))
        v = conv[2].view(-1, 24, 3, 64)
        beta = p[..., 704:707].sigmoid()
        a = torch.exp(-w("decay.A_log").exp() * F.softplus(p[..., 707] + w("decay.dt_bias")))
        return tuple(t.contiguous() for t in (q, k, v, a, beta))

    def step(self, target):
        n = len(self.gate)
        assert target > self.count and target % n == 0
        while self.count < target:
            inputs = self.fresh if not self.count else self.warm
            y, self.state = recurrence(*inputs, initial=self.state)
            self.count += n
        down, gamma = self.weights
        mixed = F.rms_norm(y * self.gate, (64,), None, eps=1e-5).flatten(1) * gamma
        return F.linear(mixed, down), self.state.mT
