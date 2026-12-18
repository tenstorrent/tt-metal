# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU attribution of SiTU softcap error using saved gate/up projections and the actual down weights."""

from pathlib import Path

import torch

from ...reference.weights import Checkpoint
from ..roofline import VISITS
from .precision import accumulate, expert_weights


def rational(x):
    """Evaluate the SFPU approximation in FP32 with a BF16 reciprocal seed."""
    u = x.abs().clamp_max(8.5)
    t = u * u
    p = t * 1.4097247624454587e-08 + 2.1120236577313374e-05
    p = t * p + 0.0035257419973683236
    p = t * p + 0.13406141983129874
    p = t * p + 0.9999999455052736
    q = t * 8.072834938007485e-07 + 0.0003335561452293039
    q = t * q + 0.025990844821325593
    q = t * q + 0.46739453362641
    q = t * q + 1
    # A stand-in for the chip's native approximate reciprocal. The probe
    # measures approximation error, not bitwise agreement with hardware.
    r = (1.0 / q).bfloat16().float()
    for _ in range(2):
        r = r * (2 - q * r)
    return torch.copysign(((u * p) * r).clamp_max(1), x)


def stock(x):
    """Blackhole _sfpu_tanh_polynomial_ in ckernel_sfpu_tanh.h."""
    a = x.abs()
    r = a * 5.876733921468257904052734375e-3 - 6.6649019718170166015625e-2
    r = a * r + 0.281917631626129150390625
    r = a * r - 0.4890659749507904052734375
    r = a * r + 3.0897438526153564453125e-2
    r = a * r + 0.999004364013671875
    return torch.copysign((r * a).clamp_max(1), x)


def relative(x, y):
    return float((x - y).norm() / y.norm())


def sample(model, ckpt, visit):
    saved = torch.load(model / f"reference/artifacts/micro_fp32/layer_{visit:02d}.pt", weights_only=True)
    pair = saved["w13"]
    gate, up = pair[..., 0::2], pair[..., 1::2]
    target = saved["activation"]
    ids = saved["router_ids"][: len(pair)]
    routes = saved["router_weights"][: len(pair)]
    expected = saved["moe"][: len(pair)]
    down = expert_weights(ckpt, f"layers.{VISITS[visit]}.mlp.experts.w2_weight", ids.unique().tolist())
    for approx in (stock, rational):
        # Hold sigmoid, W13 and selected route weights fixed to isolate the two tanh terms.
        y = 4 * approx(gate * 0.25) * torch.sigmoid(gate) * (25 * approx(up * 0.04))
        z = torch.zeros_like(expected)
        for expert, (inner, scale) in down.items():
            row, slot = torch.where(ids == expert)
            a = y[row, slot] * routes[row, slot, None] * scale
            z.index_add_(0, row, accumulate(a, inner.float(), True))
        activation_error = relative(y, target)
        output_error = relative(z, expected)
        print(f"{visit:02} {approx.__name__} activation {activation_error:.7g} output {output_error:.7g}", flush=True)
        if approx is rational:
            assert activation_error < 1e-6 and output_error < 2e-5


def main():
    torch.set_num_threads(4)
    small = torch.logspace(-20, -1, 8192)
    for x in (torch.cat((-small, torch.zeros(1), small)), torch.linspace(-40, 40, 524289)):
        ref = x.tanh()
        for approx in (stock, rational):
            diff = (approx(x) - ref).abs()
            error = float((diff / ref.abs().clamp_min(1e-30)).max())
            print(f"{approx.__name__} range ±{x.max():.1f} max abs {diff.max():.7g} max rel {error:.7g}")
            if approx is rational:
                assert error < 1e-6
    model = Path(__file__).resolve().parents[2]
    ckpt = Checkpoint(next((model.parents[3] / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    for visit in (0, 5, 18, 23, 47):
        sample(model, ckpt, visit)


if __name__ == "__main__":
    main()
