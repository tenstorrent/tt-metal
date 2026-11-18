import torch
import torch.nn.functional as F

from models.tt_dit.utils.tensor import prepare_for_fused_swiglu


def test_fused_routed_swiglu_reference():
    torch.manual_seed(90)

    hidden = 64
    inter = 640
    epd = 16
    width = epd * inter
    m = 8

    x = torch.randn(m, hidden)
    gate = torch.randn(hidden, width)
    up = torch.randn(hidden, width)

    reference = F.silu(x @ gate) * (x @ up)

    packed = prepare_for_fused_swiglu(
        torch.cat([gate, up], dim=-1),
        ndev=1,
        gate_is_first=True,
    )

    # Reconstruct the logical gate/up matrices from tile pairs.
    tiles = packed.reshape(hidden, width // 32, 2, 32)

    recovered_gate = tiles[:, :, 0, :].reshape(hidden, width)
    recovered_up = tiles[:, :, 1, :].reshape(hidden, width)

    actual = F.silu(x @ recovered_gate) * (x @ recovered_up)

    torch.testing.assert_close(actual, reference)
