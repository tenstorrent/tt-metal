import pytest
import torch
import torch.nn.functional as F

from models.demos.qwen38_flash_next.tt.moe import _use_fused_routed_swiglu
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu


@pytest.mark.parametrize(
    "m,expected",
    [
        (8, False),
        (128, False),
        (255, False),
        (256, True),
        (512, True),
        (1024, True),
    ],
)
def test_fused_routed_swiglu_threshold(m, expected):
    assert _use_fused_routed_swiglu(True, m, 256) == expected
    assert not _use_fused_routed_swiglu(False, m, 256)


def test_fused_routed_swiglu_weight_layout_and_reference():
    torch.manual_seed(90)

    hidden = 64
    inter = 640
    epd = 16
    width = inter * epd
    m = 8

    x = torch.randn(m, hidden)
    gate = torch.randn(hidden, width)
    up = torch.randn(hidden, width)

    reference = F.silu(x @ gate) * (x @ up)

    combined = torch.cat([gate, up], dim=-1)

    packed = prepare_for_fused_swiglu(
        combined,
        ndev=1,
        gate_is_first=True,
    )

    tiles = packed.reshape(hidden, width // 32, 2, 32)

    recovered_gate = tiles[:, :, 0, :].reshape(hidden, width)
    recovered_up = tiles[:, :, 1, :].reshape(hidden, width)

    assert torch.equal(recovered_gate, gate)
    assert torch.equal(recovered_up, up)

    actual = F.silu(x @ recovered_gate) * (x @ recovered_up)

    torch.testing.assert_close(actual, reference)
