"""Refinement 6c: bfloat8_b reshapes whose output face-rows gather pieces of several input face-rows.

Native serves them as typecast -> reshape -> fill pad -> typecast: every output face-row gets a new shared exponent and
re-rounded mantissas. gen_reshape re-quantizes in its tile mover (one program) and must match native bit for bit on the
decoded values (to_torch keeps the sign of a zero mantissa, so a stray -0 shows up), on random values whose face-rows
carry different shared exponents and on exponent-extreme values.
"""
import pytest
import torch
import ttnn

from ttnn.operations.gen_reshape import gen_reshape

# (input shape, output shape): W_in or W_out not a multiple of 16, and not a native view.
SHAPES = [
    ((1, 2, 24), (1, 1, 48)),
    ((1, 64, 24), (1, 32, 48)),
    ((1, 4, 100), (1, 1, 400)),
    ((1, 8, 30), (1, 2, 120)),
    ((1, 185), (1, 1, 185, 1)),
    ((2, 40, 20), (1, 80, 20)),
    ((3, 7, 40), (1, 21, 40)),
    ((1, 1, 48, 24), (1, 1, 24, 48)),
    ((1, 1, 100, 10), (1, 1, 10, 100)),
    ((1, 6, 7), (1, 42)),
    ((2, 3, 50), (1, 300)),
    ((1, 1, 1000), (1, 1, 40, 25)),
    ((1, 1, 64, 36), (1, 1, 36, 64)),
    ((1, 96, 20), (1, 1, 1920)),
    ((1, 1, 33, 17), (1, 1, 17, 33)),
    ((4, 5, 6), (1, 1, 120)),
    ((1, 1, 300), (1, 1, 10, 30)),
    ((1, 2, 8), (1, 16)),
    ((1, 3, 1000), (1, 1000, 3)),
    ((1, 128, 40), (1, 64, 80)),
    ((2, 1, 72), (1, 1, 144)),
    ((1, 256, 24), (1, 128, 48)),
    ((1, 1, 1024, 20), (1, 1, 640, 32)),
]

VALUES = ["mixed", "extreme", "sparse"]


def _values(shape, kind):
    g = torch.Generator().manual_seed(hash((shape, kind)) & 0xFFFF)
    t = torch.randn(shape, generator=g)
    if kind == "mixed":  # face-rows with different shared exponents, many values losing bits to a larger neighbour
        return t * torch.pow(2.0, torch.randint(-6, 7, shape, generator=g).float())
    if kind == "extreme":  # exponents near both ends of the range
        e = torch.randint(-110, 110, shape, generator=g).float()
        return t * torch.pow(2.0, e)
    # sparse: mostly zeros (rows whose nonzeros sit in one piece, all-zero rows)
    mask = torch.rand(shape, generator=g) < 0.15
    return t * mask * torch.pow(2.0, torch.randint(-10, 11, shape, generator=g).float())


def _bits(t):
    return ttnn.to_torch(t).float().contiguous().view(torch.int32)


@pytest.mark.parametrize("kind", VALUES)
@pytest.mark.parametrize("shapes", SHAPES, ids=[f"{a}->{b}".replace(" ", "") for a, b in SHAPES])
def test_bf8_partial_face_rows_match_native(device, shapes, kind):
    in_shape, out_shape = shapes
    x = ttnn.from_torch(_values(in_shape, kind), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    ref = ttnn.reshape(x, list(out_shape))
    got = gen_reshape(x, list(out_shape))
    assert got.buffer_address() != x.buffer_address()
    assert list(got.shape) == list(ref.shape) and list(got.padded_shape) == list(ref.padded_shape)
    assert got.dtype == ref.dtype and got.memory_config() == ref.memory_config()
    g, r = _bits(got), _bits(ref)
    bad = (g != r).sum().item()
    assert bad == 0, f"{bad} values differ from native"
