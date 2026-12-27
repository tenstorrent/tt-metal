# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Split a dense [rank,K,N] checkpoint matrix into two lossless BF16 planes."""

import os

import torch


def clipped_planes():
    """Clip only BF16 paired prompt layers. Original decode weights stay intact."""
    value = os.getenv("CASCADE_PLANE_CLIP", "1")
    if value not in {"0", "1"}:
        raise ValueError("CASCADE_PLANE_CLIP must be 0 or 1")
    return value == "1"


def decode_pairs(index, *, folded=False):
    """Select the resident paired dense matrices, independent of batch composition."""
    if index is None:
        return False, False

    def selected(ids):
        return index in {int(i) for i in ids.split(",") if i}

    return not folded and selected(os.getenv("CASCADE_DECODE_UP", "2,4")), selected(
        os.getenv("CASCADE_DECODE_DOWN", "0,2,4,5,12,19,26,33,42")
    )


def page_layers(layers, selection):
    """Choose the projection terms shared by solo and packed single pages."""
    if selection == "all":
        return layers
    ids = {int(i) for i in selection.split(",") if i}
    optional = {"prompt_up", "prompt_down", "prompt_expert"}
    available = {i for i, layer in enumerate(layers) if optional.intersection(layer)}
    if ids - available:
        raise ValueError(f"Undeclared packed weights at layers {sorted(ids - available)}")
    return [
        layer if i in ids or i not in available else {k: v for k, v in layer.items() if k not in optional}
        for i, layer in enumerate(layers)
    ]


def planes(weight):
    ranks, k, n = weight.shape
    assert ranks == 4 and k in (1024, 2688) and n % 32 == 0 and weight.dtype == torch.bfloat16
    # Shared exponent along K. The rounded grid aligns all leading
    # significands for each eight-way product group. Keep the signed
    # remainder exactly. Each core loads pairs of consecutive K tiles.
    w = weight.float().reshape(ranks, k // 32, 4, 8, n)
    scale = torch.exp2(torch.frexp(w.abs().amax(dim=3, keepdim=True))[1].float() - 5)
    coeff = (w / scale).round()
    if clipped_planes():
        # Four high fraction bits on the weights and six on the input
        # fill the ten aligned product bits. Rounding up across a
        # power of two would raise the shared alignment exponent.
        coeff.clamp_(-31, 31)
    upper = coeff * scale
    pair = torch.stack((upper, w - upper), dim=2).bfloat16()
    assert torch.equal(pair.float().sum(dim=2), w)
    return pair.reshape(ranks, 2 * k, n)


def clipped_experts():
    value = os.getenv("CASCADE_CLIP_EXPERT", "1")
    if value not in {"0", "1"}:
        raise ValueError("CASCADE_CLIP_EXPERT must be 0 or 1")
    return value == "1"


def expert_pair(state, *, compact=False, down=False, clip=False):
    """Return a pair of K-major expert matrices in TP order, including the shared tail."""
    kind = "down" if down else "up"
    dims = (480, 2688) if down else (2688, 480)
    result = torch.zeros((2, 4, 130, *dims), dtype=torch.bfloat16)
    shared = state[f"shared_experts.{kind}_proj.weight"].chunk(2, dim=int(down))
    for i in range(130):
        weight = state[f"experts.{i}.{kind}_proj.weight"] if i < 128 else shared[i - 128]
        assert weight.dtype == torch.bfloat16
        if down:
            assert weight.shape == (2688, 1856)
            x = weight.T.float().reshape(4, 464, 2688).transpose(1, 2).reshape(4, 2688, 58, 8)
        else:
            assert weight.shape == (1856, 2688)
            x = weight.float().view(4, 464, 336, 8)
        scale = torch.exp2(torch.frexp(x.abs().amax(-1, keepdim=True))[1].float() - (6 if compact else 5))
        coeff = (x / scale).round()
        if clip:
            # Keep each high product on the K8 grid shared by the FPU.
            bound = 63 if compact else 31
            coeff.clamp_(-bound, bound)
        high = coeff * scale
        if compact:
            # The exponent shared during BFP8_B conversion runs across
            # N, orthogonal to the K8 grid. Form the residual from the
            # value that will actually unpack on the device.
            groups = high.reshape(4, x.size(1) // 16, 16, x.size(2), 8)
            quantum = torch.exp2(torch.frexp(groups.abs().amax(2, keepdim=True))[1].float() - 7)
            high = ((groups / quantum).round().clamp(-127, 127) * quantum).view_as(x)
        pair = torch.stack((high, x - high)).bfloat16()
        assert torch.equal(pair.float().sum(0), x)
        result[:, :, i, : x.size(2) * 8, : x.size(1)].copy_(pair.flatten(-2).transpose(-1, -2))
    return result.unbind(0)
