# SPDX-License-Identifier: Apache-2.0
"""Storage of projected GDP heads and three outstanding convolution rows."""

import os

import torch

INPUT_SHIFT = 6
TAP_SHIFT = 15


def wide_input(path):
    if path not in ("prompt", "decode"):
        raise ValueError("Unknown GDP path")
    mode = os.getenv("NEMO_GDP_INPUT", "off")
    if mode not in ("off", "prompt", "decode", "both"):
        raise ValueError("Unknown GDP input precision")
    return mode in (path, "both")


def flags():
    mode = os.getenv("NEMO_GDP_HISTORY", "off")
    if mode not in ("off", "native", "explicit", "nearest"):
        raise ValueError("Unknown GDP history storage")
    if mode == "off":
        return []
    return [("NEMO_GDP_HALF", {"native": "1", "explicit": "2", "nearest": "3"}[mode])]


def enabled():
    return bool(flags())


def storage(cb):
    if enabled():
        from ...encoding.descriptor import bridge

        (old,) = cb.format_descriptors
        f = bridge().raw16(old.buffer_index, old.page_size)
        if old.tile is not None:
            f.tile = old.tile
        cb.format_descriptors = [f]
    return cb


def encode(data, shift=INPUT_SHIFT):
    scaled = (data * (1 << shift)).to(torch.float16)
    if not torch.isfinite(scaled).all():
        raise ValueError("Nonfinite GDP storage")
    return scaled.contiguous().view(torch.bfloat16)


def unpack(data):
    if not enabled():
        return data
    return data.contiguous().view(torch.float16).float() * (2.0**-INPUT_SHIFT)


def tap_parameters(packed):
    if not enabled():
        return packed
    out = packed.to(torch.bfloat16, copy=True)
    out[:, :2816] = encode(packed[:, :2816], TAP_SHIFT)
    return out
