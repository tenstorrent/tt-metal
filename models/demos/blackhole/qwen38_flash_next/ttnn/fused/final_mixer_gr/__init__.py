# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``final_mixer_gr``: the final mixer (RMS stats + gather + normalize, down 2560 -> 320, all_reduce, SiLU, up
320 -> 2560, sigmoid gate, branch sum: 22 programs) on the fused GR read (gr_recip_last's front + low_rank_gate: two
programs). The final mixer is the GR read without the injection columns: its weights take the GR layout with 64 zero
down columns and 64 zero up K rows (``final_mixer._gr_layout``); the zero columns' gate output is discarded. The model
side lives in ``ttnn/final_mixer.py`` (weights built and the call routed when this kernel is on)."""

from __future__ import annotations

from ..registry import COMPONENT, FusedKernel, register

NAME = "final_mixer_gr"


def _routed_by_final_mixer(*_args, **_kwargs):
    raise RuntimeError("final_mixer_gr runs through Qwen38TTNNFinalMixer (ttnn/final_mixer.py)")


register(
    FusedKernel(
        name=NAME,
        replaces="the final mixer's RMS norm, down projection, all_reduce, SiLU, up projection, gate and branch sum "
        "(22 programs) as the fused GR read's two programs with zero-padded injection columns; COMPONENT class",
        tolerance=COMPONENT,
        fused=_routed_by_final_mixer,
        composed=_routed_by_final_mixer,
        component_proof="tests/test_final_mixer_gr_device.py: the fused output against the chain on the same residual "
        "rows (PCC and max error), and the sampled-token parity of the end-to-end tier-2 gate",
    )
)
