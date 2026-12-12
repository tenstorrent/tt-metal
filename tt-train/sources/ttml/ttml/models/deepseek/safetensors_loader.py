# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace I/O for DeepSeek: not available yet.

The ttml DeepSeek has no table to HuggingFace's DeepSeek-V3 tensors (MLA's low-rank projections, the routed and shared
experts), so it can neither load nor export one. These stubs fail explicitly and point callers to what to use instead:
``ttml.distributed_checkpointing`` saves and resumes a DeepSeek run on any mesh.
"""

from __future__ import annotations

_NO_HF = (
    "DeepSeek has no HuggingFace {what} in tt-train yet; save and resume runs with "
    "ttml.distributed_checkpointing (dcp.save / dcp.load) instead"
)


# TODO(mmilosevicTT): implement DeepSeek-V3 hf_layout mapping (MLA low-rank projections, routed/shared experts)
# so DeepSeek supports load_from_safetensors and ttml.export.export_hf / export_hf_from_checkpoint.


def hf_layout(config, parameter_names=None):
    """Not available: raises ``NotImplementedError``."""
    raise NotImplementedError(_NO_HF.format(what="layout"))


def load_from_safetensors(model, safetensors_path, config=None):
    """Not available: raises ``NotImplementedError``."""
    raise NotImplementedError(_NO_HF.format(what="loader"))
