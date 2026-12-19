# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from models.experimental.alpamayo2_edge.common.config import VisionConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import Precision
from models.experimental.alpamayo2_edge.tt.vision.encoder_layer import TtVisionEncoderLayer


class TtVisionEncoder(LightweightModule):
    """``config.layers`` encoder layers."""

    def __init__(self, device, config: VisionConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        self.layers = [
            TtVisionEncoderLayer(device, config, precision, state_dict, f"{prefix}layers.{i}.")
            for i in range(config.layers)
        ]

    def forward(self, x, layout):
        """``x`` is the residual stream, block-sharded; so is the output. Consumes ``x``."""
        for layer in self.layers:
            x = layer(x, layout)
        return x
