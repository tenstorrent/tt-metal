# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Loads the golden data make_goldens.py wrote. Names and shapes: README.md.

  g = Golden("reason"); g.tokens; g.resid_in(5); g.resid_out(5); g.stage(1, "top_ids"); g.stage_names(1); g.logits()
"""
import os

import numpy as np
from safetensors import safe_open

ROOT = os.environ.get("HY_GOLDENS", "/home/ttuser/bringup-hy41-opus56/work/goldens")
TEXTS = ("reason", "code", "agentic", "mixed4k")
STAGE_LAYERS = (0, 1, 2, 5, 11)
LAYERS = 42


class Golden:
    def __init__(self, text, root=ROOT):
        self.text, self.dir = text, f"{root}/{text}"
        self.tokens = np.load(f"{self.dir}/tokens.npy")
        self.roles = np.load(f"{self.dir}/roles.npy")
        self.model_mask = np.load(f"{self.dir}/model_mask.npy")
        self.score_mask = np.load(f"{self.dir}/score_mask.npy")

    def _open(self, name):
        return safe_open(f"{self.dir}/{name}.safetensors", "pt")

    def resid_in(self, layer):
        """[T, 4, 3072] fp32, before the layer's engram addition."""
        return self._open(f"resid_{layer:02d}").get_tensor("resid")

    def resid_out(self, layer):
        return self.resid_in(layer + 1)  # resid_42 = the last layer's output

    def stage_names(self, layer):
        return sorted(self._open(f"stage_{layer:02d}").keys())

    def stage(self, layer, name):
        return self._open(f"stage_{layer:02d}").get_tensor(name)

    def final_hidden(self):
        """[T, 3072]: collapsed and normed, the input of lm_head."""
        return self._open("final").get_tensor("hidden")

    def logits(self):
        """float32 [N, 120832] memmap, row n at position logit_positions()[n]."""
        return np.load(f"{self.dir}/logits.npy", mmap_mode="r")

    def logit_positions(self):
        p = f"{self.dir}/logit_positions.npy"
        return np.load(p) if os.path.exists(p) else np.arange(len(self.tokens))

    def selected_groups(self, layer):
        """Long texts: [last n positions, 511] prior groups the DSA layer selected, -1 padded."""
        return self._open("selected").get_tensor(f"layer_{layer:02d}")
