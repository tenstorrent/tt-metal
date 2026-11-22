# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Persistent PLE inputs for slot prefill."""

import ttnn


class PersistentSlotPLEInputs:
    def __init__(self, embeddings, selectors):
        self.embeddings = embeddings
        self.selectors = selectors

    @staticmethod
    @staticmethod
    def _validate_collection(current, incoming):
        if set(current) != set(incoming):
            raise ValueError("TEN-64 PLE layer keys changed")
        for layer in current:
            dst_group, src_group = current[layer], incoming[layer]
            if set(dst_group) != set(src_group):
                raise ValueError(f"TEN-64 PLE tensor keys changed: {layer}")
            for name, dst in dst_group.items():
                src = src_group[name]
                if dst is None or src is None:
                    raise RuntimeError(f"TEN-64 missing PLE tensor: {layer}/{name}")
                if dst.shape != src.shape or dst.dtype != src.dtype or dst.layout != src.layout:
                    raise ValueError(f"TEN-64 incompatible PLE tensor: {layer}/{name}")

    @staticmethod
    def _copy_collection(current, incoming):
        for layer in current:
            for name, dst in current[layer].items():
                ttnn.copy(incoming[layer][name], dst)

    def update(self, embeddings, selectors):
        self._validate_collection(self.embeddings, embeddings)
        self._validate_collection(self.selectors, selectors)
        self._copy_collection(self.embeddings, embeddings)
        self._copy_collection(self.selectors, selectors)

    def free(self):
        for collection in (self.embeddings, self.selectors):
            for layer_inputs in collection.values():
                for tensor in layer_inputs.values():
                    ttnn.deallocate(tensor)
        self.embeddings = {}
        self.selectors = {}
