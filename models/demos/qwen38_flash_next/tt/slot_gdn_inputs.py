# SPDX-License-Identifier: Apache-2.0
"""Persistent device inputs for GDN slot prefill."""

import ttnn


class PersistentSlotGDNInputs:
    def __init__(self, inputs):
        self.inputs = inputs

    def update(self, incoming):
        if self.inputs.keys() != incoming.keys():
            raise ValueError("GDN layer structure changed")
        for layer_idx, users in self.inputs.items():
            if users.keys() != incoming[layer_idx].keys():
                raise ValueError("GDN active users changed")
            for user, tensors in users.items():
                sources = incoming[layer_idx][user]
                if tensors.keys() != sources.keys():
                    raise ValueError("GDN input structure changed")
                for name, dst in tensors.items():
                    src = sources[name]
                    if tuple(dst.shape) != tuple(src.shape) or dst.dtype != src.dtype or dst.layout != src.layout:
                        raise ValueError(f"Incompatible GDN input {layer_idx}/{user}/{name}")
        for layer_idx, users in self.inputs.items():
            for user, tensors in users.items():
                for name, dst in tensors.items():
                    ttnn.copy(incoming[layer_idx][user][name], dst)

    def free(self):
        for users in self.inputs.values():
            for tensors in users.values():
                for tensor in tensors.values():
                    ttnn.deallocate(tensor)
        self.inputs = {}
