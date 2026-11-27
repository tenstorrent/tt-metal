# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Persistent device inputs for one-user-per-chip prefill."""

import ttnn


def buffer_addresses(tensor):
    """Return physical addresses of all device shards."""
    return tuple(int(shard.buffer_address()) for shard in ttnn.get_device_tensors(tensor))


class PersistentSlotPrefillInputs:
    """Owns persistent token IDs and RoPE buffers for a fixed chunk shape.

    Device tensors must remain allocated while any trace references them.
    Updates must occur outside trace capture.
    """

    def __init__(self, ids_device, cos, sin):
        self.ids_device = ids_device
        self.cos = cos
        self.sin = sin
        self._addresses = {name: buffer_addresses(getattr(self, name)) for name in ("ids_device", "cos", "sin")}

    def update(self, ids_device, cos, sin):
        """Copy new values into existing device buffers."""
        incoming = {
            "ids_device": ids_device,
            "cos": cos,
            "sin": sin,
        }

        for name, source in incoming.items():
            target = getattr(self, name)

            if tuple(source.shape) != tuple(target.shape):
                raise ValueError(f"{name}: shape changed from " f"{tuple(target.shape)} to {tuple(source.shape)}")

            if source.dtype != target.dtype:
                raise ValueError(f"{name}: dtype changed from {target.dtype} " f"to {source.dtype}")

        for name, source in incoming.items():
            ttnn.copy(source, getattr(self, name))

        self.assert_stable()

    def assert_stable(self):
        for name, before in self._addresses.items():
            after = buffer_addresses(getattr(self, name))
            if after != before:
                raise RuntimeError(f"{name}: device-buffer addresses changed")

    def free(self):
        for name in ("ids_device", "cos", "sin"):
            tensor = getattr(self, name)
            if tensor is not None:
                ttnn.deallocate(tensor)
                setattr(self, name, None)
