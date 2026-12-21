# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Bind a late local attention window on a packed full-grid H3 stage."""

import ttnn

from ...utils.tensor import from_torch
from ...utils.tracing import StateTensor
from .c2s_minimax_h3 import local_block_mask, local_device_tensors, local_mask_key, local_mask_stats, local_radius


class C2STiles:
    """Per-pipeline routing. Geometry-free stages must also unbind any prior request's mask."""

    _c2s_host = None
    _c2s_held = None
    _c2s_bound = False
    _c2s_late = False
    _c2s_warm: frozenset[int] = frozenset()

    def _tile_layout(self) -> bool:
        return self._c2s_late

    def _tile_warm(self, geometry) -> bool:
        """Mode `full`: the local attention's programs are not the dense ones, and its routing is a trace key of its
        own. The first full-grid stage at a rung compiles them untraced, as a cold rung does, before `block_stack`
        captures that key."""
        return not self._c2s_late or geometry is None or geometry.padded_len in self._c2s_warm

    def _tile_stage(self, transformer, geometry, traced: bool) -> None:
        """Mode `full`: bind the late local attention's block mask for a full-grid stage, unbind it for any other.

        The mask depends only on the geometry, so the host form of the latest geometry is kept. It is written to the
        device again at every stage, into the one buffer pair of its rung: a buffer written once could have been
        overwritten by a trace replay (see `StateTensor`), and a pair or a trace per prompt length would never be
        freed.
        """
        if not self._c2s_late or geometry is None:
            if self._c2s_bound:  # a coarse stage, or a request with the mode off after one with it on
                transformer.set_local_routing(None)
                self._c2s_bound = False
            return
        radius = local_radius(geometry.video_grid)
        key = local_mask_key(geometry, radius)
        if self._c2s_host is None or self._c2s_host[0] != key:
            mask = local_block_mask(geometry, radius)
            heads = self.transformer_config["num_attention_heads"] // self.tp_factor
            self._c2s_host = (key, *local_device_tensors(mask, geometry.valid_counts, self.sp_factor, heads))
            stats = local_mask_stats(geometry, mask)
            self._log(f"C2S local window: tile radius {radius} (rows, columns) in every frame: {stats}")
        _key, mask, counts = self._c2s_host
        shapes = (tuple(mask.shape), tuple(counts.shape))  # set by the rung alone, so it is the trace key too
        if self._c2s_held is None:
            self._c2s_held = {}
        mask_state, counts_state = self._c2s_held.setdefault(shapes, (StateTensor(), StateTensor()))
        for state, host, axes in ((mask_state, mask, [self.sp_axis, None, None, None]), (counts_state, counts, None)):
            on_device = from_torch(
                host, device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=axes
            )
            state.update(on_device, traced=traced)
        transformer.set_local_routing({"block_mask": mask_state.value, "block_counts": counts_state.value}, shapes)
        self._c2s_bound = True
        self._c2s_warm |= {geometry.padded_len}
        self._log(
            f"C2S full-grid stage at rung {geometry.padded_len}: local attention bound ({'traced' if traced else 'untraced'})"
        )
