# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN transformer: the MiniMax-H3 DiT with every block's attention swapped for `OpenVDNHybridAttention`, as the
model repo's `apply_hybrid_attention_transform` does (all 50 blocks; the two token-refiner blocks stay dense).

Reference: OpenVDN/vdn-minimax-h3 @e262cb57, `VDNMiniMaxH3Transformer3DModel` (`stage-*/diffusers/modeling_vdn_h3.py`):
same forward and outputs as the base class, plus the packed layout, which the caller sets with `set_layout` before
each request.
"""

from __future__ import annotations

from ..minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from .hybrid_attention_openvdn import HybridLayout, OpenVDNHybridAttention


class OpenVDNTransformer3DModel(MiniMaxH3Transformer3DModel):
    def __init__(
        self,
        *,
        radius: int = 1,
        chunk: int = 5,
        anchor_frames: str = "both",
        enable_text_state: bool = True,
        is_fsdp: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(is_fsdp=is_fsdp, **kwargs)
        self.layout: HybridLayout | None = None
        # The H3 block options its attention takes but does not keep as attributes.
        attention_kwargs = {k: kwargs[k] for k in ("dynamic_length", "norm_row_capacity", "agmm_mode") if k in kwargs}
        for block in self.transformer_blocks:
            dense = block.attn
            block.attn = OpenVDNHybridAttention(
                radius=radius,
                chunk=chunk,
                anchor_frames=anchor_frames,
                enable_text_state=enable_text_state,
                hidden_size=dense.hidden_size,
                num_heads=dense.num_heads,
                head_dim=dense.head_dim,
                rotary_dim=dense.rotary_dim,
                qk_norm_eps=dense.qk_norm_eps,
                mesh_device=dense.mesh_device,
                ccl_manager=dense.ccl_manager,
                parallel_config=dense.parallel_config,
                is_fsdp=is_fsdp,
                kv_gather_capacity=dense.kv_gather_capacity,
                use_persistent_ccl_buffers=dense.use_persistent_ccl_buffers,
                **attention_kwargs,
            )

    def set_layout(self, layout: HybridLayout | None) -> None:
        self.layout = layout
        for block in self.transformer_blocks:
            block.attn.layout = layout

    def run_blocks(self, *args, traced: bool = False, tracer_trace_key: tuple = (), **kwargs):
        """The base class's `run_blocks`, its trace also keyed by the layout: the hybrid layers' masks, prompt-row
        slices and kernel row offsets are the layout's, so two layouts of one padded length are different programs.
        Holds one trace per base key, as the base class does: capturing a new layout's releases the one before."""
        if traced:
            key = (*tracer_trace_key, self.layout)
            stale = [k for k, t in self._block_tracers().items() if k[:-1] == key[:-1] and k != key]
            for k in stale:
                self._block_tracers().pop(k).release_trace()
            tracer_trace_key = key
        return super().run_blocks(*args, traced=traced, tracer_trace_key=tracer_trace_key, **kwargs)

    def _block_tracers(self) -> dict:
        """This model's `run_blocks` tracers by trace key (the base class's traced-function store)."""
        return MiniMaxH3Transformer3DModel.run_blocks._tracers_keyed.setdefault(self, {})

    # `MiniMaxH3Pipeline._rung_captured` reads the traced-function store through the model's class.
    run_blocks._tracers_keyed = MiniMaxH3Transformer3DModel.run_blocks._tracers_keyed

    def release_layout_state(self, keep: HybridLayout) -> None:
        """Free every layer's per-layout device state unless it is `keep`'s (untraced runs only)."""
        for block in self.transformer_blocks:
            block.attn.release_layout_state(keep)
