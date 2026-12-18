"""Latent shortcut MoE (ARCH.md §5): decode stage kernels (kernels/*_stage.hpp) and the prefill stage.

Prefill API (DESIGN.md "Shared helpers and the prefill stage API"):
    w = prepare_moe_weights(mesh, block)
    z = moe_prefill(w, g, u)   # g = normed FFN read, u = normed block-start shortcut, replicated bf16 [1,1,T,3072]
                               # -> per-chip partial [1,1,T,3072] bf16 (routed + shared), before the final all-reduce
"""


def prepare_moe_weights(mesh, block, **kw):
    from .prefill import prepare_moe_weights as f

    return f(mesh, block, **kw)


def moe_prefill(w, g, u, **kw):
    from .prefill import moe_prefill as f

    return f(w, g, u, **kw)


__all__ = ["prepare_moe_weights", "moe_prefill"]
