"""GDP mixer stage: decode kernel (decode.py, kernels/) and prefill (prefill.py). Interface: README.md."""
from .decode import GdpState, GdpWeights, projection_weight  # noqa: F401
from .prefill import GdpPrefillWeights, gdp_prefill, prepare_gdp_weights  # noqa: F401


def allocate_gdp_state(mesh, gdp_blocks, max_slots):
    """{block_idx: GdpState} for the given GDP blocks (Block objects or indices); max_slots sequences each."""
    out = {}
    for b in gdp_blocks:
        idx = b if isinstance(b, int) else b.idx
        out[idx] = GdpState(mesh, max_slots)
    return out
