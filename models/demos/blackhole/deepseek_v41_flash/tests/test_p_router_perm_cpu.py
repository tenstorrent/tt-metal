# pone share S3 (CPU): moe_place.p_router_perm - P's router-row order for rel7's resident experts. A permutation for
# every layer of the shipped samecol placement; the sequential placement gives P's own ExpertMapping order (chip (r, c)
# of the 4x8 mesh, row-major device r * 8 + c, slot le holds expert 48 c + 12 r + le); a samecol layer keeps every
# expert in its sequential mesh column.
import json
import os
from pathlib import Path

import pytest

from models.demos.blackhole.deepseek_v41_flash.tt import moe_place

SAMECOL = Path(__file__).resolve().parents[1] / "configs/moe_place_samecol.json"


def p_expert_mapping_order():
    return [48 * c + 12 * r + le for r in range(4) for c in range(8) for le in range(12)]


def test_sequential(monkeypatch):
    monkeypatch.delenv("DSV41_MOE_PLACE", raising=False)
    assert moe_place.p_router_perm(0) == p_expert_mapping_order()


@pytest.mark.skipif(not SAMECOL.exists(), reason="no samecol placement json")
def test_samecol(monkeypatch):
    monkeypatch.setenv("DSV41_MOE_PLACE", str(SAMECOL))
    moe_place._CACHE.clear()
    layers = sorted(int(k) for k in moe_place._load())
    moved = 0
    for layer in layers:
        perm = moe_place.p_router_perm(layer)
        assert sorted(perm) == list(range(384)), layer
        a = moe_place.assignment(layer) or moe_place.sequential()
        for b, e in enumerate(perm):
            assert a[e] == b // 12, (layer, b, e)  # (the expert sits on the device P sends block expert b to)
            assert e // 48 == (b // 12) % 8  # (samecol: the expert's sequential column)
        moved += sum(1 for b, e in enumerate(perm) if e != p_expert_mapping_order()[b])
    assert moved > 0
