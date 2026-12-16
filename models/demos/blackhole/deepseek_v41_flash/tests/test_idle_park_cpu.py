"""CPU tests of DSV41_IDLE_POS_NEG=1 (pone audit-base E2 fix): rows NOT in a spec verify call that belong to a prompt in progress run the block at their parked
position (``end``), not at position 0, so the verify writes never land on that user's already-prefilled positions. Live rows and the plain decode step are unchanged.
    PYTHONPATH=<tree> pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_idle_park_cpu.py"""
import ast
import pathlib

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as G
from models.demos.blackhole.deepseek_v41_flash.tt import vllm_state as VS


def test_register_mm_decorates_the_model_class_only():
    # regression of 95194e57da9: the new helpers sat between `@_register_mm` and the class, so the decorator wrapped
    # _idle_park_on and DeepseekV41ForCausalLM lost its vLLM multimodal processor registration (any flags).
    # Source check: runs without vLLM.
    tree = ast.parse(pathlib.Path(G.__file__).read_text())
    decorated = [
        n.name
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        and any(isinstance(d, ast.Name) and d.id == "_register_mm" for d in n.decorator_list)
    ]
    assert decorated == ["DeepseekV41ForCausalLM"]


def test_model_class_keeps_its_processor_factory():
    # with vLLM importable, MULTIMODAL_REGISTRY.register_processor sets model_cls._processor_factory
    # (vllm/multimodal/registry.py, wrapper of register_processor)
    pytest.importorskip("vllm.multimodal")
    assert "_processor_factory" in G.DeepseekV41ForCausalLM.__dict__
    assert "_processor_factory" not in G._idle_park_on.__dict__


def test_flag_default_off_and_live_switch(monkeypatch):
    monkeypatch.delenv("DSV41_IDLE_POS_NEG", raising=False)
    assert G._idle_park_on() is False
    monkeypatch.setenv("DSV41_IDLE_POS_NEG", "1")
    assert G._idle_park_on() is True  # (read per call: no import-time latch)


def test_idle_inprog_rows_are_parked_live_rows_untouched():
    base = torch.zeros(8, dtype=torch.long)
    base[2], base[5] = 1234, 99  # live rows of this verify (positions set by the caller)
    parked = {1: 7680, 2: 512, 6: 1024}  # user 2 is in progress AND live (its final piece just ended): stays live
    out = G.park_idle_rows(base, live_rows=[2, 5], parked=parked)
    assert base.tolist() == [0, 7680, 1234, 0, 0, 99, 1024, 0]
    assert sorted(out) == [(1, 1, 7680), (6, 6, 1024)]


def test_idle_rows_without_a_prompt_in_progress_keep_position_zero():
    base = torch.zeros(4, dtype=torch.long)
    assert G.park_idle_rows(base, live_rows=[0], parked={}) == []
    assert base.tolist() == [0, 0, 0, 0]


def test_bucket_runner_row_mapping():
    # a bucket runner holds only some users: row_of maps physical user -> runner row; users outside the runner are not computed at all (skipped)
    base = torch.zeros(4, dtype=torch.long)
    out = G.park_idle_rows(base, live_rows=[0], parked={5: 2048, 9: 4096, 3: 640}, row_of={5: 2, 3: 0})
    assert base.tolist() == [0, 0, 2048, 0]  # user 3 maps to the live row 0: untouched; user 9 not in the runner
    assert out == [(5, 2, 2048)]


def test_plain_decode_inputs_unchanged():
    # build_decode_inputs is not touched by the fix: parked users at their end, unused slots at position 0, live rows as given
    class Slots:
        n_logical = 4

        def physical(self, i):
            return i

    tok_b, pos_b, rows = VS.build_decode_inputs(
        4, Slots(), torch.tensor([[11], [12], [0], [0]]), torch.tensor([100, 200, -1, -1]), parked={2: 7680}
    )
    assert tok_b.tolist() == [11, 12, 0, 0]
    assert pos_b.tolist() == [100, 200, 7680, 0]
    assert rows == [(0, 0, 100), (1, 1, 200)]


def test_prebind_park_parks_prebound_users_at_their_bound_position(monkeypatch):
    """DSV41_ADMIT_PREBIND_PARK: a pone pre-bound user that is not live in a verify call runs at its bound position (where its first
    P chunk starts) instead of base 0; users bound and already chunking (no longer pre-bound) and live rows are untouched
    """
    monkeypatch.delenv("DSV41_ADMIT_PREBIND_PARK", raising=False)
    assert G._prebind_park_on() is False
    monkeypatch.setenv("DSV41_ADMIT_PREBIND_PARK", "1")
    assert G._prebind_park_on() is True

    class PP:
        _prebound = {3: "R", 5: "S", 6: "T"}
        pos = {3: 4608, 5: 8192}  # (6: its life went: position None)

        def position(self, u):
            return self.pos.get(u)

    assert G.prebound_parked(PP()) == {3: 4608, 5: 8192}
    assert G.prebound_parked(None) == {}
    base = torch.zeros(8, dtype=torch.long)
    base[5] = 9000  # (user 5 is live in this call)
    parked = {**{1: 7680}, **G.prebound_parked(PP())}
    out = G.park_idle_rows(base, live_rows=[5], parked=parked)
    assert base.tolist() == [0, 7680, 0, 4608, 0, 9000, 0, 0]
    assert sorted(out) == [(1, 1, 7680), (3, 3, 4608)]
