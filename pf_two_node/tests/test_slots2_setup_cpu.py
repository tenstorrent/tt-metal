"""CPU reproductions of every build-time failure of the two P slot classes on .45 (12-01 slots2 runs 1-4), against slots2_setup.py, with a fake runtime / engine
that enforce the same asserts as P's code (kv_contract max_seq % chunk, the compressor's slab rows == the state's max_seq rows, sparse_attention's whole-tile rows, DRAM)."""
import types

import pytest

from pf_two_node import slots2_setup as SS

CHUNK, M, STRIPE = 5120, 1044480, 160


def rows(max_seq, ratio):
    return (max_seq // CHUNK) * STRIPE // ratio


class FakeEngine:
    """build_kv: what adapter.allocate_kv_cache asserts (R1) and the slabs it hands out; the model's new_state: the compressor assert (R3) + sparse_attention's tiles (R2)"""

    def __init__(self):
        self.built = []

    def build_kv(self, mesh, nslot, max_seq, chunk):
        assert max_seq % chunk == 0, (max_seq, chunk)  # (run 1: kv_contract.py:127)
        self.built.append((nslot, max_seq))

        class Con:
            def slabs(self_, j):
                return {L: {"lat": types.SimpleNamespace(rows=rows(max_seq, r), max_seq=max_seq)} for L, r in ((2, 2), (20, 1))}

        return types.SimpleNamespace(contract=Con(), max_seq=max_seq)

    def new_state(self, max_seq, slabs, keep_history=False):
        for L, r in ((2, 2), (20, 1)):
            s = slabs[L]["lat"]
            assert s.rows == rows(max_seq, r), ("compressor slab rows", s.rows, rows(max_seq, r))  # (run 2: compressor.py:538)
            assert s.rows % 32 == 0, ("the slab's rows pack in whole tiles (P.77)", s.rows)  # (run 4: sparse_attention.py)
        return ("state", max_seq)


def runtime(eng):
    return types.SimpleNamespace(_states={}, model=types.SimpleNamespace(new_state=eng.new_state))


def test_R1_chunk_multiple():
    assert SS.check_rules(262144, CHUNK, M)[0].startswith("R1")
    eng = FakeEngine()
    with pytest.raises(AssertionError, match="R1"):
        SS.setup_small_slots(runtime(eng), eng.build_kv, None, 8, 262144, CHUNK, M)
    assert eng.built == []  # (fails before any allocation)
    with pytest.raises(AssertionError):  # (the control: the engine itself refuses it, as on .45 run 1)
        eng.build_kv(None, 8, 262144, CHUNK)


def test_R2_even_chunks_whole_tiles():
    assert SS.check_rules(261120, CHUNK, M)[0].startswith("R2")  # (51 chunks: 4080 rows)
    assert SS.check_rules(256000, CHUNK, M) == [] and SS.check_rules(266240, CHUNK, M) == []
    eng = FakeEngine()
    kv = eng.build_kv(None, 1, 261120, CHUNK)  # (the control: the state build fails on the tile rule, as on .45 run 4)
    with pytest.raises(AssertionError, match="whole tiles"):
        eng.new_state(261120, kv.contract.slabs(0))


def test_R3_small_states_built_with_small_seq():
    eng = FakeEngine()
    rt = runtime(eng)
    kv = SS.setup_small_slots(rt, eng.build_kv, None, 4, 256000, CHUNK, M, nbig=24)
    assert eng.built == [(4, 256000)] and set(rt._states) == {(id(kv), j) for j in range(4)} and all(v == ("state", 256000) for v in rt._states.values())
    with pytest.raises(AssertionError, match="compressor slab rows"):  # (the control: the runtime's own state() = the 1M max_seq on a small slab, as on .45 run 2)
        eng.new_state(M, kv.contract.slabs(0))


def test_R4_dram_estimate_matches_measurements_and_refuses_208():
    a4, _, _ = SS.dram_estimate(24, 128, 261120)
    assert abs(a4 - 3812) < 25, a4  # (.45 run 4 measured 3812 MiB/bank after the small KV + states)
    assert not SS.fits_dram(24, 208, 261120)  # (.45 run 3: OOM)
    assert SS.fits_dram(24, 128, 256000)
    eng = FakeEngine()
    with pytest.raises(AssertionError, match="R4"):
        SS.setup_small_slots(runtime(eng), eng.build_kv, None, 208, 256000, CHUNK, M, nbig=24)
    assert eng.built == []
