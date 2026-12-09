"""spec_check equivalence: the same sequence of warm hits under every way a test changes the registry
(in place, item assignment, module rebinding, taggers, exclusions, axis deletion) and under spec
changes, run once with HEAD's gen_move.py and once with the candidate; every outcome (success: output
spec + plan; failure: exception type + message) must be identical.
Run: scripts/run_safe_pytest.sh tests/ttnn/unit_tests/operations/gen_move/perf_experiments/spec_check/test_equiv.py"""
import os
import sys

import torch
import ttnn

sys.path.insert(0, os.path.dirname(__file__))
import cand  # noqa: E402
from eval.golden_tests.gen_move import helpers as H  # noqa: E402

BF8, BF16, TILE, RM = ttnn.bfloat8_b, ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def _scenarios(G, device):
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    log = []

    def call(tag, hole="none", dtype=BF8, mc=None):
        x, keep = H.build_setup(hole, tin, device, dtype=dtype, layout=TILE)
        try:
            out = G.gen_move(x) if mc is None else G.gen_move(x, memory_config=mc)
            plan = G.last_plan()
            log.append(
                (
                    tag,
                    "ok",
                    (
                        tuple(out.shape),
                        tuple(out.padded_shape),
                        out.dtype,
                        out.layout,
                        str(out.tile),
                        str(out.memory_config()),
                    ),
                    plan["plan"],
                    plan.get("kind"),
                    plan.get("d"),
                )
            )
            ttnn.synchronize_device(device)
            ttnn.deallocate(out)
        except Exception as err:  # noqa: BLE001
            log.append((tag, type(err).__name__, str(err), x.is_allocated()))
            if x.is_allocated():
                ttnn.deallocate(x)
        for k in keep:
            ttnn.deallocate(k)

    S = G.SUPPORTED
    call("warm")
    call("hit")
    call("hit_prog", hole="above_half")
    call("hit_prog2", hole="above_half")
    # 1. in place
    S["dtype"].remove(BF8)
    call("inplace_remove")
    call("inplace_remove_again")
    S["dtype"][:0] = [BF8]
    call("slice_restore")
    call("slice_restore_hit")
    # 2. item assignment of a plain list, then that plain list mutated in place
    orig = S["dtype"]
    plain = [d for d in orig if d != BF8]
    S["dtype"] = plain
    call("item_plain")
    plain.insert(0, BF8)
    call("plain_append")
    call("plain_append_hit")
    plain.remove(BF8)
    call("plain_remove")
    S["dtype"] = orig
    call("item_restore")
    call("item_restore_hit")
    # 3. module rebinding (monkeypatch.setattr)
    origS = G.SUPPORTED
    setattr(G, "SUPPORTED", {"dtype": [BF16], "layout": [TILE, RM]})
    call("rebind_narrow")
    G.SUPPORTED["dtype"].insert(0, BF8)
    call("rebind_plain_inplace")
    call("rebind_plain_inplace_hit")
    G.SUPPORTED["dtype"].remove(BF8)
    call("rebind_plain_inplace_remove")
    setattr(G, "SUPPORTED", origS)
    call("rebind_restore")
    call("rebind_restore_hit")
    S = G.SUPPORTED
    # 4. exclusions
    G.EXCLUSIONS.append({"dtype": BF8})
    call("excl_append")
    G.EXCLUSIONS.pop()
    call("excl_pop")
    origX = G.EXCLUSIONS
    setattr(G, "EXCLUSIONS", [{"layout": TILE}])
    call("excl_rebind")
    setattr(G, "EXCLUSIONS", origX)
    call("excl_restore")
    # 5. taggers (+ a SUPPORTED axis for the tag)
    G.INPUT_TAGGERS["foo"] = lambda shapes, axes: "y"
    call("tagger_add")
    call("tagger_add_hit")
    S["foo"] = ["z"]
    call("tagger_axis_refuses")
    S["foo"].append("y")  # a plain list inside the watched dict
    call("tagger_axis_ok")
    S["foo"].remove("y")
    call("tagger_axis_plain_remove")
    del S["foo"]
    del G.INPUT_TAGGERS["foo"]
    call("tagger_removed")
    call("tagger_removed_hit")
    # 6. axis deletion (HEAD's hit re-check indexes SUPPORTED["layout"])
    lay = S.pop("layout")
    call("axis_deleted")  # the one known divergence: HEAD's warm hit KeyErrors, the candidate's miss validates
    call("axis_deleted_hit")
    S["layout"] = lay
    call("axis_restored")
    # 7. spec changes (dtype, memory config argument) -> misses, then back
    call("bf16", dtype=BF16)
    call("bf16_hit", dtype=BF16)
    call("bf8_back")
    call("bf8_l1_interleaved_arg", mc=ttnn.L1_MEMORY_CONFIG)
    call("bf8_back2")
    call("bf8_back2_prog", hole="above_half")
    return log


def test_equiv(device):
    torch.manual_seed(0)
    try:
        logs = {}
        for which in ("head", "cand"):
            G = cand.install(which)
            torch.manual_seed(0)
            logs[which] = _scenarios(G, device)
        for a, b in zip(logs["head"], logs["cand"]):
            print("EQUIV", "SAME" if a == b else "DIFF", a if a == b else (a, b))
        diffs = [a[0] for a, b in zip(logs["head"], logs["cand"]) if a != b]
        assert len(logs["head"]) == len(logs["cand"]) and diffs == ["axis_deleted"], diffs
        # the scenarios exercise both refusals and the fast path
        kinds = {r[1] for r in logs["cand"]}
        assert "ok" in kinds and len(kinds) > 1, kinds
    finally:
        cand.install("head")
