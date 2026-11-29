import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.prefix_cache import plan_resume

MODEL = Path("models/demos/qwen38_flash_next/tt/model.py")


def _bind_prefill_stats(model):
    """Bind the real statistics helpers to the lightweight dispatch mock."""
    for name in (
        "reset_slot_prefill_cache_stats",
        "slot_prefill_cache_stats",
        "_record_slot_prefill",
        "_prefill_slots_counted_eager",
    ):
        method = getattr(Qwen38FlashNextModel, name)
        setattr(model, name, method.__get__(model, type(model)))

    model.reset_slot_prefill_cache_stats()
    return model


def test_active_guard_precedes_slot_mutation():
    model_source = MODEL.read_text()
    tree = ast.parse(model_source)

    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(isinstance(child, ast.FunctionDef) and child.name == "_prefill_slots_cached" for child in node.body)
    )

    methods = {child.name: child for child in cls.body if isinstance(child, ast.FunctionDef)}

    source = ast.get_source_segment(model_source, methods["_prefill_slots_cached"])
    helper = ast.get_source_segment(model_source, methods["_prefill_other_live_users"])

    assert "other_live = table.live.clone()" in helper
    assert "for slot in prompts:" in helper
    assert "other_live[table.chip(slot)] = False" in helper
    assert "return other_live" in helper

    guard = "other_live = self._prefill_other_live_users(prompts)"
    assert source.count(guard) == 2

    serving_guard = source.index(guard)
    condition = source.index("if bool(other_live.any()):", serving_guard)
    fallback = source.index("return self._prefill_slots_counted_eager(", condition)
    assert '"other_live_users"' in source[fallback : source.index("table.start(prompts)")]

    assert serving_guard < condition < fallback
    assert fallback < source.index("table.start(prompts)")
    assert fallback < source.index("layer.restart_users(new)")

    capture_guard = source.rindex(guard)
    assert capture_guard < source.index("entry.controller.capture(")
    assert "Cached prefill trace capture requires isolated slots" in source


@pytest.mark.parametrize(
    "enabled,start,kwargs,expected",
    [
        (True, 0, {}, "cached"),
        (True, 0, {"save_at": None}, "cached"),
        (True, 0, {"save_at": {}}, "cached"),
        (True, 0, {"save_at": {0: {}}}, "cached"),
        (True, 0, {"save_at": {0: {}, 1: {}}}, "cached"),
        (True, 0, {"save_at": {0: {2048: {"end"}}}}, "eager"),
        (
            True,
            0,
            {"save_at": {0: {}, 1: {2048: {"stride"}}}},
            "eager",
        ),
        (True, 2048, {"save_at": {}}, "eager"),
        (False, 0, {"save_at": {}}, "eager"),
    ],
)
def test_snapshot_plan_prefill_dispatch(enabled, start, kwargs, expected):
    model = SimpleNamespace(
        slot_prefill_cache_enabled=enabled,
        mtp=None,
        _prefill_slots_cached=Mock(return_value="cached"),
        _prefill_slots_eager=Mock(return_value="eager"),
    )
    _bind_prefill_stats(model)
    prompts = {0: object()}

    result = Qwen38FlashNextModel.prefill_slots(model, prompts, start=start, **kwargs)

    assert result == expected

    if expected == "cached":
        model._prefill_slots_cached.assert_called_once_with(prompts, all_logits=False, save_at=kwargs.get("save_at"))
        model._prefill_slots_eager.assert_not_called()
        assert model.slot_prefill_cache_stats() == {}
    else:
        model._prefill_slots_eager.assert_called_once_with(
            prompts,
            all_logits=False,
            start=start,
            save_at=kwargs.get("save_at"),
        )
        model._prefill_slots_cached.assert_not_called()

        if not enabled:
            reason = "disabled"
        elif start:
            reason = "prefix_resume"
        else:
            reason = "snapshot_write"

        assert model.slot_prefill_cache_stats() == {
            f"c1:{reason}": {"calls": 1, "requests": 1},
        }


def test_cached_prefill_rejects_snapshot_writes(expect_error):
    model = SimpleNamespace(slot_prefill_cache_enabled=True)

    with expect_error(
        AssertionError,
        "snapshot-writing prefills must not reach the cache path",
    ):
        Qwen38FlashNextModel._prefill_slots_cached(
            model,
            {0: object()},
            save_at={0: {2048: {"end"}}},
        )


def test_snapshot_free_resume_plan_uses_prefill_cache():
    model = SimpleNamespace(
        slot_prefill_cache_enabled=True,
        _prefill_slots_cached=Mock(return_value="cached"),
        _prefill_slots_eager=Mock(),
    )

    prompts = {0: object()}
    plan = plan_resume(None, (0, 0), prompts[0], 0)

    assert plan.resume == 0
    assert plan.saves == {}

    # Same snapshot-plan representation as the vLLM wrapper.
    group = {0: plan.saves}

    result = Qwen38FlashNextModel.prefill_slots(model, prompts, start=plan.resume, save_at=group)

    assert result == "cached"
    model._prefill_slots_cached.assert_called_once_with(prompts, all_logits=False, save_at=group)
    model._prefill_slots_eager.assert_not_called()


def test_prefill_with_the_mtp_head_stays_eager():
    """The cached (traced) prefill has no MTP prompt pass and keeps no last prompt residuals: with the head loaded,
    the eager prefill runs, so the first draft never reads stale or missing prompt state."""
    model = SimpleNamespace(
        slot_prefill_cache_enabled=True,
        mtp=object(),
        _prefill_slots_cached=Mock(return_value="cached"),
        _prefill_slots_eager=Mock(return_value="eager"),
    )
    _bind_prefill_stats(model)

    assert Qwen38FlashNextModel.prefill_slots(model, {0: object()}) == "eager"
    model._prefill_slots_cached.assert_not_called()
    assert model.slot_prefill_cache_stats() == {
        "c1:mtp": {"calls": 1, "requests": 1},
    }
