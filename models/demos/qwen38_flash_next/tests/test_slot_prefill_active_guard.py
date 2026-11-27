import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.prefix_cache import plan_resume

MODEL = Path("models/demos/qwen38_flash_next/tt/model.py")


def test_active_guard_precedes_slot_mutation():
    tree = ast.parse(MODEL.read_text())

    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(isinstance(child, ast.FunctionDef) and child.name == "_prefill_slots_cached" for child in node.body)
    )

    method = next(
        child for child in cls.body if isinstance(child, ast.FunctionDef) and child.name == "_prefill_slots_cached"
    )

    source = ast.get_source_segment(MODEL.read_text(), method)

    assert "other_live = table.live.clone()" in source
    assert "return self._prefill_slots_eager(" in source

    assert source.index("other_live = table.live.clone()") < (source.index("table.start(prompts)"))
    assert source.index("other_live = table.live.clone()") < (source.index("layer.restart_users(new)"))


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
    prompts = {0: object()}

    result = Qwen38FlashNextModel.prefill_slots(model, prompts, start=start, **kwargs)

    assert result == expected

    if expected == "cached":
        model._prefill_slots_cached.assert_called_once_with(prompts, all_logits=False, save_at=kwargs.get("save_at"))
        model._prefill_slots_eager.assert_not_called()
    else:
        model._prefill_slots_eager.assert_called_once_with(
            prompts,
            all_logits=False,
            start=start,
            save_at=kwargs.get("save_at"),
        )
        model._prefill_slots_cached.assert_not_called()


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
    assert Qwen38FlashNextModel.prefill_slots(model, {0: object()}) == "eager"
    model._prefill_slots_cached.assert_not_called()
