from models.demos.qwen38_flash_next.tt import model


def _model_class():
    return next(
        cls
        for cls in vars(model).values()
        if isinstance(cls, type) and "reset_slot_prefill_cache_stats" in cls.__dict__
    )


def _stats_model():
    cls = _model_class()
    instance = object.__new__(cls)
    instance.reset_slot_prefill_cache_stats()
    return instance


def test_counts_calls_and_requests():
    m = _stats_model()

    m._record_slot_prefill({0: [1]}, "hit")

    prompts = {i: [1] for i in range(32)}
    m._record_slot_prefill(prompts, "hit")
    m._record_slot_prefill(prompts, "hit")
    m._record_slot_prefill(prompts, "signature_miss")

    assert m.slot_prefill_cache_stats() == {
        "c1:hit": {"calls": 1, "requests": 1},
        "c32:hit": {"calls": 2, "requests": 64},
        "c32:signature_miss": {"calls": 1, "requests": 32},
    }


def test_excludes_startup_work():
    m = _stats_model()
    prompts = {i: [1] for i in range(32)}

    m._slot_prefill_warming = True
    m._record_slot_prefill(prompts, "warming")

    m._slot_prefill_warming = False
    m._slot_prefill_capture_allowed = True
    m._record_slot_prefill(prompts, "hit")

    assert m.slot_prefill_cache_stats() == {}

    m._slot_prefill_capture_allowed = False
    m._record_slot_prefill(prompts, "hit")

    assert m.slot_prefill_cache_stats()["c32:hit"]["requests"] == 32


def test_snapshot_and_reset():
    m = _stats_model()

    m._record_slot_prefill({0: [1]}, "hit")

    snapshot = m.slot_prefill_cache_stats()
    snapshot["c1:hit"]["calls"] = 999

    assert m.slot_prefill_cache_stats()["c1:hit"]["calls"] == 1

    m.reset_slot_prefill_cache_stats()

    assert m.slot_prefill_cache_stats() == {}


def test_successful_eager_call_is_counted_once():
    from unittest.mock import Mock

    m = _stats_model()
    m._prefill_slots_eager = Mock(return_value="logits")

    prompts = {0: [1], 1: [2]}

    result = m._prefill_slots_counted_eager(
        prompts,
        "signature_miss",
    )

    assert result == "logits"
    assert m.slot_prefill_cache_stats() == {
        "c2:signature_miss": {"calls": 1, "requests": 2},
    }

    m._prefill_slots_eager.assert_called_once_with(
        prompts,
        all_logits=False,
        start=0,
        save_at=None,
    )


def test_failed_eager_call_is_not_counted(expect_error):
    from unittest.mock import Mock

    m = _stats_model()
    m._prefill_slots_eager = Mock(side_effect=RuntimeError("prefill failed"))

    with expect_error(RuntimeError, "prefill failed"):
        m._prefill_slots_counted_eager(
            {0: [1]},
            "signature_miss",
        )

    assert m.slot_prefill_cache_stats() == {}
