from types import SimpleNamespace

from models.demos.qwen38_flash_next.tt.qwen38_vllm import Qwen38FlashNextForCausalLM


def _wrapper():
    wrapper = object.__new__(Qwen38FlashNextForCausalLM)
    wrapper.model = SimpleNamespace(
        slot_prefill_cache_stats=lambda: {
            "c1:hit": {"calls": 2, "requests": 2},
            "c32:hit": {"calls": 1, "requests": 32},
            "c1:prefix_resume": {"calls": 1, "requests": 1},
        }
    )
    return wrapper


def test_model_hit_requests():
    wrapper = _wrapper()
    assert wrapper._prefill_trace_hit_requests() == 34


def test_serving_request_accounting():
    wrapper = _wrapper()

    wrapper._record_serving_prefill(32, 32, False)
    wrapper._record_serving_prefill(16, 0, False)
    wrapper._record_serving_prefill(1, 0, True)

    assert wrapper._serving_prefill_stats == {
        "calls": 3,
        "requests": 49,
        "hit_requests": 32,
        "row_split_requests": 1,
    }


def test_row_split_resume_counted_once():
    wrapper = _wrapper()

    wrapper._record_serving_prefill(1, 0, True)

    assert wrapper._serving_prefill_stats["requests"] == 1
    assert wrapper._serving_prefill_stats["row_split_requests"] == 1
    assert wrapper._serving_prefill_stats["hit_requests"] == 0


def test_invalid_hit_count(expect_error):
    wrapper = _wrapper()

    with expect_error(AssertionError, "Invalid prefill trace hits"):
        wrapper._record_serving_prefill(1, 2, False)

    assert not hasattr(wrapper, "_serving_prefill_stats")
