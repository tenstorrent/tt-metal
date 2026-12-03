import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        item.add_marker(pytest.mark.use_module_device)


# Native fallback (2026-12-03): the public g6_indexed_fill runs ttnn's own indexed_fill for a call it cannot take. This suite checks the strict contract of the
# generated op (a call outside SUPPORTED raises before dispatch), so the fallback is off for every test of it.
@pytest.fixture(autouse=True)
def _strict_no_native_fallback():
    import importlib

    module = importlib.import_module("ttnn.operations.g6_indexed_fill.g6_indexed_fill")
    previous = module.NATIVE_FALLBACK
    module.NATIVE_FALLBACK = False
    yield
    module.NATIVE_FALLBACK = previous
