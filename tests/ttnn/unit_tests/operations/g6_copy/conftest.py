import pytest


def pytest_collection_modifyitems(items):
    # A module that sets its own use_module_device(device_params) (the trace test) keeps it.
    for item in items:
        if item.get_closest_marker("use_module_device") is None:
            item.add_marker(pytest.mark.use_module_device)


# Native fallback (2026-12-03): the public g6_copy runs ttnn's own copy for a call it cannot take. This suite checks the strict contract of the
# generated op (a call outside SUPPORTED raises before dispatch), so the fallback is off for every test of it.
@pytest.fixture(autouse=True)
def _strict_no_native_fallback():
    import importlib

    module = importlib.import_module("ttnn.operations.g6_copy.g6_copy")
    previous = module.NATIVE_FALLBACK
    module.NATIVE_FALLBACK = False
    yield
    module.NATIVE_FALLBACK = previous
