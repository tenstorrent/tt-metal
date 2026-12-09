import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        # A module that asks for its own device params (e.g. a trace region) keeps its marker.
        if item.get_closest_marker("use_module_device") is None:
            item.add_marker(pytest.mark.use_module_device)
