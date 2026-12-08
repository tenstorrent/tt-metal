"""Task 1526 on yyz2-d35u08: a pytest plugin (-p telem1526d) that starts task 1500's read-only chip telemetry
sampler (t1486/telem1500.py, named by T1500_TELEM; rows go to T1500_TELEM_OUT) around the test's call, as
tt-project/t1486/drive_flash1486.py does inside its test. drive_flash1526.py has no such lines and stays unchanged.
The sampler is started once the mesh_device fixture is open and stopped before the fixture closes the device.
Every failure here is printed and never fails the test. Only pytest and the standard library are imported at load.
"""
import os

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    sampler = None
    try:
        path, out = os.environ.get("T1500_TELEM"), os.environ.get("T1500_TELEM_OUT")
        mesh = getattr(item, "funcargs", {}).get("mesh_device")
        if path and out and mesh is not None:
            import importlib.util

            spec = importlib.util.spec_from_file_location("telem1500", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sampler = mod.start(out, mesh.get_device_ids())
            print(f"T1500 telemetry: {'on, ' + str(len(sampler.chips)) + ' chips' if sampler.chips else 'off: ' + str(sampler.off)}", flush=True)
    except Exception as e:  # noqa: BLE001 - the clips matter more than the telemetry
        sampler = None
        print(f"T1500 telemetry off: {e!r}", flush=True)
    yield
    if sampler is not None:
        try:
            print(f"T1500 telemetry stopped: {sampler.stop()}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"T1500 telemetry stop failed: {e!r}", flush=True)
