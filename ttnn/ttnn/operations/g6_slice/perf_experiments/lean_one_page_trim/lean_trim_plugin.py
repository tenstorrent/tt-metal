"""pytest plugin (-p lean_trim_plugin, this dir on PYTHONPATH): LEAN_TRIM=<variant> installs trim_descriptor before the
shared bench (generated/meta/g6_slice/bench/bench_cases.py) runs, so the shared file stays untouched. A bench copy
inside the ttnn package tree cannot be collected (pytest imports it as a second ttnn)."""
import os


def pytest_configure(config):
    if os.environ.get("LEAN_TRIM"):
        import trim_descriptor

        trim_descriptor.install(os.environ["LEAN_TRIM"])
