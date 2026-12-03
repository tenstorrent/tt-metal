"""pytest plugin (-p half_plugin, this dir on PYTHONPATH): HALF_MODE=<variant> installs half_descriptor."""
import os


def pytest_configure(config):
    if os.environ.get("HALF_MODE"):
        import half_descriptor

        if os.environ["HALF_MODE"] == "grad":
            half_descriptor.install_graduate()
        else:
            half_descriptor.install(os.environ["HALF_MODE"])
