"""tt-metal's prefill runner with the DFlash 2 tap export installed (``runtime_patch``). Run it where the prefill harness
runs ``models.demos.common.prefill.runners.prefill_runner``::

    python3 -m dflash_prefill.runner
"""

import runpy

from .runtime_patch import install

if __name__ == "__main__":
    install()
    runpy.run_module("models.demos.common.prefill.runners.prefill_runner", run_name="__main__", alter_sys=True)
