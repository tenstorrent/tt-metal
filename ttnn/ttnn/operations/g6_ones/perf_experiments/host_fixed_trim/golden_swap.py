"""pytest plugin (-p): run the golden suite against the host_fixed_trim variant.

Swaps the variant's g6_ones / validate (and the module-level tables) into the
`ttnn.operations.g6_ones` package before the golden modules import it.
Usage:
  scripts/run_safe_pytest.sh --run-all eval/golden_tests/g6_ones/ \
      -p ttnn.operations.g6_ones.perf_experiments.host_fixed_trim.golden_swap
"""

import ttnn.operations.g6_ones as _pkg

from ttnn.operations.g6_ones.perf_experiments.host_fixed_trim import g6_ones as _fast

for _name in ("g6_ones", "validate", "INPUT_TAGGERS", "SUPPORTED", "EXCLUSIONS"):
    setattr(_pkg, _name, getattr(_fast, _name))

print("HOST_FIXED_TRIM: golden suite runs the variant", _fast.__file__, flush=True)


def pytest_sessionfinish(session, exitstatus):
    # Proof the variant served the calls: its own per-call cache holds the golden shapes.
    from ttnn.operations.g6_ones.perf_experiments.host_fixed_trim import g6_ones_program_descriptor as _vpd

    shapes = sorted({k[1] for k in _vpd._CALL_CACHE})
    print(f"\nHOST_FIXED_TRIM: variant call cache served shapes {shapes}", flush=True)
