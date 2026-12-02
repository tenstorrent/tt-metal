# tt-llk-test-harness

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](https://www.apache.org/licenses/LICENSE-2.0)

A standalone test harness for low level kernels on Tenstorrent hardware.

Writing a kernel for a Tensix core is the easy half. The other half is everything
around it: generating stimuli in the right data format, laying them out as tiles
in L1, building firmware for three separate RISC-V cores, getting it onto the
device, reading the result back, and deciding whether the numbers that came out
are the numbers that should have. This package is that half, already written.

It is the harness [tt-llk](https://github.com/tenstorrent/tt-metal/tree/main/tt_metal/tt-llk)
uses to test its own kernel library on every pull request, published so that a
suite living in another repository can use it directly. Not a reduced copy of
it: the same code, with the same coverage behind it.

## What it does

You describe a variant. The harness runs it end to end:

| | |
| --- | --- |
| **Stimuli** | generated to your spec and data format, tiled into the layout the hardware expects |
| **Build** | your kernel compiled for the unpack, math and pack cores, with the SFPI toolchain |
| **Run** | loaded and executed on a Wormhole, Blackhole or Quasar device |
| **Golden** | a reference result computed in software for the same inputs |
| **Compare** | results read back, untiled and checked, with the tolerances the format deserves |

Around that: a pytest plugin, a parametrisation layer for sweeping formats,
dimensions, math fidelity and destination accumulation, per-architecture skip
markers, and performance counters for when correctness is settled and cycles
are the question.

Compilation and execution are separate phases, so a sweep of several hundred
variants compiles in parallel across your cores and then runs on the one device:

```bash
pytest --compile-producer -n 8 .   # build every variant
pytest --compile-consumer .        # run them
```

## Install

```bash
pip install tt-llk-test-harness
```

## Use

In the pytest rootdir `conftest.py` of your suite:

```python
pytest_plugins = ["tt_llk_test_harness.plugin"]

import tt_llk_test_harness
tt_llk_test_harness.require_version(1, 1)

from tt_llk_test_harness import TestConfig
TestConfig.add_include_dirs(my_kernel_headers)
```

Then write a test the way you would write any pytest test:

```python
from tt_llk_test_harness import (
    DataFormat, StimuliConfig, TestConfig, generate_stimuli,
    get_golden_generator, passed_test, parametrize,
)
```

## What you supply

The harness holds no kernels, no LLK sources and no toolchain, which is what
lets it stay useful as those change. You provide:

- **`LLK_HOME`**, a tree containing the LLK sources to test against.
- **The SFPI toolchain**, installed separately and named by `LLK_SFPI_ROOT`
  (or found at `$LLK_HOME/tests/sfpi` or `/opt/tenstorrent/sfpi`).
- **Your kernels and C++ test drivers**, registered on `TestConfig`.

```bash
LLK_HOME=<tree with the LLKs> LLK_SFPI_ROOT=<SFPI root> CHIP_ARCH=wormhole \
    pytest --compile-producer -n 8 .
```

## Compatibility

`tt_llk_test_harness` is the supported surface and the only thing to import
from. Everything under `helpers` is implementation and is restructured without
notice.

`require_version(major, minor)` fails immediately and legibly on a mismatch
rather than surfacing as an `AttributeError` somewhere deep in a run.
Compatible means same major, minor no older than you asked for. A newer major
is a rejection rather than an upgrade, because a major only moves for a
breaking change that has finished its deprecation period.

## Documentation

[Getting started with the tt-llk tests](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/tt-llk/docs/tests/getting_started.md).
"Testing out of tree" and "Installing the harness as a wheel" cover what
`LLK_HOME` has to contain, how drivers and include paths are registered, and
the promise behind `require_version`.

## License

Apache-2.0. Copyright Tenstorrent AI ULC.
