In order to keep our test suite clean, organized and searchable, please follow the guidelines provided below when adding new tests, modifying existing tests or deleting outdated tests.

<!-- toc -->

Table of Contents
=================

- [Table of Contents](#table-of-contents)
  - [Test Naming](#test-naming)
  - [Test Organization](#test-organization)
  - [Fixture Naming](#fixture-naming)
  - [Fixture Organization](#fixture-organization)
  - [File Naming](#file-naming)
  - [File Organization](#file-organization)
    - [api/](#api)
    - [debug_tools/](#debug_tools)
    - [device/](#device)
    - [dispatch/](#dispatch)
    - [eth/](#eth)
    - [integration/](#integration)
    - [llk/](#llk)
    - [stl/](#stl)
    - [test_kernels/](#test_kernels)
    - [common/](#common)
    - [context/](#context)
    - [data_movement/](#data_movement)
    - [deployment/](#deployment)
    - [drisc_service/](#drisc_service)
    - [hal_codegen/](#hal_codegen)
    - [jit_build/](#jit_build)
    - [lightmetal/](#lightmetal)
    - [misc/](#misc)
    - [noc/](#noc)
    - [noc_debugging/](#noc_debugging)
    - [profiler_options/](#profiler_options)
    - [sfpi/](#sfpi)
    - [perf_microbenchmark/](#perf_microbenchmark)
    - [scripts/](#scripts)

<!-- Created by https://luciopaiva.com/markdown-toc/ -->

<!-- tocstop -->

## Test Naming
Prefix test names with the core type(s) that the test is using:
 - If it's using Tensix cores, prefix it with `Tensix`
 - If it's using active ethernet cores, prefix it with `ActiveEth`
 - If it's using idle ethernet cores, prefix it with `IdleEth`
 - If it's using both active and idle ethernet cores, prefix it with `Eth`
 - If it's using multiple core types, prefix it with each core type, eg. `TensixActiveEth`, `TensixIdleEth`, `TensixEth`, etc.
 - If it isn't using any core type, don't prefix it with anything

## Test Organization
Every test should belong to either a test suite or a test fixture. Use the TEST macro for tests in test suites and the TEST_F or TEST_P macros for tests in test fixtures.

Test suites are ideal for grouping related tests that don’t require shared code. Test fixtures are better suited for related tests that need shared code, which can be defined in the fixture.

Keep related tests grouped together to make it easier to understand the overall test coverage.

## Fixture Naming
All fixture names should end in `Fixture`.

## Fixture Organization
Before creating a new fixture, check if an existing fixture meets your needs. If you need to create a new fixture, consider subclassing an existing fixture to avoid duplicating functionality already provided by another fixture.

## File Naming
File names should include specific prefixes or suffixes based on their content:
 - Files that contain fixtures should have their names end with `_fixture`
 - Files that contain helper functions and/or test utilities should have their names end with `_test_utils`
 - Files that contain tests should have their names start with `test_`

## File Organization
Place test utility files and fixture files as close as possible to the files that rely on them. For example, if you have a test file `test_A.cpp` in `tests/tt_metal/tt_metal/dispatch/dispatch_buffer/` and another test file `test_B.cpp` in `tests/tt_metal/tt_metal/dispatch/dispatch_program/`, and both need to use a fixture file `C_fixture.hpp`, it is logical to place `C_fixture.hpp` in `tests/tt_metal/tt_metal/dispatch/`. This ensures the fixture is easily accessible to the relevant test files while avoiding unnecessary clutter in a more generic directory like `tests/tt_metal/tt_metal/common/`.

Tests using Google Test should be placed in one of the directories listed below that best aligns with their purpose. If multiple directories seem suitable, use your best judgment to select the most appropriate one.

__Important note: only tests that use Google Test should be placed in the following directories.__

### `api/`
 - Contains tests that explicitly test `tt-metal`'s API
 - Contains tests that read from and/or write to the device

### `context/`
 - Contains tests for `MetalContext`/`MetalEnv` setup, mesh device ownership, and device seat locking

### `data_movement/`
 - Contains functional and performance tests for data movement scenarios; see `data_movement/README.md`

### `debug_tools/`
 - Contains tests for DPrint and Watcher

### `deployment/`
 - Contains system deployment checks (DRAM, NOC data integrity, Ethernet) run on a whole system through `deployment/test_runner.sh`

### `device/`
 - Contains tests for device initialization and teardown
 - Contains tests that check device-specific properties

### `dispatch/`
 - Contains tests that explicitly test for properties relating to dispatch
 - Contains both slow dispatch and fast dispatch tests

### `drisc_service/`
 - Contains tests for the DRISC service run through a bare UMD cluster

### `eth/`
 - Contains tests that check ethernet communication between multiple devices
 - Contains tests that explicitly test ethernet properties on a single device

### `hal_codegen/`
 - Contains tests for the HAL message-struct code generator

### `integration/`
 - Contains tests for real-world use cases, eg. matmul, etc

### `jit_build/`
 - Contains tests for JIT kernel/firmware builds (compiler version probing, build caching, dependency tracking) and a compile-stress benchmark

### `lightmetal/`
 - Contains FlatBuffer round-trip tests for program types

### `llk/`
 - Contains tests for compute Low-Level Kernel (LLK) API
 - Tests don't cover individual compute LLK calls, but cover testing LLK API calls as these are used in compute kernels

### `misc/`
 - Contains host-only tests for small utilities (executor, stable hash, broadcast ring, tilize/untilize)

### `noc/`
 - Contains tests for NOC features such as dynamic NOC, optimal DRAM worker selection, and Quasar address translation (ATT)

### `noc_debugging/`
 - Contains tests for the NOC debugging tracker (missing barriers, counter wrap, scoped locks)

### `profiler_options/`
 - Contains tests for profiler counter and capture options set through environment variables

### `sfpi/`
 - Contains SFPI compiler execution tests that run the kernels in `test_kernels/sfpi/`

### `stl/`
 - Contains tests which test custom data structures and algorithms used in `tt-metal`
 - None of the tests in this directory should run on the device

The following directory holds standalone performance microbenchmarks plus a few Google Test suites.

### `perf_microbenchmark/`
 - Contains performance microbenchmarks (compute, NOC, DRAM, PCIe, Ethernet, dispatch), each built as its own executable; the dispatch prefetcher and dispatcher tests (`dispatch/test_prefetcher.cpp`, `dispatch/test_dispatcher.cpp`) are Google Test suites

The following directories should be reserved for files that support testing but should not contain actual tests themselves.

### `scripts/`
 - Contains helper scripts for running tests and parsing their output (compile-stress harness, DFB init timing log parser)

### `test_kernels/`
 - Contains kernels that are used in tests

### `common/`
 - Contains test fixtures and utilities shared across multiple directories listed above
