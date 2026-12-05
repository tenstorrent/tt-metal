# Fabric visualizer tests

The tests for the fabric visualizer's components: `common` (code the components share), `manifest` (the file that
describes a run's fabric), `capture` (reading a run's router cores into a capture) and `decode` (turning a capture
into typed values). Each component has two kinds of
tests:

- **Unit tests** need no device. Each component builds its own unit test binary.
- **Device tests** bring up fabric and check what the components produce. All components share one set of device
  fixtures, built as one binary.

## Layout

```
fabric_visualizer/
  fixture/                     the shared device fixtures
    visualizer_fixture.hpp     the fixture: brings up fabric, reads the manifest, runs checks
    test_visualizer_fixtures.cpp   the suites, and the list of every component's checks
    t3k_trimming_profile.yaml  a channel trimming profile the run script uses
  common/
    unit/                      common's unit tests
  manifest/
    unit/                      the manifest's unit tests
    support/                   what the manifest's unit and device tests share
    device/                    the manifest's checks for the device fixtures
    check_manifest_ranks.py    checks that one run's per-rank manifests fit together
  capture/
    unit/                      capture's unit tests
    device/                    capture's checks for the device fixtures
  decode/
    unit/                      decode's unit tests
```

## Unit tests

| Binary | Sources | Tests |
|---|---|---|
| `fabric_visualizer_common_unit_tests` | `common/unit/` | The JSON reader. Links no `tt_metal`. |
| `fabric_manifest_unit_tests` | `manifest/unit/`, `manifest/support/` | The manifest's model, writer, reader, validators and docs, on hand-built facts. |
| `fabric_capture_unit_tests` | `capture/unit/` | Matching a plan to the chips, the capture's files, and its record. |
| `fabric_decode_unit_tests` | `decode/unit/` | Typed read: a capture written by capture's own writer, read back as each region's type. Interpreters that read their value's context: its ERISC and its slot's channel from the path. Stream registers: each register's facts from its path, and uncredited_at_peer from two routers' captures. Mesh geometry: steps between chips, and the router that receives from a side. |

## Device tests

`fabric_visualizer_device_tests` holds the device fixtures. A fixture:

1. brings up fabric in one configuration, with manifest generation on,
2. reads the manifest that bring-up wrote,
3. runs each check as its own test.

Every component's checks run in every fixture, so fabric comes up once per configuration however many components
check it. A test is named `<Suite>.Checks/<Component>_<Check>`, such as
`Visualizer2DFixture.Checks/Manifest_RouterLink`.

| Suite | Fabric config |
|---|---|
| `Visualizer1DFixture` | `FABRIC_1D` |
| `Visualizer2DFixture` | `FABRIC_2D` |
| `VisualizerTorusXFixture` | `FABRIC_2D_TORUS_X` |
| `VisualizerTorusYFixture` | `FABRIC_2D_TORUS_Y` |
| `VisualizerTorusXYFixture` | `FABRIC_2D_TORUS_XY` |
| `VisualizerMuxFixture` | `FABRIC_2D`, with the tensix mux |

The fixtures run on whatever cluster the process finds. Set `TT_METAL_MOCK_CLUSTER_DESC_PATH` to a cluster descriptor
and they run on a mock cluster; leave it unset and they run on the machine's hardware.

## Running the tests

`tests/scripts/run_fabric_visualizer_tests.sh` runs everything that needs no hardware. Run it from the repository root
with a built tree. It has three stages:

1. **Unit:** each component's unit test binary.
2. **Fixtures:** the device tests on a set of mock clusters, such as a T3K, Blackhole and Wormhole galaxies, and runs
   across several ranks under tt-run. Each run writes its files under `generated/fabric_visualizer_tests/<config>`.
3. **After-run checks:** checks on what stage 2 wrote, such as `check_manifest_ranks.py` on each run's manifests.

Two variables change what it runs:

- `BUILD_DIR` is the build tree. The default is `./build`.
- `COMPONENT` runs one component's tests only: its unit tests, its checks in each fixture, and its after-run checks.
  For example, `COMPONENT=manifest tests/scripts/run_fabric_visualizer_tests.sh`.

CI runs the script on a CPU runner, as `fabric-cpu-visualizer` in
`tests/pipeline_reorg/fabric_cpu_only_unit_tests.yaml`. No hardware CI job runs `fabric_visualizer_device_tests`.

To run one suite on hardware, run the binary with a filter:

```bash
./build/test/tt_metal/tt_fabric/fabric_visualizer_device_tests --gtest_filter='Visualizer2DFixture.*'
```

## Adding tests

**A unit test.** Add a file to the component's `unit/` folder, and list it in that component's source list in
`tests/tt_metal/tt_fabric/sources.cmake`.

**A device check.** Write a function that takes the `FixtureManifest` a fixture read, and add it to the component's
check list: `k_live_checks` in `manifest/device/manifest_live_checks.cpp` for the manifest, and `k_capture_checks`
in `capture/device/capture_live_checks.cpp` for capture. Every fixture then runs it.

**A mock cluster configuration.** Add a `run_mock` line (one rank) or a `run_ranks` line (several ranks, under tt-run)
to stage 2 of the run script.

**A fabric configuration.** Add a `VISUALIZER_FIXTURE` line to `fixture/test_visualizer_fixtures.cpp`, then run the new
suite from the script.

**A component.** A new component gets:

- a `unit/` folder and its own unit test binary, run in stage 1 of the script,
- a `device/` folder with a function that returns its checks, each named `<Component>_<Check>`, added to
  `every_fixture_check` in `fixture/test_visualizer_fixtures.cpp`,
- an entry in the script's `fixture_check_prefix`, so `COMPONENT` can select it,
- any after-run checks, in stage 3 of the script.

Each component's own testing notes are in its README, under "Testing": the
[manifest's](../../../../tt_metal/fabric/debug/visualizer/manifest/README.md) and
[capture's](../../../../tt_metal/fabric/debug/visualizer/capture/README.md).
