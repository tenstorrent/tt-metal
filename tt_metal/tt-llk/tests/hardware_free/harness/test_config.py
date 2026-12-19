# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``helpers/test_config.py`` — the harness's own behaviour.

This is the home for host-side tests of ``TestConfig`` itself, as opposed to the
kernel tests that use it. New ones belong here rather than in another one-off
file.

What it covers today is the two properties whose failures are silent:

* **Variant keying.** The variant id decides which ELF a test loads —
  ``prepare`` does not rebuild in CONSUME mode, it trusts the id to find what
  the producer pass built. An id that ignores a compilation input means a test
  runs a binary built from different flags, and nothing reports it.
* **Parameter ownership.** Configs must not mutate a caller's lists or a shared
  default, or one variant silently changes what later variants compile.
* **Command assembly.** Compile commands must reach the child as argv. A shell
  splits a build root containing a space, and the compiler then names a
  fragment of it as a missing input — which reads as a broken checkout.

None of these raise anything on their own, so there is nothing to notice unless
something asserts on them directly.

Host-only: no toolchain, no device. Every test restores the process-wide
``TestConfig`` state it touches, because that state is shared with every other
test in the same xdist worker.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from helpers import harness_files, variant_collapse_check
from helpers.llk_params import DestSync, PackerReluType, PerfRunType
from helpers.perf.core import PerfConfig, PerfReport
from helpers.test_config import BuildMode, CoverageBuild, TestConfig
from helpers.test_variant_parameters import (
    COMPRESSED_META,
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    QUASAR_VARIANT,
    RELU_TYPE,
    SFPLOADMACRO,
    TILE_COUNT,
)
from helpers.utils import run_shell_command

SEARCH_DIR_STATE = (
    "EXTRA_INCLUDE_PREPEND",
    "EXTRA_INCLUDE_APPEND",
    "EXTRA_SRC_INCLUDE_PREPEND",
    "EXTRA_SRC_INCLUDE_APPEND",
    "EXTRA_LINKER_SCRIPT_DIRS",
)

DRIVER = "sources/eltwise_unary_datacopy_test.cpp"

# Both regimes matter: before ``setup_build`` header extras live in
# ``EXTRA_INCLUDE_*`` and the hash's group fences separate them; after it they
# are folded into ``INCLUDES`` by order and the fences are empty.
_IN_TREE_REGIMES = pytest.mark.parametrize(
    "in_tree",
    [
        pytest.param(True, id="after-setup-build"),
        pytest.param(False, id="before-setup-build"),
    ],
)


@pytest.fixture
def isolated_search_dirs():
    """Snapshot and restore the class-level search-dir registries."""
    saved = {name: list(getattr(TestConfig, name)) for name in SEARCH_DIR_STATE}
    saved_includes = list(TestConfig.INCLUDES)
    try:
        yield
    finally:
        for name, value in saved.items():
            getattr(TestConfig, name)[:] = value
        TestConfig.INCLUDES = saved_includes


@pytest.fixture
def speed_of_light():
    saved = TestConfig.SPEED_OF_LIGHT
    TestConfig.SPEED_OF_LIGHT = True
    try:
        yield
    finally:
        TestConfig.SPEED_OF_LIGHT = saved


def variant_id() -> str:
    configuration = TestConfig(DRIVER, skip_build_header=True)
    configuration.generate_variant_hash()
    return configuration.variant_id


def test_compressed_metadata_words_change_the_variant_id():
    def compressed_variant_id(packed_meta):
        configuration = TestConfig(
            DRIVER,
            templates=[COMPRESSED_META("mixed", packed_meta)],
            skip_build_header=True,
        )
        configuration.generate_variant_hash()
        return configuration.variant_id

    assert compressed_variant_id(bytes.fromhex("0100000002000000")) != (
        compressed_variant_id(bytes.fromhex("0300000004000000"))
    )


def test_runtime_parameter_order_changes_the_variant_id():
    """build.h compiles the RuntimeParams layout in, and the host packs values in that order.

    Same runtimes in another order is another ELF: sharing one makes the kernel read each
    field from its neighbour's slot (test_hadamard read TILE_CNT=8 as LOOP_FACTOR).
    """

    def runtime_variant_id(runtimes):
        configuration = TestConfig(DRIVER, runtimes=runtimes, skip_build_header=True)
        configuration.generate_variant_hash()
        return configuration.variant_id

    assert runtime_variant_id([DEST_INDEX(1), TILE_COUNT(8)]) != runtime_variant_id(
        [TILE_COUNT(8), DEST_INDEX(1)]
    )
    assert runtime_variant_id([TILE_COUNT(8), DEST_INDEX(1)]) == runtime_variant_id(
        [TILE_COUNT(1), DEST_INDEX(4)]
    ), "runtime values alone must keep sharing one ELF"


def template_variant_id(templates) -> str:
    configuration = TestConfig(DRIVER, templates=templates, skip_build_header=True)
    configuration.generate_variant_hash()
    return configuration.variant_id


def test_loop_factor_changes_the_template_variant_id():
    assert template_variant_id([LOOP_FACTOR(1)]) != template_variant_id(
        [LOOP_FACTOR(2)]
    )


def test_report_only_templates_do_not_change_the_variant_id():
    """RELU_TYPE only labels the perf report, and tests sweep it as a runtime() axis.

    The producer compiles one id per compile group, so ids that differ only in it must share
    that id's ELF.
    """
    ids = {
        template_variant_id([DEST_SYNC(DestSync.Half), RELU_TYPE(relu_type)])
        for relu_type in PackerReluType
    }
    assert len(ids) == 1
    assert ids == {template_variant_id([DEST_SYNC(DestSync.Half)])}


@pytest.mark.parametrize(
    "first, second",
    [
        pytest.param(
            DEST_SYNC(DestSync.Half), DEST_SYNC(DestSync.Full), id="code-emitting"
        ),
        pytest.param(
            QUASAR_VARIANT("quasar"), QUASAR_VARIANT("quasar_b0"), id="quasar-variant"
        ),
        pytest.param(SFPLOADMACRO("On"), SFPLOADMACRO("Off"), id="sfploadmacro"),
    ],
)
def test_build_input_templates_change_the_variant_id(first, second):
    """Templates that emit no code but mirror a build input still key the ELF."""
    assert template_variant_id([first]) != template_variant_id([second])


def test_report_only_templates_stay_out_of_the_speed_of_light_hash(speed_of_light):
    """Speed-of-light folds runtimes into templates; the filter must accept both kinds."""
    assert template_variant_id(
        [RELU_TYPE(PackerReluType.NoRelu), LOOP_FACTOR(1)]
    ) == template_variant_id([RELU_TYPE(PackerReluType.ZeroRelu), LOOP_FACTOR(1)])


@pytest.fixture
def hash_only():
    saved = TestConfig.HASH_ONLY, list(TestConfig.HASHED_VARIANT_IDS)
    TestConfig.HASH_ONLY = True
    TestConfig.HASHED_VARIANT_IDS.clear()
    try:
        yield
    finally:
        TestConfig.HASH_ONLY = saved[0]
        TestConfig.HASHED_VARIANT_IDS[:] = saved[1]


def test_hash_only_records_the_id_and_builds_nothing(hash_only):
    """--check-variant-collapse hashes each id and must stop before compiling it."""
    configuration = TestConfig(DRIVER, skip_build_header=True)
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        pytest.skip.Exception, match=TestConfig.SKIP_JUST_FOR_HASH_MARKER
    ):
        configuration.prepare()
    assert TestConfig.HASHED_VARIANT_IDS == [configuration.variant_id]
    configuration.build_elfs()
    assert not (
        TestConfig.ARTEFACTS_DIR / configuration.test_name / configuration.variant_id
    ).exists()


@pytest.fixture
def hash_only_producer(hash_only, monkeypatch):
    monkeypatch.delenv("LLK_PERF_RUN_TYPES", raising=False)
    saved = TestConfig.BUILD_MODE
    TestConfig.BUILD_MODE = BuildMode.PRODUCE
    try:
        yield
    finally:
        TestConfig.BUILD_MODE = saved


def test_hash_only_hashes_every_perf_run_config(hash_only_producer):
    """A perf test builds one config per run type in a loop; the check must see each one."""
    configuration = PerfConfig(
        DRIVER,
        run_types=[PerfRunType.L1_TO_L1, PerfRunType.PACK_ISOLATE],
        skip_build_header=True,
    )
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        pytest.skip.Exception, match=TestConfig.SKIP_JUST_FOR_COMPILE_MARKER
    ):
        configuration._run_at_position(PerfReport(), 1, first=True, last=True)
    assert len(set(TestConfig.HASHED_VARIANT_IDS)) == 2


@pytest.fixture
def consumer_with_runtime_axes():
    saved = TestConfig.BUILD_MODE, TestConfig.CURRENT_RUNTIME_AXES
    TestConfig.BUILD_MODE = BuildMode.CONSUME
    TestConfig.CURRENT_RUNTIME_AXES = ("relu_type", "tile_dimensions")
    try:
        yield
    finally:
        TestConfig.BUILD_MODE, TestConfig.CURRENT_RUNTIME_AXES = saved


def test_a_missing_variant_names_the_runtime_axes(consumer_with_runtime_axes):
    hint = TestConfig._collapsed_variant_hint()
    assert "relu_type, tile_dimensions" in hint
    assert "--check-variant-collapse" in hint


def test_a_missing_variant_without_runtime_axes_has_no_hint(consumer_with_runtime_axes):
    TestConfig.CURRENT_RUNTIME_AXES = ()
    assert TestConfig._collapsed_variant_hint() == ""


def test_a_compile_group_with_one_variant_id_does_not_split():
    records = [
        ["test_a (key)", "test_a[relu:0]", ["aaa"]],
        ["test_a (key)", "test_a[relu:1]", ["aaa"]],
        ["test_a (other)", "test_a[relu:0-other]", ["bbb"]],
    ]
    assert variant_collapse_check.split_groups(records) == {}


def test_a_compile_group_with_two_variant_ids_is_reported():
    records = [
        ["test_a (key)", "test_a[relu:0]", ["aaa"]],
        ["test_a (key)", "test_a[relu:1]", ["bbb"]],
        ["test_a (key)", "test_a[relu:2]", ["bbb"]],
        ["test_b (key)", "test_b[x:0]", ["ccc"]],
    ]
    split = variant_collapse_check.split_groups(records)
    assert split == {
        "test_a (key)": {
            ("aaa",): ["test_a[relu:0]"],
            ("bbb",): ["test_a[relu:1]", "test_a[relu:2]"],
        }
    }
    report = variant_collapse_check.format_report(split)
    assert "1 compile group(s)" in report
    assert "test_a[relu:1]" in report and "2 id(s)" in report


def test_an_id_that_hashed_nothing_does_not_split_its_group():
    records = [
        ["test_a (key)", "test_a[relu:0]", ["aaa"]],
        ["test_a (key)", "test_a[relu:1]", []],
    ]
    assert variant_collapse_check.split_groups(records) == {}


# Stand-ins for the in-tree ``-I`` flags ``setup_compilation_options`` installs.
IN_TREE_INCLUDES = ["-I/in/tree/first", "-I/in/tree/second"]


def clear_search_dirs(in_tree: bool = False) -> None:
    """Reset the registries, optionally as a session that has run ``setup_build``.

    The distinction is load-bearing. ``add_include_dirs`` folds header extras
    into ``INCLUDES`` (``prepend + rest + append``) only when ``INCLUDES`` is
    already populated, which in a real session it always is by the time a test
    runs. Clearing it to ``[]`` skips that fold, so a test written that way
    exercises a path production never takes.
    """
    for name in SEARCH_DIR_STATE:
        getattr(TestConfig, name).clear()
    TestConfig.INCLUDES = list(IN_TREE_INCLUDES) if in_tree else []


# --------------------------------------------------------------------------- #
# The variant hash must cover every compilation input, roles included.
# --------------------------------------------------------------------------- #


def test_llk_assert_setting_changes_the_variant_id(isolated_search_dirs, monkeypatch):
    """Asserts-on and asserts-off ELFs must never share a CONSUME directory."""
    clear_search_dirs()

    monkeypatch.delenv("TT_LLK_DISABLE_ASSERTS", raising=False)
    asserts_on_default = variant_id()

    monkeypatch.setenv("TT_LLK_DISABLE_ASSERTS", "1")
    asserts_off = variant_id()

    monkeypatch.setenv("TT_LLK_DISABLE_ASSERTS", "0")
    asserts_on_explicit = variant_id()

    assert asserts_off != asserts_on_default
    assert asserts_on_explicit == asserts_on_default


@_IN_TREE_REGIMES
def test_registered_search_dirs_change_the_variant_id(isolated_search_dirs, in_tree):
    """Search dirs live in class state, so ``self.__dict__`` cannot see them.

    ``prepare`` does not rebuild in CONSUME mode — it trusts the variant id to
    locate the ELF the producer pass built. Two configurations that compile
    against different headers must not share an id.

    Run in both regimes: ``add_helpers_tree`` here is what a real consumer's
    conftest calls, and after ``setup_build`` its header half lands in the
    merged ``INCLUDES`` rather than in the extras.
    """
    clear_search_dirs(in_tree)
    ids = [variant_id()]

    for register in (
        lambda: TestConfig.add_include_dirs("/probe/headers-one"),
        lambda: TestConfig.add_include_dirs("/probe/headers-two"),
        lambda: TestConfig.add_src_include_dirs("/probe/src"),
        lambda: TestConfig.add_helpers_tree("/probe/helpers-tree"),
    ):
        register()
        ids.append(variant_id())

    assert len(set(ids)) == len(ids), f"variant ids collided: {ids}"


def test_a_helpers_tree_replaces_the_linker_scripts_it_has(
    isolated_search_dirs, tmp_path, monkeypatch
):
    """A suite's own memory map; the rest stay the harness's. Absolute: the link runs in ``$LLK_HOME/tests``."""
    (tmp_path / "helpers/ld").mkdir(parents=True)
    (tmp_path / "helpers/ld/brisc.ld").touch()
    monkeypatch.chdir(tmp_path)
    TestConfig.add_helpers_tree("helpers")

    assert TestConfig.linker_script("brisc.ld") == tmp_path / "helpers/ld/brisc.ld"
    assert (
        TestConfig.linker_script("sections.ld")
        == TestConfig.LINKER_SCRIPTS / "sections.ld"
    )


def test_a_checkout_harness_builds_with_the_helpers_of_llk_home(tmp_path, monkeypatch):
    """The SFPU report tool runs one harness checkout on two trees; each side's device code must be its own."""
    assert not harness_files.harness_is_installed()
    assert harness_files.build_helpers_tree(tmp_path) == tmp_path / "tests/helpers"

    # The call, not only the function: setup_paths is where a session's device code is chosen. It assigns
    # class attributes only, so the session's own are put back whatever it set.
    for name, value in list(vars(TestConfig).items()):
        if name.isupper():
            monkeypatch.setattr(TestConfig, name, value)
    TestConfig.setup_paths(tmp_path)

    helpers = tmp_path / "tests/helpers"
    assert TestConfig.HELPERS == helpers
    assert TestConfig.RISCV_SOURCES == helpers / "src"
    assert TestConfig.LINKER_SCRIPTS == helpers / "ld"


def _installed_harness(site: Path, monkeypatch, counters: str = "") -> None:
    """An installed harness under ``site``, with ``INCLUDES`` as ``setup_compilation_options`` orders them."""
    root = site / "tt_llk_harness/llk_home"
    for relative, name in (
        (harness_files.BUNDLED_HELPERS_INCLUDE, "counters.h"),
        (harness_files.BUNDLED_TOOLS_INCLUDE, "perf_counters/perf.h"),
    ):
        header = root / relative / name
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text(counters)
    monkeypatch.setattr(harness_files, "_CHECKOUT_ROOT", site / "no-checkout")
    monkeypatch.setattr(harness_files, "_INSTALLED_ROOT", root)
    monkeypatch.setattr(
        TestConfig,
        "INCLUDES",
        [
            f"-I{root / harness_files.BUNDLED_HELPERS_INCLUDE}",
            "-I../common",
            f"-I{root / harness_files.BUNDLED_TOOLS_INCLUDE}",
        ],
    )


def test_the_variant_id_does_not_follow_the_installation(
    isolated_search_dirs, tmp_path, monkeypatch
):
    """A consumer in another environment must find the ELFs a producer built with the same wheel."""
    _installed_harness(tmp_path / "producer", monkeypatch)
    assert harness_files.harness_is_installed()
    produced = variant_id()

    _installed_harness(tmp_path / "consumer", monkeypatch)
    assert variant_id() == produced

    # Another wheel is another build: the id follows the headers, not their path.
    _installed_harness(tmp_path / "other-wheel", monkeypatch, counters="// changed\n")
    assert variant_id() != produced


@_IN_TREE_REGIMES
def test_linker_script_dirs_change_the_variant_id(
    isolated_search_dirs, tmp_path, in_tree
):
    """The same headers and sources with and without the tree's ``ld/`` link differently.

    CONSUME mode finds its ELF by the id, so the two must not share one.
    """
    clear_search_dirs(in_tree)
    TestConfig.add_include_dirs(tmp_path / "include")
    TestConfig.add_src_include_dirs(tmp_path / "src")
    without_linker_scripts = variant_id()

    # The same two dirs again, so the tree's ld/ is the only thing that differs.
    TestConfig.add_helpers_tree(tmp_path)

    assert variant_id() != without_linker_scripts
    TestConfig.EXTRA_LINKER_SCRIPT_DIRS.clear()
    assert variant_id() == without_linker_scripts


@_IN_TREE_REGIMES
def test_search_dir_precedence_changes_the_variant_id(isolated_search_dirs, in_tree):
    """Registration order is a compilation input: it decides which copy wins."""
    clear_search_dirs(in_tree)
    TestConfig.add_include_dirs("/probe/low")
    TestConfig.add_include_dirs("/probe/high")
    high_wins = variant_id()

    clear_search_dirs(in_tree)
    TestConfig.add_include_dirs("/probe/high")
    TestConfig.add_include_dirs("/probe/low")
    low_wins = variant_id()

    assert high_wins != low_wins


@pytest.mark.parametrize(
    "register",
    [
        pytest.param(TestConfig.add_include_dirs, id="header-dirs"),
        pytest.param(TestConfig.add_src_include_dirs, id="src-dirs"),
    ],
)
@_IN_TREE_REGIMES
def test_search_dir_role_changes_the_variant_id(
    isolated_search_dirs, register, in_tree
):
    """The same dir, prepended vs appended, is not the same configuration.

    ``prepend`` decides whether the dir shadows the in-tree copy — for src dirs,
    whether a consumer's ``trisc.cpp`` wins over ``tests/helpers/src``. Hashing
    a flat concatenation of the groups lost that distinction: the token sequence
    was identical either way, so both roles shared one variant id and one cached
    ELF.

    Both regimes are covered because two different mechanisms carry the role.
    Before ``setup_build``, header extras sit in ``EXTRA_INCLUDE_*`` and the
    hash's group fences distinguish them. After it — which is every real session
    — they are folded into ``INCLUDES`` by order, the fences are empty, and the
    ordering is what the hash has to notice. A test that only ran the first
    regime would pass while the fold silently stopped honouring ``prepend``.
    """
    clear_search_dirs(in_tree)
    register("/probe/role", prepend=True)
    prepended = variant_id()

    clear_search_dirs(in_tree)
    register("/probe/role", prepend=False)
    appended = variant_id()

    assert prepended != appended, (
        "prepend and append hash identically, so one cached ELF now serves two "
        "different include precedences"
    )


def test_variant_id_is_stable_for_an_unchanged_configuration(isolated_search_dirs):
    """The flip side: no spurious cache invalidation."""
    clear_search_dirs()
    TestConfig.add_include_dirs("/probe/stable")
    assert variant_id() == variant_id()


# --------------------------------------------------------------------------- #
# Parameter lists belong to the instance, not to the caller or the default.
# --------------------------------------------------------------------------- #


def test_omitted_lists_do_not_accumulate_across_variants(speed_of_light):
    """A variant built without ``templates`` must not inherit the last one's.

    With a shared ``[]`` default and an in-place fold, the first
    speed-of-light variant wrote its runtimes into the default object and every
    later variant silently picked them up as templates.
    """
    first = TestConfig("/tmp/first.cpp", runtimes=["RUNTIME_A"], skip_build_header=True)
    second = TestConfig("/tmp/second.cpp", skip_build_header=True)

    assert first.templates == ["RUNTIME_A"], "speed-of-light should fold runtimes in"
    assert (
        second.templates == []
    ), f"leaked from the previous variant: {second.templates}"


def test_caller_lists_are_not_mutated(speed_of_light):
    """Constructing a config must not modify lists the caller still holds."""
    templates = ["TEMPLATE_A"]
    runtimes = ["RUNTIME_A"]

    TestConfig(
        "/tmp/x.cpp", templates=templates, runtimes=runtimes, skip_build_header=True
    )

    assert templates == ["TEMPLATE_A"]
    assert runtimes == ["RUNTIME_A"]


def test_variants_do_not_share_list_objects():
    """Two configs built from one list must not alias each other's parameters."""
    shared = ["TEMPLATE_A"]
    first = TestConfig("/tmp/a.cpp", templates=shared, skip_build_header=True)
    second = TestConfig("/tmp/b.cpp", templates=shared, skip_build_header=True)

    first.templates.append("TEMPLATE_B")

    assert second.templates == ["TEMPLATE_A"]
    assert shared == ["TEMPLATE_A"]


# --------------------------------------------------------------------------- #
# Which Tensix an xdist worker is bound to.
# --------------------------------------------------------------------------- #


@pytest.fixture
def worker_location(monkeypatch):
    """Record the core index resolve asks for, and restore the class state it writes."""
    asked = []

    def fake_location(worker_index, device_id=0):
        asked.append(worker_index)
        return f"core-{worker_index}"

    monkeypatch.setattr(
        "helpers.test_config.device_module.tensix_location_for_worker",
        fake_location,
    )
    saved = (
        TestConfig._PENDING_WORKER_INDEX,
        TestConfig.TENSIX_LOCATION,
        TestConfig.TEST_TARGET.run_simulator,
    )
    try:
        yield asked
    finally:
        (
            TestConfig._PENDING_WORKER_INDEX,
            TestConfig.TENSIX_LOCATION,
            TestConfig.TEST_TARGET.run_simulator,
        ) = saved


def test_ttsim_workers_share_the_first_core(monkeypatch, worker_location):
    """A ttsim worker past the chip's core count still gets the first core.

    Each xdist process dlopens its own simulator, so gw39 and a restarted
    gw32 both run on core 0. The descriptor size is not a pytest-worker cap.
    """
    monkeypatch.setenv("TT_METAL_SIMULATOR", "/sim/libttsim_qsr.so")
    TestConfig.TEST_TARGET.run_simulator = True
    TestConfig._PENDING_WORKER_INDEX = 39

    TestConfig.resolve_worker_tensix_location()

    assert worker_location == [0]
    assert TestConfig.TENSIX_LOCATION == "core-0"
    assert TestConfig._PENDING_WORKER_INDEX is None


def test_a_shared_device_keeps_one_core_per_worker(monkeypatch, worker_location):
    """Silicon and the RTL server still map the xdist index onto a distinct core."""
    monkeypatch.setenv("TT_METAL_SIMULATOR", "/sim/rtl_build")
    TestConfig.TEST_TARGET.run_simulator = True
    TestConfig._PENDING_WORKER_INDEX = 7

    TestConfig.resolve_worker_tensix_location()

    assert worker_location == [7]
    assert TestConfig.TENSIX_LOCATION == "core-7"

    monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    TestConfig._PENDING_WORKER_INDEX = 7
    TestConfig.TEST_TARGET.run_simulator = False

    TestConfig.resolve_worker_tensix_location()

    assert worker_location == [7, 7]
    assert TestConfig.TENSIX_LOCATION == "core-7"


# --------------------------------------------------------------------------- #
# Commands reach the compiler as argv, never as a shell string.
#
# The build root is whatever ``$RUNNER_TEMP``/``$TMPDIR`` holds, so it can carry
# a space. A command assembled as one string lets a shell split that path, and
# the compiler then reports a missing input file for a fragment of it — which
# reads as a broken checkout, not as a quoting bug.
# --------------------------------------------------------------------------- #

SPACED_ROOT = "a build root"


@pytest.fixture
def shared_build(monkeypatch, tmp_path):
    """Drive ``build_shared_artefacts`` with a spaced build root, capturing argv.

    ``run_shell_command`` is replaced, so no compiler runs and this stays
    host-only. The directories are real because the build touches a marker in
    them, and the class-level "already built" flag is restored on the way out.
    """
    obj_dir = tmp_path / SPACED_ROOT / "shared" / "obj"
    elf_dir = tmp_path / SPACED_ROOT / "shared" / "elf"
    obj_dir.mkdir(parents=True)
    elf_dir.mkdir(parents=True)

    commands = []
    monkeypatch.setattr(
        "helpers.test_config.run_shell_command",
        lambda command, *args, **kwargs: commands.append(command),
    )
    monkeypatch.setattr(TestConfig, "SHARED_OBJ_DIR", obj_dir)
    monkeypatch.setattr(TestConfig, "SHARED_ELF_DIR", elf_dir)
    monkeypatch.setattr(TestConfig, "WITH_COVERAGE", True)
    monkeypatch.setattr(TestConfig, "SHARED_ARTEFACTS_AVAILABLE", False)

    TestConfig(DRIVER, skip_build_header=True).build_shared_artefacts()
    return commands, obj_dir, elf_dir


def output_of(command) -> str:
    """The ``-o`` value as the child would receive it: one element, or a fragment."""
    assert not isinstance(command, str), f"a shell string, not an argv: {command}"
    return command[command.index("-o") + 1]


def test_a_spaced_build_root_stays_one_argv_element(shared_build):
    """Every output path the shared build writes is a single argument.

    Equality against the whole path is the assertion that matters: a shell split
    yields ``a`` plus ``build root/...`` as separate elements, so an argv that
    merely *contains* the directory name is not enough.
    """
    commands, obj_dir, elf_dir = shared_build
    outputs = {output_of(argv) for argv in commands}

    assert outputs == {str(obj_dir / "coverage.o"), str(elf_dir / "brisc.elf")}
    for argv in commands:
        assert SPACED_ROOT not in argv, f"the build root was split into {argv}"


def test_linker_scripts_stay_glued_to_their_flag(shared_build):
    """``-T<path>`` is one token; splitting it makes the path a link input."""
    commands, _, elf_dir = shared_build
    link = next(argv for argv in commands if output_of(argv).endswith("brisc.elf"))

    scripts = [token for token in link if token.startswith("-T")]
    assert scripts, f"no linker script in {link}"
    assert all(len(token) > len("-T") for token in scripts)


def test_run_shell_command_rejects_a_string_before_running_it(monkeypatch):
    """A string must not reach subprocess at all, rather than run under a shell."""

    def unreachable(*args, **kwargs):
        raise AssertionError("subprocess.run reached with a string command")

    monkeypatch.setattr("helpers.utils.subprocess.run", unreachable)

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        TypeError, match="argv sequence"
    ):
        run_shell_command(f"echo {SPACED_ROOT}")


def test_the_variant_directory_carries_no_shell_metacharacters():
    """Why ``lcov --directory <variant>`` never sees a bracket.

    Variant dirs are ``<artefact key>/<variant id>``: the id is a sha256 digest,
    and a driver path that is not already a plain token is sanitized and
    disambiguated by a digest. Parametrised test ids never reach the path.
    """
    key = TestConfig._safe_artefact_key(
        "/drivers/eltwise[formats:Float32-dest:Yes].cpp"
    )

    assert re.fullmatch(r"sources/[A-Za-z0-9._+-]+", key), key


# --------------------------------------------------------------------------- #
# A TRISC reused from another variant must be the TRISC that variant builds.
# --------------------------------------------------------------------------- #

SFPI_GXX = Path(__file__).resolve().parents[2] / "sfpi/compiler/bin/riscv-tt-elf-g++"


@pytest.fixture
def build_trisc(tmp_path, monkeypatch):
    compiler = [str(SFPI_GXX), "-mcpu=tt-wh-tensix"]
    if not SFPI_GXX.exists():
        compiler = [shutil.which("c++") or pytest.skip("no C++ compiler")]
    monkeypatch.setattr(
        TestConfig, "ARTEFACTS_DIR", tmp_path / "artefacts", raising=False
    )
    monkeypatch.setattr(TestConfig, "TESTS_WORKING_DIR", tmp_path, raising=False)

    def build(variant, build_h, prelude="", use="0", files=(), flags=(), coverage=None):
        (tmp_path / "prelude.h").write_text(prelude)
        (tmp_path / "unit.cpp").write_text(
            '#include "prelude.h"\n#include "build.h"\n'
            f'extern "C" int use() {{ return {use}; }}\n'
        )
        variant_dir = tmp_path / "artefacts" / "test" / variant
        (variant_dir / "elf").mkdir(parents=True, exist_ok=True)
        (variant_dir / "build.h").write_text(build_h)
        for name, text in files:
            (variant_dir / name).write_text(text)
        elf = variant_dir / "elf" / "trisc.o"
        command = [*compiler, "-O2", "-g0", f"-I{tmp_path}", f"-I{variant_dir}", *flags]
        command += ["-c", "-x", "c++", "-", "-o", str(elf)]
        config = TestConfig.__new__(TestConfig)
        config.test_name, config.variant_id = "test", variant
        config.coverage_build = coverage or CoverageBuild.No
        if coverage:
            config._compile_kernel_part("trisc", command, '#include "unit.cpp"\n')
        else:
            config._compile_kernel_part_once(command, '#include "unit.cpp"\n')
        subprocess.run(
            command[:-1] + [str(tmp_path / "fresh.o")],
            cwd=tmp_path,
            input='#include "unit.cpp"\n',
            text=True,
            check=True,
        )
        return elf.read_bytes(), (tmp_path / "fresh.o").read_bytes()

    return build


@pytest.mark.parametrize(
    "prelude, build_h, use",
    [
        pytest.param("", "constexpr int A = 1, B = {v};", "B", id="second-declarator"),
        pytest.param(
            "", "constexpr int A = 1; constexpr int B = {v};", "B", id="two-per-line"
        ),
        pytest.param(
            "", "constexpr int A = 1; // A\nconstexpr int B = {v};", "B", id="comment"
        ),
        pytest.param(
            "", "constexpr struct S {{ int v; }} s{{{v}}};", "s.v", id="struct"
        ),
        pytest.param(
            "",
            "constexpr int f() noexcept {{ return 1; }}\nconstexpr int B = {v};",
            "B",
            id="function",
        ),
        pytest.param(
            "#define M B",
            "constexpr int B = {v};\nconstexpr int A = M;",
            "A",
            id="macro-value",
        ),
        pytest.param("#define M B", "constexpr int M = {v};", "B", id="macro-name"),
        pytest.param(
            "#define CAT(a, b) a##b",
            "constexpr int AB = {v};\nconstexpr int C = CAT(A, B);",
            "C",
            id="token-paste",
        ),
        pytest.param(
            "#define M(x) x, B = x",
            "constexpr int A = M({v});",
            "B",
            id="macro-declares",
        ),
        pytest.param(
            "",
            "constexpr int A = 1; // A\n  #define M {v}\nconstexpr int B = 0;",
            "M",
            id="indented-directive",
        ),
        pytest.param(
            "", "constexpr int A = {v};\nconstexpr int B = A + 1;", "B", id="closure"
        ),
        pytest.param(
            "",
            lambda v: (
                "#define M 1\nconstexpr int A = M;\n#undef M\n#define M 2\n"
                if v == 1
                else "#define M 1\n#undef M\n#define M 2\nconstexpr int A = M;\n"
            ),
            "A",
            id="directive-order",
        ),
        pytest.param(
            "",
            lambda v: "constexpr int B = (1 +\n" + "\n" * v + "2);\n"
            "constexpr int A = __LINE__;",
            "A",
            id="line",
        ),
        pytest.param(
            "",
            lambda v: "constexpr int B = (1 +\n" + "\n" * v + "2);\n"
            "constexpr int A = __builtin_LINE();",
            "A",
            id="builtin-line",
        ),
        pytest.param(
            "",
            lambda v: (
                "#define M 1\nconstexpr int A = M\n#undef M\n#define M 2\n+ 0;\n"
                if v == 1
                else "#define M 1\n#undef M\n#define M 2\nconstexpr int A = M\n+ 0;\n"
            ),
            "A",
            id="directive-in-statement",
        ),
        pytest.param(
            "#define STR(...) #__VA_ARGS__",
            "constexpr const char* T = STR(\nconstexpr int Q = 0;\n"
            "constexpr int B = {v};\n);",
            "[] { int s = 0; for (auto p = T; *p; ++p) s += *p; return s; }()",
            id="multi-line-macro-call",
        ),
        pytest.param(
            "constexpr int here(int line = __builtin_LINE()) { return line; }",
            lambda v: "constexpr int B = (1 +\n" + "\n" * v + "2);\n"
            "constexpr int A = here();",
            "A",
            id="line-through-a-default-argument",
        ),
        pytest.param(
            "constexpr int here(int line = __builtin_LINE()) { return line; }",
            lambda v: "constexpr int B = 1 +" + (" \\\n", "  ")[v - 1] + "2;\n"
            "constexpr int A = here();",
            "A",
            id="line-through-a-default-argument-after-continuation",
        ),
        pytest.param(
            "#define STR(...) #__VA_ARGS__\n#define CALL STR(",
            "constexpr const char* T = CALL\nconstexpr int Q = 0;\n"
            "constexpr int B = {v};\n);",
            "[] { int s = 0; for (auto p = T; *p; ++p) s += *p; return s; }()",
            id="macro-opens-a-call",
        ),
        pytest.param(
            "",
            lambda v: "constexpr int B = 1 +" + (" \\\n", "  ")[v - 1] + "2;\n"
            "constexpr int A = __LINE__;",
            "A",
            id="line-after-continuation",
        ),
        pytest.param(
            "",
            lambda v: "constexpr int B = 1 +" + (" \\\n", "  ")[v - 1] + "2;\n"
            "constexpr int A = __builtin_LINE();",
            "A",
            id="builtin-line-after-continuation",
        ),
        pytest.param(
            "#define STR(...) #__VA_ARGS__",
            "constexpr const char* T = STR(\nconstexpr char P = ')';\n"
            "constexpr int B = {v};\n);",
            "[] { int s = 0; for (auto p = T; *p; ++p) s += *p; return s; }()",
            id="bracket-in-char-literal",
        ),
        pytest.param(
            "#define STR(...) #__VA_ARGS__",
            "constexpr const char* T = STR( /* ) */\nconstexpr int Q = 0;\n"
            "constexpr int B = {v};\n);",
            "[] { int s = 0; for (auto p = T; *p; ++p) s += *p; return s; }()",
            id="bracket-in-comment",
        ),
        pytest.param(
            "",
            'constexpr const char* T = R"x( )\nconstexpr int Q = 0;\n'
            'constexpr int B = {v};\n)x";',
            "[] { int s = 0; for (auto p = T; *p; ++p) s += *p; return s; }()",
            id="raw-string-unbalanced",
        ),
        pytest.param(
            "",
            lambda v: f"constexpr int B = {'__COUNTER__' if v == 2 else 0};\n"
            "constexpr int A = __COUNTER__;",
            "A",
            id="counter",
        ),
        pytest.param(
            "",
            'constexpr const char* A = R"(\n;\nconstexpr int B = {v};\n)";',
            "[] { int s = 0; for (auto p = A; *p; ++p) s += *p; return s; }()",
            id="raw-string",
        ),
    ],
)
def test_a_reused_trisc_is_the_trisc_its_variant_builds(
    build_trisc, prelude, build_h, use
):
    variant = build_h if callable(build_h) else lambda v: build_h.format(v=v)
    first, _ = build_trisc("first", variant(1), prelude, use)
    second, fresh = build_trisc("second", variant(2), prelude, use)
    assert second == fresh != first


def test_a_command_line_macro_is_followed(build_trisc):
    build_h = "constexpr int B = {v};\nconstexpr int A = M;"
    first, _ = build_trisc("first", build_h.format(v=1), "", "A", flags=["-DM=B"])
    second, fresh = build_trisc("second", build_h.format(v=2), "", "A", flags=["-DM=B"])
    assert second == fresh != first


@pytest.mark.parametrize("where", ["variant-dir", "command"])
def test_files_the_compile_reads_are_keyed_by_content(build_trisc, tmp_path, where):
    prelude = '#if __has_include("extra.h")\n#include "extra.h"\n#endif\n'
    forced = tmp_path / "forced.h"
    outputs = []
    for variant, value in (("first", 1), ("second", 2)):
        forced.write_text(f"#define X {value}\n")
        files = [("extra.h", f"#define X {value}\n")] if where == "variant-dir" else []
        flags = ["-include", str(forced)] if where == "command" else []
        outputs.append(build_trisc(variant, "", prelude, "X", files, flags))
    (first, _), (second, fresh) = outputs
    assert second == fresh != first


def test_the_driver_is_keyed_by_content(build_trisc):
    first, _ = build_trisc("first", "", "", "1")
    second, fresh = build_trisc("second", "", "", "2")
    assert second == fresh != first


def test_check_mode_fails_on_a_wrong_reused_trisc(build_trisc, tmp_path, monkeypatch):
    objcopy = SFPI_GXX.with_name("riscv-tt-elf-objcopy")
    if not SFPI_GXX.exists():
        objcopy = shutil.which("objcopy") or pytest.skip("no objcopy")
    monkeypatch.setattr(TestConfig, "OBJCOPY", str(objcopy), raising=False)
    monkeypatch.setenv("LLK_TRISC_REUSE", "check")
    build_trisc("first", "constexpr int A = 1;", "", "A")
    build_trisc("second", "constexpr int A = 1;", "", "A")
    (cached,) = (tmp_path / "artefacts" / "trisc").glob("*.elf")
    cached.write_bytes(build_trisc("third", "constexpr int A = 2;", "", "A")[0])
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        RuntimeError, match="LLK_TRISC_REUSE=check"
    ):
        build_trisc("fourth", "constexpr int A = 1;", "", "A")


def test_a_constant_no_trisc_uses_reuses_the_trisc(build_trisc, tmp_path):
    for variant, value in (("first", 1), ("second", 2)):
        build_trisc(
            variant, f"constexpr int A = {value}; // A\nconstexpr int B = 3;", "", "B"
        )
    assert len(list((tmp_path / "artefacts" / "trisc").glob("*.elf"))) == 1


@pytest.mark.parametrize(
    "mode, options, reuse, coverage, reused",
    [
        (BuildMode.PRODUCE, "", "1", CoverageBuild.No, True),
        (BuildMode.DEFAULT, "", "1", CoverageBuild.No, True),
        (BuildMode.CONSUME, "", "1", CoverageBuild.No, False),
        # disable address error as -save-temps macro expansion makes it trigger
        (
            BuildMode.PRODUCE,
            "-save-temps=obj  -Wno-error=address",
            "1",
            CoverageBuild.No,
            False,
        ),
        (BuildMode.PRODUCE, "", "0", CoverageBuild.No, False),
        (BuildMode.PRODUCE, "", "1", CoverageBuild.Yes, False),
    ],
)
def test_reuse_runs_only_where_it_is_on(
    build_trisc, tmp_path, monkeypatch, mode, options, reuse, coverage, reused
):
    monkeypatch.delenv("LLK_OBJ_CACHE", raising=False)
    monkeypatch.setattr(TestConfig, "BUILD_MODE", mode)
    monkeypatch.setattr(TestConfig, "OPTIONS_ALL", options)
    monkeypatch.setenv("LLK_TRISC_REUSE", reuse)
    build_trisc("first", "constexpr int A = 1;", "", "A", coverage=coverage)
    assert any((tmp_path / "artefacts" / "trisc").glob("*.elf")) == reused


def test_an_unknown_reuse_value_fails(build_trisc, monkeypatch):
    monkeypatch.delenv("LLK_OBJ_CACHE", raising=False)
    monkeypatch.setenv("LLK_TRISC_REUSE", "Check")
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError, match="LLK_TRISC_REUSE"
    ):
        build_trisc("first", "constexpr int A = 1;", "", "A", coverage=CoverageBuild.No)
