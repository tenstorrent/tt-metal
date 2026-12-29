#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    triage [--noc-id=<id>] [--remote-exalens] [--remote-server=<remote-server>] [--remote-port=<remote-port>] [--verbosity=<verbosity>] [--run=<script>]... [--skip-version-check] [--print-script-times] [-v ...] [--disable-colors] [--disable-progress] [--disable-elf-cache] [--print-elf-cache-stats] [--triage-summary-path=<path>] [--llm-output] [--llm-output-path=<path>] [--sqlite-output-path=<path>] [--additional-scripts-directory=<dir>]...

Options:
    --remote-exalens                      Connect to remote exalens server.
    --remote-server=<remote-server>       Specify the remote server to connect to. [default: localhost]
    --remote-port=<remote-port>           Specify the remote server port. [default: 5555]
    --noc-id=<id>                         NOC used for device communication (0/NOC0, 1/NOC1, 2/SYSTEM_NOC, case-insensitive). Defaults to the tt-exalens default.
    --verbosity=<verbosity>               Choose output verbosity. 1: ERROR, 2: WARN, 3: INFO, 4: VERBOSE, 5: DEBUG. [default: 3]
    --run=<script>                        Run specific script(s) by name. If not provided, all scripts will be run. [default: all]
    --skip-version-check                  Do not enforce debugger version check. [default: False]
    --print-script-times                  Print the execution time of each script. [default: False]
    -v                                    Increase verbosity level (can be repeated: -v, -vv, -vvv).
                                          Controls which columns/fields are displayed:
                                          Level 0 (default): Essential fields (Kernel ID:Name, Go Message, Subdevice, Preload, Waypoint, PC, Callstack)
                                          Level 1 (-v): Include detailed dispatcher fields (Firmware/Kernel Path, Host Assigned ID, Kernel Offset, Previous Kernel)
                                          Level 2 (-vv): Include internal debug fields (RD PTR, Base, Offset, Kernel XIP Path)
    --disable-colors                      Disable colored output. [default: False]
    --disable-progress                    Disable progress bars. [default: False]
    --disable-elf-cache                   Re-parse ELF files on every access instead of caching. [default: False]
    --print-elf-cache-stats               Print ELF cache statistics at the end of the run. [default: False]
    --triage-summary-path=<path>          Write a triage summary file to the given path (used by CI for hang reports).
    --llm-output                          Replace Rich tables on the console with a machine-readable report (CSV-formatted tables). Easier and cheaper for LLMs (and grep/CI) to consume. Implies --disable-colors.
    --llm-output-path=<path>              Additionally write the machine-readable report to <path>. Can be combined with --llm-output; without it, Rich output still goes to the console.
    --sqlite-output-path=<path>           Additionally write a SQLite database to <path>, with one table per script that returns non-empty tabular data; reported errors and warnings go to the diagnostics table.
    --additional-scripts-directory=<dir>  Discover triage scripts in <dir> too. Repeat for several directories. Scripts are imported by module name, so file names there must not repeat a file name used in tools/triage.

Description:
    Diagnoses Tenstorrent AI hardware by performing comprehensive health checks on ARC processors, NOC connectivity, L1 memory, and RISC-V cores.
    Identifies running kernels and provides callstack information to troubleshoot failed operations.
    Example use with tt-metal:
        export TT_METAL_HOME=~/work/tt-metal
        ./build_metal.sh --build-programming-examples
        build/programming_examples/matmul_multi_core
        triage

Owner:
    tt-vjovanovic
"""

# Check if tt-exalens is installed
from collections import defaultdict
from enum import Enum
import heapq
import inspect
import os
import shutil
import threading
from time import time
import traceback
import sys
import utils
from collections.abc import Iterable, Sequence
from pathlib import Path
import re


_triage_requirements_path = str(Path(__file__).resolve().parent / "requirements.txt")

try:
    from ttexalens.tt_exalens_init import init_ttexalens, init_ttexalens_remote
    import capnp
except ImportError as e:
    RST = "\033[0m" if utils.should_use_color() else ""
    GREEN = "\033[32m" if utils.should_use_color() else ""  # For instructions
    pip_cmd = "uv pip" if shutil.which("uv") is not None else "pip"
    print(f"Module '{e.name}' not found. Please install requirements by running:")
    print(f"  {GREEN}{pip_cmd} install -r {_triage_requirements_path}{RST}")
    exit(1)

# Import necessary libraries
from copy import deepcopy
from dataclasses import dataclass, field
import importlib
import importlib.metadata as importlib_metadata
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn, TimeRemainingColumn, BarColumn, TextColumn
import sys
from ttexalens.context import Context, to_noc_id
from ttexalens.device import Device
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.hardware.risc_debug import RiscLocation
from ttexalens.elf import ElfVariable
from ttexalens.umd_device import TimeoutDeviceRegisterError
from typing import Any, Callable, Iterable, TypeVar, cast
from types import ModuleType


def _raise_open_file_limit(desired: int = 65536) -> None:
    """
    Raise the open file limit for the current process to the desired value if possible.
    This is necessary to avoid hitting the open file limit when processing many ELF files with the elf cache enabled.
    If the file limit is already at or above the desired value, this function does nothing.
    """
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        new_soft = desired if hard == resource.RLIM_INFINITY else min(desired, hard)
        if new_soft <= soft:
            return
        resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
    except (ImportError, OSError, ValueError) as e:
        utils.WARN(
            f"Failed to raise open file limit: {e}. This may cause issues when processing many ELF files. Consider increasing the limit manually (ulimit -n {desired})."
        )


def _normalize_path(path: str) -> str:
    return os.path.realpath(os.path.expanduser(path))


BUILTIN_SCRIPTS_DIRECTORY = _normalize_path(os.path.dirname(__file__))
DEFAULT_SCRIPTS_DIRECTORIES: tuple[str, ...] = (BUILTIN_SCRIPTS_DIRECTORY,)


class ScriptPriority(Enum):
    LOW = 0
    MEDIUM = 1
    HIGH = 2


@dataclass
class ScriptConfig:
    data_provider: bool = False
    disabled: bool = False
    depends: list[str] = field(default_factory=list)
    priority: ScriptPriority = ScriptPriority.MEDIUM


class ScriptArguments:
    def __init__(self, args: dict[str, Any]):
        self.args = args

    def __getitem__(self, item: str) -> Any:
        return self.args.get(item, None)


# Type variables for the decorator
T = TypeVar("T")


def triage_singleton(run_method: Callable[[ScriptArguments, Context], T], /) -> Callable[[ScriptArguments, Context], T]:
    # Check that run method has two arguments (args, context)
    assert callable(run_method), "run_method must be a callable function."
    signature = inspect.signature(run_method)
    assert (
        len(signature.parameters) == 2 and "args" in signature.parameters and "context" in signature.parameters
    ), "run_method must have two arguments (args, context)."

    # Cache results and exceptions so repeat calls don't re-run on already-failed setup.
    cache: dict[tuple[int, int], tuple[bool, Any]] = {}

    def cache_wrapper(args: ScriptArguments, context: Context) -> T:
        cache_key = (id(args), id(context))
        if cache_key not in cache:
            try:
                cache[cache_key] = (True, run_method(args, context))
            except Exception as e:
                cache[cache_key] = (False, e)
        ok, payload = cache[cache_key]
        if not ok:
            raise payload
        return cast(T, payload)

    return cache_wrapper


# Data serialization
def serialize_collection(items: Iterable[Any], separator: str = ", ") -> str:
    return separator.join(default_serializer(item) for item in items)


def default_serializer(value) -> str:
    """Default serializer for fields."""
    if value is None:
        return "N/A"
    if isinstance(value, Device):
        return str(value.id)
    elif isinstance(value, OnChipCoordinate):
        return value.to_user_str()
    elif isinstance(value, ElfVariable):
        try:
            return serialize_collection(value.as_list())
        except:
            return str(value)
    elif isinstance(value, Iterable) and not isinstance(value, str):
        return serialize_collection(value)
    else:
        return str(value)


def hex_serializer(value: int | None) -> str:
    if value is None:
        return "N/A"
    return hex(value)


def collection_serializer(separator: str):
    def serializer(item):
        return serialize_collection(item, separator)

    return serializer


def triage_field(serialized_name: str | None = None, serializer: Callable[[Any], str] | None = None, verbose: int = 0):
    if serializer is None:
        serializer = default_serializer
    return field(
        metadata={"recurse": False, "serialized_name": serialized_name, "serializer": serializer, "verbose": verbose}
    )


def recurse_field(verbose: int = 0):
    return field(metadata={"recurse": True, "verbose": verbose})


# Module-level flag to control verbose field output
# Level 0 (default): Essential fields for triage
# Level 1 (-v): Include detailed fields
# Level 2 (-vv): Include internal debug fields
_verbose_level = 0


def set_verbose_level(level: int):
    """Set the global verbose level for field serialization."""
    global _verbose_level
    _verbose_level = level


def get_verbose_level() -> int:
    """Get the current verbose level for field serialization."""
    global _verbose_level
    return _verbose_level


@dataclass
class TriageScript:
    name: str
    path: str
    config: ScriptConfig
    module: ModuleType
    run_method: Callable[..., Any]
    documentation: str
    dependency_search_path: list[str] = field(default_factory=list)
    depends: list["TriageScript"] = field(default_factory=list)
    failed: bool = False
    failure_message: str | None = None

    def run(self, args: ScriptArguments, context: Context, log_error: bool = True) -> Any:
        try:
            result = self.run_method(args=args, context=context)
            if self.config.data_provider and result is None:
                if log_error:
                    self.failed = True
                    self.failure_message = "Data provider script did not return any data."
                else:
                    raise TTTriageError("Data provider script did not return any data.")
            return result
        except TimeoutDeviceRegisterError:
            raise
        except (ValueError, TTTriageError) as e:
            # User-facing exceptions: surface the message only, no traceback noise.
            if log_error:
                self.failed = True
                self.failure_message = f"{e}"
                return None
            else:
                raise
        except Exception as e:
            if log_error:
                self.failed = True
                self.failure_message = traceback.format_exc()
                return None
            else:
                raise

    @staticmethod
    def load(script_path: str, scripts_directories: Sequence[str] = DEFAULT_SCRIPTS_DIRECTORIES) -> "TriageScript":
        script_path = os.path.abspath(script_path)
        base_path = os.path.dirname(script_path)
        appended = False
        if not base_path in sys.path:
            sys.path.append(base_path)
            appended = True
        try:
            script_name = os.path.splitext(os.path.basename(script_path))[0]
            script_module = importlib.import_module(script_name)

            # Check that the imported module corresponds to the expected script file.
            module_file = getattr(script_module, "__file__", None)
            if module_file is None or os.path.realpath(module_file) != os.path.realpath(script_path):
                raise ValueError(
                    f"Script {script_path} cannot be imported: module name '{script_name}' already "
                    f"resolves to {module_file}. Rename the script so its file name is unique."
                )

            # Check if script has a configuration. The value comes from a dynamically imported
            # user module, so it may be missing/None at runtime even though the declared type isn't.
            script_config: Any = script_module.script_config
            if script_config is None:
                # This script does not have a configuration, which means it is not tt-triage script, skipping...
                raise ValueError(f"Script {script_path} does not have script_config.")

            # Check if script has a docstring and an owner
            if not script_module.__doc__:
                raise ValueError(f"Script {script_path} must have a docstring, see relevant scripts for examples.\n")

            if not re.search(r"^Owner:\s*\S+", script_module.__doc__, re.MULTILINE):
                raise ValueError(
                    f"Script {script_path} docstring must include an 'Owner:' field with the corresponding owner of the script.\n"
                )

            # Check if script has a run method with two arguments (args and context)
            run_method = script_module.run if hasattr(script_module, "run") and callable(script_module.run) else None
            if run_method is not None:
                signature = inspect.signature(run_method)
                if (
                    len(signature.parameters) != 2
                    or "args" not in signature.parameters
                    or "context" not in signature.parameters
                ):
                    run_method = None
            if run_method is None:
                raise ValueError(
                    f"Script {script_path} does not have a valid run method with two arguments (args, context)."
                )

            search_path = _dedupe_directories([base_path, *scripts_directories])
            triage_script = TriageScript(
                name=os.path.basename(script_path),
                path=script_path,
                config=deepcopy(script_config),
                module=script_module,
                run_method=run_method,
                documentation=script_module.__doc__,
                dependency_search_path=search_path,
            )

            # 'depends' comes from a user-authored module and may be None or contain non-str
            # entries at runtime, so normalize defensively despite the declared list[str] type.
            depends: Any = triage_script.config.depends
            if depends is None:
                # If script does not have dependencies, set it to empty list
                triage_script.config.depends = []
            else:
                normalized = [dep if isinstance(dep, str) and dep.endswith(".py") else f"{dep}.py" for dep in depends]
                resolved_depends = []
                for dep in normalized:
                    candidates = [os.path.join(directory, dep) for directory in search_path]
                    resolved_depends.append(next((c for c in candidates if os.path.exists(c)), candidates[0]))
                triage_script.config.depends = resolved_depends

            return triage_script
        finally:
            if appended:
                sys.path.remove(base_path)

    @staticmethod
    def load_all(
        script_path: str, scripts_directories: Sequence[str] = DEFAULT_SCRIPTS_DIRECTORIES
    ) -> dict[str, "TriageScript"]:
        scripts: dict[str, TriageScript] = {}
        script = TriageScript.load(script_path, scripts_directories)
        scripts[script_path] = script

        # Load all dependencies
        loading: list[tuple[str, TriageScript]] = [(dep, script) for dep in script.config.depends]
        while len(loading) > 0:
            loading_script, required_by = loading.pop(0)
            if loading_script not in scripts:
                if not os.path.exists(loading_script):
                    searched = ", ".join(required_by.dependency_search_path)
                    raise TTTriageError(
                        f"{required_by.name} depends on {os.path.basename(loading_script)}, which does not exist "
                        f"({loading_script}). Bare dependency names are searched for in: {searched}."
                    )
                script = TriageScript.load(loading_script, scripts_directories)
                scripts[loading_script] = script
                loading.extend((dep, script) for dep in script.config.depends)

        # Update dependencies in scripts
        for script in scripts.values():
            for dep in script.config.depends:
                assert dep in scripts, f"Dependency {dep} for script {script.name} not found."
                script.depends.append(scripts[dep])
        return scripts

    @staticmethod
    def discover_all(directories: Sequence[str]) -> dict[str, "TriageScript"]:
        directories = _dedupe_directories(directories)
        scripts: dict[str, TriageScript] = {}
        for directory in directories:
            scripts.update(TriageScript.discover_all_in_directory(directory, directories))
        return scripts

    @staticmethod
    def discover_all_in_directory(
        directory: str, scripts_directories: Sequence[str] = DEFAULT_SCRIPTS_DIRECTORIES
    ) -> dict[str, "TriageScript"]:
        directory = _normalize_path(directory)
        scripts: dict[str, TriageScript] = {}
        for fname in _python_file_names(directory):
            if fname == os.path.basename(__file__):
                continue
            script_path = os.path.join(directory, fname)
            try:
                triage_script = TriageScript.load(script_path, scripts_directories)
                if triage_script.config.disabled:
                    continue
            except (Exception, SystemExit) as e:
                utils.VERBOSE(f"Skipping {script_path}: {type(e).__name__}: {e}")
                continue
            scripts[script_path] = triage_script
        return scripts


def resolve_execution_order(scripts: dict[str, TriageScript]) -> list[TriageScript]:
    # Build script dependents graph and script missing dependencies map
    script_dependents = defaultdict(list)  # dep_path -> list of scripts depending on it
    script_missing_dependencies = defaultdict(int)  # script_path -> number of unmet dependencies

    for path, script in scripts.items():
        script_missing_dependencies[path] = len(script.config.depends)
        for dep in script.config.depends:
            script_dependents[dep].append(path)

    # Min-heap for runnable scripts: (-priority, script name, script object)
    # Negative priority because heapq is a min-heap
    heap: list[tuple[int, str, TriageScript]] = []

    # Initialize heap with scripts with in-degree 0 (no unmet dependencies)
    for path, script in scripts.items():
        if script_missing_dependencies[path] == 0:
            heapq.heappush(heap, (-script.config.priority.value, path, script))

    result = []

    while heap:
        # Pop the highest priority ready script
        _, path, script = heapq.heappop(heap)
        result.append(script)

        # Decrease in-degree of dependent scripts
        for dep_path in script_dependents[path]:
            script_missing_dependencies[dep_path] -= 1
            if script_missing_dependencies[dep_path] == 0:
                dep_script = scripts[dep_path]
                heapq.heappush(heap, (-dep_script.config.priority.value, dep_path, dep_script))

    # If some scripts remain with non-zero in-degree, we have a cycle
    if len(result) != len(scripts):
        remaining_scripts = set(scripts.keys()) - {s.path for s in result}
        raise ValueError(
            f"Bad dependency detected in scripts: {', '.join(remaining_scripts)}\n"
            f"  Circular dependency, dependency on disabled or non-existing script is not allowed.\n"
            f"  Please check if all dependencies are met and scripts are enabled."
        )

    return result


# Purposely uninitialized global console object to ensure proper initialization only once later
console: Console | None = None
progress_disabled: bool = False


def init_console_and_verbosity(args: ScriptArguments) -> None:
    global console
    global progress_disabled

    if console is not None:
        return

    # When redirecting to file (or a zero-width pty), use a larger width to avoid wrapping;
    # in a real terminal let Rich auto-detect. Higher verbosity also uses the larger width.
    width = (
        None
        if sys.stdout.isatty() and os.get_terminal_size(sys.stdout.fileno()).columns > 0 and _verbose_level == 0
        else 10000
    )
    # --llm-output implies no colors: non-table console output (status lines,
    # warnings) needs to stay plain text for cheap LLM consumption.
    disable_colors = bool(args["--disable-colors"]) or bool(args["--llm-output"])
    console = Console(theme=utils.create_console_theme(disable_colors), highlight=False, width=width)
    progress_disabled = bool(args["--disable-progress"]) or bool(args["--llm-output"])

    # Set verbose level from -v count (controls which columns are displayed)
    verbose_level = args["-v"] or 0
    set_verbose_level(verbose_level)

    # Setting verbosity level
    try:
        verbosity = int(args["--verbosity"])
        utils.Verbosity.set(verbosity)
    except:
        utils.WARN("Verbosity level must be an integer. Falling back to default value.")
    utils.VERBOSE(f"Verbosity level: {utils.Verbosity.get().name} ({utils.Verbosity.get().value})")


def create_progress() -> Progress:
    global console
    global progress_disabled

    return Progress(
        SpinnerColumn(),
        TimeElapsedColumn(),
        BarColumn(),
        TimeRemainingColumn(),
        TextColumn("[progress.tasks]{task.completed}/{task.total}[/] [progress.description]{task.description}[/]"),
        console=console,
        transient=True,
        disable=progress_disabled,
    )


def _dedupe_directories(directories: Sequence[str]) -> list[str]:
    deduped: list[str] = []
    for directory in directories:
        resolved = _normalize_path(directory)
        if resolved not in deduped:
            deduped.append(resolved)
    return deduped


def _python_file_names(directory: str) -> list[str]:
    return sorted(f for f in os.listdir(directory) if f.endswith(".py") and f != "__init__.py")


def _warn_on_shadowed_module_names(directories: Sequence[str]) -> None:
    owner = {fname: BUILTIN_SCRIPTS_DIRECTORY for fname in _python_file_names(BUILTIN_SCRIPTS_DIRECTORY)}
    for directory in directories:
        shadowed = []
        for fname in _python_file_names(directory):
            if fname in owner:
                shadowed.append(f"{fname} (also in {owner[fname]})")
            else:
                owner[fname] = directory
        if shadowed:
            utils.WARN(
                f"{directory}: {', '.join(shadowed)}. Everything is imported by module name, so only the "
                f"first copy is ever used. Rename them to keep them usable."
            )


def resolve_scripts_directories(args: ScriptArguments) -> list[str]:
    requested: list[str] = args["--additional-scripts-directory"] or []
    for directory in requested:
        if not directory:
            raise TTTriageError("--additional-scripts-directory was given an empty value.")
        if not os.path.isdir(_normalize_path(directory)):
            raise TTTriageError(f"--additional-scripts-directory {directory} is not a directory.")

    # Built-in directory first, so it wins every lookup and naming it with the flag is a no-op.
    directories = _dedupe_directories([BUILTIN_SCRIPTS_DIRECTORY, *requested])

    # Everything except the built-in directory, which is importable already.
    additional = directories[1:]
    _warn_on_shadowed_module_names(additional)
    for directory in additional:
        if directory not in sys.path:
            sys.path.append(directory)
    return directories


def process_arguments(args: ScriptArguments) -> None:
    init_console_and_verbosity(args)
    _raise_open_file_limit()


def parse_arguments(
    scripts: dict[str, TriageScript] = {},
    script_path: str | None = None,
    argv: list[str] | None = None,
    only_triage_script_args=False,
) -> ScriptArguments:
    # docopt's typeshed stub only exposes the public docopt() function, but these internal
    # parser symbols exist at runtime. Ignore the stub gaps for both checkers.
    from docopt import (  # type: ignore[attr-defined]
        parse_defaults,  # pyright: ignore[reportAttributeAccessIssue]
        parse_pattern,  # pyright: ignore[reportAttributeAccessIssue]
        formal_usage,  # pyright: ignore[reportAttributeAccessIssue]
        printable_usage,
        parse_argv,  # pyright: ignore[reportAttributeAccessIssue]
        Required,  # pyright: ignore[reportAttributeAccessIssue]
        TokenStream,  # pyright: ignore[reportAttributeAccessIssue]
        DocoptExit,
        Option,  # pyright: ignore[reportAttributeAccessIssue]
        AnyOptions,  # pyright: ignore[reportAttributeAccessIssue]
    )
    import sys

    docs: dict[str, str] = {}
    assert __doc__ is not None, "Help message must be provided in the script docstring."
    my_name = os.path.splitext(os.path.basename(__file__))[0]
    docs[my_name] = __doc__
    for script in scripts.values():
        docs[script.name] = script.documentation

    combined_options = []
    combined_pattern = Required(*[Required(*[])])

    for script_name, doc in docs.items():
        try:
            script_options = parse_defaults(doc)
            combined_options.extend(script_options)

            usage = printable_usage(doc)
            pattern = parse_pattern(formal_usage(usage), script_options)
            combined_pattern.children[0].children.extend(pattern.children[0].children)
        except BaseException as e:
            utils.ERROR(f"Error parsing arguments for script {script_name}: {e}")
            continue

    # Deduplicate options if some scripts define the same option
    seen_options: set[str | None] = set()
    unique_options = []
    for opt in combined_options:
        key = opt.long or opt.short
        if key not in seen_options:
            seen_options.add(key)
            unique_options.append(opt)

    if argv is None:
        argv = sys.argv[1:]
    parsed_argv = parse_argv(TokenStream(argv, DocoptExit), list(unique_options), options_first=False)
    pattern_options = set(combined_pattern.flat(Option))
    for ao in combined_pattern.flat(AnyOptions):
        ao.children = list(set(unique_options) - pattern_options)
    matched, left, collected = combined_pattern.fix().match(parsed_argv)
    if only_triage_script_args or (matched and left == []):
        arguments = ScriptArguments(dict((a.name, a.value) for a in (combined_pattern.flat() + collected)))
        process_arguments(arguments)
        return arguments

    detailed_help = any([a.name == "--help" or a.name == "-h" or a.name == "/?" for a in left])
    doc = __doc__ if script_path is None else scripts[script_path].documentation
    if detailed_help:
        help_message = doc
        if script_path is None:
            help_message += "\n\nYou can also use arguments of available scripts:\n"
        else:
            help_message += "\n\nYou can also use arguments of dependent scripts:\n"
        for script in scripts.values():
            if script.path != script_path:
                script_options = parse_defaults(script.documentation)
                if len(script_options) > 0:
                    help_message += f"\n{script.documentation}\n"
        print(help_message)
        sys.exit(0)
    else:
        help_message = printable_usage(doc)
        for script in scripts.values():
            if script.path != script_path:
                script_options = parse_defaults(script.documentation)
                if len(script_options) > 0:
                    usage = printable_usage(script.documentation)
                    help_message += " " + " ".join(usage.split()[2:])

    DocoptExit.usage = help_message
    raise DocoptExit()


class CheckType(Enum):
    ERROR = "error"
    WARNING = "warning"


@dataclass
class CheckEntry:
    message: str
    type: CheckType
    device: Device | None = None
    location: OnChipCoordinate | None = None
    risc_name: str | None = None

    @property
    def device_id(self) -> int | None:
        return self.device.id if self.device is not None else None

    @property
    def location_str(self) -> str | None:
        return self.location.to_user_str() if self.location is not None else None

    @property
    def block_type(self) -> str | None:
        return self.location.noc_block.block_type if self.location is not None else None

    @property
    def formatted_message(self) -> str:
        prefix = ""
        if self.device is not None:
            prefix += f"Device {self.device.id}: "
        if self.location is not None:
            prefix += f"{self.block_type} [{self.location_str}]: "
        if self.risc_name is not None:
            prefix += f"{self.risc_name}: "
        return f"{prefix}{self.message}"


CHECKS_LOCK = threading.Lock()
CHECKS: list[CheckEntry] = []


def log_entry(entry: CheckEntry) -> None:
    with CHECKS_LOCK:
        CHECKS.append(entry)


def log_check(success: bool, message: str) -> None:
    if not success:
        log_entry(CheckEntry(message=message, type=CheckType.ERROR))


def log_check_device(device: Device, success: bool, message: str) -> None:
    if not success:
        log_entry(CheckEntry(message=message, type=CheckType.ERROR, device=device))


def log_check_location(location: OnChipCoordinate, success: bool, message: str) -> None:
    if not success:
        log_entry(CheckEntry(message=message, type=CheckType.ERROR, device=location.device, location=location))


def risc_display_name(risc_location: RiscLocation) -> str:
    """Name a core for output: "trisc0", or "trisc0 (NEO 2)" where the name repeats per NEO."""
    neo = f" (NEO {risc_location.neo_id})" if risc_location.neo_id is not None else ""
    return f"{risc_location.risc_name}{neo}"


def log_check_risc(risc_name: str, location: OnChipCoordinate, success: bool, message: str) -> None:
    if not success:
        log_entry(
            CheckEntry(
                message=message,
                type=CheckType.ERROR,
                device=location.device,
                location=location,
                risc_name=risc_name,
            )
        )


def log_warning(message: str) -> None:
    log_entry(CheckEntry(message=message, type=CheckType.WARNING))


def log_warning_device(device: Device, message: str) -> None:
    log_entry(CheckEntry(message=message, type=CheckType.WARNING, device=device))


def log_warning_location(location: OnChipCoordinate, message: str) -> None:
    log_entry(CheckEntry(message=message, type=CheckType.WARNING, device=location.device, location=location))


def log_warning_risc(risc_name: str, location: OnChipCoordinate, message: str) -> None:
    log_entry(
        CheckEntry(
            message=message,
            type=CheckType.WARNING,
            device=location.device,
            location=location,
            risc_name=risc_name,
        )
    )


_output_serializer: Any = None
_output_serializer_initialized = False


def get_output_serializer() -> Any:
    """Return the active serializer, defaulting to a Rich-console one on first use."""
    global _output_serializer
    if _output_serializer is None:
        from serializers import ConsoleSink, RichSerializer

        _output_serializer = RichSerializer(ConsoleSink(console), utils, get_verbose_level)
    return _output_serializer


def set_output_serializer(serializer: Any) -> None:
    global _output_serializer
    _output_serializer = serializer


def init_output_serializer(args: ScriptArguments) -> None:
    """Build the active serializer(s) based on CLI args.

    Combinations:
      neither flag                      -> RichSerializer on the console
      --llm-output                      -> CsvSerializer on the console (replaces Rich)
      --llm-output-path=<path>          -> Rich on console + CsvSerializer to file
      --llm-output --llm-output-path=.. -> CsvSerializer on console + CsvSerializer to file

    Builds once per process. `main()` calls this, and so does every
    `run_script()`, so without the guard a `--run=` invocation would rebuild the
    back ends per script - reopening `FileSink` with mode "w" and truncating the
    report down to the last script alone.
    """
    global _output_serializer_initialized
    if _output_serializer_initialized:
        return
    _output_serializer_initialized = True

    from serializers import ConsoleSink, CsvSerializer, FileSink, MultiSerializer, RichSerializer

    console_sink = ConsoleSink(console)
    serializers: list[Any] = []

    if args["--llm-output"]:
        serializers.append(CsvSerializer(console_sink, get_verbose_level))
    else:
        serializers.append(RichSerializer(console_sink, utils, get_verbose_level))

    csv_path = utils.safe_path(args["--llm-output-path"])
    if csv_path:
        try:
            file_sink = FileSink(csv_path)
            serializers.append(CsvSerializer(file_sink, get_verbose_level))
        except OSError as e:
            utils.WARN(f"Failed to open --llm-output-path={csv_path!r}: {e}. File output will be skipped.")

    sqlite_path = utils.safe_path(args["--sqlite-output-path"])
    if sqlite_path:
        try:
            from sqlite_serializer import SqliteSerializer

            serializers.append(SqliteSerializer(sqlite_path))
        except Exception as e:
            utils.WARN(f"Failed to open --sqlite-output-path={sqlite_path!r}: {e}. SQLite output will be skipped.")

    set_output_serializer(serializers[0] if len(serializers) == 1 else MultiSerializer(serializers))


def serialize_result(script: TriageScript | None, result, execution_time: str = ""):
    global CHECKS
    with CHECKS_LOCK:
        checks = CHECKS
        CHECKS = []
    get_output_serializer().emit(
        script_name=script.name if script is not None else None,
        execution_time=execution_time,
        result=result,
        checks=checks,
        script_failed=script.failed if script is not None else False,
        failure_message=script.failure_message if script is not None else None,
        documentation=script.documentation if script is not None else None,
    )


def record_diagnostics(script: TriageScript) -> None:
    global CHECKS
    with CHECKS_LOCK:
        checks = CHECKS
        CHECKS = []
    get_output_serializer().record_diagnostics(
        script_name=script.name,
        checks=checks,
        script_failed=script.failed,
        failure_message=script.failure_message,
    )


def _enforce_dependencies(args: ScriptArguments) -> None:
    """Enforce approved `ttexalens` version unless skipped.

    Reads the `tt-exalens` requirement from `requirements.txt` in the same
    directory as this script. Compares the specifier to the installed
    `tt-exalens` version and exits on mismatch unless `--skip-version-check`
    is provided. If the requirement is missing or the file is unreadable, a
    warning is printed and the check is skipped.
    """
    from packaging.requirements import Requirement
    from packaging.version import Version

    try:
        skip_check = bool(args["--skip-version-check"])
    except Exception:
        skip_check = False

    try:
        with open(_triage_requirements_path, "r", encoding="utf-8") as f:
            req_lines = f.read().splitlines()
    except FileNotFoundError:
        utils.WARN(
            f"requirements.txt not found. Skipping debugger version check. Expected at: {_triage_requirements_path}"
        )
        return
    except Exception as e:
        utils.WARN(f"Failed to read requirements.txt: {e}. Skipping debugger version check.")
        return

    # Find the tt-exalens requirement line
    tt_exalens_req = None
    for line in req_lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            req = Requirement(line)
            if re.sub(r"[-_]", "-", req.name).lower() == "tt-exalens":
                tt_exalens_req = req
                break
        except Exception:
            continue

    if tt_exalens_req is None:
        utils.WARN(
            f"tt-exalens not found in requirements.txt ({_triage_requirements_path}). Skipping debugger version check."
        )
        return

    # Get installed version
    try:
        installed_version_str = importlib_metadata.version("tt-exalens")
        installed_version = Version(installed_version_str)
        utils.DEBUG(f"Installed tt-exalens version: {installed_version_str}")
    except importlib_metadata.PackageNotFoundError:
        pip_cmd = "uv pip" if shutil.which("uv") is not None else "pip"
        install_cmd = f"{pip_cmd} install -r {_triage_requirements_path}"
        utils.WARN(f"Required debugger component is not installed. Please run: {install_cmd}")
        if console is not None:
            console.print("Module 'tt-exalens' not found. Please install tt-exalens by running:")
            console.print(f"  [command]{install_cmd}[/]")
        else:
            print("Module 'tt-exalens' not found. Please install tt-exalens by running:")
            print(f"  {install_cmd}")
        sys.exit(1)

    # Check if installed version satisfies the requirement
    if installed_version not in tt_exalens_req.specifier:
        pip_cmd = "uv pip" if shutil.which("uv") is not None else "pip"
        install_cmd = f"{pip_cmd} install -r {_triage_requirements_path}"
        message = f"Debugger version mismatch.\n  Installed: {installed_version_str}\n  Required:  {tt_exalens_req}"
        if skip_check:
            utils.WARN(message)
            utils.WARN("Proceeding due to --skip-version-check")
        elif console is not None:
            console.print(message)
            console.print("Please install tt-exalens by running:")
            console.print(f"  [command]{install_cmd}[/]")
            console.print("Or disable this check by running with [command]--skip-version-check[/] argument.")
            sys.exit(1)
        else:
            print(message)
            print("Please install tt-exalens by running:")
            print(f"  {install_cmd}")
            print("Or disable this check by running with --skip-version-check argument.")
            sys.exit(1)


def _patch_risc_debug() -> None:
    """
    Blackhole and Wormhole HW bug: HALT → READ/WRITE → CONTINUE breaks cores.
    This patches both risc_debug and debug_hardware instances so that
    cont() is a no-op and ensure_halted() only halts, never continues.

    Also patches halt() to record which cores triage halted, so that
    check_broken_components can verify they are still halted at the end.

    More info at tt-exalens:#908
    """

    from ttexalens.exceptions import RestrictedMemoryAccessError
    from ttexalens.hardware.baby_risc_debug import BabyRiscDebugHardware
    from ttexalens.memory_access import create_l1_memory_access
    from triage_session import get_triage_session, is_affected_by_cont_bug

    original_hw_cont = BabyRiscDebugHardware.cont
    original_hw_continue_without_debug = BabyRiscDebugHardware.continue_without_debug
    original_hw_halt = BabyRiscDebugHardware.halt

    # Intentional runtime monkey-patching of a third-party class to work around a HW bug.
    BabyRiscDebugHardware.cont = (  # type: ignore[method-assign]
        lambda self: None if is_affected_by_cont_bug(self.risc_info.noc_block.device) else original_hw_cont(self)
    )
    BabyRiscDebugHardware.continue_without_debug = (  # type: ignore[method-assign]
        lambda self: None
        if is_affected_by_cont_bug(self.risc_info.noc_block.device)
        else original_hw_continue_without_debug(self)
    )

    fence_mask = 0x707F
    fence_match = 0x000F  # pause is a fence too

    def patched_halt(self):
        session = get_triage_session()
        risc_location = RiscLocation(self.risc_info.noc_block.location, self.risc_info.neo_id, self.risc_info.risc_name)
        already_halted_by_triage = session.is_halted_core(risc_location)
        if not already_halted_by_triage:
            original_hw_halt(self)
            session.add_halted_core(risc_location)
            if self.risc_info.noc_block.device.is_blackhole():
                # A Blackhole core halted right after a fence (or pause) wedges on a debug memory read: tt-exalens#1332
                risc_debug = self.risc_info.noc_block.get_risc_debug(self.risc_info.risc_name, self.risc_info.neo_id)
                l1_mem_access = create_l1_memory_access(self.risc_info.noc_block.location)
                instruction = bytearray(4)
                for _ in range(4):
                    try:
                        l1_mem_access.read(risc_debug.get_pc() - 4, instruction)
                    except RestrictedMemoryAccessError:
                        break
                    # Keep stepping while the instruction before the PC is a fence or pause
                    if int.from_bytes(instruction, "little") & fence_mask != fence_match:
                        break
                    risc_debug.step()

    BabyRiscDebugHardware.halt = patched_halt  # type: ignore[method-assign]


# Blackhole TRISC clock gaters: bits 10-12 of RISCV_DEBUG_REG_CG_CTRL_EN, which the chip's firmware sets along with
# every other gater (0xFFFFFFFF). tt-metal's firmware parks idle TRISC1 and TRISC2 on their PC buffers, so these
# gaters stop their clocks, and the debug interface never completes a request to a core whose clock is stopped
# (tt-isa-documentation Blackhole DebugInterface.md, "Clock gating").
_CG_CTRL_EN_ALL_GATERS = 0xFFFFFFFF
_CG_CTRL_EN_TRISC_GATERS = 0b111 << 10


def _ungate_trisc_clocks(context: Context) -> None:
    """
    Turns the TRISC clock gaters off on every Blackhole Tensix tile, so the debug interface reaches parked TRISCs for
    the rest of triage. A plain write of the firmware's value without those bits, not a read-modify-write. The gaters
    stay off until the chip is reset, which costs only power on a device being triaged.
    """
    for device in context.devices.values():
        if not device.is_blackhole():
            continue
        for location in device.get_block_locations("functional_workers"):
            register_store = device.get_block(location).get_register_store()
            address = register_store.get_register_noc_address("RISCV_DEBUG_REG_CG_CTRL_EN")
            assert address is not None, "RISCV_DEBUG_REG_CG_CTRL_EN has no NOC address"
            location.noc_write32(address, _CG_CTRL_EN_ALL_GATERS & ~_CG_CTRL_EN_TRISC_GATERS)


def _init_ttexalens(args: ScriptArguments) -> Context:
    """Initialize the ttexalens context."""
    if args["--remote-exalens"]:
        context = init_ttexalens_remote(ip_address=args["--remote-server"], port=args["--remote-port"])
    else:
        if args["--noc-id"]:
            context = init_ttexalens(noc_id=to_noc_id(args["--noc-id"]))
        else:
            context = init_ttexalens()

    _patch_risc_debug()
    _ungate_trisc_clocks(context)
    return context


def run_script(
    script_path: str | None = None,
    args: ScriptArguments | None = None,
    context: Context | None = None,
    argv: list[str] | None = None,
    return_result: bool = False,
    scripts_directories: Sequence[str] | None = None,
) -> Any:
    force_exit = False

    if scripts_directories is None:
        scripts_directories = resolve_scripts_directories(
            args if args is not None else parse_arguments(only_triage_script_args=True, argv=argv)
        )

    # Resolve script path
    if script_path is None:
        # Check if previous call on callstack is a TriageScript
        stack = inspect.stack()
        if len(stack) < 2:
            raise ValueError("No script path provided and no caller found in callstack.")
        script_path = stack[1].filename
        force_exit = True
    else:
        if not script_path.endswith(".py"):
            script_path = script_path + ".py"
        if os.path.isabs(script_path):
            candidates = [script_path]
        else:
            candidates = [os.path.join(directory, script_path) for directory in scripts_directories]
        found = next((os.path.abspath(c) for c in candidates if os.path.exists(c)), None)
        if found is None:
            searched = ", ".join(os.path.abspath(c) for c in candidates)
            raise FileNotFoundError(f"Script {script_path} does not exist. Looked in: {searched}.")
        script_path = found

    # Add script path to list of directories
    scripts_directories = _dedupe_directories([*scripts_directories, os.path.dirname(script_path)])

    # Load script and its dependencies (drives execution order).
    scripts = TriageScript.load_all(script_path, scripts_directories)

    # Find execution order of scripts
    script_queue = resolve_execution_order(scripts)

    # Parse arguments using every script's options
    if args is None:
        all_scripts = TriageScript.discover_all(scripts_directories)
        # Ensure the target and its deps are present even if discovery missed them somehow.
        for path, script in scripts.items():
            all_scripts.setdefault(path, script)
        args = parse_arguments(all_scripts, script_path, argv)

    # Initialize context if not provided
    if context is None:
        _enforce_dependencies(args)
        context = _init_ttexalens(args)

    # Run scripts in order
    result: Any = None
    for script in script_queue:
        if not all(not dep.failed for dep in script.depends):
            raise TTTriageError(f"{script.name}: Cannot run script due to failed dependencies.")
        else:
            result = script.run(args=args, context=context, log_error=False)
            if script.config.data_provider and result is None:
                raise TTTriageError(f"{script.name}: Data provider script did not return any data.")
    result_script = scripts[script_path] if script_path in scripts else None
    if return_result:
        return result
    init_output_serializer(args)
    serialize_result(result_script, result)

    if force_exit:
        get_output_serializer().close()
        # Remove nanobind leak check to avoid false positives on exit
        os._exit(0)


class TTTriageError(Exception):
    """Base class for TT Triage errors."""

    pass


def _build_triage_summary(script_queue: list[TriageScript]) -> str:
    summary_lines = []
    for script in script_queue:
        if script.failed:
            summary_lines.append(f"{script.name}: FAIL - {script.failure_message or 'unknown error'}")
        elif not script.config.data_provider:
            summary_lines.append(f"{script.name}: pass")
    return "\n".join(summary_lines) if summary_lines else "No triage scripts executed."


def main():
    triage_start = time()

    # Parse only tt-triage script arguments first to initialize logging and console
    bootstrap_args = parse_arguments(only_triage_script_args=True)

    # Read before discovery: this is the full set of directories that gets discovered.
    scripts_directories = resolve_scripts_directories(bootstrap_args)

    # To avoid multiple imports of this script, we add it to sys.modules
    my_name = os.path.splitext(os.path.basename(__file__))[0]
    if my_name not in sys.modules:
        sys.modules[my_name] = sys.modules["__main__"]

    # Load tt-triage scripts
    # TODO: do we need to check for subdirectories?
    scripts = TriageScript.discover_all(scripts_directories)

    # Resolve dependencies
    for script in scripts.values():
        for dep in script.config.depends:
            if dep in scripts:
                script.depends.append(scripts[dep])
            else:
                searched = ", ".join(script.dependency_search_path)
                utils.ERROR(f"Dependency {dep} for script {script.name} not found (searched {searched}).")
                script.failed = True
                script.failure_message = f"Dependency {dep} not found."

    # Find dependency graph of script execution
    script_queue = resolve_execution_order(scripts)

    # Parse common command line arguments
    args = parse_arguments(scripts)

    init_output_serializer(args)

    # Enforce debugger dependencies, then initialize
    _enforce_dependencies(args)
    context = _init_ttexalens(args)

    with create_progress() as progress:
        scripts_task = progress.add_task("Script execution", total=len(script_queue))

        # Check if we should run specific scripts
        if args["--run"] is not None and (len(args["--run"]) != 1 or args["--run"][0] != "all"):
            progress.update(scripts_task, total=len(args["--run"]))
            for script_name in args["--run"]:
                progress.update(scripts_task, description=f"Running {script_name}")
                run_script(script_name, args, context, scripts_directories=scripts_directories)
                progress.advance(scripts_task)
        else:
            # Execute all scripts
            triage_init_end = time()
            if args["--print-script-times"]:
                utils.INFO(f"Triage initialization time: {triage_init_end - triage_start:.2f}s")
            total_time = triage_init_end - triage_start
            serialization_time = 0.0
            progress.update(scripts_task, total=len(script_queue))
            for script in script_queue:
                progress.update(scripts_task, description=f"Running {script.name}")
                if not all(not dep.failed for dep in script.depends):
                    # A dependency failed (or was itself skipped); surface the skip
                    failed_deps = ", ".join(dep.name for dep in script.depends if dep.failed)
                    script.failed = True
                    script.failure_message = f"Skipped: dependency {failed_deps} failed."
                    print()
                    utils.INFO(f"{script.name}:")
                    utils.WARN(f"  Skipping: dependency {failed_deps} failed")
                    record_diagnostics(script)
                else:
                    start_time = time()
                    result = script.run(args=args, context=context)
                    end_time = time()
                    total_time += end_time - start_time
                    execution_time = f" [{end_time - start_time:.2f}s]" if args["--print-script-times"] else ""
                    if script.config.data_provider:
                        if result is None:
                            print()
                            utils.INFO(f"{script.name}{execution_time}:")
                            if script.failure_message is not None:
                                utils.ERROR(f"  Data provider script failed: {script.failure_message}")
                            else:
                                utils.ERROR(f"  Data provider script did not return any data.")
                        elif execution_time:
                            print()
                            utils.INFO(f"{script.name}{execution_time}:")
                            utils.INFO("  pass")
                        record_diagnostics(script)
                    else:
                        start_time = time()
                        serialize_result(script, result, execution_time)
                        end_time = time()
                        total_time += end_time - start_time
                        serialization_time += end_time - start_time
                progress.advance(scripts_task)
            if args["--print-script-times"]:
                print()
                utils.INFO(f"Total serialization time: {serialization_time:.2f}s")
                utils.INFO(f"Total execution time: {total_time:.2f}s")
        progress.remove_task(scripts_task)

    triage_summary_path = utils.safe_path(args["--triage-summary-path"])
    if triage_summary_path:
        try:
            os.makedirs(os.path.dirname(triage_summary_path), exist_ok=True)
            with open(triage_summary_path, "w") as f:
                f.write(_build_triage_summary(script_queue))
            utils.INFO(f"Triage summary written to {triage_summary_path}")
        except Exception as e:
            utils.WARN(f"Failed to write triage summary: {e}")

    if args["--print-elf-cache-stats"]:
        from elfs_cache import run as get_elfs_cache

        get_elfs_cache(args, context).log_stats()

    get_output_serializer().close()

    # Remove nanobind leak check to avoid false positives on exit
    os._exit(0)


if __name__ == "__main__":
    main()
