#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    callstack_provider [--full-callstack] [--gdb-callstack] [--active-eth]

Options:
    --full-callstack   Dump full callstack with all frames. Defaults to dumping only the top frame.
    --gdb-callstack    Dump callstack using GDB client instead of built-in methods.
    --active-eth       Override default behaviour of not dumping callstack for active eth cores if full callstack or gdb callstack is used.

Description:
    Provides callstack extraction functionality for RISC cores on devices.

Owner:
    adjordjevic-TT
"""

from dataclasses import dataclass
import io
import re

from triage import (
    ScriptConfig,
    TTTriageError,
    log_warning,
    log_warning_risc,
    recurse_field,
    triage_field,
    hex_serializer,
    run_script,
    triage_singleton,
)
from dispatcher_data import run as get_dispatcher_data, DispatcherData, DispatcherCoreData
from elfs_cache import run as get_elfs_cache, ElfsCache
from ttexalens.hardware.risc_debug import RiscDebug
from ttexalens.hardware.rocket_core_debug import RocketCoreDebug
from ttexalens.context import Context
from ttexalens.gdb.gdb_server import GdbServer, ServerSocket
from ttexalens.gdb.gdb_client import get_gdb_callstack
from ttexalens.elf import ElfFile
from ttexalens.elf import CallstackEntry, CallstackEntryVariable, DwarfAttributeTag, DwarfDieTag
from ttexalens.tt_exalens_lib import top_callstack, callstack
from ttexalens.umd_device import TimeoutDeviceRegisterError
from utils import WARN
from rich.markup import escape

import socket
import threading
from contextlib import closing
from pathlib import Path

script_config = ScriptConfig(
    data_provider=True,
    depends=["dispatcher_data", "elfs_cache"],
)


# Class for storing callstack and message that should be displayed together
@dataclass
class KernelCallstackWithMessage:
    callstack: list[CallstackEntry]
    message: str | None
    pc: int | None  # None if the PC couldn't be read


def _pc_not_in_range_message(dispatcher_core_data: DispatcherCoreData) -> str:
    msg = "PC was not in range of any provided ELF files."
    if dispatcher_core_data.block_type == "active_eth":
        msg += " Probably context switch occurred and PC is contained in base ERISC firmware."
    if dispatcher_core_data.kernel_lookup_warning:
        msg += "\n" + dispatcher_core_data.kernel_lookup_warning
    return msg


def read_pc(risc_debug: RiscDebug, rewind_pc_for_ebreak: bool, detect_ebreak: bool) -> int:
    """The PC to look up for the core's top frame.

    A core halted on an ebreak reports the instruction after it, which can belong to another line or function:
    Quasar puts nothing after an ebreak, and Wormhole and Blackhole drop their padding in builds with lightweight or
    LLK asserts. So with detect_ebreak, step back to the ebreak the way ttexalens.callstack() does, which also skips
    Rocket cores: their debug module reports the ebreak's own address. rewind_pc_for_ebreak steps back from the PC
    that get_pc() reads, for a caller that has already found the ebreak there.
    """
    if detect_ebreak and not isinstance(risc_debug, RocketCoreDebug):
        try:
            halted_on_ebreak = risc_debug.is_halted() and risc_debug.is_ebreak_hit()
        except TimeoutDeviceRegisterError:
            raise
        except Exception:
            halted_on_ebreak = False  # e.g. a core without debug hardware, whose PC get_pc() still reads
        if halted_on_ebreak:
            return risc_debug.read_gpr(32) - 4
    return risc_debug.get_pc() - (4 if rewind_pc_for_ebreak else 0)


def get_callstack(
    risc_debug: RiscDebug,
    dispatcher_core_data: DispatcherCoreData,
    elfs_cache: ElfsCache,
    full_callstack: bool,
    rewind_pc_for_ebreak: bool,
) -> KernelCallstackWithMessage:
    location = risc_debug.risc_location.location
    risc_name = risc_debug.risc_location.risc_name
    neo_id = risc_debug.risc_location.neo_id
    context = location.device._context
    elfs: list[ElfFile] = [elfs_cache[dispatcher_core_data.firmware_path]]
    offsets: list[int | None] = [None]
    if dispatcher_core_data.kernel_path is not None:
        elfs.append(elfs_cache[dispatcher_core_data.kernel_path])
        offsets.append(dispatcher_core_data.kernel_offset)
    pc: int | None = None
    # Active ethernet cores run their base firmware, whose debug hardware triage leaves alone in the default view
    detect_ebreak = dispatcher_core_data.block_type != "active_eth"
    try:
        if not full_callstack:
            pc = read_pc(risc_debug, rewind_pc_for_ebreak, detect_ebreak)
            try:
                cs = top_callstack(pc, elfs, offsets, context)
                if len(cs) == 0:
                    # The first PC read of a running core sometimes resolves in no ELF, so read it once more
                    first_pc = pc
                    pc = read_pc(risc_debug, rewind_pc_for_ebreak, detect_ebreak)
                    if pc != first_pc:
                        cs = top_callstack(pc, elfs, offsets, context)
                        log_warning_risc(
                            risc_name,
                            location,
                            f"PC 0x{first_pc:08X} was not in range of any provided ELF files, "
                            f"second read 0x{pc:08X} {'was' if len(cs) > 0 else 'was not either'}.",
                            neo_id,
                        )
                error_message = None
                if len(cs) == 0:
                    error_message = _pc_not_in_range_message(dispatcher_core_data)
                return KernelCallstackWithMessage(callstack=cs, message=error_message, pc=pc)
            except TimeoutDeviceRegisterError:
                raise
            except Exception as e:
                return KernelCallstackWithMessage(callstack=[], message=str(e), pc=pc)
        else:
            try:
                cs = callstack(location, elfs, offsets, risc_name, neo_id=neo_id)
                error_message = None
                if len(cs) == 0:
                    error_message = _pc_not_in_range_message(dispatcher_core_data)
                return KernelCallstackWithMessage(
                    callstack=cs, message=error_message, pc=cs[0].pc if len(cs) > 0 else risc_debug.get_pc()
                )
            except TimeoutDeviceRegisterError:
                raise
            except Exception as e:
                error_message = str(e) + " - defaulting to top callstack"
                try:
                    # If full callstack failed, we default to top callstack
                    pc = read_pc(risc_debug, rewind_pc_for_ebreak, detect_ebreak)
                    cs = top_callstack(pc, elfs, offsets, context)
                    if len(cs) == 0:
                        error_message = "\n".join([error_message, _pc_not_in_range_message(dispatcher_core_data)])
                    return KernelCallstackWithMessage(callstack=cs, message=error_message, pc=pc)
                except TimeoutDeviceRegisterError:
                    raise
                except Exception as e:
                    # If top callstack failed too, print both error messages
                    return KernelCallstackWithMessage(callstack=[], message="\n".join([error_message, str(e)]), pc=pc)
    except TimeoutDeviceRegisterError:
        raise
    except Exception as e:
        return KernelCallstackWithMessage(callstack=[], message=str(e), pc=None)


def format_variable_value(var: CallstackEntryVariable) -> str:
    """Text ExaLens prints for one variable, or "?" if the debugger returned no value for it or reading it failed."""
    value, type_die = var.value, var.type
    if value is None:
        return "?"
    try:
        # ExaLens reads uint8_t*/int8_t* as text up to a zero byte, but they point at data, not text:
        # show the address instead of reading up to 64 KiB of it
        if type_die is not None and type_die.tag == DwarfDieTag.pointer_type:
            pointee = type_die.get_dereference_type()
            if pointee is not None and pointee.name in ("unsigned char", "signed char"):
                return str(int.from_bytes(value.read_bytes(), "little"))
        return str(value)
    except TimeoutDeviceRegisterError:
        raise
    except Exception:
        return "?"


def _declared_type(var: CallstackEntryVariable) -> str | None:
    """The variable's type as written in the source (e.g. "uint32_t volatile*"), or None if it can't be named."""
    try:
        # Variables in inlined code keep their type on the original declaration
        origin = var.die.get_die_from_attribute(DwarfAttributeTag.abstract_origin) or var.die
        type_die = origin.get_die_from_attribute(DwarfAttributeTag.type)
        type_name = type_die.get_path() if type_die is not None else None
    except Exception:
        return None
    # ExaLens can't name some types yet (e.g. arrays) and returns "tag (...) at offset ..." for them
    if not type_name or type_name.startswith("tag ("):
        return None
    # Template arguments can be hundreds of characters long; the value still shows the full type
    return re.sub(r"<.*>", "<...>", type_name)


def serialize_variables(variables: list[CallstackEntryVariable], highlight: str = "") -> str:
    """One "- type name = value" line per named variable ("?" if no value); names found in `highlight` are colored."""
    result = ""
    highlighted_words = set(re.findall(r"\w+", highlight))
    for var in variables:
        var_name = var.name
        if not var_name:
            continue
        var_type = _declared_type(var)
        type_prefix = f"{escape(var_type)} " if var_type else ""
        var_value = format_variable_value(var)
        if var_name in highlighted_words:
            serialized = f"- {type_prefix}[info]{escape(var_name)}[/] = [command]{escape(var_value)}[/]\n"
        else:
            serialized = f"- {type_prefix}{escape(var_name)} = {escape(var_value)}\n"
        result += serialized
    return result


def _format_callstack(callstack: list[CallstackEntry]) -> list[str]:
    """Return string representation of the callstack."""
    frame_number_width = len(str(len(callstack) - 1))
    result = []
    cwd = Path.cwd()

    for i, frame in enumerate(callstack):
        line = f"#{i:<{frame_number_width}} "
        if frame.pc is not None:
            line += f"[blue]0x{frame.pc:08X}[/] in "
        if frame.function_name is not None:
            line += f"[yellow]{frame.function_name}[/] () "
        if frame.file_info is not None:
            fi = frame.file_info
            # Convert absolute path to relative path with ./ prefix
            file_path = Path(fi.file)
            try:
                if file_path.is_absolute():
                    rel_path = file_path.relative_to(cwd)
                    display_path = f"./{rel_path}"
                else:
                    display_path = fi.file
            except ValueError:
                # Path is not relative to cwd, keep as is
                display_path = fi.file

            line += f"at [green]{display_path}[/]"
            line += f" [green]{fi.line}[/]"
            line += f"[green]:{fi.column}[/]"
        result.append(line)
    return result


def format_callstack_with_message(callstack_with_message: KernelCallstackWithMessage) -> str:
    """Return string representation of the callstack with optional error message. Adding empty line at the beginning for prettier look."""
    empty_line = ""  # For prettier look

    if callstack_with_message.message is not None:
        return "\n".join(
            [f"[error]{callstack_with_message.message}[/]"] + _format_callstack(callstack_with_message.callstack)
        )
    else:
        return "\n".join([empty_line] + _format_callstack(callstack_with_message.callstack))


@dataclass
class CallstacksData:
    """Callstack data with verbosity levels.

    Level 0: Essential fields (Kernel ID:Name, Go Message, Subdevice, Preload, Waypoint, PC, Callstack)
    Level 1+: Includes all dispatcher core data fields
    """

    # Recurse into dispatcher core data (fields have their own verbose levels)
    dispatcher_core_data: DispatcherCoreData = recurse_field()

    # Always show PC and callstack
    pc: int | None = triage_field("PC", hex_serializer)
    kernel_callstack_with_message: KernelCallstackWithMessage = triage_field(
        "Kernel Callstack", format_callstack_with_message
    )


class CallstackProvider:
    def __init__(
        self,
        dispatcher_data: DispatcherData,
        elfs_cache: ElfsCache,
        full_callstack: bool,
        gdb_callstack: bool,
        gdb_server: GdbServer | None,
        force_active_eth: bool = False,
    ):
        self.dispatcher_data = dispatcher_data
        self.elfs_cache = elfs_cache
        self.full_callstack = full_callstack
        self.gdb_callstack = gdb_callstack
        self.gdb_server = gdb_server
        self.force_active_eth = force_active_eth
        self._callstack_cache: dict[tuple, CallstacksData] = {}
        self.lock = threading.Lock()  # For thread-safe cache access

    def __del__(self):
        # After all callstacks are dumped, stop GDB server if it was started
        if self.gdb_server is not None:
            self.gdb_server.stop()

    def get_cached_callstacks(
        self,
        risc_debug: RiscDebug,
        rewind_pc_for_ebreak: bool = False,
        use_full_callstack: bool | None = None,
        use_gdb_callstack: bool | None = None,
    ) -> CallstacksData:
        full = use_full_callstack if use_full_callstack is not None else self.full_callstack
        gdb = use_gdb_callstack if use_gdb_callstack is not None else self.gdb_callstack

        cache_key = (
            risc_debug.risc_location,
            full,
            gdb,
            rewind_pc_for_ebreak,
        )

        with self.lock:
            if cache_key in self._callstack_cache:
                return self._callstack_cache[cache_key]

        callstacks = self.get_callstacks(
            risc_debug,
            rewind_pc_for_ebreak=rewind_pc_for_ebreak,
            use_full_callstack=use_full_callstack,
            use_gdb_callstack=use_gdb_callstack,
        )

        with self.lock:
            self._callstack_cache[cache_key] = callstacks

        return callstacks

    def get_callstacks(
        self,
        risc_debug: RiscDebug,
        rewind_pc_for_ebreak: bool = False,
        use_full_callstack: bool | None = None,
        use_gdb_callstack: bool | None = None,
    ) -> CallstacksData:
        location = risc_debug.risc_location.location
        risc_name = risc_debug.risc_location.risc_name
        dispatcher_core_data = self.dispatcher_data.get_cached_core_data(risc_debug.risc_location)

        if risc_debug.is_in_reset():
            return CallstacksData(
                dispatcher_core_data=dispatcher_core_data,
                pc=None,
                kernel_callstack_with_message=KernelCallstackWithMessage(
                    callstack=[], message="Core is in reset", pc=None
                ),
            )

        if dispatcher_core_data.block_type == "active_eth" and not self.force_active_eth:
            callstack_with_message = get_callstack(
                risc_debug,
                dispatcher_core_data,
                self.elfs_cache,
                full_callstack=False,
                rewind_pc_for_ebreak=rewind_pc_for_ebreak,
            )
        else:
            if use_gdb_callstack or (use_gdb_callstack is None and self.gdb_callstack):
                if risc_name == "ncrisc":
                    # Cannot attach to NCRISC process due to lack of debug hardware so we are defaulting to top callstack
                    error_message = (
                        "Cannot attach to NCRISC process due to lack of debug hardware - defaulting to top callstack"
                    )
                    # Default to top callstack
                    callstack_with_message = get_callstack(
                        risc_debug,
                        dispatcher_core_data,
                        self.elfs_cache,
                        full_callstack=False,
                        rewind_pc_for_ebreak=rewind_pc_for_ebreak,
                    )
                    # If top callstack failed too, print both error messages
                    callstack_with_message.message = (
                        error_message
                        if callstack_with_message.message is None
                        else "\n".join([error_message, callstack_with_message.message])
                    )
                else:
                    assert self.gdb_server is not None
                    elf_paths: list[str] = [dispatcher_core_data.firmware_path]
                    offsets: list[int | None] = [None]
                    if dispatcher_core_data.kernel_path is not None:
                        elf_paths.append(dispatcher_core_data.kernel_path)
                        offsets.append(dispatcher_core_data.kernel_offset)
                    gdb_callstack = get_gdb_callstack(location, risc_name, elf_paths, offsets, self.gdb_server)
                    callstack_with_message = KernelCallstackWithMessage(
                        callstack=gdb_callstack,
                        message=None,
                        pc=gdb_callstack[0].pc if len(gdb_callstack) > 0 else None,
                    )
                    # If GDB failed to get callstack, surface errors and default to top callstack
                    if len(gdb_callstack) == 0:
                        error_message = ""
                        if isinstance(self.gdb_server.error_stream, io.StringIO):
                            error_message = f"\n  {self.gdb_server.error_stream.getvalue().strip()}"
                            # Clear after read so we don't repeat the same errors next time
                            self.gdb_server.error_stream.seek(0)
                            self.gdb_server.error_stream.truncate(0)
                        # Default to top callstack
                        callstack_with_message = get_callstack(
                            risc_debug,
                            dispatcher_core_data,
                            self.elfs_cache,
                            full_callstack=False,
                            rewind_pc_for_ebreak=rewind_pc_for_ebreak,
                        )
                        # If top callstack failed too, print both error messages
                        callstack_with_message.message = (
                            error_message
                            if callstack_with_message.message is None
                            else "\n".join([error_message, callstack_with_message.message])
                        )

                # If GDB has not recoreded PC we do that ourselves, this also provides PC for NCRISC case
                if len(callstack_with_message.callstack) > 0 and callstack_with_message.callstack[0].pc is None:
                    try:
                        callstack_with_message.pc = (
                            location.device.get_block(location).get_risc_debug(risc_name).get_pc()
                        )
                        callstack_with_message.callstack[0].pc = callstack_with_message.pc
                    except TimeoutDeviceRegisterError:
                        raise
                    except:
                        pass
            else:
                callstack_with_message = get_callstack(
                    risc_debug,
                    dispatcher_core_data,
                    self.elfs_cache,
                    use_full_callstack or (use_full_callstack is None and self.full_callstack),
                    rewind_pc_for_ebreak=rewind_pc_for_ebreak,
                )

        # Create result with dispatcher core data (verbose levels handled in serialization)
        return CallstacksData(
            dispatcher_core_data=dispatcher_core_data,
            pc=callstack_with_message.pc,
            kernel_callstack_with_message=callstack_with_message,
        )


# Global lock for thread-safe port finding
_port_lock = threading.Lock()


def find_available_port() -> int:
    """
    Find an available port for gdb_server in a thread-safe manner.
    Returns:
        An available port number
    """
    try:
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            s.bind(("", 0))  # 0 → OS picks a free port
            s.listen()
            return int(s.getsockname()[1])
    except (socket.error, OSError) as e:
        # If we get here, no port was found
        raise TTTriageError(f"No available port found: {e}")


def start_gdb_server(port: int, context: Context) -> GdbServer:
    """Start GDB server and return it along with an error stream buffer."""
    try:
        server = ServerSocket(port)
        server.start()
        gdb_server = GdbServer(context, server, error_stream=io.StringIO())
        gdb_server.start()
    except TimeoutDeviceRegisterError:
        raise
    except Exception as e:
        raise TTTriageError(f"Failed to start GDB server on port {port}. Error: {e}")

    return gdb_server


@triage_singleton
def run(args, context: Context):
    full_callstack: bool = args["--full-callstack"]
    gdb_callstack: bool = args["--gdb-callstack"]
    active_eth: bool = args["--active-eth"]
    force_active_eth = (full_callstack or gdb_callstack) and active_eth

    if context.devices[0].is_blackhole():
        if full_callstack:
            log_warning(
                "Full callstack is currently disabled for blackhole devices due to https://github.com/tenstorrent/tt-exalens/issues/902"
            )
        if gdb_callstack:
            log_warning(
                "GDB callstack is currently disabled for blackhole devices due to https://github.com/tenstorrent/tt-exalens/issues/902"
            )

    if force_active_eth:
        WARN(
            "Getting full or gdb callstack may break active eth core. Use tt-smi reset to fix. See issue #661 in tt-exalens for more details."
        )

    elfs_cache = get_elfs_cache(args, context)
    dispatcher_data = get_dispatcher_data(args, context)

    gdb_server: GdbServer | None = None
    if gdb_callstack:
        # Locking thread until we start gdb server on available port
        with _port_lock:
            port = find_available_port()
            gdb_server = start_gdb_server(port, context)

    return CallstackProvider(
        dispatcher_data,
        elfs_cache,
        full_callstack,
        gdb_callstack,
        gdb_server,
        force_active_eth,
    )


if __name__ == "__main__":
    run_script()
