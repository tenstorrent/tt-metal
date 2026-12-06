# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

from helpers.chip_architecture import ChipArchitecture
from helpers.llk_params import (
    DestSync,
    GoldenType,
    ReduceDimension,
    Tilize,
)
from helpers.tile_shape import TileShape

from .arch_common import fpu_common, pack_common, unpack_common
from .base_fpu import Fpu
from .base_sfpu import Sfpu
from .base_unpacker import Unpacker
from .fpu_node import FpuNode
from .golden.executor import GoldenExecutor
from .pack_node import PackNode
from .pipeline_plan import PlannedBlock
from .sfpu_node import SfpuNode

if TYPE_CHECKING:
    from .fuser_config import GlobalConfig


@dataclass
class L1Operation:
    math_nodes: List[Union[FpuNode, SfpuNode]]
    pack_nodes: List[Union[PackNode, SfpuNode]]
    max_output_dimensions: Tuple[int, int]
    tile_shape: TileShape
    stage_id: int = field(default=0, init=False)
    needs_pack_sync: bool = field(default=False, init=False)
    has_pack_consumer: bool = field(default=False, init=False)
    dest_sync: DestSync = DestSync.Half
    bh_tilize: Tilize = Tilize.No

    def __post_init__(self):
        nodes = self.math_nodes + self.pack_nodes
        self.block_tiles_x = max(node.block_tiles_x for node in nodes)
        self.block_tiles_y = max(node.block_tiles_y for node in nodes)

    @property
    def reduce_dim(self) -> Optional[ReduceDimension]:
        for node in self.math_nodes:
            if isinstance(node, FpuNode) and hasattr(node.fpu, "reduce_dim"):
                return node.fpu.reduce_dim
        return None

    @property
    def custom_op(self) -> bool:
        return any(
            node.index_spec is not None for node in self.math_nodes + self.pack_nodes
        )

    def _get_pack_nodes(self) -> List[PackNode]:
        return [pn for pn in self.pack_nodes if isinstance(pn, PackNode)]

    def get_unpackers(self) -> List[Unpacker]:
        unpackers: List[Unpacker] = []
        for node in self.math_nodes:
            if isinstance(node, FpuNode) and node.unpacker is not None:
                unpackers.append(node.unpacker)
        return unpackers

    def get_math_units(self) -> List[Union[Fpu, Sfpu]]:
        math_units = []
        for node in self.math_nodes:
            if isinstance(node, FpuNode):
                math_units.append(node.fpu)
            elif isinstance(node, SfpuNode):
                math_units.append(node.sfpu)
        return math_units

    def _all_same_operand_formats(self, ops: List[FpuNode]) -> bool:
        def signature(op: FpuNode):
            return (
                tuple(
                    (
                        (src.data_format, src.tile_shape.tile_dims)
                        if src is not None
                        else None
                    )
                    for src in (op.src_a, op.src_b)
                ),
                type(op.unpacker),
                getattr(op.unpacker, "reverse_operands", False),
                op.reuse_dest,
                op.unpack_to_dest,
            )

        return len({signature(op) for op in ops}) <= 1

    @staticmethod
    def _same_per_block(blocks, emit) -> Optional[str]:
        """emit(planned) when every block emits the same code, else None."""
        codes = {emit(planned) for planned in blocks}
        return codes.pop() if len(codes) == 1 else None

    def _hoisted_block_init(
        self, config: "GlobalConfig", blocks, init, uninit
    ) -> Optional[Tuple[str, str]]:
        """(init, uninit) of a per-block init that is the same for every block: Quasar production runs it once."""
        if config.architecture != ChipArchitecture.QUASAR:
            return None
        init_code = self._same_per_block(blocks, init)
        uninit_code = self._same_per_block(blocks, uninit)
        if init_code is None or uninit_code is None:
            return None
        return init_code, uninit_code

    def _batch_loop(self, blocks, body_fn, init_fn=None, uninit_fn=None) -> str:
        code = ""
        for planned in blocks:
            body = planned.bank.emit_banks(
                lambda constants: body_fn(planned, constants)
            )
            if not body:
                continue
            if init_fn is not None:
                code += init_fn(planned)
            code += body
            if uninit_fn is not None:
                code += uninit_fn(planned)
        return code

    def _zone(self, config: "GlobalConfig", name: str, body: str) -> str:
        if not config.profiler_enabled:
            return body
        code = "{\n"
        code += f'ZONE_SCOPED("{name}")\n'
        code += body
        code += "PROFILER_SYNC();\n"
        code += "}\n"
        return code

    def _zone_loop(self, config: "GlobalConfig", name: str, body: str) -> str:
        if not config.profiler_enabled:
            return body
        code = "{\n"
        code += f'ZONE_SCOPED("{name}")\n'
        code += f"for(int loop = 0; loop < {config.loop_factor}; loop++)\n"
        code += "{\n"
        code += body
        code += "}\n"
        code += "PROFILER_SYNC();\n"
        code += "}\n"
        return code

    def unpack(self, config: "GlobalConfig", blocks: List[PlannedBlock]) -> str:
        config.sentinel.prepare_operation(config, self, blocks)
        unpack_ops = [
            cu
            for cu in self.math_nodes
            if isinstance(cu, FpuNode) and cu.unpacker is not None
        ]
        hoist = len(unpack_ops) == 1
        hoist_reconfig = hoist or self._all_same_operand_formats(unpack_ops)

        init_code = ""
        hw_configure = config.sentinel.hw_configure_unpack(config, self)
        startup = ""
        if config.architecture == ChipArchitecture.QUASAR:
            # compute_kernel_hw_startup runs before the op's init, outside the measured INIT zone.
            startup, hw_configure = hw_configure, ""
            init_code += unpack_common.reconfig_swapped_operands(config, self, startup)
        init_code += unpack_common.dvalid_init(config=config, operation=self)
        init_code += hw_configure
        if unpack_ops and not config.skip_unpack_init:
            init_code += config.sentinel.configure_unpack(config, self, unpack_ops[0])
        init_code += unpack_common.unpack_to_dest_sync_init(config, self)
        init_fn = None
        uninit_fn = None
        hoisted_uninit = ""
        if hoist and not unpack_ops[0].unpacker.per_block_init:
            init_code += unpack_ops[0].unpack_init(self, config, None)
        elif hoist:
            init_fn = lambda planned: unpack_ops[0].unpack_init(
                self, config, planned.block_for(unpack_ops[0])
            )
            uninit_fn = lambda planned: unpack_ops[0].unpack_uninit(
                self, config, planned.block_for(unpack_ops[0])
            )
            once = self._hoisted_block_init(config, blocks, init_fn, uninit_fn)
            if once is not None:
                init_code += once[0]
                hoisted_uninit = once[1]
                init_fn = uninit_fn = None
        code = startup + self._zone(config, "INIT", init_code)

        code += unpack_common.sync_with_packer(config, self)

        def batch_body(planned: PlannedBlock, constants):
            body = unpack_common.unpack_to_dest_wait_for_dest_available(config)
            after_commit = ""
            for cu in self.math_nodes:
                if not isinstance(cu, FpuNode):
                    continue
                block = planned.block_for(cu)
                node_body = ""
                if (
                    not hoist_reconfig
                    and cu.unpacker is not None
                    and not config.skip_unpack_init
                ):
                    node_body += config.sentinel.configure_unpack(config, self, cu)
                if not hoist:
                    node_body += cu.unpack_init(self, config, block)
                if cu.unpacker is not None:
                    node_body += planned.plan(cu, "unpack").emit_calls(
                        constants,
                        partial(cu.unpack_call, self, config, block),
                    )
                if not hoist:
                    node_body += cu.unpack_uninit(self, config, block)
                if (
                    config.uses_unpack_to_dest_sync
                    and cu.unpacker is not None
                    and cu.unpacker.emits_dummy_srcb_valid
                ):
                    after_commit += node_body
                else:
                    body += node_body
            if not hoist_reconfig and not config.skip_unpack_init:
                body += config.sentinel.configure_unpack(config, self, unpack_ops[0])
            body += unpack_common.unpack_to_dest_section_done(config, self)
            return body + after_commit

        code += self._zone_loop(
            config,
            "TILE_LOOP",
            self._batch_loop(blocks, batch_body, init_fn, uninit_fn),
        )

        uninit_code = hoisted_uninit
        if hoist and not unpack_ops[0].unpacker.per_block_init:
            uninit_code += unpack_ops[0].unpack_uninit(self, config, None)
        code += self._zone(config, "UNINIT", uninit_code)

        return code

    def do_math(self, config: "GlobalConfig", blocks: List[PlannedBlock]) -> str:
        config.sentinel.prepare_operation(config, self, blocks)
        code = f"// Operation {self.stage_id}: Math Setup\n"
        fpu_ops = [cu for cu in self.math_nodes if isinstance(cu, FpuNode)]
        hoist = len(fpu_ops) == 1
        hoist_reconfig = hoist or self._all_same_operand_formats(fpu_ops)

        init_code = config.sentinel.hw_configure_math(config, self)
        init_code += fpu_common.math_pack_sync_init(config, self)
        init_code += fpu_common.math_dest_remap_config(
            any(pn.packer.requires_dest_remap for pn in self._get_pack_nodes())
        )
        if fpu_ops and not config.skip_math_init:
            init_code += config.sentinel.configure_math(config, self, fpu_ops[0])
        init_fn = None
        uninit_fn = None
        hoisted_uninit = ""
        if hoist and not fpu_ops[0].fpu.per_block_init:
            init_code += fpu_ops[0].fpu_init(self, config, None)
        elif hoist:
            init_fn = lambda planned: fpu_ops[0].fpu_init(
                self, config, planned.block_for(fpu_ops[0])
            )
            uninit_fn = lambda planned: fpu_ops[0].fpu_uninit(
                self, config, planned.block_for(fpu_ops[0])
            )
            once = self._hoisted_block_init(config, blocks, init_fn, uninit_fn)
            if once is not None:
                init_code += once[0]
                hoisted_uninit = once[1]
                init_fn = uninit_fn = None

        # With every FPU init out of the loop, the stage's only SFPU op inits once after it, as production does.
        sfpu_ops = [cu for cu in self.math_nodes if isinstance(cu, SfpuNode)]
        hoisted_sfpu = None
        if (
            len(sfpu_ops) == 1
            and (not fpu_ops or (hoist and init_fn is None))
            and not config.skip_math_init
        ):
            sfpu = sfpu_ops[0]
            once = self._hoisted_block_init(
                config,
                blocks,
                lambda planned: sfpu.sfpu_init(self, config, planned.block_for(sfpu)),
                lambda planned: sfpu.sfpu_uninit(self, config, planned.block_for(sfpu)),
            )
            if once is not None and not config.sentinel.sfpu_math_reconfig(config):
                hoisted_sfpu = sfpu
                init_code += once[0]
                hoisted_uninit = once[1] + hoisted_uninit
        code += self._zone(config, "INIT", init_code)

        def batch_body(planned: PlannedBlock, constants):
            body = fpu_common.math_wait_for_dest(config, self)
            for cu in self.math_nodes:
                block = planned.block_for(cu)
                if isinstance(cu, FpuNode):
                    if not hoist_reconfig and not config.skip_math_init:
                        body += config.sentinel.configure_math(config, self, cu)
                    if not hoist:
                        body += cu.fpu_init(self, config, block)
                    body += planned.plan(cu, "math").emit_calls(
                        constants,
                        partial(cu.fpu_call, self, config, block),
                    )
                    if not hoist:
                        body += cu.fpu_uninit(self, config, block)
                elif cu is hoisted_sfpu:
                    body += planned.plan(cu, "sfpu").emit_calls(
                        constants,
                        partial(cu.sfpu_call, self, config, block),
                    )
                elif isinstance(cu, SfpuNode):
                    init = cu.sfpu_init(self, config, block)
                    body += config.sentinel.sfpu_math_reconfig(config)
                    body += init
                    body += planned.plan(cu, "sfpu").emit_calls(
                        constants,
                        partial(cu.sfpu_call, self, config, block),
                    )
                    body += cu.sfpu_uninit(self, config, block)
                    body += config.sentinel.sfpu_math_reconfig(config, restore=True)
            if not hoist_reconfig and not config.skip_math_init:
                body += config.sentinel.configure_math(config, self, fpu_ops[0])
            body += fpu_common.math_dest_section_done(config, self)
            return body

        code += self._zone_loop(
            config,
            "TILE_LOOP",
            self._batch_loop(blocks, batch_body, init_fn, uninit_fn),
        )

        uninit_code = hoisted_uninit
        if hoist and not fpu_ops[0].fpu.per_block_init:
            uninit_code += fpu_ops[0].fpu_uninit(self, config, None)
        code += self._zone(config, "UNINIT", uninit_code)

        return code

    def _all_same_pack_formats(self, config) -> bool:
        formats = {
            config.sentinel._resolve_pack_formats(config, self, node)
            for node in self._get_pack_nodes()
        }
        return len(formats) <= 1

    def pack(self, config: "GlobalConfig", blocks: List[PlannedBlock]) -> str:
        config.sentinel.prepare_operation(config, self, blocks)
        code = f"// Operation {self.stage_id}: Packer\n"
        pack_only = self._get_pack_nodes()
        hoist = len(pack_only) == 1 and len(self.pack_nodes) == 1
        hoist_reconfig = hoist or self._all_same_pack_formats(config)

        init_code = config.sentinel.hw_configure_pack(config, self, pack_only)
        if hoist_reconfig and pack_only:
            init_code += config.sentinel.configure_pack(config, self, pack_only[0])
        init_code += pack_common.pack_reduce_mask_config(self)
        init_code += pack_common.pack_dest_init(config, self, pack_only[0])
        init_fn = None
        uninit_fn = None
        hoisted_uninit = ""
        if hoist and not pack_only[0].packer.per_block_init:
            init_code += pack_only[0].init(self, config, None)
        elif hoist:
            init_fn = lambda planned: pack_only[0].init(
                self, config, planned.block_for(pack_only[0])
            )
            uninit_fn = lambda planned: pack_only[0].uninit(self, config)
            once = self._hoisted_block_init(config, blocks, init_fn, uninit_fn)
            if once is not None:
                init_code += once[0]
                hoisted_uninit = once[1]
                init_fn = uninit_fn = None
        code += self._zone(config, "INIT", init_code)

        def batch_body(planned: PlannedBlock, constants):
            body = pack_common.packer_wait_for_math(config, self)
            if not hoist_reconfig:
                config.sentinel.reset_pack_formats()
            prev_was_pack = False
            for pack_node in self.pack_nodes:
                block = planned.block_for(pack_node)
                if isinstance(pack_node, SfpuNode):
                    if prev_was_pack:
                        body += "TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK);\n"
                    body += pack_node.sfpu_init(self, config, block)
                    body += planned.plan(pack_node, "sfpu").emit_calls(
                        constants,
                        partial(pack_node.sfpu_call, self, config, block),
                    )
                    body += pack_node.sfpu_uninit(self, config, block)
                    prev_was_pack = False
                elif isinstance(pack_node, PackNode):
                    if not hoist_reconfig:
                        body += config.sentinel.configure_pack(config, self, pack_node)
                    if not hoist:
                        body += pack_node.init(self, config, block)
                    body += planned.plan(pack_node, "pack").emit_calls(
                        constants,
                        partial(pack_node.pack_call, self, config, block),
                    )
                    if not hoist:
                        body += pack_node.uninit(self, config)
                    prev_was_pack = True
            body += pack_common.packer_dest_section_done(config, self)
            return body

        code += self._zone_loop(
            config,
            "TILE_LOOP",
            self._batch_loop(blocks, batch_body, init_fn, uninit_fn),
        )

        uninit_code = pack_common.packer_sync_with_unpacker(config, self)
        uninit_code += hoisted_uninit
        if hoist and not pack_only[0].packer.per_block_init:
            uninit_code += pack_only[0].uninit(self, config)
        uninit_code += pack_common.pack_reduce_mask_clear(self)
        code += self._zone(config, "UNINIT", uninit_code)

        return code

    def golden(self, config: "GlobalConfig", blocks: List[PlannedBlock]):
        for golden_type in (GoldenType.L1_GOLDEN, GoldenType.MASTER_GOLDEN):
            GoldenExecutor(self, config, golden_type).run(blocks)

    def __str__(self):
        result = (
            f"\n{'=' * 60}\n" f"Operation {self.stage_id}\n" f"{'=' * 60}\n" "  Math:"
        )
        for node in self.math_nodes:
            result += f"\n    {node}"
        result += "\n  Pack:"
        for node in self.pack_nodes:
            result += f"\n    {node.output if isinstance(node, PackNode) else node}"
        result += f"\n  Dest Sync: {self.dest_sync}\n"
        return result
