import ttnn, torch
from tests.ttnn.unit_tests.operations.aten_compare.pre_migration.compare_support import make_operands, device_operands
from ttnn.operations.aten_compare import aten_compare
import tests.ttnn.unit_tests.operations.aten_compare.pre_migration.test_acceptance as ta_mod

device = ttnn.open_device(device_id=0)
try:
    for p in ta_mod.FIELD_CHANGES:
        a_case, b_case, _ = p.values
        device.clear_program_cache()
        device.enable_program_cache()
        deltas = []
        for i, case in enumerate((a_case, b_case, a_case)):
            a_spec, op, b_spec, opts = case
            a, b = make_operands(a_spec, b_spec, 7 + i)
            x, y = device_operands(a, b, op, device)
            before = device.num_program_cache_entries()
            aten_compare(x, y, op=op, **opts)
            deltas.append(device.num_program_cache_entries() - before)
        print("DELTA", p.id, deltas)
finally:
    ttnn.close_device(device)
