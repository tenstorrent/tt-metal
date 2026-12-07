import ttnn, inspect

print(
    "PROBE",
    type(ttnn.generic_op),
    getattr(ttnn.generic_op, "__module__", None),
    type(ttnn.allocate_tensor_on_device),
    getattr(ttnn.allocate_tensor_on_device, "__module__", None),
)
print("PROBE", ttnn.generic_op.__class__.__mro__)
print("PROBE", ttnn.allocate_tensor_on_device.__class__.__mro__)
for name in ("python_fully_qualified_name", "function", "__wrapped__", "golden_function"):
    print("PROBE attr", name, hasattr(ttnn.generic_op, name))
print("PROBE gop raw:", getattr(ttnn._ttnn.operations, "generic", None))
import ttnn._ttnn as T
import pkgutil

cands = [n for n in dir(T) if "generic" in n.lower()]
print("PROBE", cands)
