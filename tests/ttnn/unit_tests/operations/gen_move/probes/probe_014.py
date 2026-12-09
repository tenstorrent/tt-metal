import ttnn, inspect

f = ttnn._ttnn.operations.generic.generic_op
print(
    "TYPE",
    type(f),
    type(ttnn._ttnn.operations.core.allocate_tensor_on_device),
    type(ttnn._ttnn.operations.core.deallocate),
)
print("TYPE dir", [a for a in dir(f) if not a.startswith("__")][:20])
print("TYPE ttnn.generic_op", type(ttnn.generic_op))
