Adding New TT-NN Operation
##########################

.. note::
   This document is meant for contributors to TT-NN.

   Not all operations may be functional on all Tenstorrent hardware (Grayskull,
   Wormhole, or others).


FAQ
***

What is a TT-NN operation?
--------------------------

A TT-NN operation is a function that takes in one or more input tensors and produces one or more output tensors. It is implemented in C++ and can be called from Python.

What steps are needed to add TT-NN operation in C++?
----------------------------------------------------
1. There are 2 options for writing a new operation. Option ``a`` is to write a device operation and option ``b`` is to write an operation that calls other operations
   a. Implement device operation in C++. Device operation is a struct that satisfies `DeviceOperationConcept` and specifies how to create output tensors and a program to run on the device.
   b. Implement an operation in C++ that calls other operations. This type of operation simply defines an ``invoke()`` method that calls other operations.
2. Expose the operation as a free function under ``ttnn`` or ``ttnn::experimental`` (e.g. ``ttnn::tilize`` or ``ttnn::experimental::dropout``) namespace
   that invokes corresponding ``ttnn::prim`` operation(e.g. ``ttnn::prim::dropout``).

What steps are needed to add TT-NN operation in Python?
-------------------------------------------------------
1. Take an existing C++ operation and add a nanobind Python binding for it using ``ttnn::bind_function``.
   If the operation is called ``ttnn::add`` in C++, then the Python binding will be ``ttnn.add``.
2. (Optional) Attach golden function to the operation using ``ttnn.attach_golden_function``. This is useful for debugging and testing.


Example of Adding a new Device Operation
****************************************

Let's implement `ttnn.example` (It will just copy the input tensor to the output tensor on the device)

C++ Implementation
------------------

Step 1: Implement device operation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In order to add a new device operation, follow the directory structure shown below:

`ttnn/cpp/ttnn/operations/<category>/<operation_name>/device/<operation_name>_device_operation.hpp`
`ttnn/cpp/ttnn/operations/<category>/<operation_name>/device/<operation_name>_device_operation.cpp`
`ttnn/cpp/ttnn/operations/<category>/<operation_name>/device/<program_factory_0>_program_factory.cpp`

.. note::
 Add as many program factories as needed. But the minimum requirement is one program factory.

.. note::
 **New operations use a Metal 2.0 spec factory** (``create_program_artifacts``, see below), as the
 example does. Every TT-NN program factory is being ported to one so that operations run on Quasar
 (#68117). The ``ProgramDescriptor`` pattern and the older ``CachedProgram`` / ``shared_variables_t``
 pattern remain only in operations that have not been ported yet; do not use them for new operations.

A concrete example of a device operation can be found in `ttnn/cpp/ttnn/operations/examples/example/device`

Metal 2.0 Spec Factory (Recommended)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A program factory with a static ``create_program_artifacts`` describes the program as a Metal 2.0
``ProgramSpec`` and returns it with its ``ProgramRunArgs``, the values of one call:

.. code-block:: cpp

   struct MyDeviceOperation {
       // ... operation_attributes_t, tensor_args_t, etc. ...

       struct MultiCore {
           static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
               const operation_attributes_t& operation_attributes,
               const tensor_args_t& tensor_args,
               tensor_return_value_t& tensor_return_value);
       };
       using program_factory_t = std::variant<MultiCore>;
   };

- The ``ProgramSpec`` holds the tensor parameters, the dataflow buffers between kernels, and one
  ``KernelSpec`` per kernel with its dataflow buffer and tensor bindings and the names of its runtime
  arguments. Kernels find everything by name (``dfb::``, ``tensor::``, ``args::``).
- The ``ProgramRunArgs`` holds the runtime argument values per core and the common ones, and the
  tensors for each tensor parameter.
- The framework builds and caches the program and rebinds the tensors on every cache hit, so most
  factories need nothing else. A factory whose other values change between calls with the same
  program (a random seed, for example) also defines ``override_runtime_arguments`` returning a
  ``ProgramRunArgs``; one that needs a different program per device defines
  ``create_mesh_workload_artifacts`` instead. The concepts are in ``ttnn/api/ttnn/operation_concepts.hpp``.

:ref:`generic_op_program_spec` describes the ``ProgramSpec`` and ``ProgramRunArgs`` fields, and the
full example files below show a complete factory.

ProgramDescriptor Pattern (Legacy)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Operations that have not been ported to a spec factory yet use the **ProgramDescriptor** pattern.
Instead of imperatively constructing a ``Program`` object and returning a ``CachedProgram``,
they declaratively describe the program using a ``ProgramDescriptor`` struct. The framework
then handles program construction, caching, and buffer address patching on cache hits.

**Single-descriptor operations:**

Place ``create_descriptor`` directly on the operation struct. No wrapper struct,
``program_factory_t``, or ``select_program_factory`` needed:

.. code-block:: cpp

   struct MyDeviceOperation {
       // ... operation_attributes_t, tensor_args_t, etc. ...

       static tt::tt_metal::ProgramDescriptor create_descriptor(
           const operation_attributes_t& operation_attributes,
           const tensor_args_t& tensor_args,
           tensor_return_value_t& tensor_return_value);
   };

**Multi-variant programs (advanced):**

When an operation needs different program strategies, define named factory structs
with ``create_descriptor`` and put them in a variant:

.. code-block:: cpp

   struct SmallInput {
       static tt::tt_metal::ProgramDescriptor create_descriptor(
           const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
   };
   struct LargeInput {
       static tt::tt_metal::ProgramDescriptor create_descriptor(
           const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
   };
   using program_factory_t = std::variant<SmallInput, LargeInput>;
   static program_factory_t select_program_factory(
       const operation_attributes_t&, const tensor_args_t&);

**Building a ProgramDescriptor:**

.. code-block:: cpp

   ProgramDescriptor desc;

   // 1. Declare circular buffers
   desc.cbs.push_back(CBDescriptor{
       .total_size = num_tiles * tile_size,
       .core_ranges = all_cores,
       .format_descriptors = {{CBFormatDescriptor{
           .buffer_index = cb_id,
           .data_format = data_format,
           .page_size = tile_size,
       }}},
   });

   // 2. Declare kernels with compile-time args and config
   //    Use ReaderConfigDescriptor{} for reader, WriterConfigDescriptor{} for writer,
   //    and ComputeConfigDescriptor{...} for compute kernels.
   //
   //    IMPORTANT: Kernels are identified by their index in desc.kernels (0, 1, 2, ...).
   //    The framework uses these indices as kernel handles when applying runtime
   //    arguments to a cached Program.  Push kernels in a fixed, deterministic
   //    order so that indices are stable across create_descriptor calls.
   KernelDescriptor reader_desc;
   reader_desc.kernel_source = "path/to/reader_kernel.cpp";
   reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
   reader_desc.core_ranges = all_cores;
   reader_desc.compile_time_args = {cb_id};
   // If the kernel uses get_named_compile_time_arg_val(), set named args:
   reader_desc.named_compile_time_args = {{"cb_in0", tt::CBIndex::c_0}};
   reader_desc.config = ReaderConfigDescriptor{};

   KernelDescriptor compute_desc;
   compute_desc.kernel_source = "path/to/compute_kernel.cpp";
   compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
   compute_desc.core_ranges = all_cores;
   compute_desc.compile_time_args = {cb_id};
   compute_desc.named_compile_time_args = {
       {"cb_in0", tt::CBIndex::c_0},
       {"cb_out", tt::CBIndex::c_4},
       {"cb_intermed0", tt::CBIndex::c_5},
   };
   compute_desc.config = ComputeConfigDescriptor{
       .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
       .fp32_dest_acc_en = false,
       .math_approx_mode = false,
   };

   // 3. Add runtime args per core
   reader_desc.runtime_args.emplace_back(
       core, KernelDescriptor::CoreRuntimeArgs{buffer_addr, tiles_per_core, offset});

   // 4. Push kernels in a fixed order (reader=0, compute=1 here).
   desc.kernels.push_back(std::move(reader_desc));
   desc.kernels.push_back(std::move(compute_desc));
   return desc;

.. warning::

   If a kernel source uses ``get_named_compile_time_arg_val()`` to retrieve
   compile-time arguments by name, you **must** set ``named_compile_time_args``
   on the corresponding ``KernelDescriptor``. This field maps string names to
   ``tt::CBIndex`` values and causes the ``KERNEL_COMPILE_TIME_ARG_MAP`` macro
   to be defined during JIT compilation. Without it, the kernel will fail to
   compile with a ``'get_named_compile_time_arg_val' was not declared in this
   scope`` error. This applies to all kernel types (reader, writer, and
   compute).

.. note::
   **Always use** ``named_compile_time_args`` **to map CB indices by name** in every
   kernel descriptor, even when the kernel only uses positional compile-time args.
   This enables automated tooling to introspect which circular buffers each kernel
   references without parsing the kernel source.

Full Example
^^^^^^^^^^^^

The example's spec factory, in full:

.. literalinclude::  examples/example/device/example_device_operation.hpp
   :language: cpp
   :linenos:
   :caption: ttnn/cpp/ttnn/operations/examples/example/device/example_device_operation.hpp


.. literalinclude::  examples/example/device/example_device_operation.cpp
   :language: cpp
   :linenos:
   :caption: ttnn/cpp/ttnn/operations/examples/example/device/example_device_operation.cpp


.. literalinclude::  examples/example/device/multi_core_program_factory.cpp
   :language: cpp
   :linenos:
   :caption: ttnn/cpp/ttnn/operations/examples/example/device/multi_core_program_factory.cpp


Step 2: Implement the operation in C++
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In order to add a new operation, add the following file:

`ttnn/cpp/ttnn/operations/<category>/<operation_name>/<operation_name>.hpp`

A concrete example:

.. literalinclude::  examples/example/example.hpp
   :language: cpp
   :linenos:
   :caption: ttnn/cpp/ttnn/operations/examples/example/example.hpp


Python Implementation
---------------------

Step 1: Add Python binding
~~~~~~~~~~~~~~~~~~~~~~~~~~

In order to add a python binding for the operation, follow the directory structure shown below:

`ttnn/python/ttnn/operations/<category>/<operation_name>/<operation_name>_nanobind.hpp`
`ttnn/python/ttnn/operations/<category>/<category>_nanobind.hpp`

A concrete example:

.. literalinclude::  examples/example/example_nanobind.hpp
   :language: cpp
   :linenos:
   :caption: ttnn/cpp/ttnn/operations/examples/example/example_nanobind.hpp


.. literalinclude::  examples/examples_nanobind.hpp
   :language: cpp
   :linenos:
   :caption: ttnn/cpp/ttnn/operations/examples/examples_nanobind.hpp

Finally, call the module defined in `examples/example/example_nanobind.hpp` wherever you want it to be added.



Step 2: (Optional) Add golden function for the operation in Python
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A golden function can be added to an operation in order to compare its output with an equivalent `torch` implementation

Add the following code in a python file:

.. code-block:: python

    import ttnn

    # For the golden function, use the same signature as the operation
    # Keep in mind that all `ttnn.Tensor`s are converted to `torch.Tensor`s
    # And arguments not needed by torch can be ignored using `*args` and `**kwargs`
    def golden_function(input_tensor: "torch.Tensor", *args, **kwargs):
        output_tensor:  "torch.Tensor" = ...
        return output_tensor

    # TT-NN Tensors are converted to torch tensors before calling the golden function automatically
    # And the outputs are converted back to TT-NN Tensors
    # But in some cases you may need to preprocess the inputs and postprocess the outputs manually

    # In order to preprocess the inputs manually, use the following signature
    # Note that the arguments are not packed into *args and **kwargs as in the golden function!!!
    def preprocess_golden_function_inputs(args, kwargs):
        # i.e.
        ttnn_input_tensor = args[0]
        return ttnn.to_torch(ttnn_input_tensor)

    # In order to postprocess the outputs manually, use the following signature
    # Note that the arguments are not packed into *args and **kwargs as in the golden function!!!
    def postprocess_golden_function_outputs(args, kwargs, output):
        # i.e.
        ttnn_input_tensor = args[0]
        torch_output_tensor = outputs[0]
        return ttnn.from_torch(torch_output_tensor, dtype=ttnn_input_tensor.dtype, device=ttnn_input_tensor.device)

    ttnn.attach_golden_function(
        ttnn.example,
        golden_function=golden_function,
        preprocess_golden_function_inputs=preprocess_golden_function_inputs, # Optional
        postprocess_golden_function_outputs=postprocess_golden_function_outputs # Optional
    )

.. note::
   `ttnn.example` is the name of the operation in Python because the operation was registered as `ttnn::example` in C++.


Step 3: (Optional) Add example usage to docs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

It is good practice to include an example demonstrating how to use the new function.
The simplest method is to add an **Example** section directly in the documentation passed to the ``ttnn::bind_function`` function. However, this approach makes it difficult to keep the example up to date and prevents the snippet from being tested.

A better approach is to place the example code in a test file and have it included automatically during the documentation build process.

In the file
`examples_mapping.py <https://github.com/tenstorrent/tt-metal/blob/main/tests/ttnn/docs_examples/examples_mapping.py>`_,
each function is mapped to an example usage snippet that will appear in its documentation.

Add the new operation to the ``FUNCTION_TO_EXAMPLES_MAPPING_DICT`` dictionary, as shown below:

.. code-block:: python

    FUNCTION_TO_EXAMPLES_MAPPING_DICT = {
        ...
        "ttnn.example": example.test_example,
        ...
    }

Place the example usage function in a new file named ``test_example_examples.py`` (or an existing file, if appropriate).
Make sure the file is imported at the top of ``examples_mapping.py``:

.. code-block:: python

    # ...
    from . import test_data_movement_examples as data_movement
    from . import test_core_examples as core

    # Import the new file
    from . import test_example_examples as example
    # ...

Implement the example as a standard ``ttnn`` pytest:

.. code-block:: python

    def test_example(device):
        # Create tensor
        tensor = ttnn.rand((2, 3), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

        # Call the new operation
        output_tensor = ttnn.example(tensor)

This ensures that all example code snippets are executed and validated in the TT-NN CI pipeline.

Testing Metal 2.0 Program-Cache Hits
************************************

For operations using Metal 2.0 ``ProgramSpec`` / ``ProgramRunArgs``, TT-NN always runs full Metal 2.0 validation on
program-cache misses (``Program`` / ``MeshWorkload`` construction and ``Program::set_program_run_args``). On
program-cache hits (``Program::update_tensor_args`` and ``Program::update_program_run_args``), re-validation is gated
by ``ttnn.CONFIG.validate_program_args``, which defaults to ``True`` when ``DEBUG`` is defined:
``Debug`` (``--debug``) and ``RelWithDebInfo`` (``--development``). It defaults to ``False`` otherwise,
including ``Release`` (``--release``).

To enable cache-hit re-validation when testing release builds, set
``TTNN_CONFIG_OVERRIDES='{"validate_program_args": true}'`` or use
``with ttnn.manage_config("validate_program_args", True):``.
Use ``false`` / ``False`` in these overrides to disable cache-hit re-validation in any build.
If an operation calls ``Program::update_tensor_args`` or ``Program::update_program_run_args`` directly instead of
going through the TT-NN adapter, pass ``ttnn::device_operation::program_args_validation_mode()`` as the
``ValidationMode`` argument so it respects ``validate_program_args``.
