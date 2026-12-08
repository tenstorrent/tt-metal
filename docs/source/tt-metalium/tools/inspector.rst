Inspector
=========

Overview
--------

The Inspector is a tool that provides insights into Metal host runtime. It is designed to be on by default and to have
minimal impact on performance.
It consists of two components: one that logs necessary data to do investigation and one that allows clients to connect
and query Metal host runtime data.

Enabling
--------

Configure the Inspector by setting the following environment variables:

.. code-block::

   export TT_METAL_INSPECTOR=1                                  # optional: enable/disable the Inspector. Default is `1` (enabled).
   export TT_METAL_INSPECTOR_INITIALIZATION_IS_IMPORTANT=1      # optional: enable/disable stopping execution if the Inspector is not initialized properly. Default is `0` (disabled).
   export TT_METAL_INSPECTOR_WARN_ON_WRITE_EXCEPTIONS=0         # optional: enable/disable warnings on logging write exceptions (like disk out of space). Default is `1` (enabled).
   export TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS=localhost:50051 # optional: set the address of the Inspector RPC server. Default is `localhost:50051`.
   export TT_METAL_INSPECTOR_RPC=1                              # optional: enable/disable the Inspector RPC server. Default is `1` (enabled).

RISC-V debug info defaults to on when the Inspector is enabled; set `TT_METAL_RISCV_DEBUG_INFO=0` to disable it, or `TT_METAL_RISCV_DEBUG_INFO=1` to enable it independently of the Inspector.
You can also use unix sockets for the RPC server by setting `TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS` to a unix socket path,
e.g. `unix:/tmp/inspector_socket`.

Tracking tensors
----------------

A model can ask ``tt-triage`` to dump the values of chosen tensors, for example tensors that hold per-core metadata.
It is meant for small tensors like these: ``tt-triage`` locates every page of each tracked tensor when it runs, which
takes about a second per million pages. Mark the tensor once, after it is allocated on a device:

.. code-block:: python

   metadata = ttnn.from_torch(rows, dtype=ttnn.uint32, device=mesh_device, memory_config=memory_config)
   ttnn.experimental.inspector.track_tensor(metadata, name="my_model.layer0.metadata")

.. code-block:: cpp

   tt::tt_metal::experimental::inspector::TrackTensor(tensor.mesh_tensor(), "my_model.layer0.metadata");

The Inspector records where each page of the tensor is on every device the tensor is on. It does not read or write
device memory and does not keep the tensor alive. The tensor leaves the list when its device memory is deallocated or
its mesh device is closed, or when ``untrack_tensor`` / ``UntrackTensor`` is called. ``ttnn.device.DeallocateBuffers``
is an exception: it frees every buffer on the device, and tracked tensors stay listed. Writing new values into the
tensor, for example with ``ttnn.copy_host_to_device_tensor``, keeps it tracked. A view, such as a ``ttnn.reshape``
result, stays tracked while the tensor it views is allocated; in C++, pass that tensor's allocation id to
``TrackTensor``. In C++, also pass the coordinates of the tensor's devices (``tensor.device_storage().get_coords()``)
when it is on only some devices of the mesh; ``track_tensor`` does both itself. Tracking a tensor again replaces its
name, and untracking a tensor that is not tracked does nothing. ``track_tensor`` / ``TrackTensor`` return ``True`` once
the tensor is tracked, and ``False`` if the Inspector is disabled or the tensor could not be registered. In Python,
tracking a tensor that is on the host or already deallocated raises ``RuntimeError``.

The values ``tt-triage`` shows are read when it runs, so they are what the device holds then. An operation that puts a
tensor in new memory, such as ``ttnn.to_memory_config``, gives a new tensor, which is not tracked. On a multi-host
system each host records the devices it holds; a host that holds none of the tensor's devices records nothing and
``track_tensor`` returns ``True``. After a dispatch timeout the Inspector saves what it holds to disk, so ``tt-triage``
run after the process has exited shows the tensors tracked at that moment.

When ``tt-triage`` runs, ``dump_tracked_tensors.py`` reads the tracked tensors from device memory and prints their
values, one row per device for an interleaved tensor and one row per device and shard for a sharded one. A row shows its
first values, and with ``-v`` all of them, up to ``--max-tensor-values`` per row. Pass ``--tensor-dump-directory=<dir>``
to have bigger rows, and tensors of types that are not decoded, written to files. See the script's ``--help`` for the
columns and options.

Extending
---------

To add new RPC functionality, review the ``Inspector`` interface in the ``tt_metal/impl/debug/inspector/rpc.capnp`` file.
Add your new method to this interface.
This will generate a corresponding callback that you can attach by calling ``Inspector::get_rpc_server().setYourNewMethodCallback(...)``.
Next, implement your callback to handle the request and send a response to the client.

Examples
________

Example changes in ``tt_metal/impl/debug/inspector/rpc.capnp``:

.. code-block:: capnp

   interface Inspector {
       getHelloWorld @0 () -> (message :Text);

       sumTwoNumbers @1 (a :Int32, b :Int32) -> (result :Int32);

       ... other methods ...
   }

Example changes in your Metal host runtime code:

.. code-block:: cpp

   #include "tt_metal/impl/debug/inspector/inspector.hpp"
   #include "impl/debug/inspector/rpc_server_generated.hpp"

   // In your initialization code
   Inspector::get_rpc_server().setGetHelloWorldCallback(
       [](auto result) {
           result.setMessage("Hello, World!");
       });
   Inspector::get_rpc_server().setSumTwoNumbersCallback(
       [](auto params, auto result) {
           result.setResult(params.getA() + params.getB());
       });

Using in tt-triage
__________________

After adding your new RPC method, you can use it in the ``tt-triage`` tool to fetch data from the Metal host runtime.
The tool automatically generates code to call your new RPC method.
In your script, add a dependency to the inspector data script:

.. code-block::

   from inspector_data import run as get_inspector_data, InspectorData

   script_config = ScriptConfig(
      depends=["inspector_data"],
   )

   def run(args, context: Context):
       inspector_data = get_inspector_data(args, context)

You can then call your new RPC method:

.. code-block:: python

       hello_world = inspector_data.getHelloWorld()
       print(hello_world.message)

       sum_result = inspector_data.sumTwoNumbers(3, 5)
       print(f"Sum of 3 and 5 is {sum_result.result}")

Limitations
-----------

Inspector data is designed to be available even after the Metal host runtime exits.
To achieve this, data is serialized to disk in the ``generated/inspector`` directory.
Methods of the ``Inspector`` interface that do not require arguments are automatically serialized during Metal runtime exit.
If you add a method that requires arguments, you must implement serialization and deserialization for that data yourself.
Serialization should be implemented in the Metal host runtime code, and deserialization in the ``tt-triage`` tool.

It is acceptable to add methods that require arguments and query Metal host runtime state during execution, and use this data in
``tt-triage`` scripts to provide insights into the system's state during execution.
If you run a ``tt-triage`` script that requires data which is not serialized, you will receive an error indicating that script execution is blocked due to a dependency failure.
