.. _Environment Variables:

Environment Variables
=====================

TT_METAL_HOME
-------------

**Optional:** Needed only for specific workflows.

**Description:**

``TT_METAL_HOME`` is an environment variable that points to the root directory of the tt-metal repository. It may be needed before running some tests, or scripts. It is not mandated by the metal runtime, but the runtime still reads it when it is set, for example for the default profiler output directory and for the fabric physical grouping descriptor lookup.

**Usage:**

.. code-block:: bash

   export TT_METAL_HOME=/path/to/your/tt-metal

**When is it needed:**

- **Development:** Used by test scripts and build tools to locate repository files
- **Documentation builds:** Referenced when checking spelling and building docs
- **CMake builds:** Used as a fallback when building tt-train standalone

TT_METAL_RUNTIME_ROOT
---------------------

**Required:** Conditional (only for specific C++ application scenarios)

**Description:**

``TT_METAL_RUNTIME_ROOT`` serves as an override to tell ``libtt_metal.so`` where to look for artifacts - firmware blobs, etc.. that is needed during runtime.

**When is it required:**

This variable is **only** required when running a C++ application (not ttnn Python) **AND**:

- Not using the metalium prebuilt binary package
- Not running from a repository clone directory

**Usage:**

Set this variable to point to the directory containing runtime artifacts:

.. code-block:: bash

   export TT_METAL_RUNTIME_ROOT=/path/to/runtime/artifacts

**Background:**

When running Python applications with ttnn, the runtime root is automatically determined by the package installation location. However, C++ applications that link against ``libtt_metal.so`` need to know where to find runtime files like kernel binaries and device firmware.

The library uses the following fallback order to locate runtime artifacts:

1. ``TT_METAL_RUNTIME_ROOT`` environment variable (if set)
2. ``RunTimeOptions::set_root_dir()`` (C++ API). The ``RunTimeOptions`` constructor reads this path, so call it before the first ``RunTimeOptions`` is created; only the first call takes effect
3. Package installation directory (default for prebuilt packages)
4. Current working directory, only if it contains a ``tt_metal/`` directory (i.e. running from the repository root)

**Example scenarios:**

- **Scenario 1 (No override needed):** Running from repo clone

  .. code-block:: bash

     cd ~/tt-metal
     ./build/my_cpp_app  # Uses repo root automatically

- **Scenario 2 (Override required):** Custom C++ application outside repo

  .. code-block:: bash

     export TT_METAL_RUNTIME_ROOT=/opt/tt-metalium-runtime
     /usr/local/bin/my_cpp_app

TT_METAL_CACHE
--------------

**Optional**

**Description:**

Base path for the JIT cache. With an explicit override, the runtime appends
``tt-metal-cache`` to the supplied path and currently concatenates the build key
without a separator. The example below stores artifacts under
``/path/to/cache/tt-metal-cache<build-key>/``, in its ``kernels/`` and
``firmware/`` subdirectories.

**Default:** ``$XDG_CACHE_HOME/tt-metal-cache``, else ``~/.cache/tt-metal-cache``, else ``${TMPDIR:-/tmp}/tt-metal-cache-<uid>``.

**Usage:**

.. code-block:: bash

   export TT_METAL_CACHE=/path/to/cache

TT_METAL_KERNEL_PATH
--------------------

**Optional**

**Description:**

Path to kernel source files. Relative kernel paths are resolved in this order: the current working directory, this directory (when set), the system kernel directory, then the runtime root (see ``TT_METAL_RUNTIME_ROOT`` above). Absolute paths are used as-is.

**Usage:**

.. code-block:: bash

   export TT_METAL_KERNEL_PATH=/path/to/kernels

TT_METAL_LOGS_PATH
------------------

**Optional**

**Description:**

Directory for generated logs and debug output (device print, watcher, etc.).
The device profiler does not use this variable. Its logs go to
``$TT_METAL_PROFILER_DIR/.logs/`` if set, or to ``generated/profiler/.logs/``
under ``TT_METAL_HOME`` if set and under the current working directory otherwise.
See :doc:`/tools/device_program_profiler`.

**Default:** the current working directory.

**Usage:**

.. code-block:: bash

   export TT_METAL_LOGS_PATH=/path/to/logs

TT_METAL_SIMULATOR
------------------

**Optional**

**Description:**

Path to the simulator to target instead of hardware: a simulator build directory for RTL emulation, or a ttsim ``.so`` library (the runtime selects ttsim when the path ends in ``.so``). If ``TT_METAL_MOCK_CLUSTER_DESC_PATH`` is also set, the simulator takes precedence.

**Default:** not set (hardware mode).

**Usage:**

.. code-block:: bash

   export TT_METAL_SIMULATOR=/path/to/simulator/build_dir

TT_METAL_OPERATION_TIMEOUT_SECONDS
----------------------------------

**Optional**

**Description:**

Inactivity timeout, in seconds, for command-queue waits. A wait that sees no dispatch progress for this long runs ``TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE`` (if set) and throws; a wait that keeps making progress is not aborted, so this is not a total execution deadline. ``0`` disables the timeout.

**Default:** ``0`` (no timeout).

**Usage:**

.. code-block:: bash

   export TT_METAL_OPERATION_TIMEOUT_SECONDS=30.0

Debug and Tool Variables
------------------------

Variables that control debug and profiling tools are documented on the page for each tool:

- :doc:`/tools/checkpoint`
- :doc:`/tools/watcher`
- :doc:`/tools/device_print`
- :doc:`/tools/tracy_profiler`
- :doc:`/tools/device_program_profiler`
- :doc:`/tools/lightweight_kernel_asserts`
- :doc:`/tools/llk_asserts`
- :doc:`/tools/inspector`
- :doc:`/tools/noc_debug_dump`
- :doc:`/tools/triage`

The ``EnvVarID`` enum in ``tt_metal/llrt/rtoptions.cpp`` lists variables handled by the runtime options parser. Some variables, including ``TT_METAL_PROFILER_DIR``, are read separately.
