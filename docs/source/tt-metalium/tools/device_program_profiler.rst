.. _device_program_profiler:

Device Program Profiler
=======================

Device-side performance profiling provides a scope-based method for analyzing kernel performance on Tenstorrent hardware, similar to how Tracy works for host-side code. It is a powerful tool for identifying performance bottlenecks and optimizing kernel execution. Profiling is available on all RISC-V cores within a Tensix (including both compute and data movement kernels), as well as on cores outside of a Tensix (such as Ethernet tiles).

This document provides a guide for developers on how to use the device program profiler. It assumes you are familiar with the basic programming examples.

Enabling Device Profiling
-------------------------

Profiling support is enabled by default when building Metalium. Simply build using:

.. code-block:: bash

    ./build_metal.sh

This enables both device-side profiling and Tracy for host-side profiling. For a general overview of profiling in Metalium and how to use the Tracy GUI, see :ref:`tracy_profiler`.

Device profiling is disabled by default at runtime to avoid unnecessary runtime overhead. To enable profiling, set the environment variable before running your application. You can do this either in your shell session or inline when launching your program:

.. code-block:: bash

    TT_METAL_DEVICE_PROFILER=1 /path/to/your/application

This flag ensures that the overhead is only incurred when you are actively profiling device code.

.. note::

    Profiling, kernel debug print and watcher cannot be used at the same time, as both features use a significant amount of SRAM for data storage and will conflict with each other. Ensure that ``TT_METAL_DPRINT_CORES``, ``TT_METAL_WATCHER`` and ``TT_METAL_DEVICE_PROFILER`` are not set simultaneously.

Instrumenting Kernel Code
-------------------------

To profile a section of your C++ kernel, you can use the ``DeviceZoneScopedN(zone_name)`` macro. This works just like Tracy's ``ZoneScopedN``, creating a named zone that will be captured by the profiler.

First, include the necessary header in your kernel file:

.. code-block:: c++

    #include <api/debug/kernel_profiler.hpp>

Then, wrap the code you want to measure with the macro:

.. code-block:: c++

    void kernel_main() {
        DeviceZoneScopedN("MyCustomZone");
        // Kernel code to be profiled
    }

.. note::

    The ``DeviceZoneScopedN`` annotation introduces some overhead. Use it selectively in performance-critical sections, and be cautious when interpreting timings for code with many ``DeviceZoneScopedN`` annotations.

To keep a zone in the source but profile it only on some builds or cores, use ``DeviceZoneScopedNIf(zone_name, active)``, where ``active`` is a constant expression (for example a compile-time argument of the kernel). When it is false the zone is compiled out of the kernel: no code, no markers, no room taken in the profiler buffer. A condition that is only known at run time does not compile; the streaming profiler's ``DeviceZoneScopedNIf`` is the one that decides at run time.

.. code-block:: c++

    void kernel_main() {
        constexpr bool profile_loop = get_compile_time_arg_val(0) != 0;
        DeviceZoneScopedNIf("MyLoop", profile_loop);
        // Kernel code, profiled only on the cores built with the argument set
    }

Controlling Profiling from Host Code
------------------------------------

After instrumenting your kernels, the profiling data is automatically collected when closing the device.

.. code-block:: c++

    // Run the workload
    auto& cq = mesh_device->mesh_command_queue(0);
    tt::tt_metal::distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    tt::tt_metal::distributed::Finish(cq);

    // Also reads profiler results from all devices in the mesh
    mesh_device->close();

If for any reason you need to manually trigger the reading of profiling results (for example, more than 1000 kernel runs before device close), you can call ``ReadMeshDeviceProfilerResults``:

.. code-block:: c++

    // Manually read profiler results from all devices in the mesh (if needed)
    tt::tt_metal::ReadMeshDeviceProfilerResults(*mesh_device);

This call should be placed after you have finished running the program of interest. It signals the device to sync the profiling results, which can then be viewed in the Tracy client or analyzed from the generated CSV file.

Example Walkthrough: ``test_full_buffer``
-----------------------------------------

The ``full_buffer`` programming example, located in ``tt_metal/programming_examples/profiler/test_full_buffer``, demonstrates how to use the device profiler and will be used throughout this guide to illustrate the concepts.

The host code in ``test_full_buffer.cpp`` sets up and runs a simple kernel, defines compile-time arguments like ``LOOP_COUNT``, and calls ``ReadMeshDeviceProfilerResults`` to collect the data.

The kernel code in ``kernels/full_buffer.cpp`` uses ``DeviceZoneScopedN`` to profile a loop of ``nop`` instructions:

.. code-block:: c++
    :linenos:

    // SPDX-FileCopyrightText: 2023 Tenstorrent USA, Inc.
    //
    // SPDX-License-Identifier: Apache-2.0

    #include <cstdint>
    #include <api/debug/kernel_profiler.hpp>

    void kernel_main() {
        for (int i = 0; i < LOOP_COUNT; i ++)
        {
            DeviceZoneScopedN("TEST-FULL");
            //Max unroll size
            #pragma GCC unroll 65534
            for (int j = 0 ; j < LOOP_SIZE; j++)
            {
                asm("nop");
            }
        }
    }

To build and run this example:

.. code-block:: bash

    cd $TT_METAL_HOME
    ./build_metal.sh --build-programming-examples
    TT_METAL_DEVICE_PROFILER=1 ./build/programming_examples/profiler/test_full_buffer

The results will be available in the Tracy GUI and in the ``profile_log_device.csv`` file.

Analyzing Profiler Output
-------------------------

The primary output of the device profiler is a CSV file, which provides detailed, machine-readable data for analysis. For visual inspection of device-side profiling results alongside host-side data, see :ref:`tracy_profiler`.

A CSV file named ``profile_log_device.csv`` is generated in ``${TT_METAL_PROFILER_DIR}/.logs/`` if ``TT_METAL_PROFILER_DIR`` is set, otherwise in ``${TT_METAL_HOME}/generated/profiler/.logs/``. This file contains the raw profiling data, including the start and end times for each zone, and is useful for automated analysis.

Here is a snippet from the CSV generated by the ``full_buffer`` programming example:

.. code-block:: c++

    ARCH: grayskull, CHIP_FREQ[MHz]: 1202
    PCIe slot, core_x, core_y, RISC processor type, timer_id, time[cycles since reset], stat value, Run ID, zone name, zone phase, source line, source file
    0,1,1,BRISC,53427 ,11233712278980,0,0,BRISC-FW    ,begin,315,tt-metal/tt_metal/hw/firmware/src/tt-1xx/brisc.cc
    0,1,1,BRISC,118963,11233712334431,0,0,BRISC-FW    ,end  ,315,tt-metal/tt_metal/hw/firmware/src/tt-1xx/brisc.cc
    0,1,1,BRISC,25255 ,11233712279447,0,0,BRISC-KERNEL,begin,40 ,tt-metal/tt_metal/hw/firmware/src/tt-1xx/brisck.cc
    0,1,1,BRISC,90791 ,11233712325701,0,0,BRISC-KERNEL,end  ,40 ,tt-metal/tt_metal/hw/firmware/src/tt-1xx/brisck.cc
    0,1,1,BRISC,36986 ,11233712279499,0,0,TEST-FULL   ,begin,10 ,./kernel.cpp
    0,1,1,BRISC,102522,11233712279792,0,0,TEST-FULL   ,end  ,10 ,./kernel.cpp
    ...

The log includes default markers like ``BRISC-FW`` (profiling a single iteration of the BRISC firmware loop) and ``BRISC-KERNEL`` (profiling the duration of the kernel's ``main`` function). Following these are the custom zones you defined, such as ``TEST-FULL``. The source file and line number can help you trace the origin of each zone.

Tracy GUI Integration
~~~~~~~~~~~~~~~~~~~~~

When a Tracy client is running, the device profiling data is automatically sent to it, allowing for interactive visualization. You can see the execution timeline for each RISC on each core.

The following screenshot shows a high-level view of the profiled zones. You can see that each RISC reports the zones captured under its main ``KERNEL`` scope.

.. image:: ../_static/tracy-device-zoom-out.png
    :alt: Tracy device zoomed out

Zooming in reveals the individual ``TEST-FULL`` zones executing in series.

.. image:: ../_static/tracy-device-zoom-in.png
    :alt: Tracy device zoomed in

Limitations
-----------

- **Buffer Size**: Each core has a limited L1 buffer for storing scope data, with space for only 125 scopes.
- **Clock Sync (Intra-Core)**: The cycle counts from RISCs on the same core are perfectly synced as they read from the same clock counter.
- **Clock Sync (Inter-Core)**: The cycle counts from RISCs on different cores are closely synced but may have minor skews.
- **Clock Sync (Inter-Device)**: The cycle counts from cores on different devices are generally not synced.
