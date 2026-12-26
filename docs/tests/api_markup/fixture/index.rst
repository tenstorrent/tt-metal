Repro
=====

API index (autosummary table — row 6)
-------------------------------------

.. autosummary::

   ttnn_like.add
   ttnn_like.subtract
   ttnn_like.remainder

API page (field-list + dtypes table + example — rows 3/4/5)
-----------------------------------------------------------

.. autofunction:: ttnn_like.remainder

C++ page (breathe-shaped parameter table)
-----------------------------------------

.. cpp:function:: void tt_metal_launch(int device_id, int core_count)

   Launches a kernel on the given device.

   .. list-table::

      * - device_id
        - the device to launch on
      * - core_count
        - how many cores to use

C++ page with a header row (Breathe's "Argument / Description" form)
--------------------------------------------------------------------

.. cpp:function:: void tt_metal_wait(int device_id, int timeout_ms)

   Waits for the device.

   .. list-table::
      :header-rows: 1

      * - Argument
        - Description
      * - device_id
        - the device to wait on
      * - timeout_ms
        - how long to wait, in milliseconds

C++ page with a template parameter table and an argument table
--------------------------------------------------------------

.. cpp:function:: template<bool approx> void tt_metal_exp(int idst)

   Computes the exponential of a tile.

   .. list-table::
      :header-rows: 1

      * - Template Parameter
        - Description
      * - approx
        - use the approximate mode

   .. list-table::
      :header-rows: 1

      * - Argument
        - Description
      * - idst
        - the tile's index in the destination register

C++ page with a class whose member functions each have an argument table
------------------------------------------------------------------------

.. cpp:class:: TtMetalQueue

   A command queue.

   .. cpp:function:: void push(int command_id)

      Pushes a command.

      .. list-table::
         :header-rows: 1

         * - Argument
           - Description
         * - command_id
           - the command to push

   .. cpp:function:: void finish(int timeout_ms)

      Waits for the queue to drain.

      .. list-table::
         :header-rows: 1

         * - Argument
           - Description
         * - timeout_ms
           - how long to wait, in milliseconds

C++ page with a "Param Type | Name | Description" table
-------------------------------------------------------

.. cpp:function:: void tt_metal_pack(int icb)

   Packs a tile.

   .. list-table::
      :header-rows: 1

      * - Param Type
        - Name
        - Description
      * - Function
        - icb
        - the output circular buffer

Returns field in the form the ttnn pages emit
----------------------------------------------

.. py:function:: ttnn_like_op(a)

   Does a thing.

   :param a: the input tensor.
   :type a: ttnn.Tensor
   :returns: *ttnn.Tensor* -- the output tensor.

Usage
-----

Repeated on purpose: two sections share this title, so Sphinx has to dedupe
the second anchor. The right-hand TOC reads those anchors, and a TOC that
derived them from the heading text instead would send both entries here.

Usage
-----

The second one. Its anchor is not ``usage``.
