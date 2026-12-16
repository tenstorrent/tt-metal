# Distributed Programming Examples

This directory contains examples of distributed programming model using the TT-Metalium API.

They are intended to be simple demonstrations for distributed program dispatch, distributed memory management, and end-to-end distributed program execution.

Users familiar with the single-device TT-Metal programming model will find the distributed programming model to be a natural extension.

| Example | What it shows |
|---|---|
| [1_distributed_program_dispatch](1_distributed_program_dispatch/distributed_program_dispatch.cpp) | Running one program (a `ProgramSpec`) on every device of a 2x4 mesh with a `MeshWorkload` |
| [2_distributed_buffer_rw](2_distributed_buffer_rw/distributed_buffer_rw.cpp) | Writing and reading a different shard of a `MeshBuffer` on each device |
