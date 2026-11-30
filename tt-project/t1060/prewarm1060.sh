#!/bin/bash
# t1060: read main's source weights once so the first device job's conversion reads them from memory, not disk.
# CPU only, through fasth3-cpu (one process, nice 19, cores 16-23). Writes nothing.
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash -c 'cat /home/smarton/models/minimax-h3/transformer/*.safetensors /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors /home/smarton/models/minimax-h3/text_encoder/*.safetensors > /dev/null'
