# Task 1942: run1942.sh's paths on yyz2-c21u08 (sourced there only; this file is not staged on blx04, whose lint
# refuses a job script that names a path under a mount). Task 1946's build, tree, leaf and voice are only read.
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1942; B=$T/build-91b739f8f40b; W=$T/tree-c43101b15110; IN=$Q/in
V1T=$T/t1946/in/v1t.safetensors; UPS=$T/models/upscaler/upscaler.safetensors; DIT=$T/cache/dit; VOICE0=$IN/male3.wav
MP_PLAIN=$T/models/minimax-h3; MP_VOICE=$T/models-t1946/minimax-h3; PYBIN=$T/venv/bin; KILL=
# where a masking variable hides the chips, this is not a broker job: nothing is opened (it is never unset here)
export TT_METAL_CACHE=$Q/cache/jit-91b739f8f40b TT_METAL_KERNEL_PATH=$W HOME=$Q/home PATH=$PYBIN:$PATH
