#!/bin/bash
# Task 1940, on yyz2-c31u02: the reference VAE decode of the device's rows. Set-up (venv, ComfyUI, video VAE), then one
# decode per tail given (0 = all latent frames). Every step skips what is done, so a start after a host restart goes
# on where the last one stopped. An empty file $T/stop keeps it from starting a step.
#   chain1940b.sh <name> <tail>...        CPUS and THREADS as rig1940.sh
set -u
T=/mnt/raid/smarton/fasth3-t1940; name=$1; shift
stopped() { [ -e "$T/stop" ] && { echo "chain1940b: stop file, leaving"; exit 0; }; }
stopped; bash "$T/bin/rig1940.sh" setup venv comfy vae; rc=$?; [ $rc = 0 ] || exit $rc
for tail in "$@"; do stopped; bash "$T/bin/rig1940.sh" dec "$name" "$tail"; rc=$?; [ $rc = 0 ] || exit $rc; done
touch "$T/out-dec/$name.DONE"; echo "chain1940b: all decodes of $name done"
