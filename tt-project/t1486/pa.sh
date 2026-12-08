#!/bin/bash
# Task 1486: the port cell of mode a (see port1486.sh); the lane runs job scripts without arguments.
exec bash "$(dirname "$0")/port1486.sh" a
