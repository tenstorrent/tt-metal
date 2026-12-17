#!/bin/bash
# usage: basetest.sh <worktree>  -- the five named C2S tests against build 91b739f8f40b
W=$1; B=/home/smarton/fasth3/data/builds/91b739f8f40b
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib
cd $W && exec /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -q -p no:cacheprovider \
  models/tt_dit/tests/models/minimax_h3/test_c2s_minimax_h3.py \
  -k "test_the_key_names_a_mode_and_unset_is_off or test_the_coarse_grid_is_two_thirds_of_a_full_grid_that_has_one or test_coarse_sigmas_are_the_full_grids_states_as_the_coarse_grid_holds_them or test_the_resize_keeps_noise_white_and_splits_it_into_two_bands or test_the_coarse_noise_rows_are_the_requests_noise_resized"
