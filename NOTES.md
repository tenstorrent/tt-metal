# t1989 audio export step (done)
Step lives in serving's h3._pcm (case 2a): patch handed to sulphur, nothing landed, nothing written in /home/sulphur/ltx-server.
Clone: /home/smarton/fasth3/data/t1989/ltx-server (branch audio-export-step, commit on ea56d04505b5, venv .venv, no torch).
Deliverable: /home/smarton/fasth3/private/audio-export-step/ (patch, test, README). Note to sulphur e0159dc49b0e0708.
Test: PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_audio_export_step.py tests/test_audio_limit.py -> 28 passed, 2 skipped; new file 5/5 fail on base.
Rows: 1985 ErosMax fast s42/43/44: side_cut vs arm A max abs 8.9e-8; mono vs arm B 0.0.
Next: nothing; the value comes from the owner's agent after Steve's listen (key h3.AUDIO_EXPORT_STEP).
