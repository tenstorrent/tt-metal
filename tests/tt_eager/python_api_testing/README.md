# Running the python tests
If you have not set up the Python environment yet, run `./create_venv.sh` from the repository root first; building the project does not create it (see [INSTALLING.md](../../../INSTALLING.md)).
After you have compiled the project in project root, run the following to be able
to run the python tests
```
cd $TT_METAL_HOME # Make sure you exported this env var already
source python_env/bin/activate
pytest tests/tt_eager/python_api_testing/unit_testing/misc/test_concat.py # Example test
```
