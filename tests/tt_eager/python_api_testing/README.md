# Running the python tests
After you have compiled the project in project root, run the following to be able
to run the python tests
```
cd $TT_METAL_HOME # Make sure you exported this env var already
source python_env/bin/activate
pytest tests/tt_eager/python_api_testing/unit_testing/misc/test_concat.py # Example test
```
