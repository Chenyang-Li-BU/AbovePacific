# Dependency maintenance

`requirements.txt` lists the direct third-party runtime dependencies for all
Python scripts under `scripts/`. When a script adds, removes, or changes a
dependency, update `requirements.txt` in the same change. Include packages
loaded through pandas or xarray engines as well as packages imported directly.
Leave out Python standard-library modules and dependencies installed
transitively unless a script uses them directly.

Install the dependencies from the project root with
`python -m pip install -r requirements.txt`.
