"""Locations of the working files (data, simulated tasks, evaluations, models) and of the results."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("BERPFN_WORK", os.path.join(ROOT, "work"))
RESULTS = os.environ.get("BERPFN_RESULTS", os.path.join(ROOT, "results_fullval"))
DATA = os.path.join(WORK, "data")
