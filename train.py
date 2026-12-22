"""Train BER-PFN on the simulated tasks and calibrate its interval on separate simulated tasks.

usage: python train.py      writes work/models/berpfn.pkl
"""

import os
import pickle

import paths
from benchmark_tools import CALIBRATION, TRAINING, VALIDATION, load_tasks
from berpfn import BERPFN

if __name__ == "__main__":
    T, ber, _ = load_tasks(*TRAINING)
    T_val, ber_val, _ = load_tasks(*VALIDATION)
    stop = len(ber_val) // 2  # the second half of the validation tasks is used to choose the anchor
    model = BERPFN().fit(T, ber, T_val[:stop], ber_val[:stop])
    model.calibrate(*load_tasks(*CALIBRATION)[:2])
    with open(os.path.join(paths.MODELS, "berpfn.pkl"), "wb") as f:
        pickle.dump(model, f)
    print("BER-PFN:", len(ber), "training tasks, widening of the interval", round(model.widening, 4))
