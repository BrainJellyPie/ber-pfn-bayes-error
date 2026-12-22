"""Choice of the anchor and of the distance-resolved Cover-Hart statistics.

The compared models differ only in these two choices. The comparison uses the second half of the simulated validation
tasks and the representations MNIST, Fashion-MNIST and Letter.

usage: python anchor_selection.py      writes results/anchor_selection.json
"""

import json
import os

import numpy as np

import paths
from benchmark_tools import TRAINING, VALIDATION, load, load_tasks
from berpfn import BERPFN, ONE_MODEL, add_distance_resolved, statistics_table
from pools import SELECTION

VARIANTS = {
    "Cover-Hart anchor": dict(anchor="ch_1nn", distance_resolved=False),
    "Cover-Hart anchor with distance-resolved statistics": dict(anchor="ch_1nn"),
    "distance-resolved Cover-Hart anchor": dict(anchor="ch_q1"),
}

if __name__ == "__main__":
    T, ber, _ = load_tasks(*TRAINING)
    T_val, ber_val, _ = load_tasks(*VALIDATION)
    half = len(ber_val) // 2
    semi = [r for r in load("semi_synthetic") if r["rep"] in SELECTION]
    noisy = [r for r in load("label_noise") if r["rep"] in SELECTION]
    low, high = (np.array([r[k] for r in noisy]) for k in ("low", "high"))

    def errors(estimate):
        """Errors x 100 of a function that maps a table of statistics to estimates."""
        e_val = estimate(T_val[half:]) - ber_val[half:]
        e_semi = estimate(statistics_table(semi)) - np.array([r["ber"] for r in semi])
        e = estimate(statistics_table(noisy))
        distance = np.maximum(low - e, 0) + np.maximum(e - high, 0)
        return dict(
            validation_tasks=float(100 * np.abs(e_val).mean()),
            semi_synthetic=float(100 * np.abs(e_semi).mean()),
            label_noise_distance=float(100 * distance.mean()),
            label_noise_inside=float((distance <= 1e-9).mean()),
        )

    out = {}
    for name, options in VARIANTS.items():
        model = BERPFN(seeds=(0,), **ONE_MODEL, **options).fit(T, ber, T_val[:half], ber_val[:half])
        out[name] = errors(model.predict)
    for name, column in (("Cover-Hart estimate", "ch_1nn"), ("distance-resolved Cover-Hart estimate", "ch_q1")):
        out[name] = errors(lambda S: add_distance_resolved(S)[column].to_numpy())
    with open(os.path.join(paths.RESULTS, "anchor_selection.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
