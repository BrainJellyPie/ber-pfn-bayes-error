"""Simulated classification tasks with a known Bayes error and their summary statistics.

The tasks of a set come from one or two streams of random numbers, each given by its seed and its number of tasks.

usage: python simulate_tasks.py {train_404,train_414,validation_505,test_606,calibration_707,calibration_717}
"""

import os
import pickle
import sys

import numpy as np

import berpfn_base
import paths
from baselines import estimates_from_data
from dataset_statistics import summary_statistics
from task_prior import sample_task

STREAMS = {
    "train_404": [(404, 500), (3959904, 4500)],
    "train_414": [(414, 500), (3959914, 4500)],
    "validation_505": [(505, 2000)],
    "test_606": [(606, 750), (5939856, 1250)],
    "calibration_707": [(707, 500)],
    "calibration_717": [(717, 500)],
}


def simulate(seed, count, samples=15000, **options):
    """Yield the description, Bayes error and statistics of `count` tasks with at least two observed classes."""
    rng = np.random.default_rng(seed)
    while count > 0:
        X, y, ber, task = sample_task(rng, samples=samples, **options)
        if len(np.unique(y)) < 2:
            continue
        task.update(ber=ber, statistics=summary_statistics(X, y, task["C"], seed=int(rng.integers(1 << 30))))
        count -= 1
        yield X, y, task


def save_tasks(name, tasks):
    with open(os.path.join(paths.TASKS, name + ".pkl"), "wb") as f:
        pickle.dump(tasks, f)
    print(name, len(tasks), "tasks")


if __name__ == "__main__":
    name = sys.argv[1]
    test = name.startswith("test")
    tasks = []
    for seed, count in STREAMS[name]:
        for X, y, task in simulate(seed, count, samples=50000 if test else 15000):
            i = len(tasks)
            if test and i % 5 == 0:  # slower baselines on 400 of the test tasks
                task["baselines"] = estimates_from_data(X, y, task["C"], seed=i)
                task["berpfn_base"] = berpfn_base.estimate(X, y, task["C"], seed=i)
            tasks.append(task)
    save_tasks(name, tasks)
