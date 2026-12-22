"""Reproduce the experiments of the paper, from the public data files to the tables of results.

usage: python run_all_berpfn_experiments.py [STEP]

The data files listed in README.md belong in work/data. STEP is the number of the first step (default 0).
"""

import os
import subprocess
import sys

FEATURES = (
    "c10_clip,c10_rn18,c100_clip,agnews,c10_rn18_more,c100_clip_more,agnews_more,c10_dino,c100_dino,"
    "plankton,benthic,turkey,micebone,plankton_dino,benthic_dino,turkey_dino,micebone_dino"
)
SEEDS = "0,1,2,3,4"

STEPS = [
    # features, tables and simulated tasks
    "extract_features.py " + FEATURES,
    "scientific_tables.py",
    "berpfn_base.py",
    "simulate_tasks.py train_404",
    "simulate_tasks.py train_414",
    "simulate_tasks.py validation_505",
    "simulate_tasks.py test_606",
    "simulate_tasks.py calibration_707",
    "simulate_tasks.py calibration_717",
    "irrelevant_features.py tasks",
    # the estimator
    "train.py",
    # main benchmarks with real inputs and choice of the anchor
    "real_benchmarks.py semi_synthetic",
    "real_benchmarks.py label_noise",
    "real_benchmarks.py cifar10h",
    "real_benchmarks.py real_labels",
    "real_benchmarks.py real_labels_tables",
    "anchor_selection.py",
    # variants of the semi-synthetic benchmark
    "benchmark_variants.py noisy_teacher",
    "benchmark_variants.py other_teachers",
    "benchmark_variants.py two_classes",
    "benchmark_variants.py class_noise",
    "larger_datasets.py",
    "preprocessing.py",
    # recurring inputs, human labels and simulated measurements
    "recurring_inputs.py tables",
    "recurring_inputs.py variants",
    "recurring_inputs.py stations",
    "human_labels.py cifar10h_pools",
    "human_labels.py annotated_images",
    "human_labels.py annotated_images_dino",
    "photon_counts.py",
    # classifiers trained on real labels
    "learning_curves.py",
    "classifiers.py",
    "large_tables.py tables",
    "large_tables.py higgs",
    # semi-synthetic datasets with chosen Bayes errors
    "chosen_bayes_errors.py further_representations",
    "chosen_bayes_errors.py small",
    "chosen_bayes_errors.py below_classifier",
    "chosen_bayes_errors.py at_classifier",
    "chosen_bayes_errors.py large_tables",
    "chosen_bayes_errors.py many_classes",
    # other estimators and reduced models
    "classical_estimators.py",
    "reference_estimators.py calibrated",
    "reference_estimators.py linear",
    "reference_estimators.py recalibrated",
    "ablations.py " + SEEDS,
    "prior_and_statistics.py " + SEEDS,
    "irrelevant_features.py compare",
    # tables of results
    "benchmark_summary.py",
    "classifier_comparison.py",
    "estimator_comparison.py",
    "interval_baselines.py",
    "prior_distance.py",
    "robustness_summary.py",
]

if __name__ == "__main__":
    folder = os.path.dirname(os.path.abspath(__file__))
    environment = dict(os.environ, OMP_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for i, step in enumerate(STEPS[first:], first):
        print(f"step {i}: {step}", flush=True)
        subprocess.run([sys.executable, *step.split()], cwd=folder, env=environment, check=True)
