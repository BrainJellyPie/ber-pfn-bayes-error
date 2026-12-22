"""Folders of the input files, the intermediate files and the results."""

import os

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("BERPFN_WORK", os.path.join(ROOT, "work"))
RESULTS = os.environ.get("BERPFN_RESULTS", os.path.join(ROOT, "results"))

DATA = os.path.join(WORK, "data")  # images, texts, tables and encoders, see README.md
RAW = os.path.join(DATA, "raw")  # raw files of the scientific tables and of the images with several annotators
FEATURES = os.path.join(WORK, "features")  # image and text features
TABLES = os.path.join(WORK, "tables")  # standardized tables
POOLS = os.path.join(WORK, "pools")  # pools of examples with the class scores of the teachers
TASKS = os.path.join(WORK, "tasks")  # simulated tasks
DATASETS = os.path.join(WORK, "datasets")  # statistics of the benchmark datasets
CLASSIFIERS = os.path.join(WORK, "classifiers")  # errors of trained classifiers
MODELS = os.path.join(WORK, "models")  # trained estimators

for folder in (FEATURES, TABLES, POOLS, TASKS, DATASETS, CLASSIFIERS, MODELS, RESULTS):
    os.makedirs(folder, exist_ok=True)
