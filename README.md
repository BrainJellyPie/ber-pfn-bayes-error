# BER-PFN

BER-PFN estimates the Bayes error of a labeled classification dataset, the lowest error that any classifier can reach with
the given inputs. It summarizes the dataset by 86 statistics, most of them derived from nearest neighbors. A
gradient-boosted corrector, trained on 10,000 simulated tasks with known Bayes errors, turns these statistics into an
estimate and a 90% interval. This repository contains the code of the paper "A model trained on simulated tasks estimates
the error floor of real classification data".

## Installation

The code runs on CPUs with Python 3.13.

```
pip install -r requirements.txt
```

## Estimating the Bayes error of a dataset

The estimator needs the simulated tasks and one training step:

```
for tasks in train_404 train_414 validation_505 calibration_707 calibration_717; do python simulate_tasks.py $tasks; done
python train.py
```

For inputs `X` (an `n x D` array, standardized or scaled to unit length as appropriate) and labels `y` in `0, ..., C-1`:

```python
import pickle

from berpfn import statistics_table
from dataset_statistics import summary_statistics

with open("work/models/berpfn.pkl", "rb") as f:
    model = pickle.load(f)
T = statistics_table([dict(statistics=summary_statistics(X, y, C))])
estimate = model.predict(T)[0]
lower, upper = (end[0] for end in model.interval(T))
```

This interval is calibrated on simulated tasks. The 90% interval of the paper also uses a calibration on real inputs, which
needs BER-PFN-base (`python berpfn_base.py`) and the semi-synthetic benchmark (`python real_benchmarks.py semi_synthetic`):

```python
from evaluation import dataset_table, with_interval

D = with_interval(dataset_table([dict(rep="new dataset", statistics=summary_statistics(X, y, C), ber=float("nan"))]))
lower, upper = D.lower[0], D.upper[0]
```

## Files

| file | content |
|---|---|
| `task_prior.py` | prior over simulated tasks with known Bayes errors |
| `dataset_statistics.py` | the 86 summary statistics |
| `berpfn.py`, `train.py` | the estimator and its training |
| `berpfn_base.py` | the reduced estimator BER-PFN-base |
| `baselines.py`, `classical_estimators.py`, `reference_estimators.py` | classical estimators and simple corrections of the Cover-Hart estimate |
| `evaluation.py` | estimates of all methods, the 90% interval and error measures |
| `simulate_tasks.py` | simulated training, validation, calibration and test tasks |
| `extract_features.py`, `scientific_tables.py`, `pools.py` | image and text features, tables, and pools with the class scores of the teachers |
| `real_benchmarks.py` | semi-synthetic benchmark, label noise, CIFAR-10H and real labels |
| `benchmark_variants.py`, `larger_datasets.py` | other teachers, two classes, noisy teachers, class-dependent noise, 32,000 examples |
| `chosen_bayes_errors.py` | further representations, small Bayes errors, Bayes errors relative to a classifier, 100 classes |
| `recurring_inputs.py` | real labels whose Bayes error follows from recurring inputs |
| `human_labels.py` | label distributions of human annotators |
| `photon_counts.py` | simulated measurements with an exact likelihood |
| `preprocessing.py` | transformations of the inputs that keep the Bayes error |
| `learning_curves.py`, `classifiers.py`, `large_tables.py` | classifiers trained on real labels |
| `anchor_selection.py`, `ablations.py`, `prior_and_statistics.py`, `irrelevant_features.py` | choice of the anchor and models with reduced or extended priors and statistics |
| `benchmark_summary.py`, `classifier_comparison.py`, `estimator_comparison.py`, `interval_baselines.py`, `prior_distance.py`, `robustness_summary.py` | tables of results |
| `run_all_berpfn_experiments.py` | order of the steps |
| `benchmark_tools.py`, `paths.py` | shared functions and folders |

## Data

All datasets are public (see the Data availability statement of the paper). Place the following files in `work/data/`:

| file(s) | content |
|---|---|
| `mnist.npz` | MNIST, arrays `x_train`, `y_train`, `x_test`, `y_test` |
| `fashion_train.parquet`, `fashion_test.parquet` | Fashion-MNIST, columns `image` (PNG bytes) and `label` |
| `cifar10_train.parquet`, `cifar10_test.parquet` | CIFAR-10, columns `img` (PNG bytes) and `label` |
| `cifar100_train.parquet`, `cifar100_test.parquet` | CIFAR-100, columns `img` (PNG bytes) and `fine_label` |
| `cifar10h-probs.npy` | CIFAR-10H label distributions of the 10,000 CIFAR-10 test images |
| `agnews_train.parquet` | AG News training split, columns `text` and `label` |
| `letter.data` | UCI Letter Recognition |
| `covtype.data.gz` | UCI Covertype |
| `pendigits.tra`, `pendigits.tes` | UCI Pen-Based Recognition of Handwritten Digits |
| `optdigits.tra`, `optdigits.tes` | UCI Optical Recognition of Handwritten Digits |
| `sat.trn`, `sat.tst` | UCI Statlog (Landsat Satellite) |
| `clip_vision.onnx` | ONNX export of the CLIP ViT-B/32 vision encoder with the output `image_embeds` |
| `resnet18.onnx` | ONNX export of the ImageNet ResNet-18 classifier with the output `logits` |
| `dinov2s.onnx` | ONNX export of the DINOv2 ViT-S/14 image encoder; the class token of the first output is used |
| `minilm.onnx`, `minilm_tokenizer.json` | ONNX export and tokenizer of the all-MiniLM-L6-v2 sentence encoder |

The files of the scientific tables and of the images with several annotators belong in `work/data/raw/`:

| file(s) | source |
|---|---|
| `rainsnow.csv` | rain and snow observations, doi:10.5061/dryad.c9h35 |
| `diabetes.csv`, `skin.zip`, `census.zip` | UCI: CDC diabetes health indicators, skin segmentation, census income (KDD) |
| `magic04.data`, `miniboone.txt`, `susy_head.gz` | UCI: MAGIC gamma telescope, MiniBooNE, first 1.2 million rows of SUSY |
| `higgs.pq`, `jets.pq` | OpenML data sets 23512 and 42468 (Parquet) |
| `helena.arff` | OpenML data set 41169 |
| `higgs_head.gz` | UCI: first 3.2 million rows (or all rows) of HIGGS |
| `crop.zip`, `sensorless.zip`, `drybean.zip`, `har.zip`, `gasdrift.zip`, `eeg.zip` | UCI: crop mapping, sensorless drive, dry bean, human activity recognition, gas sensor array drift, EEG eye state |
| `shuttle.trn.Z`, `shuttle.tst` | UCI: Statlog (Shuttle), both files compressed as in the repository |
| `Plankton.zip`, `Benthic.zip`, `Turkey.zip`, `MiceBone.zip` | images with labels from several annotators, doi:10.5281/zenodo.8115942 |

## Reproducing the paper

```
python run_all_berpfn_experiments.py
```

The script lists the steps in order. Intermediate files are written to `work/` and results to `results/`; the environment
variables `BERPFN_WORK` and `BERPFN_RESULTS` select other folders. The usage line at the top of each file describes how to
run a single step. The random seeds are fixed. Between processors, small differences can occur for tables with many equal
distances, because the order of equally distant neighbors is not unique.

| results | content |
|---|---|
| `paper_tables.txt`, `benchmarks.json`, `estimates/` | errors, ranks and intervals of all methods on every benchmark, estimates for every dataset |
| `classifier_comparison.json`, `learning_curves.json` | estimates and intervals compared with trained classifiers |
| `estimator_comparison.json`, `reference_*.json` | further estimators, affine corrections, real and human labels |
| `interval_baselines.json` | intervals of simpler estimators |
| `prior_distance.json` | distance of the datasets to the simulated tasks |
| `robustness.json` | small Bayes errors, equal class shares, weather stations, 100 classes, bootstrap intervals of the error ratios |
| `anchor_selection.json`, `ablations/`, `prior_and_statistics/`, `irrelevant_features.json` | reduced and extended models |
