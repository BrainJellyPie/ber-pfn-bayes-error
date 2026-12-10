# BER-PFN

BER-PFN estimates the Bayes error of a labeled classification dataset. It summarizes the dataset by 86 statistics,
most of them derived from nearest neighbors, and a gradient-boosted corrector trained on 10,000 simulated tasks with
known Bayes error maps these statistics to an estimate and a 90% interval. This repository contains the code of the
task prior, the statistics, the estimator, the baselines and all experiments of the manuscript.

## Requirements

Python 3.13 and the packages in `requirements.txt` (`pip install -r requirements.txt`). All steps run on CPUs.

## Files

| file | content |
|---|---|
| `berlib.py` | task prior with known Bayes error, summary statistics, classical baselines |
| `train_models.py` | corrector, quantile models and split-conformal calibration |
| `analysis.py` | estimates of all methods, errors, ranks and cluster-bootstrap intervals |
| `base_lib.py`, `base_estimator.py` | BER-PFN-base, the reduced estimator used for comparison |
| `gen_bank.py` | simulated tasks with their statistics (and the slower baselines on a subset) |
| `extract_embeddings.py` | CLIP, ResNet-18 and MiniLM features of the image and text datasets |
| `real_suites.py` | semi-synthetic, label-noise, CIFAR-10H and sample-size benchmarks on real inputs |
| `anchor_study.py` | choice of the anchor on validation tasks and three development representations |
| `make_results.py` | final model, interval calibration, ablations and evaluation on all benchmarks |
| `multiseed.py`, `prior_variants.py` | ablations and prior variants repeated with five seeds |
| `recalibrated_ch.py` | correctors that see only the Cover-Hart estimate and the size and class statistics |
| `classifier_curves.py` | learning curves of reference classifiers on real labels |
| `run_all_berpfn_experiments.py` | all steps in order |
| `paths.py` | working and result folders |

## Data

The datasets are public (see the Data availability statement of the manuscript). Place the following files in
`work/data/`:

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
| `minilm.onnx`, `minilm_tokenizer.json` | ONNX export and tokenizer of the all-MiniLM-L6-v2 sentence encoder |

The working folder (`work/`) and the result folder (`results_fullval/`) can be moved with the environment variables
`BERPFN_WORK` and `BERPFN_RESULTS`.

## Running the experiments

```
python run_all_berpfn_experiments.py
```

runs the following steps in order and writes all results to `results_fullval/` (JSON files and `paper_tables.txt`).

| step | command | output |
|---|---|---|
| features of the image and text datasets | `extract_embeddings.py work/data 1` | `work/emb/` |
| BER-PFN-base | `base_estimator.py` | `work/models/berpfn_base.pkl` |
| training tasks | `gen_bank.py work/bank/train_s404.pkl 404 5000 15000` and seed 414 | `work/bank/` |
| validation tasks | `gen_bank.py work/bank/val_s505.pkl 505 2000 15000` | `work/bank/` |
| test tasks | `gen_bank.py work/bank/test_s606.pkl 606 2000 50000 5` | `work/bank/` |
| calibration tasks | `gen_bank.py work/bank/cal_s707.pkl 707 500 15000` and seed 717 | `work/bank/` |
| benchmarks with real inputs | `real_suites.py SUITE 0 1 work/evals/SUITE_PART.pkl [REPRESENTATIONS]` | `work/evals/` |
| choice of the anchor | `anchor_study.py` | `results_fullval/anchor_study.json` |
| final model and evaluation | `make_results.py` | `work/models/`, `results_fullval/` |
| five seeds | `multiseed.py 1,2,3,4`, `prior_variants.py 0,1,2,3,4` | `results_fullval/` |
| recalibrated Cover-Hart baselines | `recalibrated_ch.py` | `results_fullval/recalibrated_ch.json` |
| classifier learning curves | `classifier_curves.py` | `results_fullval/classifier_curves.json` |

The arguments of `gen_bank.py` are the output file, the random seed, the number of tasks, the number of Monte Carlo
samples for the Bayes error and, optionally, the spacing of the tasks on which the slower baselines are computed. The
seeds are part of the file names. The benchmark suites are `teacher` (semi-synthetic), `feebee` (label noise), `c10h`
(CIFAR-10H) and `ladder` (real labels at several sample sizes). The `teacher` and `feebee` suites are run separately
for the pixel and tabular representations (`_tab`) and for the feature representations (`_emb`), as in
`run_all_berpfn_experiments.py`.

## Estimating the Bayes error of a new dataset

After `make_results.py train`, the trained estimator is in `work/models/berpfn.pkl`. For features `X` (an `n x D` array,
standardized or scaled to unit length as appropriate) and labels `y` coded as `0, ..., C-1`:

```python
import pickle, warnings
import berlib as bl, train_models as tm
warnings.filterwarnings("ignore")

model = pickle.load(open("work/models/berpfn.pkl", "rb"))
T = tm.tok_frame([{"tok": bl.tokens(X, y, C, seed=0)}])
estimate = model.predict(T)[0]
lower, upper = (v[0] for v in model.conformal(T))
```
