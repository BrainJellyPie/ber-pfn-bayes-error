"""Run every step of the BER-PFN experiments in order.

usage: python run_all_berpfn_experiments.py [FIRST_STEP]

The data files listed in README.md must be in <work>/data. The features, simulated tasks and evaluation rows are
written incrementally and reused when the same command is run again, so after an interruption the sequence can be
restarted from the interrupted step: FIRST_STEP (an integer, the number printed before each step) starts it there.
"""
import os, sys, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
BANK = os.path.join(paths.WORK, "bank")
EVALS = os.path.join(paths.WORK, "evals")
TAB = "mnist,fashion,letter,covtype,pendigits,satimage,optdigits"
EMB = "agnews,c10_clip,c10_rn18,c100_clip"

STEPS = [
    # frozen features of the image and text datasets
    ["extract_embeddings.py", paths.DATA, "1"],
    # reduced comparison estimator BER-PFN-base
    ["base_estimator.py"],
    # simulated tasks: OUT SEED N_TASKS MONTE_CARLO_SIZE [SLOW_BASELINES_EVERY]
    ["gen_bank.py", os.path.join(BANK, "train_s404.pkl"), "404", "5000", "15000"],
    ["gen_bank.py", os.path.join(BANK, "train_s414.pkl"), "414", "5000", "15000"],
    ["gen_bank.py", os.path.join(BANK, "val_s505.pkl"), "505", "2000", "15000"],
    ["gen_bank.py", os.path.join(BANK, "test_s606.pkl"), "606", "2000", "50000", "5"],
    ["gen_bank.py", os.path.join(BANK, "cal_s707.pkl"), "707", "500", "15000"],
    ["gen_bank.py", os.path.join(BANK, "cal_s717.pkl"), "717", "500", "15000"],
    # benchmarks with real inputs: SUITE SHARD N_SHARDS OUT [REPRESENTATIONS]
    ["real_suites.py", "teacher", "0", "1", os.path.join(EVALS, "teacher_tab.pkl"), TAB],
    ["real_suites.py", "teacher", "0", "1", os.path.join(EVALS, "teacher_emb.pkl"), EMB],
    ["real_suites.py", "feebee", "0", "1", os.path.join(EVALS, "feebee_tab.pkl"), TAB],
    ["real_suites.py", "feebee", "0", "1", os.path.join(EVALS, "feebee_emb.pkl"), EMB],
    ["real_suites.py", "c10h", "0", "1", os.path.join(EVALS, "c10h_emb.pkl")],
    ["real_suites.py", "ladder", "0", "1", os.path.join(EVALS, "ladder_all.pkl")],
    # choice of the anchor on validation tasks and the development representations
    ["anchor_study.py"],
    # final model, interval calibration, ablations and evaluation
    ["make_results.py"],
    # repeated ablations and prior variants with five seeds, recalibrated Cover-Hart baselines
    ["multiseed.py", "1,2,3,4"],
    ["prior_variants.py", "0,1,2,3,4"],
    ["recalibrated_ch.py"],
    # learning curves of reference classifiers on real labels
    ["classifier_curves.py"],
]

if __name__ == "__main__":
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for d in (paths.WORK, BANK, EVALS, paths.RESULTS):
        os.makedirs(d, exist_ok=True)
    t0 = time.time()
    for i, step in enumerate(STEPS):
        if i < first:
            continue
        print(f"[{i}] {' '.join(step)}", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, step[0])] + step[1:], check=True)
    print(f"all steps finished in {time.time() - t0:.0f}s", flush=True)
