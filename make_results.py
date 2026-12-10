"""Train BER-PFN (final model and ablations) on the simulated tasks, calibrate its interval and evaluate every suite.
Writes results_fullval/*.json, results_fullval/paper_tables.txt and the trained models.

usage: python make_results.py [stage ...]   stages: train ablate evaluate   (default: all)
"""
import os, sys, json, pickle, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import berlib as bl, train_models as tm, analysis as an

CACHE = paths.WORK
RES = paths.RESULTS
MOD = os.environ.get("MOD_DIR", CACHE + "/models"); os.makedirs(RES, exist_ok=True); os.makedirs(MOD, exist_ok=True)
stages = sys.argv[1:] or ["train", "ablate", "evaluate"]


def load_bank(names):
    rows = []
    for name, prior in names:
        rr = pickle.load(open(f"{CACHE}/bank/{name}.pkl", "rb"))
        for r in rr:
            r["prior"] = prior
        rows += rr
    T = tm.tok_frame(rows); b = np.array([r["ber"] for r in rows])
    meta = pd.DataFrame([{k: v for k, v in r.items() if k not in ("tok", "heavy")} for r in rows])
    return rows, T, b, meta


_env = lambda k, d: [(x, "main") for x in os.environ.get(k, d).split(",")]
tr_rows, Ttr, btr, Mtr = load_bank(_env("BANKS_TR", "train_s404,train_s414"))
va_rows, Tva, bva, Mva = load_bank(_env("BANKS_VA", "val_s505"))
te_rows, Tte, bte, Mte = load_bank(_env("BANKS_TE", "test_s606"))
cal_rows, Tcal, bcal, _ = load_bank(_env("BANKS_CAL", "cal_s707,cal_s717"))
ES = np.arange(len(bva)) < len(bva) // 2       # first half of the validation tasks: early stopping
print("banks", len(btr), len(bva), len(bte), len(bcal), flush=True)


def fit(mask=None, **kw):
    m = mask if mask is not None else np.ones(len(btr), bool)
    vm = kw.pop("vmask", None)
    vm = ES if vm is None else (ES & vm)
    return tm.BERPFN(**kw).fit(Ttr[m], btr[m], Tva[vm], bva[vm])


if "train" in stages:
    t0 = time.time()
    final = fit(seeds=(0, 1, 2, 3, 4), quantiles=True)
    final.calibrate(Tcal, bcal, alpha=0.1)       # split-conformal calibration on independent simulated tasks
    pickle.dump(final, open(MOD + "/berpfn.pkl", "wb"))
    json.dump({"q": float(final.cq), "n_calibration_tasks": int(len(bcal))}, open(RES + "/calibration.json", "w"), indent=1)
    print("final model", f"{time.time()-t0:.0f}s", "iters", [m.best_iteration_ for m in final.models], "cq", round(final.cq, 4), flush=True)

if "ablate" in stages:
    t0 = time.time(); abl = {}
    one = dict(seeds=(0,), quantiles=False, params={"learning_rate": 0.06})   # ablations: single seed, faster schedule; compared with "full (1 seed)" trained the same way
    abl["full (1 seed)"] = fit(**one)
    for g in tm.GROUPS:
        abl[f"drop:{g}"] = fit(drop=(g,), **one)
    abl["no distance-CH tokens"] = fit(derived=False, **one)          # without the distance-resolved Cover-Hart statistics
    abl["anchor:distance-CH"] = fit(anchor="ch_q1", **one)
    abl["anchor:none"] = fit(anchor="none", **one)
    abl["anchor:median4"] = fit(anchor="median4", **one)
    fam = Mtr.family.to_numpy(); vfam = Mva.family.to_numpy()
    for f in bl.FAMILIES:
        abl[f"lofo:{f}"] = fit(mask=fam != f, vmask=vfam != f, **one)
    abl["prior:gmm-only"] = fit(mask=fam == "gmm", vmask=vfam == "gmm", **one)
    abl["prior:no-teacher"] = fit(mask=fam != "teacher", vmask=vfam != "teacher", **one)
    abl["prior:no-noise"] = fit(mask=Mtr.noise.to_numpy() == "none", vmask=Mva.noise.to_numpy() == "none", **one)
    hier_tr = Mtr["sub"].astype(str).str.contains("hier").to_numpy(); hier_va = Mva["sub"].astype(str).str.contains("hier").to_numpy()
    abl["prior:no-superclass"] = fit(mask=~hier_tr, vmask=~hier_va, **one)
    rs = np.random.default_rng(0); perm = rs.permutation(len(btr))
    for k in (500, 1000, 2000, 4000, 8000):
        m = np.zeros(len(btr), bool); m[perm[:k]] = True
        abl[f"size:{k}"] = fit(mask=m, **one)
    abl["regime:C<=20"] = fit(mask=Mtr.C.to_numpy() <= 20, vmask=Mva.C.to_numpy() <= 20, **one)
    abl["regime:n<=1500"] = fit(mask=Mtr.n.to_numpy() <= 1500, vmask=Mva.n.to_numpy() <= 1500, **one)
    abl["regime:d<=12"] = fit(mask=Mtr.d.to_numpy() <= 12, vmask=Mva.d.to_numpy() <= 12, **one)
    pickle.dump(abl, open(MOD + "/ablations.pkl", "wb"))
    print("ablations", len(abl), f"{time.time()-t0:.0f}s", flush=True)


def binned(err, x, edges, methods, labels=None):
    out = {"edges": list(map(float, edges)), "count": [], "mae": {m: [] for m in methods}, "centers": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (x >= lo) & (x < hi)
        out["count"].append(int(k.sum())); out["centers"].append(float(np.sqrt(max(lo, 1e-9) * hi)) if lo > 0 else float(hi / 2))
        for m in methods:
            out["mae"][m].append(float(err.loc[k, m].mean() * 100) if k.sum() else None)
    if labels:
        out["labels"] = labels
    return out


if "evaluate" in stages:
    final = pickle.load(open(MOD + "/berpfn.pkl", "rb")); abl = pickle.load(open(MOD + "/ablations.pkl", "rb"))
    J = {}
    # ------------------------------------------------------------------ synthetic held-out test bank
    E, T = an.estimates(te_rows, final); err = an.errors(E, te_rows)
    cheap = ["BER-PFN", "BER-PFN-base"] + list(bl.CHEAP)
    hv = Mte.index[[("heavy" in r) for r in te_rows]].to_numpy()
    syn = {"n_all": len(te_rows), "n_heavy": int(len(hv))}
    syn["mae_all"] = {m: float(err[m].mean() * 100) for m in cheap if err[m].notna().all()}
    syn["mae_heavy"] = {m: float(err.loc[hv, m].mean() * 100) for m in an.METHODS}
    syn["rank_heavy"] = {k: float(v) for k, v in an.mean_rank(err.loc[hv], an.METHODS).items()}
    syn["bias_all"] = {m: float((E[m] - bte).mean() * 100) for m in cheap if E[m].notna().all()}
    syn["scatter"] = {"truth": np.round(bte, 4).tolist(), **{m: np.round(E[m].to_numpy(), 4).tolist() for m in ["BER-PFN", "1NN Cover-Hart", "1NN-extrapolate (Cover-Hart)"]}}
    lm = ["BER-PFN", "BER-PFN-base", "1NN Cover-Hart", "1NN-extrapolate (Cover-Hart)", "kNN-LOO (best k)", "Gaussian (LDA) plug-in"]
    syn["curves"] = {
        "ber": binned(err, bte, np.array([0, 0.01, 0.03, 0.07, 0.15, 0.3, 0.5, 1.0]), lm),
        "d": binned(err, Mte.d.to_numpy(), np.array([1, 2, 4, 8, 16, 32, 49]), lm),
        "n": binned(err, Mte.n.to_numpy(), np.array([300, 600, 1200, 2400, 5001]), lm),
        "C": binned(err, Mte.C.to_numpy(), np.array([2, 4, 11, 31, 101]), lm),
    }
    best_cheap = lambda idx: min(list(bl.CHEAP), key=lambda m: err.loc[idx, m].mean())
    syn["lofo"] = []
    for f in bl.FAMILIES:
        idx = Mte.index[Mte.family == f]
        pf = abl[f"lofo:{f}"].predict(T.loc[idx]); bb = best_cheap(idx)
        syn["lofo"].append(dict(family=f, n=int(len(idx)), full=float(err.loc[idx, "BER-PFN"].mean() * 100),
                                lofo=float(np.abs(pf - bte[idx]).mean() * 100), best=float(err.loc[idx, bb].mean() * 100), best_name=bb))
    syn["regime"] = []
    for key, name, sel in (("regime:C<=20", "C > 20", Mte.C > 20), ("regime:n<=1500", "n > 1500", Mte.n > 1500), ("regime:d<=12", "d > 12", Mte.d > 12)):
        idx = Mte.index[sel]; pr = abl[key].predict(T.loc[idx]); bb = best_cheap(idx)
        syn["regime"].append(dict(name=name, n=int(len(idx)), full=float(err.loc[idx, "BER-PFN"].mean() * 100),
                                  regime=float(np.abs(pr - bte[idx]).mean() * 100), best=float(err.loc[idx, bb].mean() * 100), best_name=bb))
    lo, hi = final.conformal(T)
    syn["conformal"] = {"coverage": float(((bte >= lo) & (bte <= hi)).mean()), "width": float((hi - lo).mean() * 100)}
    syn["rough"] = {"r": np.round(Mte.nn_tv_ratio.to_numpy(), 4).tolist(), "err_berpfn": np.round(err["BER-PFN"].to_numpy() * 100, 3).tolist(),
                    "err_ch": np.round(err["1NN Cover-Hart"].to_numpy() * 100, 3).tolist()}
    J["synthetic"] = syn
    json.dump(J, open(RES + "/synthetic.json", "w"))
    A = {k: float(np.abs(m.predict(T) - bte).mean() * 100) for k, m in abl.items()}; A["n_train"] = int(len(btr))
    json.dump(A, open(RES + "/ablation_synth.json", "w"))
    print("synthetic", {k: round(v, 3) for k, v in syn["mae_all"].items()}, flush=True)

    # ------------------------------------------------------------------ real-data suites
    import real_suites as rs_

    def load_suite(name):
        rows = []
        for fn in sorted(os.listdir(CACHE + "/evals")):
            if fn.startswith(name + "_") and fn.endswith(".pkl"):
                rows += pickle.load(open(CACHE + "/evals/" + fn, "rb"))
        return rows

    def summarize(rows, kind, cluster_keys, fine_keys):
        E, T = an.estimates(rows, final, extra_models={k: v for k, v in abl.items()})
        err = an.errors(E, rows, "exact" if kind == "exact" else "interval")
        D = pd.DataFrame([{k: r.get(k) for k in ("rep", "teacher", "beta", "rho", "n", "r", "ber", "lo", "hi", "C", "nn_tv_ratio")} for r in rows])
        clusters = D[cluster_keys].astype(str).agg("|".join, axis=1).to_numpy()
        fine = D[fine_keys].astype(str).agg("|".join, axis=1).to_numpy()
        out = {"n_datasets": len(rows), "mae": {m: float(err[m].mean() * 100) for m in an.METHODS}}
        bb = an.best_baseline(err); out["best_baseline"] = bb
        out["ratio"] = an.cluster_boot_ratio(err, "BER-PFN", bb, clusters)
        out["ratio_base"] = an.cluster_boot_ratio(err, "BER-PFN-base", bb, clusters)
        out["rank"] = {k: float(v) for k, v in an.mean_rank(err, an.METHODS).items()}
        out["win_vs_best"] = float((err["BER-PFN"] < err[bb]).mean())
        from scipy.stats import wilcoxon
        out["wilcoxon_p"] = float(wilcoxon(err["BER-PFN"], err[bb]).pvalue) if (err["BER-PFN"] != err[bb]).any() else 1.0
        out["n_clusters"] = int(len(np.unique(clusters)))
        out["per_rep"] = {}
        for rep in rs_.REPS:
            k = (D.rep == rep).to_numpy()
            if not k.any():
                continue
            e = err[k]; bbr = an.best_baseline(e)
            out["per_rep"][rep] = {"n": int(k.sum()), "mae": {m: float(e[m].mean() * 100) for m in an.METHODS}, "best_baseline": bbr,
                                   "ratio": an.cluster_boot_ratio(e, "BER-PFN", bb, fine[k]),
                                   "ratio_own": an.cluster_boot_ratio(e, "BER-PFN", bbr, fine[k]),
                                   "rank": {kk: float(v) for kk, v in an.mean_rank(e, an.METHODS).items()}}
        if kind != "exact":   # interval suites: fraction of datasets inside the interval, and error difference (ratio undefined when best = 0)
            out["hit"] = {m: float((err[m] <= 1e-9).mean()) for m in an.METHODS}
            out["diff"] = an.cluster_boot_diff(err, "BER-PFN", bb, clusters)
            out["diff_ch"] = an.cluster_boot_diff(err, "BER-PFN", "1NN Cover-Hart", clusters)
            sgn = {}
            for m in an.METHODS:
                below = (E[m].to_numpy() < D.lo.to_numpy() - 1e-9).mean(); above = (E[m].to_numpy() > D.hi.to_numpy() + 1e-9).mean()
                sgn[m] = {"below": float(below), "above": float(above)}
            out["side"] = sgn
            for rep in out["per_rep"]:
                k = (D.rep == rep).to_numpy()
                out["per_rep"][rep]["hit"] = {m: float((err[k][m] <= 1e-9).mean()) for m in an.METHODS}
        out["abl_mae"] = {k: float(err[k].mean() * 100) for k in abl}
        lo, hi = final.conformal(T)
        if kind == "exact":
            b = D.ber.to_numpy(); out["conformal"] = {"coverage": float(((b >= lo) & (b <= hi)).mean()), "width": float((hi - lo).mean() * 100)}
        else:
            out["conformal"] = {"overlap": float(((hi >= D.lo) & (lo <= D.hi)).mean()), "width": float((hi - lo).mean() * 100)}
        return E, err, D, (lo, hi), out

    for suite, kind, ck, fk in (("teacher", "exact", ["rep", "teacher"], ["rep", "teacher", "beta"]), ("feebee", "interval", ["rep"], ["rep", "rho"]),
                                ("c10h", "exact", ["rep", "n"], ["rep", "n", "r"]), ("ladder", "none", ["rep"], ["rep"])):
        rows = load_suite(suite)
        if not rows:
            continue
        if kind == "none":
            E, T = an.estimates(rows, final); lo, hi = final.conformal(T)
            D = pd.DataFrame([{k: r.get(k) for k in ("rep", "n", "r", "s", "s_lin", "s_mlp", "C")} for r in rows])
            J[suite] = {"rows": [dict(**D.iloc[i].to_dict(), lo=float(lo[i]), hi=float(hi[i]), **{m: (None if pd.isna(E.iloc[i][m]) else float(E.iloc[i][m])) for m in an.METHODS}) for i in range(len(rows))]}
        else:
            E, err, D, (lo, hi), out = summarize(rows, kind, ck, fk)
            out["rows"] = [dict(**{k: (None if pd.isna(v) else v) for k, v in D.iloc[i].to_dict().items()}, cl_lo=float(lo[i]), cl_hi=float(hi[i]),
                                **{m: float(E.iloc[i][m]) for m in an.METHODS}) for i in range(len(rows))]
            J[suite] = out
            print(suite, out["n_datasets"], "BER-PFN", round(out["mae"]["BER-PFN"], 3), "best", out["best_baseline"], round(out["mae"][out["best_baseline"]], 3),
                  "ratio", np.round(out["ratio"], 3), flush=True)
        json.dump(J[suite], open(RES + f"/{suite}.json", "w"), default=float)
    imp = final.importance()
    json.dump({"gain": {k: float(v) for k, v in imp.items()}}, open(RES + "/importance.json", "w"))

    # ------------------------------------------------------------------ text tables
    L = []
    L.append("== Synthetic held-out test bank: MAE x100 (all %d tasks; heavy baselines on %d) ==" % (syn["n_all"], syn["n_heavy"]))
    for m, v in sorted(syn["mae_heavy"].items(), key=lambda t: t[1]):
        L.append(f"  {m:34s} all {syn['mae_all'].get(m, float('nan')):6.2f}   heavy-subset {v:6.2f}   rank {syn['rank_heavy'][m]:.2f}")
    L.append(f"  conformal 90%: coverage {syn['conformal']['coverage']:.3f} width x100 {syn['conformal']['width']:.2f}")
    L.append("  leave-one-family-out: " + "; ".join(f"{d['family']} lofo {d['lofo']:.2f} full {d['full']:.2f} best {d['best']:.2f} ({d['best_name']})" for d in syn["lofo"]))
    L.append("  unseen regimes: " + "; ".join(f"{d['name']} regime {d['regime']:.2f} full {d['full']:.2f} best {d['best']:.2f} ({d['best_name']})" for d in syn["regime"]))
    for suite in ("teacher", "feebee", "c10h"):
        if suite not in J:
            continue
        o = J[suite]
        L.append(f"\n== {suite}: {o['n_datasets']} datasets; metric x100 ({'abs error' if suite != 'feebee' else 'distance to BER interval'}) ==")
        for m, v in sorted(o["mae"].items(), key=lambda t: t[1]):
            L.append(f"  {m:34s} {v:6.2f}   rank {o['rank'][m]:.2f}")
        if "hit" in o:
            L.append("  inside-interval rate: " + "; ".join(f"{m} {v:.2f}" for m, v in sorted(o["hit"].items(), key=lambda t: -t[1])))
            L.append("  below/above interval: " + "; ".join(f"{m} {v['below']:.2f}/{v['above']:.2f}" for m, v in o["side"].items()))
            L.append(f"  diff BER-PFN-best ({o['best_baseline']}) x100 {o['diff'][0]:.3f} [{o['diff'][1]:.3f}, {o['diff'][2]:.3f}];  BER-PFN-CH {o['diff_ch'][0]:.3f} [{o['diff_ch'][1]:.3f}, {o['diff_ch'][2]:.3f}]")
        else:
            L.append(f"  ratio BER-PFN/best ({o['best_baseline']}) {o['ratio'][0]:.3f} [{o['ratio'][1]:.3f}, {o['ratio'][2]:.3f}];  BER-PFN-base/best {o['ratio_base'][0]:.3f} [{o['ratio_base'][1]:.3f}, {o['ratio_base'][2]:.3f}];  win {o['win_vs_best']:.3f}")
        L.append(f"  conformal: {o['conformal']}")
        for rep, pr in o["per_rep"].items():
            L.append(f"   {rep:10s} n={pr['n']:3d} BER-PFN {pr['mae']['BER-PFN']:6.2f} BER-PFN-base {pr['mae']['BER-PFN-base']:6.2f} best {pr['best_baseline']} {pr['mae'][pr['best_baseline']]:6.2f}  ratio-vs-global-best {pr['ratio'][0]:.3f} [{pr['ratio'][1]:.3f}, {pr['ratio'][2]:.3f}]")
        L.append("  ablations: " + "; ".join(f"{k} {v:.2f}" for k, v in o["abl_mae"].items()))
    L.append("\n== ablations on synthetic test bank (MAE x100) ==")
    L.append("  " + "; ".join(f"{k} {v:.2f}" for k, v in A.items() if k != "n_train"))
    open(os.path.join(RES, "paper_tables.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
