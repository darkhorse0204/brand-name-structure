"""Predict human word-processing measures from form alone. usage: 03_... TARGET

Cross-validation keeps all words sharing a stem in one fold; nonwords are grouped
by the stem of their nearest real word.
"""
import json, sys, time
from pathlib import Path
import joblib, lightgbm as lgb, numpy as np, pandas as pd, xgboost as xgb
from nltk.stem.snowball import SnowballStemmer
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from wordfreq import zipf_frequency
from features import FORM
R = Path(__file__).resolve().parents[1]
D = R/"data/derived"; T = 3
LENGTH = ["n_char","n_phon","n_syll"]

def data(target):
    f = pd.read_csv(D/"elp_features.csv", keep_default_na=False).set_index("word")
    if target == "naming_z":
        d = pd.read_csv(D/"elp_naming.csv", keep_default_na=False, na_values={"z":""})
        d = d[(d.n_rt >= 10)].assign(y=lambda x: x.z.astype(float))
    else:
        d = pd.read_csv(D/"elp_ldt.csv", keep_default_na=False, na_values={"z":"","n_rt":""})
        d = d[(d.lex == int(target == "ldt_word_z"))]
        if target == "nonword_err": d = d.assign(y=1 - d.acc)
        else: d = d[d.n_rt >= 10].assign(y=lambda x: x.z.astype(float))
    d = d.merge(f, left_on="w", right_index=True).reset_index(drop=True)
    st = SnowballStemmer("english").stem
    d["group"] = [st(a) for a in (d.nearest if target.startswith("nonword") else d.w)]
    d["zipf"] = [zipf_frequency(w, "en") for w in d.w]
    return d

def boosters(name):
    if name == "lgbm":
        return lgb.LGBMRegressor(n_estimators=1500, learning_rate=.04, num_leaves=31, min_child_samples=40,
                                 subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=1, n_jobs=T, verbose=-1, random_state=0)
    return xgb.XGBRegressor(n_estimators=1500, learning_rate=.04, max_depth=6, min_child_weight=20, subsample=.8,
                            colsample_bytree=.7, tree_method="hist", early_stopping_rounds=50, n_jobs=T, random_state=0)

def fit_boost(name, X, y, g):
    a, b = next(GroupShuffleSplit(1, test_size=.12, random_state=1).split(X, y, g))
    m = boosters(name)
    if name == "lgbm": m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], callbacks=[lgb.early_stopping(50, verbose=False)])
    else: m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], verbose=False)
    return m

A = np.logspace(-2, 4, 13)
MODELS = {
    "letters only (linear)": (["n_char"], lambda X, y, g: make_pipeline(StandardScaler(), RidgeCV(A)).fit(X, y)),
    "three lengths (linear)": (LENGTH, lambda X, y, g: make_pipeline(StandardScaler(), RidgeCV(A)).fit(X, y)),
    "form (ridge)": (FORM, lambda X, y, g: make_pipeline(StandardScaler(), RidgeCV(A)).fit(X, y)),
    "form (spline ridge)": (FORM, lambda X, y, g: make_pipeline(StandardScaler(), SplineTransformer(5, extrapolation="linear"), RidgeCV(A)).fit(X, y)),
    "form (XGBoost)": (FORM, lambda X, y, g: fit_boost("xgb", X, y, g)),
    "form (LightGBM)": (FORM, lambda X, y, g: fit_boost("lgbm", X, y, g)),
    "form + word frequency (LightGBM)": (FORM + ["zipf"], lambda X, y, g: fit_boost("lgbm", X, y, g)),
}

if __name__ == "__main__":
    target = sys.argv[1]; t0 = time.time()
    d = data(target); y = d.y.to_numpy(float); g = d.group.to_numpy()
    folds = list(GroupKFold(5).split(d, y, g)); oof = {}
    for name, (cols, fit) in MODELS.items():
        p = np.empty(len(d))
        for a, b in folds: p[b] = fit(d.iloc[a][cols], y[a], g[a]).predict(d.iloc[b][cols])
        oof[name] = p
    # negative control: shuffled target must give R2 of about zero
    ys = np.random.default_rng(0).permutation(y); p = np.empty(len(d))
    for a, b in folds: p[b] = fit_boost("lgbm", d.iloc[a][FORM], ys[a], g[a]).predict(d.iloc[b][FORM])
    r2 = lambda t, q: 1 - ((t-q)**2).sum() / ((t-t.mean())**2).sum()
    # cluster bootstrap over stems
    codes, U = pd.factorize(g); rng = np.random.default_rng(0); nG = len(U)
    W = np.stack([np.bincount(rng.integers(nG, size=nG), minlength=nG) for _ in range(1000)])
    s1 = lambda v: W @ np.bincount(codes, v, nG)
    n_, sy, syy = s1(np.ones(len(y))), s1(y), s1(y*y); tss = syy - sy**2/n_
    boot = {k: 1 - s1((y-q)**2)/tss for k, q in oof.items()}
    out = dict(target=target, n=len(d), groups=nG, shuffled_r2=r2(ys, p), models={})
    for k, q in oof.items():
        fr = [r2(y[b], q[b]) for _, b in folds]
        out["models"][k] = dict(r2=r2(y, q), ci=np.percentile(boot[k], [2.5, 97.5]).tolist(), fold_sd=float(np.std(fr, ddof=1)),
                                rho=float(spearmanr(y, q)[0]), rmse=float(np.sqrt(((y-q)**2).mean())))
    dd = boot["form (LightGBM)"] - boot["form (spline ridge)"]
    out["lgbm_minus_spline_ci"] = np.percentile(dd, [2.5, 97.5]).tolist()
    dd = boot["form (LightGBM)"] - boot["three lengths (linear)"]
    out["lgbm_minus_lengths_ci"] = np.percentile(dd, [2.5, 97.5]).tolist()
    json.dump(out, open(R/f"results/fluency_{target}.json", "w"), indent=1)
    d.assign(**{k: v for k, v in oof.items()}).to_csv(D/f"oof_{target}.csv", index=False)
    joblib.dump(fit_boost("lgbm", d[FORM], y, g), D/f"model_{target}.joblib")
    joblib.dump(MODELS["form (spline ridge)"][1](d[FORM], y, g), D/f"spline_{target}.joblib")
    print(target, len(d), nG, "shuffled", round(out["shuffled_r2"], 4), f"{time.time()-t0:.0f}s")
    for k, v in out["models"].items(): print(f"  {k:36s} R2 {v['r2']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] rho {v['rho']:.3f}")
    print("  lgbm-spline", out["lgbm_minus_spline_ci"])
