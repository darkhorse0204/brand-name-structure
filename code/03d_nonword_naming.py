"""Validate and recalibrate the ease score on invented words read aloud by people.
Data: Mousikou et al. (2017), 915 two-syllable nonwords x 41 readers (item means); external test: OSF 6ew4c complex nonwords."""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd, statsmodels.api as sm
from nltk.stem.snowball import SnowballStemmer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import features as F
R = Path(__file__).resolve().parents[1]; D = R/"data/derived"; RAW = R/"data/raw/nonword_naming"
T = ("naming_z","ldt_word_z","nonword_z","nonword_err"); LEN = ["n_char","n_phon","n_syll"]; S = [f"s_{t}" for t in T]
r2 = lambda y, p: float(1 - ((y-p)**2).sum()/((y-y.mean())**2).sum())
def feats(words):
    lex = pd.read_csv(D/"elp_ldt.csv", keep_default_na=False); lex = lex[lex.lex == 1].w.unique()
    f = F.form_features(sorted(set(words)), lex)
    for t in T: f[f"s_{t}"] = joblib.load(D/f"model_{t}.joblib").predict(f[F.FORM])
    return f.loc[words].reset_index(drop=True)
def rid(): return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1,4,16)))
def boot(a, b, cl=None, n=3000):
    """95% interval; resamples clusters (nonwords built on the same stem) when given"""
    g = np.random.default_rng(0); cl = np.arange(len(a)) if cl is None else pd.factorize(cl)[0]; ix = [np.flatnonzero(cl == c) for c in range(cl.max()+1)]; k = len(ix)
    q = [np.corrcoef(a[i], b[i])[0,1] for i in (np.concatenate([ix[j] for j in g.integers(k, size=k)]) for _ in range(n))]; return [float(v) for v in np.percentile(q,[2.5,97.5])]
def partial(x, y, C): e = lambda v: sm.OLS(v, sm.add_constant(C)).fit().resid; return e(x), e(y)
def cors(score, y, L, cl=None):
    a, b = partial(score, y, np.column_stack([L, L**2])[:, np.r_[0:L.shape[1], L.shape[1]:2*L.shape[1]]])
    return dict(r=float(np.corrcoef(score,y)[0,1]), ci=boot(score,y,cl), r_partial=float(np.corrcoef(a,b)[0,1]), ci_partial=boot(a,b,cl))
if __name__ == "__main__":
    d = pd.read_excel(RAW/"mousikou2017_mmc1.xlsx", keep_default_na=False); d["w"] = d.Item.astype(str).str.lower().str.strip(); f = feats(d.w.tolist())
    y = d.Human_RTs.astype(float).to_numpy(); H = d.H.astype(float).to_numpy(); st = SnowballStemmer("english").stem
    v = f[["n_char","n_phon"]].to_numpy(float)
    on = pd.get_dummies(d[["Onset_Voicing","Onset_Manner"]].astype(str), drop_first=True, dtype=float); f = f.join(on)
    out = dict(n=len(d), frozen_word_model=dict(rt=cors(f.s_naming_z.to_numpy(), y, v), variability=cors(f.s_naming_z.to_numpy(), H, v)),
               frozen_wordlikeness={s: cors(f[s].to_numpy(), y, v) for s in S[1:]}, published_model_cdp=float(np.corrcoef(d["CDP++_RTs"].replace("", np.nan).astype(float).fillna(d["CDP++_RTs"].replace("", np.nan).astype(float).mean()), y)[0,1]))
    g = f.nearest.map(st) if "nearest" in f else d.w.str[:4]
    SETS = {"length": ["n_char","n_phon"], "length + word score": ["n_char","n_phon","s_naming_z"], "form": F.FORM, "form + four scores": F.FORM + S, "form + four scores + onset": F.FORM + S + list(on)}
    cv = {k: [] for k in SETS}; best = {}
    for rep in range(10):
        gg = g.map({u: i for i, u in enumerate(np.random.default_rng(rep).permutation(g.unique()))}).to_numpy()
        folds = [(np.flatnonzero(gg % 5 != k), np.flatnonzero(gg % 5 == k)) for k in range(5)]
        for k, c in SETS.items():
            p = np.empty(len(y)); X = f[c].to_numpy(float)
            for a, b in folds: p[b] = rid().fit(X[a], y[a]).predict(X[b])
            cv[k].append(r2(y, p)); best[k] = best.get(k, 0) + p/10
    out["cv_r2"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in cv.items()}
    out["cv_partial"] = {k: cors(best[k], y, v) for k in ("form","form + four scores")}
    m = rid().fit(f[F.FORM+S].to_numpy(float), y); joblib.dump(m, D/"model_nonword_naming.joblib")
    # external test: different items, readers and lab
    e = pd.read_csv(RAW/"complex_nonwords_controls.csv", encoding="utf-8-sig", low_memory=False); print(e["item.type"].value_counts().to_dict(), e.participant.nunique())
    e["rt"] = pd.to_numeric(e["real.RT"], errors="coerce"); e = e[(e["item.type"] != "real word") & (pd.to_numeric(e["overall.error"], errors="coerce") == 0) & e.rt.between(200, 3000)]
    z = e.groupby("participant").rt; e = e[((e.rt - z.transform("mean"))/z.transform("std")).abs() < 3]; z = e.groupby("participant").rt; e["z"] = (e.rt - z.transform("mean"))/z.transform("std")
    i = e.groupby("item").agg(z=("z","mean"), n=("z","size")); i = i[(i.n >= 5) & i.index.str.fullmatch("[a-z]+")]; fe = feats(i.index.tolist()); L = fe[["n_char","n_phon"]].to_numpy(float); yy = i.z.to_numpy(); cl = i.index.str[:4]
    out["external"] = dict(n=len(i), readers=int(e.participant.nunique()), frozen=cors(fe.s_naming_z.to_numpy(), yy, L, cl), recalibrated=cors(m.predict(fe[F.FORM+S].to_numpy(float)), yy, L, cl), stems=int(cl.nunique()), n_per_item=float(i.n.mean()))
    ps = e.participant.unique(); rel = []
    for s in range(50):
        h = set(np.random.default_rng(s).permutation(ps)[:len(ps)//2]); a = e[e.participant.isin(h)].groupby('item').z.mean(); b = e[~e.participant.isin(h)].groupby('item').z.mean(); c = a.corr(b); rel.append(2*c/(1+c))
    out['external']['reliability'] = float(np.mean(rel))
    ys = np.random.default_rng(1).permutation(y); p = np.empty(len(y)); X = f[F.FORM+S].to_numpy(float)
    for a, b in folds: p[b] = rid().fit(X[a], ys[a]).predict(X[b])
    out['shuffled_r2'] = r2(ys, p)
    json.dump(out, open(R/"results/nonword_naming.json","w"), indent=1); print(json.dumps(out, indent=1))
