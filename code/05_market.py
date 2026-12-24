"""Brand-level associations between name structure and market outcomes.
usage: 05_market.py assoc clothing | assoc beauty | predict OUTCOME
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from features import FORM
warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]
OUT = {"price": ("n_priced", 3), "rating": ("n_ratings", 10), "reviews": ("n_prod", 1)}   # minimum evidence per outcome

def table(dom):
    b = pd.read_csv(R/f"data/derived/brands_{dom}.csv", keep_default_na=False, na_values={c: "" for c in ("year","price","raw_price","rating","reviews")}).set_index("name")
    b["log_prod"] = np.log(b.n_prod); b["yearc"] = b.year.fillna(b.year.median()) - 2018
    b["w2"] = (b.words == 2)*1; b["w3"] = (b.words == 3)*1
    b["phon_c"] = b.n_phon - 6                     # per phoneme, centred at the median
    vc = b.segment.value_counts(); b["seg"] = b.segment.where(b.segment.map(vc) >= 50, "other")
    # part of predicted ease not explained by name length and word count
    m = smf.ols("ease ~ C(words)*(n_phon + n_char + n_syll) + I(n_phon**2) + I(n_char**2)", b).fit()
    b["ease_res"] = m.resid / m.resid.std(); b["ease_z"] = (b.ease - b.ease.mean())/b.ease.std()
    b.attrs["ease_r2_length"] = m.rsquared
    return b
def sample(b, y):
    c, k = OUT[y]; return b[(b[c] >= k) & b[y].notna()]
CTRL = "log_prod + yearc + C(seg)"
SPEC = {"M1 words": "w2 + w3", "M2 + length": "w2 + w3 + phon_c", "M3 + ease": "w2 + w3 + phon_c + ease_res",
        "M4 + name type": "w2 + w3 + phon_c + ease_res + person + descriptor + dict_share"}
def fit(d, y, rhs, w=None):
    f = f"{y} ~ {rhs} + {CTRL}"
    m = smf.ols(f, d) if w is None else smf.wls(f, d, weights=w)
    return m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.family)[0]})
def co(m, ks): 
    ci = m.conf_int(); return {k: dict(b=m.params[k], lo=ci.loc[k,0], hi=ci.loc[k,1], p=m.pvalues[k]) for k in ks if k in m.params}
def two_lines(d, y, extra):
    """Simonsohn-style interrupted regression over candidate breakpoints: an inverted U
    needs a significant positive slope below AND a significant negative slope above."""
    best = None
    for c in range(int(d.n_phon.quantile(.1)), int(d.n_phon.quantile(.9)) + 1):
        e = d.assign(lo=np.minimum(d.n_phon - c, 0), hi=np.maximum(d.n_phon - c, 0), up=(d.n_phon > c)*1)
        m = fit(e, y, f"lo + hi + up + {extra}")
        r = dict(cut=c, slope_low=m.params.lo, p_low=m.pvalues.lo, slope_high=m.params.hi, p_high=m.pvalues.hi)
        s = max(r["p_low"], r["p_high"]) if r["slope_low"] > 0 > r["slope_high"] else 1.0
        u = max(r["p_low"], r["p_high"]) if r["slope_low"] < 0 < r["slope_high"] else 1.0
        r.update(p_invU=s, p_U=u)
        if best is None or min(s, u) < min(best["p_invU"], best["p_U"]): best = r
    best["n_cuts"] = c - int(d.n_phon.quantile(.1)) + 1
    best["p_invU_bonf"] = min(1, best["p_invU"]*best["n_cuts"]); best["p_U_bonf"] = min(1, best["p_U"]*best["n_cuts"])
    return best

def assoc(dom):
    b = table(dom); res = dict(n=len(b), ease_r2_length=b.attrs["ease_r2_length"], outcomes={}); P = []
    X = b[["w2","w3","phon_c","ease_res","person","descriptor","dict_share","log_prod","yearc"]].assign(k=1.0).to_numpy(float)
    res["max_vif"] = float(max(variance_inflation_factor(X, i) for i in range(X.shape[1]-1)))
    KEY = ["w2","w3","phon_c","ease_res","person","descriptor","dict_share"]
    for y in OUT:
        d = sample(b, y); o = dict(n=len(d), families=d.family.nunique(), sd=float(d[y].std()), models={}, desc={})
        base = smf.ols(f"{y} ~ {CTRL}", d).fit().rsquared; o["r2_controls"] = base
        for n, s in SPEC.items():
            m = fit(d, y, s); o["models"][n] = dict(r2=m.rsquared, coef=co(m, KEY))
        for k in KEY[:4]: P.append((y, k, o["models"]["M4 + name type"]["coef"][k]["p"]))
        for w, g in d.groupby("words"): o["desc"][int(w)] = dict(n=len(g), mean=float(g[y].mean()), se=float(g[y].std()/len(g)**.5))
        T = "person + descriptor + dict_share + ease_res"
        o["shape"] = {"all": two_lines(d, y, "w2 + w3 + " + T)}
        for w in (1, 2):
            g = d[d.words == w]; o["shape"][f"{w}-word"] = two_lines(g, y, T if w == 2 else "dict_share + descriptor + ease_res")
        m = fit(d, y, "w2*phon_c + w3*phon_c + ease_res + person + descriptor + dict_share"); o["interaction"] = co(m, ["w2:phon_c","w3:phon_c"])
        # robustness: coefficient of each focal term under alternative samples / measures
        S = SPEC["M4 + name type"]; rob = {}
        def add(n, dd, s=S, w=None): rob[n] = dict(n=len(dd), coef=co(fit(dd, y, s, w), KEY[:4]))
        add("main", d); add("10+ products", d[d.n_prod >= 10]); add("weighted by evidence", d, w=np.sqrt(d[OUT[y][0]].clip(upper=500)))
        add("dictionary pronunciations only", d[d.cmu_all == 1]); add("no descriptor words", d[d.descriptor == 0]); add("no person names", d[d.person == 0])
        add("one brand per family", d.sort_values("n_prod", ascending=False).drop_duplicates("family"))
        for alt in ("spline_naming_z","model_nonword_z","model_ldt_word_z"):
            r = smf.ols(f"I(-{alt}) ~ C(words)*(n_phon + n_char + n_syll) + I(n_phon**2) + I(n_char**2)", d).fit().resid
            add("ease from " + alt, d.assign(ease_res=r/r.std()))
        for s in ("Clothing","Shoes","Jewelry"):
            if (d.segment == s).sum() > 200: add("segment " + s, d[d.segment == s])
        o["robust"] = rob; res["outcomes"][y] = o
    q = multipletests([p for *_, p in P], method="fdr_bh")[1]
    res["fdr"] = [dict(outcome=a, term=k, p=p, q=float(v)) for (a, k, p), v in zip(P, q)]
    json.dump(res, open(R/f"results/assoc_{dom}.json","w"), indent=1)
    print(dom, res["n"], "ease~length R2", round(res["ease_r2_length"],3), "max VIF", round(res["max_vif"],2))
    for y, o in res["outcomes"].items():
        print("==", y, o["n"], "sd", round(o["sd"],3), "R2 ctrl", round(o["r2_controls"],4), {k: round(v["r2"],4) for k,v in o["models"].items()}); print("  raw", {k:(v["n"],round(v["mean"],3),round(v["se"],3)) for k,v in o["desc"].items()})
        for n in SPEC: print("  ", n, {k: f"{v['b']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]" for k,v in o["models"][n]["coef"].items()})
        print("   shape", {k:{a:round(c,4) for a,c in v.items()} for k,v in o["shape"].items()}); print("   inter", {k:(round(v["b"],4),round(v["p"],4)) for k,v in o["interaction"].items()})
        for n, r in o["robust"].items(): print(f"   {n:34s}{r['n']:6d}", {k: f"{v['b']:+.3f}{'*' if v['p']<.05 else ' '}" for k,v in r["coef"].items()})
    print(pd.DataFrame(res["fdr"]).round(4).to_string())

def predict(y):
    import lightgbm as lgb
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    t0 = time.time(); d = sample(table("clothing"), y); g = pd.factorize(d.family)[0]; t = d[y].to_numpy(float)
    ctl = pd.concat([d[["log_prod","yearc"]], pd.get_dummies(d.seg, prefix="seg", dtype=float)], axis=1)
    L = ["words","n_char","n_phon","n_syll"]; FF = L + [c for c in FORM if c not in L] + ["ease"]; ALL = FF + ["person","descriptor","dict_share"]
    ctl.columns = [c.replace(" ","_").replace("&","n").replace(",","") for c in ctl.columns]
    sets = {"controls": ctl, "+ lengths": ctl.join(d[L]), "+ form and ease": ctl.join(d[FF]), "+ name type": ctl.join(d[ALL])}
    lm = lambda X, v, gg: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1,5,13))).fit(X, v)
    sp = lambda X, v, gg: make_pipeline(StandardScaler(), SplineTransformer(4, extrapolation="linear"), RidgeCV(np.logspace(-1,5,13))).fit(X, v)
    def gb(X, v, gg):
        a, b = next(GroupShuffleSplit(1, test_size=.15, random_state=1).split(X, v, gg))
        return lgb.LGBMRegressor(n_estimators=1000, learning_rate=.03, num_leaves=15, min_child_samples=60, subsample=.8, subsample_freq=1, colsample_bytree=.6,
            reg_lambda=5, n_jobs=3, verbose=-1, random_state=0).fit(X.iloc[a], v[a], eval_set=[(X.iloc[b], v[b])], callbacks=[lgb.early_stopping(50, verbose=False)])
    r2 = lambda a, p: 1 - ((a-p)**2).sum()/((a-a.mean())**2).sum(); folds = list(GroupKFold(10).split(d, t, g)); res = {}; oof = {}
    for mn, fn in {"ridge": lm, "spline ridge": sp, "LightGBM": gb}.items():
        for sn, X in sets.items():
            p = np.empty(len(t))
            for a, b in folds: p[b] = fn(X.iloc[a], t[a], g[a]).predict(X.iloc[b])
            oof[mn, sn] = p; res[f"{mn}|{sn}"] = r2(t, p)
    U = g.max()+1; rng = np.random.default_rng(0); W = np.stack([np.bincount(rng.integers(U, size=U), minlength=U) for _ in range(1000)])
    s = lambda v: W @ np.bincount(g, v, U); tss = s(t*t) - s(t)**2/s(np.ones(len(t)))
    gain = {}
    for mn in ("ridge","spline ridge","LightGBM"):
        for sn in list(sets)[1:]:
            v = (s((t-oof[mn,"controls"])**2) - s((t-oof[mn,sn])**2))/tss; gain[f"{mn}|{sn}"] = [res[f"{mn}|{sn}"]-res[f"{mn}|controls"], *np.percentile(v,[2.5,97.5])]
    import shap
    X = sets["+ name type"]; m = gb(X, t, g); sv = shap.TreeExplainer(m).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), X.columns).sort_values(ascending=False)
    np.savez_compressed(R/f"data/derived/shap_{y}.npz", sv=sv.astype("f4"), X=X.to_numpy("f4"), cols=np.array(X.columns, dtype=str))
    json.dump(dict(n=len(t), families=int(U), r2=res, gain=gain, shap=imp.to_dict()), open(R/f"results/predict_{y}.json","w"), indent=1)
    print(y, len(t), f"{time.time()-t0:.0f}s", {k: round(v,4) for k,v in res.items()}); print({k:[round(x,4) for x in v] for k,v in gain.items()}); print(imp.head(12).round(4).to_dict())

if __name__ == "__main__":
    {"assoc": assoc, "predict": predict}[sys.argv[1]](sys.argv[2])
