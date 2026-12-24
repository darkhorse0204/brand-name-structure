"""Confirmatory test of the word count x lexicality interaction on unseen categories (docs/confirmatory-protocol.md).
usage: 09_confirm.py confirm | selftest (selftest reruns the exploratory clothing sample as a code check)"""
import importlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
m5 = importlib.import_module("05_market"); R = Path(__file__).resolve().parents[1]
# segment dummies already contain the category intercepts, so none are added separately
DOMS = ["home","sports","toys","pet"]; CT = "C(dom):log_prod + C(dom):yearc + C(ds)"; NAME = "w2*lex + w3*lex + phon_c + descriptor"

def load(doms, exclude_seen=True):
    seen = set()
    if exclude_seen:
        for s in ("clothing","beauty"): seen |= set(pd.read_csv(R/f"data/derived/brands_{s}.csv", keep_default_na=False).family)
    out, log = [], {}
    for k in doms:
        b = m5.table(k); n = len(b); b = b[~b.family.isin(seen)]; log[k] = dict(all=n, unseen=len(b)); out.append(b.assign(dom=k, ds=k + ":" + b.seg))
    b = pd.concat(out).reset_index(); b["lex"] = (b.dict_share == 1)*1; return b, log
def rhs(d, name, ctrl): 
    if d.dom.nunique() == 1: ctrl = ctrl.replace("C(dom):log_prod + C(dom):yearc", "log_prod + yearc")
    return name + " + " + ctrl
def fit(d, y, name=NAME, ctrl=CT):
    return smf.ols(f"{y} ~ {rhs(d, name, ctrl)}", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.family)[0]})
def lin(m, w):
    L = np.zeros(len(m.params)); ix = list(m.params.index)
    for k, v in w.items(): L[ix.index(k)] = v
    t = m.t_test(L); q = np.ravel(t.conf_int()); q90 = np.ravel(t.conf_int(alpha=.10))
    return dict(b=float(np.ravel(t.effect)[0]), lo=float(q[0]), hi=float(q[1]), p=float(np.ravel(t.pvalue)[0]), lo90=float(q90[0]), hi90=float(q90[1]))
IX, CO, LX = {"w2:lex":1}, {"w2":1}, {"w2":1, "w2:lex":1}
def trio(d, y, **k): m = fit(d, y, **k); return dict(n=len(d), inter=lin(m,IX), coined=lin(m,CO), lexical=lin(m,LX))
def pr2(d, y, term, name=NAME, ctrl=CT):
    m = smf.ols(f"{y} ~ {rhs(d, name, ctrl)}", d).fit(); t = m.tvalues[term]; return t*t/(t*t + m.df_resid), m.df_resid, t, m.params[term], m.bse[term]
def sensitivity(d, y, term, name=NAME):
    """Cinelli & Hazlett (2020) robustness values, plus adjusted estimates for a confounder k times as strong as an observed control."""
    r, df, t, b, se = pr2(d, y, term, name); f = abs(t)/df**.5; rv = lambda f: 0.0 if f <= 0 else .5*((f**4 + 4*f*f)**.5 - f*f)
    from scipy.stats import t as T
    out = dict(partial_r2=float(r), rv=float(rv(f)), rv_05=float(rv(f - abs(T.ppf(.025, df-1))/(df-1)**.5)), bench={})
    # residualise the focal term so its relation with each observed control can be measured
    # the focal term is the outcome here, so it is dropped and its main effects stay on the right-hand side
    d2 = d.assign(foc=d.w2*d.lex if term == "w2:lex" else d[term]); others = "w2 + lex + w3*lex + phon_c + descriptor" if term == "w2:lex" else name.replace(term + " + ", "")
    for c in ("phon_c","descriptor","log_prod","yearc"):
        base = CT if c in ("phon_c","descriptor") else CT.replace("C(dom):log_prod + C(dom):yearc", "log_prod + yearc")
        nm = name
        rd = pr2(d2, "foc", c, others, base)[0]; ry = pr2(d2, y, c, nm, base)[0]
        for k in (1, 3, 5):
            r2d = k*rd/(1-rd); r2y = min(1.0, k*ry/(1-ry))       # conservative version of the paper's bound
            bias = se*(r2y*r2d/(1-r2d)*df)**.5; out["bench"][f"{k}x {c}"] = float(np.sign(b)*(abs(b)-bias))
    return out
def within(d, y):
    """Family fixed effects: names that share their first distinctive word, coined first word only."""
    e = d[(d.person == 0) & (d.lex == 0) & (d.words <= 2)].copy(); e["fd"] = e.family + "|" + e.dom
    e = e[e.groupby("fd").w2.transform("nunique") == 2]; cols = [y,"w2","phon_c","descriptor","log_prod","yearc"]
    if len(e) < 40: return dict(n=len(e), families=int(e.fd.nunique()))
    q = e[cols] - e.groupby("fd")[cols].transform("mean"); m = smf.ols(f"{y} ~ 0 + w2 + phon_c + descriptor + log_prod + yearc", q).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(e.family)[0]})
    c = m.conf_int().loc["w2"]; return dict(n=len(e), families=int(e.fd.nunique()), b=float(m.params.w2), lo=float(c[0]), hi=float(c[1]), p=float(m.pvalues.w2))
def matched(d, y):
    """Cross-fitted partialling out with boosted trees: nonlinear controls instead of linear ones."""
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    X = d[["log_prod","yearc","phon_c","descriptor","w3","lex"]].join(pd.get_dummies(d.ds, dtype=float)); X.columns = [f"x{i}" for i in range(X.shape[1])]; X["w3lex"] = X.x4*X.x5
    X1 = X.drop(columns=[]); g = pd.factorize(d.family)[0]; T = {"w2": d.w2.to_numpy(float), "ix": (d.w2*d.lex).to_numpy(float), "y": d[y].to_numpy(float)}; r = {}
    for k, v in T.items():
        p = np.empty(len(d))
        for a, b in GroupKFold(5).split(X1, v, g): p[b] = lgb.LGBMRegressor(n_estimators=200, learning_rate=.04, num_leaves=15, min_child_samples=80, n_jobs=3, verbose=-1, random_state=0).fit(X1.iloc[a], v[a]).predict(X1.iloc[b])
        r[k] = v - p
    m = smf.ols("y ~ w2 + ix", pd.DataFrame(r)).fit(cov_type="cluster", cov_kwds={"groups": g}); return dict(inter=lin(m, {"ix":1}), coined=lin(m, {"w2":1}), lexical=lin(m, {"w2":1,"ix":1}))

if __name__ == "__main__":
    test = sys.argv[1] == "selftest"; doms = ["clothing"] if test else DOMS
    b, log = load(doms, not test); out = dict(counts=log, n=len(b), outcomes={}); Y = ["price","reviews","rating"]
    for y in Y:
        d = m5.sample(b, y); e = d[d.person == 0].copy(); o = trio(e, y)
        o["cells"] = {f"{'lexical' if l else 'coined'}{w}": int(n) for (l, w), n in e.groupby(["lex","words"]).size().items()}
        o["person"] = lin(fit(d.assign(mult=(d.words > 1)*1), y, "person + w2 + w3 + phon_c + descriptor + dict_share"), {"person":1})
        o["by_category"] = {k: trio(e[e.dom == k], y) for k in doms}
        o["robust"] = {"10+ products": trio(e[e.n_prod >= 10], y), "no category words": trio(e[e.descriptor == 0], y, name=NAME.replace(" + descriptor","")), "one brand per family": trio(e.sort_values("n_prod", ascending=False).drop_duplicates("family"), y),
                       "with residual ease": trio(e, y, name=NAME + " + ease_res"), "boosted-tree controls": matched(e, y)}
        o["within_family"] = within(d, y); out["outcomes"][y] = o
    d = m5.sample(b, "price"); e = d[d.person == 0].copy()
    out["sensitivity"] = {"interaction": sensitivity(e, "price", "w2:lex"), "coined": sensitivity(e[e.lex == 0], "price", "w2", "w2 + w3 + phon_c + descriptor")}
    P = [("price interaction (primary)", out["outcomes"]["price"]["inter"]["p"])]; S = [("price coined", out["outcomes"]["price"]["coined"]["p"]), ("reviews interaction", out["outcomes"]["reviews"]["inter"]["p"]), ("rating interaction", out["outcomes"]["rating"]["inter"]["p"]), ("price person", out["outcomes"]["price"]["person"]["p"])]
    out["holm_secondary"] = {k: float(q) for (k, _), q in zip(S, multipletests([p for _, p in S], method="holm")[1])}
    lx = out["outcomes"]["price"]["lexical"]; out["lexical_equivalent_10pct"] = bool(lx["lo90"] > np.log(.9) and lx["hi90"] < np.log(1.1))
    json.dump(out, open(R/f"results/confirm{'_selftest' if test else ''}.json","w"), indent=1); f = lambda c: f"{c['b']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}] p={c['p']:.4f}"
    print(log)
    for y, o in out["outcomes"].items():
        print("==", y, o["n"], o["cells"]); [print("  ", k, f(o[k])) for k in ("inter","coined","lexical","person")]; print("   within", o["within_family"])
        for h in ("by_category","robust"):
            for k, v in o[h].items(): print(f"     {k:24s}", v.get("n",""), "| inter", f(v["inter"]), "| coined", f(v["coined"]), "| lexical", f(v["lexical"]))
    print(json.dumps(out["sensitivity"], indent=0)); print(out["holm_secondary"], out["lexical_equivalent_10pct"])
