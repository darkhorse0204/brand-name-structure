"""Second validation: price of coined names without any attested word, in one unused category (docs/attestation-protocol.md).
usage: 13b_attest_confirm.py tools | selftest (selftest repeats the four earlier categories as a code check)"""
import importlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from attest import kind
m5 = importlib.import_module("05_market"); c9 = importlib.import_module("09_confirm"); R = Path(__file__).resolve().parents[1]; D = R/"data/derived"
A = {"all_u": 1}; NM = "all_u + " + c9.NAME
def load(doms):
    b, log = c9.load(doms, True)
    if doms == ["tools"]:                 # families seen in any earlier category are removed as well
        seen = set().union(*[set(pd.read_csv(D/f"brands_{s}.csv", keep_default_na=False).family) for s in c9.DOMS]); b = b[~b.family.isin(seen)].reset_index(drop=True); log["tools"]["unseen"] = len(b)
    b = b[b.person == 0].copy(); K = [kind(s) for s in b.name]
    b["all_u"] = [int(set(k) == {"u"}) for k in K]; b["other"] = [int("o" in k) for k in K]
    for c in (1.0, 3.0): b[f"all_u_{c:.0f}"] = [int(set(kind(s, c)) == {"u"}) for s in b.name]
    ex = pd.concat([pd.read_csv(D/f"storecheck_{k}.csv", keep_default_na=False).assign(dom=k) for k in doms]); return b.merge(ex, how="left", on=["name","dom"]), log
def go(e, y, name=NM, w=None, ctrl=c9.CT):
    if w is None: m = c9.fit(e, y, name=name, ctrl=ctrl)
    else: m = smf.wls(f"{y} ~ {c9.rhs(e, name, ctrl)}", e, weights=e[w]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(e.family)[0]})
    return dict(n=len(e), all_u=c9.lin(m, A), inter=c9.lin(m, c9.IX), coined=c9.lin(m, c9.CO))
def one(e, y):
    q = e[(e.words == 1) & (e.lex == 0)]; m = c9.fit(q, y, name="all_u + phon_c + descriptor"); return dict(n=len(q), all_u=c9.lin(m, A))
def boosted(d, y):
    """cross-fitted partialling out with boosted trees"""
    import lightgbm as lgb
    X = d[["log_prod","yearc","phon_c","descriptor","w2","w3","lex","letter_logp","phone_logp","ease_res"]].join(pd.get_dummies(d.ds, dtype=float)); X.columns = [f"x{i}" for i in range(X.shape[1])]; g = pd.factorize(d.family)[0]; r = {}
    for k, v in {"u": d.all_u.to_numpy(float), "y": d[y].to_numpy(float)}.items():
        p = np.empty(len(d))
        for a, b in GroupKFold(5).split(X, v, g): p[b] = lgb.LGBMRegressor(n_estimators=200, learning_rate=.04, num_leaves=15, min_child_samples=80, n_jobs=3, verbose=-1, random_state=0).fit(X.iloc[a], v[a]).predict(X.iloc[b])
        r[k] = v - p
    m = smf.ols("y ~ u", pd.DataFrame(r)).fit(cov_type="cluster", cov_kwds={"groups": g}); return dict(n=len(d), all_u=c9.lin(m, {"u":1}))
if __name__ == "__main__":
    test = sys.argv[1] == "selftest"; b, log = load(c9.DOMS if test else ["tools"]); out = dict(counts=log, n=len(b), coined=int((b.lex == 0).sum()), all_u=int(b.all_u.sum()), outcomes={})
    b["has"] = ((b.n_priced >= 3) & b.price.notna())*1; b["yr"] = b.yearc.round().clip(-8, 5).astype(int)
    X = b[["w2","w3","lex","all_u","other","descriptor","log_prod","yearc","reviews"] + [c for c in m5.FORM if c not in ("n_char","n_syll")]].astype(float).join(pd.get_dummies(b.ds, dtype=float)); X["w2lex"] = b.w2*b.lex; X["rat"] = b.rating; X["p2"] = X.log_prod**2; X["y2"] = X.yearc**2; X = X.fillna(X.mean())
    p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, b.has).predict_proba(X)[:, 1]; w = b.has.mean()/p; b["ipw"] = np.clip(w, *np.quantile(w[b.has == 1], [.01, .99])); out["has_price"] = dict(share=float(b.has.mean()), **go(b, "has"))
    for y in ("price","rating","reviews"):
        d = m5.sample(b, y).copy(); o = out["outcomes"][y] = {"main": go(d, y), "one-word coined names": one(d, y)}; q = d[d.lex == 0].letter_logp.quantile(.2)
        o["interaction without the attestation term"] = c9.trio(d, y)
        o["controls for typicality and ease"] = go(d, y, NM + " + letter_logp + phone_logp + ease_res"); o["drop least typical 20% of coined"] = go(d[(d.lex == 1) | (d.letter_logp > q)], y)
        o["listing-year dummies"] = go(d, y, ctrl=c9.CT + " + C(yr)"); o["boosted-tree controls"] = boosted(d, y)
        o["store equals brand field"] = go(d[d.same > .5], y); o["attested only through foreign vocabulary"] = go(d[(d.lex == 1) | (d.other == 0)], y)
        o["one brand per family"] = go(d.sort_values("n_prod", ascending=False).drop_duplicates("family"), y); o["10+ products"] = go(d[d.n_prod >= 10], y)
        for c in ("1","3"): o[f"attestation threshold {c}"] = go(d.assign(all_u=d[f"all_u_{c}"]), y)
        if y == "price": o["inverse-probability weighted"] = go(d, y, w="ipw"); out["sensitivity"] = c9.sensitivity(d, y, "all_u", NM)
    O = out["outcomes"]; P = O["price"]["main"]["all_u"]; out["primary_confirmed"] = bool(P["b"] < 0 and P["p"] < .05)
    S = [("price, one-word coined names", O["price"]["one-word coined names"]["all_u"], -1), ("rating", O["rating"]["main"]["all_u"], -1), ("rating volume", O["reviews"]["main"]["all_u"], 1), ("price, two words x dictionary", O["price"]["interaction without the attestation term"]["inter"], -1)]
    h = multipletests([s[1]["p"] for s in S], method="holm")[1]; out["secondary"] = {k: dict(b=c["b"], holm_p=float(q), confirmed=bool(q < .05 and np.sign(c["b"]) == sg)) for (k, c, sg), q in zip(S, h)}
    json.dump(out, open(R/("data/derived/attest_selftest.json" if test else "results/attest_confirm.json"),"w"), indent=1); f = lambda c: f"{c['b']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}] p={c['p']:.4f}"
    print(log, {k: out[k] for k in ("n","coined","all_u","primary_confirmed")}, "has price", f"{out['has_price']['share']:.2f}", f(out["has_price"]["all_u"])); print(json.dumps(out["secondary"])); print(json.dumps(out["sensitivity"]))
    for y, o in O.items():
        for k, v in o.items(): print(f"{y:8s}{k:42s}{v.get('n',0):6d}", ("all_u " + f(v["all_u"])) if "all_u" in v else "", ("| inter " + f(v["inter"])) if "inter" in v else "")
