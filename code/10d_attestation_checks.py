"""Checks of the attestation contrast: coined names made only of strings found in no language, against other coined names with the same number of words.
Exploratory, added after external review. usage: 10d_attestation_checks.py clothing|beauty|new"""
import importlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from wordfreq import zipf_frequency
from attest import LANGS, CUT, kind
m5 = importlib.import_module("05_market"); c9 = importlib.import_module("09_confirm"); R = Path(__file__).resolve().parents[1]; D = R/"data/derived"
which = sys.argv[1]; doms = c9.DOMS if which == "new" else [which]; b, _ = c9.load(doms, which == "new"); b = b[b.person == 0].copy()
ex = pd.concat([pd.read_csv(D/f"storecheck_{k}.csv", keep_default_na=False).assign(dom=k) for k in doms]); b = b.merge(ex, how="left", on=["name","dom"])
K = [kind(s) for s in b.name]; b["all_u"] = [int(set(k) == {"u"}) for k in K]; b["other"] = [int("o" in k) for k in K]; b["foreign"] = [int("f" in k) for k in K]
NM = "all_u + " + c9.NAME; A = {"all_u": 1}; out = {"n": len(b), "outcomes": {}}
def go(e, y, name=NM, w=None):
    if w is None: m = c9.fit(e, y, name=name)
    else: m = smf.wls(f"{y} ~ {c9.rhs(e, name, c9.CT)}", e, weights=e[w]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(e.family)[0]})
    return dict(n=len(e), all_u=c9.lin(m, A), inter=c9.lin(m, c9.IX), coined=c9.lin(m, c9.CO), lexical=c9.lin(m, c9.LX))
b["has"] = ((b.n_priced >= 3) & b.price.notna())*1
X = b[["w2","w3","lex","all_u","foreign","other","descriptor","log_prod","yearc","reviews"] + [c for c in m5.FORM if c not in ("n_char","n_syll")]].astype(float).join(pd.get_dummies(b.ds, dtype=float)); X["w2lex"] = b.w2*b.lex; X["rat"] = b.rating; X["p2"] = X.log_prod**2; X["y2"] = X.yearc**2; X = X.fillna(X.mean())
p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, b.has).predict_proba(X)[:, 1]; w = b.has.mean()/p; b["ipw"] = np.clip(w, *np.quantile(w[b.has == 1], [.01, .99])); out["has_price"] = go(b, "has")
for y in ("price","reviews","rating"):
    d = m5.sample(b, y).copy(); one = d[(d.words == 1)]; o = out["outcomes"][y] = {"main": go(d, y)}; q = d[d.lex == 0].letter_logp.quantile(.2)
    o["controls for typicality and ease"] = go(d, y, NM + " + letter_logp + phone_logp + ease_res"); o["drop least typical 20% of coined"] = go(d[(d.lex == 1) | (d.letter_logp > q)], y); o["store equals brand field"] = go(d[d.same > .5], y)
    o["attested only through foreign vocabulary"] = go(d[(d.lex == 1) | (d.other == 0)], y); o["one brand per family"] = go(d.sort_values("n_prod", ascending=False).drop_duplicates("family"), y); o["10+ products"] = go(d[d.n_prod >= 10], y)
    if y == "price": o["inverse-probability weighted"] = go(d, y, w="ipw"); out["sensitivity"] = c9.sensitivity(d, y, "all_u", NM)
    m = c9.fit(one[one.lex == 0], y, name="all_u + phon_c + descriptor"); o["one-word coined names"] = dict(n=int((one.lex == 0).sum()), all_u=c9.lin(m, A))
json.dump(out, open(R/f"results/attestcheck_{which}.json","w"), indent=1); f = lambda c: f"{c['b']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}] p={c['p']:.4f}"
print("=====", which, out["n"], "has price", f(out["has_price"]["all_u"]), "| RV", {k: v for k, v in out["sensitivity"].items() if k != "bench"}, {k: round(v,3) for k, v in out["sensitivity"]["bench"].items() if k[0] in "35"})
for y, o in out["outcomes"].items():
    for k, v in o.items(): print(f"{y:8s}{k:42s}{v['n']:6d} all_u {f(v['all_u'])}" + (f" | inter {f(v['inter'])} | coined {v['coined']['b']:+.3f}" if "inter" in v else ""))
