"""Checks added after external review (exploratory): foreign and nonsense names, missing prices, store field versus brand field.
usage: 10b_robustness.py clothing|new"""
import importlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from wordfreq import zipf_frequency
m5 = importlib.import_module("05_market"); c9 = importlib.import_module("09_confirm"); R = Path(__file__).resolve().parents[1]; D = R/"data/derived"
LANGS = "en fr it es de pt nl ca da sv nb fi pl cs hu ro tr id ms sh sl sk lt lv is fil vi".split()   # Latin-script languages in wordfreq
CUT = 2.0                                               # at least one occurrence per ten million words in some language
which = sys.argv[1]; b, _ = c9.load(["clothing"], False) if which == "clothing" else c9.load(c9.DOMS)
ex = pd.concat([pd.read_csv(D/f"storecheck_{k}.csv", keep_default_na=False).assign(dom=k) for k in (["clothing"] if which == "clothing" else c9.DOMS)])
b = b.merge(ex, how="left", on=["name","dom"]); b = b[b.person == 0].copy()
L = pd.read_csv(D/"elp_ldt.csv", keep_default_na=False); L = set(L[L.lex == 1].w)
tok = {t for s in b.name for t in s.split()}; Z = {t: max(zipf_frequency(t, l) for l in LANGS) for t in tok}
T = b.name.str.split()
b["n_dict"] = [sum(t in L for t in ts) for ts in T]
b["unattested"] = [int(any(t not in L and Z[t] < CUT for t in ts)) for ts in T]    # a word found in no language: invented or random string
b["attested"] = [int(any(t not in L and Z[t] >= CUT for t in ts)) for ts in T]     # a non-dictionary word that is used somewhere: foreign word, surname, known brand
b["fame"] = [max([Z[t] for t in ts if t not in L] or [0]) for ts in T]
out = dict(n=len(b), kinds={}); d = m5.sample(b, "price").copy(); d["pr"] = 1; coin = d.lex == 0
for (l, w), g in b[b.lex == 0].groupby(["lex","words"]): out["kinds"][f"coined{w}"] = dict(n=len(g), unattested=float(g.unattested.mean()), attested=float(g.attested.mean()), some_dictionary=float((g.n_dict > 0).mean()))
V = {}
def add(k, e, **kw): V[k] = c9.trio(e, "price", **kw)
add("main", d)
for q in (.1, .2):
    for c, nm in (("letter_logp","typicality"),("ease","ease")): add(f"coined: drop lowest {int(q*100)}% {nm}", d[~coin | (d[c] > d[coin][c].quantile(q))])
add("coined: only names attested in some language", d[~coin | (d.unattested == 0)])
add("coined: only names with no attested foreign word", d[~coin | (d.attested == 0)])
one = c9.NAME
add("control: letter and phoneme typicality, ease", d, name=one + " + letter_logp + phone_logp + ease_res")
add("control: attested and unattested words", d, name=one + " + unattested + attested + fame")
add("coined two-word names without any dictionary word", d[~coin | (d.words == 1) | (d.n_dict == 0)])
add("coined two-word names with one dictionary word", d[~coin | (d.words == 1) | (d.n_dict > 0)])
add("brand field present and equal to store", d[d.same > .5])
# missing prices: does having a usable price depend on the interaction, and does reweighting change it?
b["has"] = ((b.n_priced >= 3) & b.price.notna())*1; b["share"] = b.n_priced/b.n_prod
out["missing"] = dict(priced=float(b.has.mean()), has_price=c9.trio(b, "has"), share=c9.trio(b, "share"))
F_ = [c for c in m5.FORM if c not in ("n_char","n_syll")]
X = pd.concat([b[["w2","w3","lex","n_phon","descriptor","log_prod","yearc","reviews","unattested","attested","fame"] + [c for c in F_ if c != "n_phon"]].astype(float), pd.get_dummies(b.ds, dtype=float)], axis=1)
X["w2lex"], X["w3lex"] = b.w2*b.lex, b.w3*b.lex; X["rat"] = b.rating.fillna(b.rating.mean()); X["prod2"] = X.log_prod**2; X["year2"] = X.yearc**2
for c in ("log_prod","yearc"):
    for k in b.dom.unique(): X[f"{c}:{k}"] = X[c]*(b.dom == k)
X = X.fillna(X.mean()); p = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, b.has).predict_proba(X)[:, 1]
from sklearn.metrics import roc_auc_score
w = b.has.mean()/p; lo, hi = np.quantile(w[b.has == 1], [.01, .99]); b["ipw"] = np.clip(w, lo, hi); out["missing"].update(auc=float(roc_auc_score(b.has, p)), w_range=[float(lo), float(hi)])
e = b[b.has == 1]; m = smf.wls(f"price ~ {c9.rhs(e, c9.NAME, c9.CT)}", e, weights=e.ipw).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(e.family)[0]})
V["inverse-probability weighted"] = dict(n=len(e), ess=float(e.ipw.sum()**2/(e.ipw**2).sum()), inter=c9.lin(m, c9.IX), coined=c9.lin(m, c9.CO), lexical=c9.lin(m, c9.LX))
s = float(b.has.mean()); out["missing"]["unpriced_interaction_needed_to_cancel"] = -s/(1-s)*V["inverse-probability weighted"]["inter"]["b"]
for lo_ in (.5,): add("brands with at least half of products priced", d[d.n_priced/d.n_prod >= lo_])
out["variants"] = V; json.dump(out, open(R/f"results/robust_{which}.json","w"), indent=1)
f = lambda c: f"{c['b']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}] p={c['p']:.4f}"
print(which, out["n"], out["kinds"]); mi = out["missing"]; print("missing", {k: (f(v["inter"]) if isinstance(v, dict) else v) for k, v in mi.items()})
for k, v in V.items(): print(f"{k:52s}{v['n']:6d} inter {f(v['inter'])} | coined {f(v['coined'])} | dict {v['lexical']['b']:+.3f}")
