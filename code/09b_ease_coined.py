"""Exploratory: does the recalibrated ease score relate to market outcomes among one-word coined names? (single test family, all domains shown)"""
import importlib, json
from pathlib import Path
import joblib, numpy as np, pandas as pd, statsmodels.formula.api as smf
import features as F
m5 = importlib.import_module("05_market"); c9 = importlib.import_module("09_confirm"); R = Path(__file__).resolve().parents[1]; D = R/"data/derived"
m = joblib.load(D/"model_nonword_naming.joblib"); T = ("naming_z","ldt_word_z","nonword_z","nonword_err"); out = {}
def run(b, y):
    d = m5.sample(b, y); d = d[(d.lex == 0) & (d.words == 1) & (d.person == 0)].copy(); r = {"n": len(d)}
    for k in ("ease2","ease"):
        e = smf.ols(f"{k} ~ n_phon + n_char + n_syll + I(n_phon**2) + I(n_char**2)", d).fit().resid; d["er"] = e/e.std(); r[k] = c9.lin(c9.fit(d, y, "er + phon_c + descriptor"), {"er": 1})
    return r
def add(b):
    b = b.copy(); X = b[F.FORM].to_numpy(float); b["ease2"] = -m.predict(np.column_stack([X] + [b[f"model_{t}"] for t in T])); return b   # exact for one-word names
seen, _ = c9.load(["clothing"], False); new, _ = c9.load(c9.DOMS); seen, new = add(seen), add(new)
one = new[new.words == 1]; out["corr_old_new"] = float(np.corrcoef(one.ease, one.ease2)[0,1])
for nm, b in (("clothing", seen), ("new categories", new)): out[nm] = {y: run(b, y) for y in ("price","rating","reviews")}
json.dump(out, open(R/"results/ease_coined.json","w"), indent=1); print(json.dumps(out, indent=0))
