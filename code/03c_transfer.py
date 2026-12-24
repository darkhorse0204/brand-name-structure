"""Does the naming-speed score, trained on real words only, carry information about unseen nonwords?"""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd, statsmodels.api as sm
from features import FORM
R = Path(__file__).resolve().parents[1]; D = R/"data/derived"
f = pd.read_csv(D/"elp_features.csv", keep_default_na=False).set_index("word"); m = joblib.load(D/"model_naming_z.joblib"); out = {}
for t, lab in (("nonword_z","rejection latency"), ("nonword_err","false-alarm rate")):
    d = pd.read_csv(D/f"oof_{t}.csv", keep_default_na=False); X = f.loc[d.w, FORM]; ease = -m.predict(X); y = d.y.astype(float).to_numpy()
    C = sm.add_constant(np.column_stack([X[c].astype(float)**k for c in ("n_char","n_phon","n_syll") for k in (1,2)]))
    re, ry = sm.OLS(ease, C).fit().resid, sm.OLS(y, C).fit().resid
    out[t] = dict(n=len(d), r=float(np.corrcoef(ease, y)[0,1]), r_partial_length=float(np.corrcoef(re, ry)[0,1]))
json.dump(out, open(R/"results/transfer.json","w"), indent=1); print(out)
