"""Item-level latency and accuracy from raw ELP trials, with within-person z-scores."""
import re, zipfile
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]
def load(z, task):
    # subject comes from the line under each 'Univ,...' header; trial = 6 fields
    out = []
    with zipfile.ZipFile(R/"data/raw/elp"/z) as zf:
        for n in zf.namelist():
            if not n.upper().endswith(task): continue
            subj = None; head = False
            for l in zf.read(n).decode("latin1").splitlines():
                if l.startswith("Univ,"): head = True; continue
                p = l.split(",")
                if head: subj = (p[0], p[3]); head = False; continue
                if len(p) == 6 and all(re.fullmatch(r"-?\d+", x) for x in p[:5]):
                    out.append((n, "_".join(subj), *map(int, p[:5]), p[5].strip()))
    return out
def z_items(d, by):
    # published ELP trimming: 200-3000 ms, then +-3 SD within participant
    d = d[(d.rt >= 200) & (d.rt <= 3000)].copy()
    g = d.groupby("subj").rt; m, s = g.transform("mean"), g.transform("std")
    d = d[(d.rt - m).abs() <= 3*s].copy()
    g = d.groupby("subj").rt; d["z"] = (d.rt - g.transform("mean")) / g.transform("std")
    return d.groupby(by).agg(rt=("rt","mean"), z=("z","mean"), n_rt=("rt","size"))
if __name__ == "__main__":
    L = pd.DataFrame(load("ldt_raw.zip", ".LDT"), columns="file subj order item lex acc rt string".split())
    N = pd.DataFrame(load("nmg_raw.zip", ".NMG"), columns="file subj order item code_rt code rt string".split())
    for d in (L, N): d["w"] = d.string.str.lower().str.replace(r"[^a-z]", "", regex=True)
    print("LDT trials", len(L), "subjects", L.subj.nunique(), "| naming trials", len(N), "subjects", N.subj.nunique())
    # a few participants are archived in two files with the same trial list: keep the first
    for nme, d in (("LDT", L), ("naming", N)):
        dup = d.duplicated(["subj","order","item"]); print(nme, "repeated trials removed:", dup.sum(), "from", d[dup].subj.nunique(), "participants")
        d.drop(d.index[dup], inplace=True)
    # a handful of lines carry corrupt codes (e.g. accuracy 118): remove them
    v = L.acc.isin([0,1]) & L.lex.isin([0,1]); print("LDT trials with invalid codes removed:", (~v).sum()); L = L[v].copy()
    # drop participants below 80% accuracy in lexical decision (inattentive)
    ok = L.groupby("subj").acc.mean(); bad = ok[ok < .8].index
    print("LDT participants below 80% accuracy, removed:", len(bad)); L = L[~L.subj.isin(bad)]
    # possessives and apostrophes make spelling != string; keep plain alphabetic only
    L, N = (d[d.string.str.fullmatch(r"[A-Za-z]+")] for d in (L, N))
    acc = L.groupby(["w","lex"]).agg(acc=("acc","mean"), n=("acc","size"))
    lat = z_items(L[L.acc == 1], ["w","lex"])
    ldt = acc.join(lat).reset_index()
    ncode = N[N.code.isin([1,2,3])]
    nm = z_items(N[N.code == 1], ["w"]).join(N.assign(ok=(N.code==1)).groupby("w").agg(acc=("ok","mean"), n=("ok","size"))).reset_index()
    # split-half reliability of item means (random halves of participants, Spearman-Brown)
    rng = np.random.default_rng(0)
    def rel(d, col, agg):
        r = []
        for _ in range(10):
            s = d.subj.unique(); h = set(rng.choice(s, len(s)//2, replace=False)); a = d.subj.isin(h)
            q = pd.concat([agg(d[a]), agg(d[~a])], axis=1).dropna(); c = q.corr().iloc[0,1]; r.append(2*c/(1+c))
        return round(float(np.mean(r)), 4)
    zf = lambda d: z_items(d, ["w"]).z
    REL = {"naming_z": rel(N[N.code==1], "z", zf), "ldt_word_z": rel(L[(L.acc==1)&(L.lex==1)], "z", zf),
           "nonword_z": rel(L[(L.acc==1)&(L.lex==0)], "z", zf), "nonword_err": rel(L[L.lex==0], "acc", lambda d: d.groupby("w").acc.mean())}
    import json; json.dump(REL, open(R/"results/reliability.json","w")); print("reliability", REL)
    (R/"data/derived").mkdir(exist_ok=True)
    ldt.to_csv(R/"data/derived/elp_ldt.csv", index=False); nm.to_csv(R/"data/derived/elp_naming.csv", index=False)
    print(ldt.groupby("lex")[["acc","rt","n"]].agg(["mean","count"]).round(3).to_string()); print(nm.describe().round(3).to_string())
