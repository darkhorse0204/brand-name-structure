"""Follow-up (post hoc): is the word-count association really a lexicality association?
Also checks whether having a visible price depends on name structure. usage: 05b_lexicality.py clothing|beauty"""
import importlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
m5 = importlib.import_module("05_market"); R = Path(__file__).resolve().parents[1]
dom = sys.argv[1]; b = m5.table(dom); out = {}
b["lex"] = (b.dict_share == 1)*1
def kind(r):
    if r.person: return "person"
    return f"{'lexical' if r.lex else 'coined'}{r.words}"
b["kind"] = [kind(r) for r in b[["person","lex","words"]].itertuples()]
for y in m5.OUT:
    d = m5.sample(b, y); o = dict(cells={}, contrasts={})
    m = m5.fit(d, y, "C(kind, Treatment('coined1')) + phon_c + descriptor")
    names = {k: f"C(kind, Treatment('coined1'))[T.{k}]" for k in ("lexical1","coined2","lexical2","coined3","lexical3","person")}
    ci = m.conf_int()
    for k, v in d.kind.value_counts().items():
        t = names.get(k); o["cells"][k] = dict(n=int(v), b=0 if t is None else m.params[t], lo=0 if t is None else ci.loc[t,0], hi=0 if t is None else ci.loc[t,1], p=None if t is None else m.pvalues[t])
    for nm, (a, c) in {"2 vs 1 word, lexical": ("lexical2","lexical1"), "3 vs 1 word, lexical": ("lexical3","lexical1")}.items():
        t = m.t_test(f"{names[a]} - {names[c]} = 0".replace("C(kind, Treatment('coined1'))","C(kind, Treatment('coined1'))")) if False else None
        L = np.zeros(len(m.params)); ix = list(m.params.index); L[ix.index(names[a])] = 1; L[ix.index(names[c])] = -1
        t = m.t_test(L); q = np.asarray(t.conf_int()).ravel(); o["contrasts"][nm] = dict(b=float(np.ravel(t.effect)[0]), lo=float(q[0]), hi=float(q[1]), p=float(np.ravel(t.pvalue)[0]))
    k = "coined2"; o["contrasts"]["2 vs 1 word, coined"] = {a: o["cells"][k][a] for a in ("b","lo","hi","p")}
    # interaction form of the same question, brands without person names
    e = d[d.person == 0]; mi = m5.fit(e, y, "w2*lex + w3*lex + phon_c + descriptor"); o["interaction"] = m5.co(mi, ["w2","w3","lex","w2:lex","w3:lex"])
    out[y] = o
b["share_priced"] = b.n_priced/b.n_prod; m = m5.fit(b, "share_priced", m5.SPEC["M4 + name type"])
out["share_priced"] = dict(mean=float(b.share_priced.mean()), coef=m5.co(m, ["w2","w3","phon_c","ease_res","person"]))
out["examples"] = {k: g.sort_values("n_prod", ascending=False).index[:8].tolist() for k, g in b.groupby("kind")}
json.dump(out, open(R/f"results/lexicality_{dom}.json","w"), indent=1)
for y in m5.OUT:
    print(dom, y); 
    for k, c in sorted(out[y]["cells"].items()): print(f"   {k:9s} n={c['n']:6d} {c['b']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}]")
    print("   ", {k: f"{c['b']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}] p={c['p']:.4f}" for k, c in out[y]["contrasts"].items()}); print("    inter", {k: f"{c['b']:+.3f} p={c['p']:.4f}" for k, c in out[y]["interaction"].items()})
print({k: (round(v["b"],4), round(v["p"],4)) for k, v in out["share_priced"]["coef"].items()}, out["share_priced"]["mean"]); print(out["examples"])
