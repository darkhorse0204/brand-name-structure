"""What is inside 'coined'? Splits non-dictionary words by whether they occur in ordinary text of any of 27 languages (exploratory, after external review).
usage: 10c_attestation.py clothing|new"""
import importlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from attest import label as cls
m5 = importlib.import_module("05_market"); c9 = importlib.import_module("09_confirm"); R = Path(__file__).resolve().parents[1]; D = R/"data/derived"
which = sys.argv[1]
b, _ = c9.load(["clothing"], False) if which == "clothing" else c9.load(c9.DOMS)
b = b[b.person == 0].copy(); f = lambda c: f"{c['b']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}] p={c['p']:.4f}"; out = {}
for y in ("price","reviews"):
    out[y] = {}
    for cut in (1.0, 1.5, 2.0, 2.5, 3.0):
        k = [[cls(t, cut) for t in s.split()] for s in b.name]; b["has_u"] = [int("u" in q) for q in k]; b["all_u"] = [int(set(q) == {"u"}) for q in k]; b["foreign"] = [int("f" in q) for q in k]; b["other"] = [int("o" in q) for q in k]
        b["cell"] = ["".join(sorted(q)) if len(q) <= 2 else "three" for q in k]; d = m5.sample(b, y); r = out[y][str(cut)] = {}
        # one indicator, fixed in form for both samples: does the name consist only of strings found in no text?
        m = c9.fit(d, y, name="all_u + " + c9.NAME); r["with_all_u"] = dict(all_u=c9.lin(m, {"all_u":1}), inter=c9.lin(m, c9.IX), coined=c9.lin(m, c9.CO), lexical=c9.lin(m, c9.LX))
        if cut == 2.0:
            keep = d.cell.value_counts(); q = d.assign(c=d.cell.where(d.cell.map(keep) >= 40, "rare")); m = c9.fit(q, y, name="C(c, Treatment('u')) + phon_c + descriptor")
            r["cells"] = {c: dict(n=int((q.c == c).sum()), **({"b":0} if c == "u" else c9.lin(m, {f"C(c, Treatment('u'))[T.{c}]":1}))) for c in q.c.unique()}
            r["examples"] = {c: g.sort_values("n_prod", ascending=False).name[:7].tolist() for c, g in q.groupby("c")}
            for nm, e in {"coined without foreign vocabulary": d[(d.lex == 1) | (d.foreign == 0)], "coined without other attested words": d[(d.lex == 1) | (d.other == 0)]}.items(): r[nm] = c9.trio(e, y)
            for dm in d.dom.unique(): e = d[d.dom == dm]; mm = c9.fit(e, y, name="all_u + " + c9.NAME); r["all_u|"+dm] = c9.lin(mm, {"all_u":1})
        r["share_all_u"] = float(d.all_u.mean())
    print("=====", which, y)
    for cut, r in out[y].items(): print(cut, f"{r['share_all_u']:.2f}", {k: f(v) for k, v in r["with_all_u"].items()})
    r = out[y]["2.0"]
    for c, v in sorted(r["cells"].items()): print(f"   {c:6s}{v['n']:6d}", f(v) if "p" in v else "ref", r["examples"][c][:5])
    for k in [k for k in r if k.startswith(("coined ","all_u|"))]: print("  ", k, {a: f(q) for a, q in r[k].items() if isinstance(q, dict)} if "inter" in r[k] else f(r[k]))
json.dump(out, open(R/f"results/attestation_{which}.json","w"), indent=1)
