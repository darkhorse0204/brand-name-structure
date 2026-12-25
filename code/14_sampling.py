"""Does the systematic file sample behave like a random one? Exploratory checks on the fashion sample, added after external review.
(a) relation of product properties to file position, (b) main price results in split halves of the file, (c) other minimum numbers of products,
(d) the fashion results with the intended block of stratum 5 instead of the longer stretch that was read by mistake (docs/sampling-note.md).
usage: 01c_fetch_designed_block.py; 04_brands.py clothing 3; 04_brands.py clothing designed; then 14_sampling.py"""
import importlib, json
from pathlib import Path
import numpy as np, pandas as pd
from attest import kind
from brand_clean import canonical
m4 = importlib.import_module("04_brands"); m5 = importlib.import_module("05_market"); c9 = importlib.import_module("09_confirm")
R = Path(__file__).resolve().parents[1]

def results(b, y="price"):
    """two-word price difference without and with name type, interaction, attestation gap"""
    b = b.reset_index() if b.index.name == "name" else b.copy(); b["lex"] = (b.dict_share == 1)*1; b["dom"] = "clothing"; b["ds"] = "clothing:" + b.seg
    d = m5.sample(b, y); e = d[d.person == 0].copy(); e["all_u"] = [int(set(kind(s)) == {"u"}) for s in e.name]
    return dict(n=len(d), words=c9.lin(m5.fit(d, y, m5.SPEC["M1 words"]), {"w2":1}), full=c9.lin(m5.fit(d, y, m5.SPEC["M4 + name type"]), {"w2":1}),
                inter=c9.lin(c9.fit(e, y), c9.IX), all_u=c9.lin(c9.fit(e, y, name="all_u + " + c9.NAME), {"all_u":1}))

if __name__ == "__main__":
    P = []
    for i, f in enumerate(m4.parts("clothing", True)):
        P.append(pd.read_csv(f, sep="\t", names=m4.C, dtype=str, keep_default_na=False, usecols=["asin","store","price","rating","cats","date"]).assign(st=i))
    d = pd.concat(P).drop_duplicates("asin").reset_index(drop=True); u = {s: canonical(s)[0] for s in d.store.unique()}; d["name"] = d.store.map(lambda s: " ".join(u[s]) if u[s] else None)
    d["price"] = pd.to_numeric(d.price.str.replace(r"[$,]", "", regex=True).str.extract(r"([\d.]+)")[0], errors="coerce"); d.loc[(d.price < 1) | (d.price > 10000), "price"] = np.nan; d["lp"] = np.log(d.price)
    d["year"] = pd.to_datetime(d.date, errors="coerce", format="%B %d, %Y").dt.year; d["stars"] = pd.to_numeric(d.rating, errors="coerce")
    p = d.cats.str.split(" > ")
    for k in (5, 4, 3, 2): d[f"c{k}"] = p.map(lambda x: ">".join(x[:k]))
    d["price_net"] = m4.net(d, "lp", ["c5","c4","c3","c2"])
    out = dict(strata=int(d.st.nunique()), products=len(d), usable_products=int(d.name.notna().sum()), year_missing=float(d.year.isna().mean()), price_missing=float(d.lp.isna().mean()))
    n = d[d.name.notna()].copy(); L = {s: len(s.split()) for s in n.name.unique()}; n["two"] = (n.name.map(L) == 2)*1.; n["priced"] = n.lp.notna()*1.
    # (a) share of variance between strata, less what chance alone gives, and rank correlation of stratum means with file position
    out["position"] = {}
    for c in ("lp","price_net","priced","stars","year","two"):
        q = n[n[c].notna()]; g = q.groupby("st")[c]; m = g.mean(); r2 = float(((g.transform("mean") - q[c].mean())**2).sum()/((q[c] - q[c].mean())**2).sum())
        out["position"][c] = dict(r2=r2, adj_r2=1-(1-r2)*(len(q)-1)/(len(q)-300), rho=float(m.corr(pd.Series(m.index, m.index), method="spearman")))
    # (b) the brands of the main sample, with price measured only on the products of one part of the file
    b = m5.table("clothing_designed"); S = {"odd strata": n.st % 2 == 1, "even strata": n.st % 2 == 0, "first half": n.st < 150, "second half": n.st >= 150}; out["split"] = {"all": results(b)}
    for k, s in S.items():
        g = n[s & n.name.isin(b.index)].groupby("name"); h = b.copy()
        for c, v in dict(n_prod=g.size(), n_priced=g.lp.count(), price=g.price_net.mean()).items(): h[c] = v.reindex(h.index)
        h = h[h.n_prod > 0].copy(); h["log_prod"] = np.log(h.n_prod); out["split"][k] = results(h)
    # (c) minimum number of sampled products per brand
    a = m5.table("clothing_min3"); full = n.groupby("name").size(); out["min"] = {}
    N1 = json.load(open(R/"results/brands_clothing.json"))["products_by_name_status"]["ok"]
    for k in (3, 5, 10, 20): out["min"][k] = dict(brands=int((a.n_prod >= k).sum()), products=float(a.n_prod[a.n_prod >= k].sum()/N1), **results(a[a.n_prod >= k]))
    main = m5.table("clothing"); out["designed"] = {y: dict(main=results(main, y), designed=results(b, y)) for y in m5.OUT}
    out["brand_names"] = len(full); out["year_missing_brands"] = float(pd.read_csv(R/"data/derived/brands_clothing.csv").year.isna().mean())
    json.dump(out, open(R/"results/sampling.json","w"), indent=1); f = lambda c: f"{c['b']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}]"
    print({k: v for k, v in out.items() if not isinstance(v, dict)}); [print(k, {a: round(x, 4) for a, x in v.items()}) for k, v in out["position"].items()]
    for y, v in out["designed"].items():
        for k, r in v.items(): print(y, k, r["n"], *(q + " " + f(r[q]) for q in ("words","full","inter","all_u")))
    for t in ("split","min"):
        for k, v in out[t].items(): print(t, k, v["n"], v.get("brands",""), round(v.get("products",0),3), *(q + " " + f(v[q]) for q in ("words","full","inter","all_u")))
