"""Does the seller-entered store field name the brand? Compares it with the separate Brand field that some listings carry. usage: 10a_store_vs_brand.py DOMAIN"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from brand_clean import canonical, family
R = Path(__file__).resolve().parents[1]; D = R/"data/derived"; dom = sys.argv[1]
C = "asin store brand maker price rating n_rating cats date title".split()
d = pd.concat([pd.read_csv(f, sep="\t", names=C, dtype=str, keep_default_na=False, usecols=["asin","store","brand"]) for f in sorted(glob.glob(str(R/f"data/raw/amazon_parts/{dom}_*.gz")))]).drop_duplicates("asin")
u = {s: canonical(s)[0] for s in set(d.store) | set(d.brand)}
kept = set(pd.read_csv(D/f"brands_{dom}.csv", keep_default_na=False).name)
d["s"] = d.store.map(u); d = d[d.s.notna()]; d["name"] = d.s.map(" ".join); d = d[d.name.isin(kept)]
n0 = len(d); d["b"] = d.brand.map(u); d = d[d.b.notna()]
d["same"] = [s == b for s, b in zip(d.s, d.b)]
d["related"] = [s == b or family(s) == family(b) or set(s) <= set(b) or set(b) <= set(s) or "".join(s) == "".join(b) for s, b in zip(d.s, d.b)]
g = d.groupby("name").agg(n_field=("same","size"), same=("same","mean"), related=("related","mean")); g.to_csv(D/f"storecheck_{dom}.csv")
out = dict(products=n0, with_brand_field=len(d), same=float(d.same.mean()), related=float(d.related.mean()), names=len(kept), names_with_field=len(g), names_majority_same=float((g.same > .5).mean()))
json.dump(out, open(R/f"results/storecheck_{dom}.json","w"), indent=1); print(dom, out); print(d[~d.related][["store","brand"]].drop_duplicates().head(6).to_string())
