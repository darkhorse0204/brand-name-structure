"""Brand table: market outcomes net of category and listing year, plus name features. usage: 04_brands.py clothing|beauty|home|sports|toys|pet|tools [MIN_PRODUCTS|designed]"""
import glob, json, sys
from collections import Counter
from pathlib import Path
import joblib, numpy as np, pandas as pd
from nltk.corpus import names
import features as F
import brand_clean
from brand_clean import DESCRIPTOR, DESCRIPTOR_NEW, DESCRIPTOR_TOOLS, canonical, family, is_person
R = Path(__file__).resolve().parents[1]; D = R/"data/derived"
C = "asin store brand maker price rating n_rating cats date title".split()

def parts(dom, designed=False):
    """designed: use the intended block of fashion stratum 5 (see docs/sampling-note.md)"""
    fs = sorted(glob.glob(str(R/f"data/raw/amazon_parts/{dom}_*.gz")))
    return [str(R/"data/raw/amazon_parts_designed"/Path(f).name) if designed and Path(f).name == "clothing_005.tsv.gz" else f for f in fs]

def net(d, col, keys, min_n=30):
    """Subtract the mean of the finest category x year cell with at least min_n products."""
    out = pd.Series(np.nan, d.index)
    for k in keys:
        g = d.groupby(k)[col]; m, n = g.transform("mean"), g.transform("count")
        out = out.where(out.notna(), (d[col] - m).where(n >= min_n))
    return out.where(out.notna(), d[col] - d[col].mean())

if __name__ == "__main__":
    dom = sys.argv[1]; ARG = sys.argv[2] if len(sys.argv) > 2 else ""; FIX = ARG == "designed"; MIN = int(ARG) if ARG and not FIX else 0; tag = dom + ("_designed" if FIX else f"_min{MIN}" if MIN else ""); log = {}; NEW = dom not in ("clothing","beauty")
    if NEW: DESCRIPTOR.update(DESCRIPTOR_NEW)          # in place, so is_person sees it too
    if dom == "tools": DESCRIPTOR.update(DESCRIPTOR_TOOLS)
    lev = 1 if NEW else 2                              # category level that plays the role of clothing/shoes/jewelry
    d = pd.concat([pd.read_csv(f, sep="\t", names=C, dtype=str, keep_default_na=False) for f in parts(dom, FIX)])
    log["product_rows"] = len(d); d = d.drop_duplicates("asin").reset_index(drop=True); log["unique_products"] = len(d)
    u = {s: canonical(s) for s in d.store.unique()}
    log["store_strings"] = len(u); log["products_by_name_status"] = dict(Counter(d.store.map(lambda s: u[s][1])))
    log["strings_by_name_status"] = dict(Counter(v[1] for v in u.values()))
    d["name"] = d.store.map(lambda s: " ".join(u[s][0]) if u[s][0] else None)
    d["price"] = pd.to_numeric(d.price.str.replace(r"[$,]", "", regex=True).str.extract(r"([\d.]+)")[0], errors="coerce")
    d.loc[(d.price < 1) | (d.price > 10000), "price"] = np.nan
    d["lp"] = np.log(d.price); d["rating"] = pd.to_numeric(d.rating, errors="coerce"); d["nr"] = pd.to_numeric(d.n_rating, errors="coerce")
    d["lr"] = np.log(d.nr.clip(lower=1)); d["year"] = pd.to_datetime(d.date, errors="coerce", format="%B %d, %Y").dt.year.fillna(0).astype(int)
    p = d.cats.str.split(" > ")
    for k in (5, 4, 3, 2): d[f"c{k}"] = p.map(lambda x: ">".join(x[:k]))
    d["price_net"] = net(d, "lp", ["c5","c4","c3","c2"])
    ky = [["c4","year"],["c3","year"],["c2","year"],["year"]]
    d["reviews_net"] = net(d, "lr", ky); d["rating_net"] = net(d, "rating", ky)
    d["rw"] = d.nr.clip(upper=200)                      # cap so one best-seller does not define a brand
    d["rwx"] = d.rw * d.rating_net
    d["seg"] = p.map(lambda x: x[lev] if len(x) > lev else "other"); d["yr"] = d.year.replace(0, np.nan)
    d = d[d.name.notna()]; g = d.groupby("name")
    b = pd.DataFrame(dict(n_prod=g.size(), n_priced=g.lp.count(), price=g.price_net.mean(), raw_price=g.price.median(), reviews=g.reviews_net.mean(),
        n_ratings=g.nr.sum(), rating=g.rwx.sum()/g.rw.sum(), year=g.yr.median(), segment=g.seg.agg(lambda s: s.value_counts().index[0])))
    log["canonical_brands"] = len(b); mn = MIN or (3 if dom == "beauty" else 5)
    b = b[b.n_prod >= mn].copy(); log[f"brands_min_{mn}_products"] = len(b)
    b["words"] = b.index.str.split().map(len); log["dropped_4plus_words"] = int((b.words > 3).sum()); b = b[b.words <= 3].copy()
    toks = sorted({t for s in b.index for t in s.split()})
    lex = pd.read_csv(D/"elp_ldt.csv", keep_default_na=False); lex = lex[lex.lex == 1].w.unique(); L = set(lex)
    f = F.form_features(toks, lex)
    for t in ("naming_z","ldt_word_z","nonword_err","nonword_z"):
        for k in ("model","spline"): f[f"{k}_{t}"] = joblib.load(D/f"{k}_{t}.joblib").predict(f[F.FORM])
    first = {F.clean(x) for x in names.words()}
    T = b.index.str.split(); fd = f.to_dict("index")
    mean = lambda c: [np.mean([fd[t][c] for t in ts]) for ts in T]
    b["n_phon"] = [sum(fd[t]["n_phon"] for t in ts) for ts in T]; b["n_syll"] = [sum(fd[t]["n_syll"] for t in ts) for ts in T]
    b["n_char"] = [sum(map(len, ts)) for ts in T]
    for c in [c for c in F.FORM if c not in ("n_phon","n_syll","n_char")]: b[c] = mean(c)
    for k in ("model","spline"):
        for t in ("naming_z","ldt_word_z","nonword_err","nonword_z"): b[f"{k}_{t}"] = mean(f"{k}_{t}")
    b["ease"] = -b.model_naming_z                      # higher = predicted faster to read aloud
    b["ease_worst"] = [-max(fd[t]["model_naming_z"] for t in ts) for ts in T]
    b["dict_share"] = [np.mean([t in L for t in ts]) for ts in T]
    b["descriptor"] = [int(any(t in DESCRIPTOR for t in ts)) for ts in T]
    common = set((D/"elp_common_words.txt").read_text().split())   # words ELP lists in lower case
    b["person"] = [int(is_person(ts, first, common)) for ts in T]
    b["cmu_all"] = [int(all(fd[t]["pron_source"] == "cmu" for t in ts)) for ts in T]
    b["family"] = [family(ts) for ts in T]
    log["final_brands"] = len(b); log["with_3_priced"] = int((b.n_priced >= 3).sum()); log["with_10_ratings"] = int((b.n_ratings >= 10).sum())
    log["products_in_final"] = int(b.n_prod.sum()); log["words"] = b.words.value_counts().to_dict()
    b.to_csv(D/f"brands_{tag}.csv"); json.dump(log, open(R/f"results/brands_{tag}.json","w"), indent=1, default=int)
    print(json.dumps(log, indent=1, default=int)); print(b.groupby("words")[["n_phon","ease","price","raw_price","rating","reviews","dict_share","person","descriptor","n_prod","cmu_all"]].mean().round(3).to_string())
    print(b.sort_values("ease")[["ease"]].iloc[[0,1,2,3,-4,-3,-2,-1]].T.to_string()); print(b.sample(12, random_state=3)[["n_prod","words","n_phon","ease","raw_price","price","person","descriptor"]].round(2).to_string())
