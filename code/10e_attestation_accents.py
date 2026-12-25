"""Does ignoring accents change the attestation result? Brand names are stripped of accents, frequency lists are not, so 'cafe' must also match 'café'.
Also counts names with at least one, and with only, unattested words. usage: 10e_attestation_accents.py"""
import importlib, json, unicodedata
from pathlib import Path
from wordfreq import get_frequency_dict, zipf_frequency
from attest import LANGS, CUT, dictionary, label
c9 = importlib.import_module("09_confirm"); m5 = importlib.import_module("05_market"); R = Path(__file__).resolve().parents[1]
S = {"ß":"ss","ø":"o","ł":"l","đ":"d","æ":"ae","œ":"oe","ı":"i","þ":"th","ð":"d"}
strip = lambda w: "".join(S.get(c, c) for c in unicodedata.normalize("NFKD", w) if not unicodedata.combining(c))
data = {"clothing": c9.load(["clothing"], False)[0], "beauty": c9.load(["beauty"], False)[0], "new": c9.load(c9.DOMS)[0]}
U = {t for b in data.values() for s in b.name for t in s.split() if label(t) == "u"}; hit = set()
for l in LANGS:                                         # one language at a time to limit memory
    for w, f in get_frequency_dict(l, wordlist="best").items():
        if f >= 10**(CUT-9) and not w.isascii():
            q = strip(w)
            if q in U: hit.add(q)
    get_frequency_dict.cache_clear() if hasattr(get_frequency_dict, "cache_clear") else None
out = {"unattested_words": len(U), "attested_when_accents_ignored": len(hit), "examples": sorted(hit)[:40]}
for k, b in data.items():
    b = b[b.person == 0].copy(); T = b.name.str.split(); o = out[k] = {}
    b["one_u"] = [int(any(t in U for t in ts)) for ts in T]; b["all0"] = [int(all(t in U for t in ts)) for ts in T]; b["all_u"] = [int(all(t in U and t not in hit for t in ts)) for ts in T]
    co = b[b.lex == 0]; o["coined"] = {int(w): dict(n=len(g), at_least_one=float(g.one_u.mean()), all_words=float(g.all0.mean())) for w, g in co.groupby("words")}
    for y in ("price","rating","reviews"):
        d = m5.sample(b, y); m = c9.fit(d, y, name="all_u + " + c9.NAME); o[y] = dict(all_u=c9.lin(m, {"all_u":1}), inter=c9.lin(m, c9.IX))
    d = m5.sample(b, "price").assign(all_u=lambda x: x.all0); o["price_as_published"] = c9.lin(c9.fit(d, "price", name="all_u + " + c9.NAME), {"all_u":1})
json.dump(out, open(R/"results/attestation_accents.json","w"), indent=1)
f = lambda c: f"{c['b']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}]"
print(len(U), len(hit), sorted(hit)[:25])
for k in data: print(k, out[k]["coined"], "| published", f(out[k]["price_as_published"]), "| no accents", {y: f(out[k][y]["all_u"]) for y in ("price","rating","reviews")}, "inter", f(out[k]["price"]["inter"]))
