"""Does a word occur in ordinary written language? Labels each word of a name:
d = in the ELP dictionary list; f = foreign vocabulary; o = otherwise attested (surname, place, known brand); u = unattested in all 27 languages."""
from functools import lru_cache
from pathlib import Path
import pandas as pd
from wordfreq import zipf_frequency
LANGS = "en fr it es de pt nl ca da sv nb fi pl cs hu ro tr id ms sh sl sk lt lv is fil vi".split()   # Latin-script languages in wordfreq
CUT = 2.0                                                # Zipf 2 = one occurrence per ten million words
@lru_cache(None)
def dictionary():
    L = pd.read_csv(Path(__file__).resolve().parents[1]/"data/derived/elp_ldt.csv", keep_default_na=False); return frozenset(L[L.lex == 1].w)
@lru_cache(None)
def label(t, cut=CUT):
    if t in dictionary(): return "d"
    en, fo = zipf_frequency(t, "en"), max(zipf_frequency(t, l) for l in LANGS[1:])
    return "u" if max(en, fo) < cut else "f" if fo >= 3 and fo - en >= 1 else "o"
def kind(name, cut=CUT): return [label(t, cut) for t in name.split()]
