"""Score any list of names: predicted reading ease (original and recalibrated) and the kind of words each name contains.
usage: python code/score_names.py "north face" zorvella ...   or   python code/score_names.py names.txt > scores.csv
Needs the word lists and models written by 02, 02b, 03 and 03d. Ease is higher when a name should be read aloud faster; it is not a forecast of sales or price."""
import importlib, sys
from pathlib import Path
import joblib, pandas as pd
import features as F
from attest import kind
n3 = importlib.import_module("03d_nonword_naming")
def score(names):
    clean = [" ".join("".join(c if c.isalpha() and c.isascii() else " " for c in s.lower()).split()) for s in names]; words = sorted({t for s in clean for t in s.split()})
    if not words: return pd.DataFrame()
    f = n3.feats(words); f.index = words; m = joblib.load(n3.D/"model_nonword_naming.joblib"); f["re"] = -m.predict(f[F.FORM + n3.S].to_numpy(float)); L = {"d":"dictionary","f":"foreign","o":"otherwise attested","u":"unattested"}; r = []
    for s, c in zip(names, clean):
        t = c.split()
        if not t: r.append(dict(name=s)); continue
        g = f.loc[t]; k = kind(c); r.append(dict(name=s, words=len(t), phonemes=int(g.n_phon.sum()), ease_words=round(float(-g.s_naming_z.mean()), 3), ease_nonwords_ms=round(float(g.re.mean()), 1), word_types=" + ".join(L[q] for q in k), no_attested_word=set(k) == {"u"}))
    return pd.DataFrame(r).astype({'words':'Int64','phonemes':'Int64'})
if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 1 and Path(a[0]).is_file(): a = [x.strip() for x in open(a[0], encoding="utf8") if x.strip()]
    if not a: sys.exit(__doc__)
    score(a).to_csv(sys.stdout, index=False, lineterminator="\n")
