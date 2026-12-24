"""Form features of a single lower-case word: spelling, sound, neighbourhood.

Nothing here uses word frequency or meaning, because the frequency of a brand
name in text partly reflects how famous the brand already is.
"""
import re
import cmudict
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

VOWELS = {"AA","AE","AH","AO","AW","AY","EH","ER","EY","IH","IY","OW","OY","UH","UW"}
FRONT = {"IY","IH","EY","EH","AE"}
BACK = {"UW","UH","OW","AO","AA","OY"}
STOPS = {"P","B","T","D","K","G"}
FRIC = {"F","V","TH","DH","S","Z","SH","ZH","HH","CH","JH"}
VOICED_OBS = {"B","D","G","V","DH","Z","ZH","JH"}
SONORANT = {"M","N","NG","L","R","W","Y"}
CMU = cmudict.dict()
_g2p = None
CACHE = {}

def clean(w):
    return re.sub(r"[^a-z]", "", w.lower())

def phones(w):
    """(phonemes without stress, source) - dictionary first, then neural G2P."""
    if w not in CACHE:
        CACHE[w] = _phones(w)
    return CACHE[w]

def prefill(words, procs=6):
    """Pronounce many out-of-dictionary words in parallel."""
    todo = [w for w in set(words) if w not in CMU and w not in CACHE]
    if len(todo) > 2000:
        from multiprocessing import Pool
        with Pool(procs) as p:
            CACHE.update(zip(todo, p.map(_phones, todo, chunksize=200)))

def _phones(w):
    global _g2p
    if w in CMU:
        return tuple(re.sub(r"\d", "", p) for p in CMU[w][0]), "cmu"
    if _g2p is None:
        from g2p_en import G2p
        _g2p = G2p()
    out = [re.sub(r"\d", "", p) for p in _g2p.predict(w)]
    return tuple(p for p in out if p.isalpha()), "g2p"

def ngram_logp(seqs, n_types):
    """Add-one bigram model over sequences with boundary marks; returns scorer."""
    big, uni = {}, {}
    for s in seqs:
        s = ("#",) + tuple(s) + ("#",)
        for a, b in zip(s, s[1:]):
            big[a, b] = big.get((a, b), 0) + 1
            uni[a] = uni.get(a, 0) + 1
    def score(s):
        s = ("#",) + tuple(s) + ("#",)
        v = [np.log((big.get((a, b), 0) + 1) / (uni.get(a, 0) + n_types)) for a, b in zip(s, s[1:])]
        return float(np.mean(v)), float(np.min(v))
    return score

def max_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best

def old20(words, lexicon, workers=8, block=2000):
    """Mean edit distance to the 20 nearest *other* lexicon entries, and the nearest."""
    lex = np.array(lexicon, dtype=object)
    mean, near = np.empty(len(words)), np.empty(len(words), dtype=object)
    for i in range(0, len(words), block):
        d = cdist(words[i:i+block], lexicon, scorer=Levenshtein.distance,
                  dtype=np.uint8, workers=workers)
        d[d == 0] = 255                       # exclude the item itself
        k = np.argpartition(d, 20, axis=1)[:, :20]
        v = np.take_along_axis(d, k, 1)
        mean[i:i+block] = v.mean(1)
        near[i:i+block] = lex[k[np.arange(len(k)), v.argmin(1)]]
    return mean, near

def form_features(words, lexicon):
    """DataFrame indexed by word. `lexicon`: lower-case English reference words."""
    lexicon = sorted(set(lexicon))
    prefill(words)
    letter = ngram_logp(lexicon, 27)
    phone = ngram_logp([phones(w)[0] for w in lexicon if w in CMU], 40)
    enc = {p: chr(65 + i) for i, p in enumerate(sorted(VOWELS | STOPS | FRIC | SONORANT))}
    code = lambda w: "".join(enc[p] for p in phones(w)[0])
    rows = []
    for w in words:
        ph, src = phones(w)
        n = max(len(ph), 1)
        vow = [p for p in ph if p in VOWELS]
        nc = max(n - len(vow), 1)
        lm, lmin = letter(w)
        pm, pmin = phone(ph)
        rows.append(dict(
            word=w, n_char=len(w), n_phon=len(ph), n_syll=len(vow),
            letters_per_phoneme=len(w) / n, letter_logp=lm, letter_logp_min=lmin,
            phone_logp=pm, phone_logp_min=pmin, vowel_share=len(vow) / n,
            max_cons_letters=max_run([c not in "aeiouy" for c in w]),
            max_cons_phones=max_run([p not in VOWELS for p in ph]),
            double_letters=sum(a == b for a, b in zip(w, w[1:])),
            front_vowel=sum(p in FRONT for p in vow) / max(len(vow), 1),
            back_vowel=sum(p in BACK for p in vow) / max(len(vow), 1),
            stop_share=sum(p in STOPS for p in ph) / nc,
            fric_share=sum(p in FRIC for p in ph) / nc,
            sonorant_share=sum(p in SONORANT for p in ph) / nc,
            voiced_obs_share=sum(p in VOICED_OBS for p in ph) / nc,
            onset_stop=int(bool(ph) and ph[0] in STOPS),
            onset_fric=int(bool(ph) and ph[0] in FRIC),
            onset_vowel=int(bool(ph) and ph[0] in VOWELS),
            pron_source=src))
    f = pd.DataFrame(rows).set_index("word")
    f["old20"], f["nearest"] = old20(list(words), lexicon)
    f["pld20"], _ = old20([code(w) for w in words],
                          sorted({code(w) for w in lexicon if w in CMU}))
    return f

FORM = ["n_char","n_phon","n_syll","letters_per_phoneme","letter_logp","letter_logp_min",
        "phone_logp","phone_logp_min","vowel_share","max_cons_letters","max_cons_phones",
        "double_letters","front_vowel","back_vowel","stop_share","fric_share",
        "sonorant_share","voiced_obs_share","onset_stop","onset_fric","onset_vowel",
        "old20","pld20"]
