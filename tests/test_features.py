import sys; sys.path.insert(0, "code")
import features as F
LEX = ["cat","cap","can","car","bat","rat","hat","mat","sat","fat","pat","vat","cot","cut","dog","dig","dot","day","sun","run","strengths","table","gable","cable","lamp"]
f = F.form_features(["cat", "strengths", "zxqv", "revlon"], LEX)
def test_counts():
    assert tuple(f.loc["cat", ["n_char","n_phon","n_syll"]]) == (3, 3, 1)
    assert f.loc["strengths", "n_syll"] == 1 and f.loc["strengths", "n_phon"] >= 7
def test_neighbours_exclude_self():
    assert f.loc["cat", "nearest"] != "cat" and f.loc["cat", "old20"] < f.loc["strengths", "old20"]
def test_odd_spelling_less_probable():
    assert f.loc["zxqv", "letter_logp"] < f.loc["cat", "letter_logp"]
def test_oov_gets_predicted_pronunciation():
    assert f.loc["zxqv", "pron_source"] == "g2p"
def test_no_missing():
    assert f[F.FORM].notna().all().all()
