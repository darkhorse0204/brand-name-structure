import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
from attest import kind, label
def test_dictionary_word(): assert kind("north face") == ["d", "d"]
def test_foreign_word(): assert label("franco") != "u" and label("sarto") == "f"
def test_known_brand_is_attested(): assert label("nike") == "o"
def test_invented_string(): assert kind("zorvella ekouaer") == ["u", "u"]
def test_lower_cut_never_unattests():
    for w in ("ecco", "saucony", "zorvella"): assert label(w, 1.0) != "u" or label(w, 3.0) == "u"
