import sys; sys.path.insert(0, "code")
from brand_clean import canonical, family
def c(s): return canonical(s)[0]
def test_variants_collapse():
    assert c("NIKE") == c("Nike") == c("Brand: Nike") == ["nike"]
    assert c("Skechers Women's") == ["skechers"] and c("Visit the Nike Store") == ["nike"]
def test_accents_and_apostrophes():
    assert c("HÖTER") == ["hoter"] and c("Levi's") == ["levis"]
def test_word_boundaries():
    assert c("RAY-BAN") == ["ray","ban"] and c("Dolce & Gabbana") == ["dolce","gabbana"]
def test_rejections():
    for s, r in {"Generic":"placeholder","unbrands":"placeholder","G2 Chic":"contains digits","ZBXXMQZZ":"token without a vowel","J Crew":"initials or single letters","名創":"non-Latin","":"empty"}.items():
        assert canonical(s) == (None, r)
def test_legal_suffix_not_sole_word(): assert c("Squatchy Bigfoot Co") == ["squatchy","bigfoot"] and c("Company") == ["company"]
def test_family(): assert family(["the","sak"]) == "sak" and family(["nike","golf"]) == family(["nike"])

def test_person():
    from brand_clean import is_person
    first, common = {"calvin","kate","diamond","grace"}, {"diamond","channel","spade","grace"}
    assert is_person(["calvin","klein"], first, common) and is_person(["kate","spade"], first, common)
    for t in (["diamond","channel"], ["grace","jewelry"], ["calvin"], ["mellow","world"]): assert not is_person(t, first, common)
