"""Turn a seller-entered store string into a canonical brand name."""
import re, unicodedata
PLACEHOLDER = {"generic","unknown","unbranded","unbrands","unbrand","no brand","nobrand","none","na","n a","brand","brands","various","other",
               "others","not applicable","oem","amazon","amazon collection","store","shop","null","no name","noname","does not apply","misc"}
LEGAL = {"inc","llc","ltd","co","corp","corporation","company","gmbh","limited","incorporated","plc"}
AUDIENCE = {"mens","men","womens","women","kids","girls","boys","footwear"}   # trailing department labels
DESCRIPTOR = {"fashion","fashions","jewelry","jewellery","jewelers","jewels","leather","shoes","shoe","footwear","clothing","clothes","apparel","wear",
    "sportswear","swimwear","activewear","underwear","lingerie","watches","watch","boots","boot","socks","hats","hat","bags","bag","handbags","accessories",
    "costumes","costume","uniforms","uniform","shirts","shirt","tees","tee","shirts","denim","jeans","silver","gold","diamond","diamonds","gems","beads",
    "sports","sport","outdoor","outdoors","design","designs","designer","collection","collections","boutique","style","styles","usa","store","shop","gifts",
    "beauty","cosmetics","skincare","hair","nails","wigs","fragrance","fragrances","perfume","perfumes","products","essentials","london","paris","york"}
# product words for the confirmatory categories, fixed before those data were downloaded
DESCRIPTOR_NEW = {"home","kitchen","house","houseware","housewares","decor","furniture","bedding","textiles","cookware","kitchenware","lighting","art","arts","crafts",
    "fitness","gear","golf","fishing","hunting","tactical","cycling","athletics","athletic","toys","toy","games","game","puzzles","dolls","party","hobbies","hobby",
    "pet","pets","dog","dogs","cat","cats","aquatics","aquarium","supply","supplies","tools","equipment","goods","brands","international","group","industries","enterprises"}
# product words added for the second validation (Tools and Home Improvement), fixed before those data were downloaded
DESCRIPTOR_TOOLS = {"tool","hardware","electric","electrical","electronics","plumbing","faucet","faucets","lights","light","lamp","lamps","led","paint","paints","abrasives","fasteners",
    "locks","lock","safety","security","saw","saws","blades","machinery","machine","machines","manufacturing","mfg","industrial","filters","filter","batteries","battery","power","building","construction"}
def canonical(s):
    """-> list of lower-case tokens, or (None, reason)."""
    s = unicodedata.normalize("NFKD", s or "")
    if re.search(r"[^\W\d_]", re.sub(r"[A-Za-z\u0300-\u036f]", "", s)): return None, "non-Latin"
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"^\s*brand\s*:\s*", "", s); s = re.sub(r"^visit the (.*) store$", r"\1", s)
    s = re.sub(r"['\u2019`\u00b4\u2122\u00ae.]", "", s)
    if re.search(r"\d", s): return None, "contains digits"
    t = re.sub(r"[^a-z]+", " ", s).split()
    while len(t) > 1 and t[-1] in LEGAL: t = t[:-1]
    while len(t) > 1 and t[-1] in AUDIENCE: t = t[:-1]
    if len(t) > 2 and t[0] == "the": t = t[1:]
    if not t: return None, "empty"
    if " ".join(t) in PLACEHOLDER: return None, "placeholder"
    if any(len(x) == 1 for x in t): return None, "initials or single letters"
    if any(not re.search(r"[aeiouy]", x) for x in t): return None, "token without a vowel"
    return t, "ok"
def family(t):
    k = [x for x in t if x not in {"the","la","le","el","de","los","les","by","and","of"}]
    return (k or t)[0]

def is_person(t, first, common):
    """First token is a given name, and the pair is not simply two ordinary words
    ('Diamond Channel'), nor a name plus a product word ('Grace Jewelry')."""
    return len(t) > 1 and t[0] in first and t[1] not in DESCRIPTOR and not (t[0] in common and t[1] in common)
