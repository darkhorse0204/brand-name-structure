"""Form features for every ELP word and nonword."""
from pathlib import Path
import pandas as pd, features as F
R = Path(__file__).resolve().parents[1] / "data/derived"
if __name__ == "__main__":
    d = pd.read_csv(R/"elp_ldt.csv", keep_default_na=False)
    lex = d[d.lex == 1].w.unique()
    f = F.form_features(sorted(set(d.w)), lex)
    f.to_csv(R/"elp_features.csv")
    print(f.shape, f.pron_source.value_counts().to_dict(), f[F.FORM].describe().T.round(2).to_string())
    # words that ELP lists in lower case (i.e. not proper nouns), used by the person-name rule
    import re, zipfile
    w = set()
    with zipfile.ZipFile(R.parent/"raw/elp/nmg_raw.zip") as z:
        for n in z.namelist():
            if n.endswith(".NMG"): w |= set(re.findall(r"^\d+,\d+,-?\d+,\d,-?\d+,([a-z]+)\s*$", z.read(n).decode("latin1"), re.M))
    (R/"elp_common_words.txt").write_text("\n".join(sorted(w)))
