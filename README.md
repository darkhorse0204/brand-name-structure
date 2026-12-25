# Brand-name structure and market outcomes
Code and results for "Word count or word type? How brand-name structure relates to price, ratings, and rating volume on an online marketplace" (A. Jerath and J. Srinivasan).

- `code/`, `tests/`: full analysis pipeline
- `figures/`: PNG (400 dpi) and PDF
- `results/`: every number used in the paper, as JSON
- `docs/`: confirmatory protocol with its later deviations; `docs/frozen/` holds the versions hashed before the data were downloaded; `attestation-protocol.md` is the protocol of the second validation, pushed before its data were downloaded

## Reproduce (from this folder)
```
pip install -r requirements.txt
pip install --no-deps g2p_en
python code/00_fetch_elp.py          # human data, hash-checked
python code/01_fetch_amazon.py       # product sample, about 10 min
python code/02_elp_items.py
python code/02b_elp_features.py
bash   code/run_fluency.sh
python code/03b_neural.py TARGET     # naming_z, ldt_word_z, nonword_z, nonword_err
python code/03c_transfer.py
python code/04_brands.py clothing    # then: beauty
python code/05_market.py assoc clothing   # then: assoc beauty; predict price|rating|reviews
python code/05b_lexicality.py clothing    # then: beauty
python code/03d_nonword_naming.py    # recalibrated ease score; needs the two files listed below
python code/01b_fetch_confirm.py     # confirmatory categories, about 15 min
python code/04_brands.py home        # then: sports, toys, pet
python code/09_confirm.py confirm    # protocol: docs/confirmatory-protocol.md
python code/09b_ease_coined.py
# exploratory checks added after the frozen validation
python code/10a_store_vs_brand.py clothing   # then: beauty, home, sports, toys, pet; store field against Brand attribute
python code/10b_robustness.py clothing       # then: new
python code/10c_attestation.py clothing      # then: new
python code/10d_attestation_checks.py clothing   # then: beauty, new
python code/10e_attestation_accents.py             # does ignoring accents matter?
python code/13a_fetch_tools.py               # second validation: Tools and Home Improvement (about 10 min)
python code/04_brands.py tools && python code/10a_store_vs_brand.py tools && python code/13b_attest_confirm.py tools
python code/03e_sequence.py scratch naming_z     # GRU, Transformer, ensembles; then: canine naming_z (GPU)
python code/06_figures.py
python -m pytest tests
# sampling checks and the corrected fashion block (docs/sampling-note.md)
python code/01c_fetch_designed_block.py
python code/04_brands.py clothing designed && python code/04_brands.py clothing 3
python code/14_sampling.py
```

## Score your own names
After the steps above up to `03d`:
```
python code/score_names.py "north face" zorvella    # or a text file with one name per line
```
The output gives predicted reading ease and the kind of words in each name (dictionary, foreign, otherwise attested, unattested). It does not forecast price or sales.

Nonword reading data go in `data/raw/nonword_naming/`: `mousikou2017_mmc1.xlsx` (supplement of doi 10.1016/j.jml.2016.09.003) and
`complex_nonwords_controls.csv` (unimpaired participants' data, https://osf.io/6ew4c).

No raw data are redistributed here. The download scripts fetch them from their original sources.
