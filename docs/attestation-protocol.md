# Second validation: coined names without any attested word

Written and pushed to this public repository before any product from the category below was downloaded or viewed. The commit date is the public record.
It is not a registration with an independent registry.

**Origin.** After the first validation, exploratory checks found that coined names in which no word is attested in any of 27 languages were priced lower than
other coined names with the same number of words (log points: fashion -0.283, beauty -0.261, four further categories pooled -0.128). The contrast was found and
checked on the same data. This is its first test on data that played no part in finding it.

**New data.** Amazon Reviews 2023 metadata for Tools and Home Improvement. 300 equal strata, one 8 MB block per stratum, seed `20261224-tools`
(`code/13a_fetch_tools.py`). No other category will be tried in its place, whatever the result.

**Exclusions.** Same name rules as before; at least five sampled products; one to three words. Every brand whose family (first distinctive word) occurs in any of
the six earlier brand tables is removed. Personal names are left out. Price needs at least three priced products, rating at least ten ratings.

**Definitions.** Coined: at least one word is not in the English Lexicon Project list. Attested: a word is in that list or has a Zipf frequency of at least 2.0 in
`wordfreq` for any of the 27 languages in `code/attest.py`. The focal indicator equals 1 if no word of the name is attested.

**Model.** Outcome ~ focal indicator + two-word x dictionary + three-word x dictionary + phonemes + product word + log catalog size + listing year + segment
(second category level). Ordinary least squares, standard errors clustered by family (`code/13b_attest_confirm.py`). Product words for this category were added to
`code/brand_clean.py` before the download; earlier categories are unaffected.

**Primary hypothesis (one test, two-sided alpha .05).** Price: the coefficient of the focal indicator is negative.
**Decision.** Confirmed only if the estimate is negative and p < .05. Otherwise reported as not confirmed.

**Secondary (Holm-adjusted across four).** (a) The price coefficient is also negative among one-word coined names alone. (b) The coefficient is negative for rating.
(c) It is positive for rating volume. (d) Without the focal indicator in the model, the two-word x dictionary interaction for price is negative, as in the first validation.

**Sensitivity, reported whatever they show.** Typicality and ease controls; least typical 20% of coined names dropped; listing-year dummies; boosted-tree controls with
cross-fitting; listings whose store and Brand fields agree; names attested only through foreign vocabulary; one brand per family; 10+ products; attestation thresholds
1 and 3; inverse-probability weights for missing prices; Cinelli-Hazlett robustness values and benchmarks.
These bound hidden confounding. They do not make the design causal.

---
## Outcome and notes (added after the analysis; the text above is unchanged)
- Primary hypothesis: confirmed. Secondary (a), (b) and (c): confirmed. Secondary (d): not confirmed. All results are in `results/attest_confirm.json`.
- The analysis was run once and nothing was changed after posting.
- The fashion estimate quoted under Origin should read -0.282, not -0.283 (a rounding slip; it is not used in the test).
- The hash in `attestation-protocol.sha256` refers to the version without this section (commit c76c814).
