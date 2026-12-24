# Confirmatory protocol: word count x lexicality

Written before any product from the four categories below was downloaded or viewed. It is a local, dated
and hashed record. It is not a public preregistration.

**Origin.** The interaction was found post hoc in Clothing, Shoes and Jewelry (price: -0.167) and seen with the same sign in All Beauty.

**New data.** Amazon Reviews 2023 metadata for Home and Kitchen, Sports and Outdoors, Toys and Games, Pet Supplies.
120 equal strata per file, one 8 MB block per stratum, seed 20261224 + category tag. No category is dropped afterwards.

**Exclusions.** Same name rules as before; at least five sampled products; one to three words. Every brand whose family (first distinctive
word) occurs in the clothing or beauty brand tables is removed, so no name family is tested twice. Personal names are left out of the interaction test.

**Model.** Brand x category rows stacked. Outcome ~ two-word x dictionary + three-word x dictionary + phonemes + product word
+ category-specific slopes for log catalog size and listing year + segment (second category level). Standard errors clustered by family.

**Primary hypothesis (one test, two-sided alpha .05).** Price: two-word x dictionary interaction is negative.
**Decision.** Confirmed only if the estimate is negative and p < .05. Otherwise reported as not confirmed.

**Secondary (Holm-adjusted across four).** (a) Two-word coined names are priced above one-word coined names. (b) The interaction is positive for
review volume. (c) It is negative for rating. (d) Personal names are priced higher.
**Equivalence.** Two-word versus one-word dictionary names on price: 90% CI inside -10% to +10%.

**Sensitivity, reported whatever they show.** Each category alone; 10+ products; no product words; one brand per family; residual ease added; boosted-tree
controls with cross-fitting; first-word fixed effects among coined names; Cinelli-Hazlett robustness values.
These bound hidden confounding. They do not make the design causal.

---
## Deviations (added after the freeze; the frozen text above is unchanged)
1. The first run stopped with an indexing error in the boosted-tree sensitivity check, because a brand sold in two categories appears in two rows
   with the same index label. `load()` now resets the row index. The run had printed no estimates. No model, sample rule or hypothesis changed.
   The hashes in confirmatory-protocol.sha256 refer to the versions before this fix.
2. The second run gave point estimates but unusable pooled standard errors (missing or absurdly wide). The frozen formula contained category
   intercepts that the segment dummies already determine, so the design matrix was singular. The redundant intercepts were dropped. This is the
   same model: fitted values and the coefficients of interest do not change (compared in results/confirm_run1_singular.json and results/confirm.json).
   The point estimates and the single-category results, which were not affected, had been seen when this was changed.
