# Note on the fashion sample (2026-12-25)

The fashion sample was designed as 300 strata with one 8 MB block each. `01_fetch_amazon.py` keeps finished files, and the file for stratum 5
(`clothing_005`) was left over from an earlier download attempt. It holds a contiguous 256 MB stretch (101,395 products, 9% of the sample)
instead of the intended block. This was found after all analyses were complete, during a check of the sampling design. No other category is affected.

- The paper keeps the original sample, because both validation hypotheses and the lists of excluded name families were based on it.
- `01c_fetch_designed_block.py` fetches the intended block; `14_sampling.py` repeats the main analyses with it (`results/sampling.json`).
- Price results, original and intended sample: two words before name type +0.155 and +0.153; full model +0.068 and +0.064;
  two words x dictionary -0.167 and -0.154; no attested word -0.282 and -0.301.
- A fresh run of `01_fetch_amazon.py` downloads the intended block, so it reproduces the "intended sample" figures, not the main ones.
