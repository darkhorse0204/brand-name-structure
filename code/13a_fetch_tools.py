"""Fetch Tools and Home Improvement for the second validation: 300 strata x one 8 MB slice each (seeded). Run only after docs/attestation-protocol.md is frozen."""
import importlib, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
m = importlib.import_module("01_fetch_amazon"); NAME = "meta_Tools_and_Home_Improvement.jsonl"; STRATA = 300
if __name__ == "__main__":
    m.OUT.mkdir(parents=True, exist_ok=True); size = int(urllib.request.urlopen(urllib.request.Request(m.BASE + NAME, method="HEAD"), timeout=60).headers["Content-Length"])
    w = size // STRATA; rng = random.Random(f"{m.SEED}-tools"); jobs = []
    for i in range(STRATA): lo = i*w + rng.randrange(w - m.SLICE); jobs.append(("tools", NAME, size, i, lo, lo + m.SLICE))
    bad = 0; t0 = time.time()
    with ThreadPoolExecutor(12) as ex:
        for f in [ex.submit(m.fetch, *j) for j in jobs]:
            try: f.result()
            except Exception as e: bad += 1; print("FAILED", e, flush=True)
    print(len(jobs), "slices", bad, "failed", f"{time.time()-t0:.0f}s"); sys.exit(bool(bad))
