"""Fetch the confirmatory categories: 120 strata x one 8 MB slice each (seeded). Run only after docs/confirmatory-protocol.md is frozen."""
import importlib, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
m = importlib.import_module("01_fetch_amazon")
CATS = {"home":"Home_and_Kitchen", "sports":"Sports_and_Outdoors", "toys":"Toys_and_Games", "pet":"Pet_Supplies"}
STRATA = 120
if __name__ == "__main__":
    m.OUT.mkdir(parents=True, exist_ok=True); jobs = []
    for tag, c in CATS.items():
        name = f"meta_{c}.jsonl"; h = urllib.request.urlopen(urllib.request.Request(m.BASE + name, method="HEAD"), timeout=60)
        size = int(h.headers["Content-Length"]); w = size // STRATA; rng = random.Random(f"{m.SEED}-{tag}")
        for i in range(STRATA):
            lo = i*w + rng.randrange(w - m.SLICE); jobs.append((tag, name, size, i, lo, lo + m.SLICE))
    bad = 0; t0 = time.time()
    with ThreadPoolExecutor(12) as ex:
        for f in [ex.submit(m.fetch, *j) for j in jobs]:
            try: f.result()
            except Exception as e: bad += 1; print("FAILED", e, flush=True)
    print(len(jobs), "slices", bad, "failed", f"{time.time()-t0:.0f}s"); sys.exit(bool(bad))
