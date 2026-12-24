"""Fetch Amazon Reviews 2023 product metadata, keeping only the fields needed.

Clothing, Shoes & Jewelry is one ~18 GB JSON-lines file, so a systematic sample
is taken: the file is cut into 300 equal strata and one 8 MB slice is read at a
seeded random offset in each. A line belongs to the slice in which it starts.
All Beauty (the replication category) is small and is read in full.
Finished slices are kept, so a rerun resumes.
"""
import csv, gzip, json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "amazon_parts"
BASE = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
        "resolve/main/raw/meta_categories/")
CLOTHING, SIZE = "meta_Clothing_Shoes_and_Jewelry.jsonl", 17960532903
STRATA, SLICE, SEED, WORKERS = 300, 8 * 1024 * 1024, 20261224, 8


def row(d):
    det = d.get("details") or {}
    if isinstance(det, str):
        try:
            det = json.loads(det)
        except ValueError:
            det = {}
    cats = d.get("categories") or []
    return [d.get("parent_asin"), d.get("store"), det.get("Brand") or det.get("Brand Name"),
            det.get("Manufacturer"), d.get("price"), d.get("average_rating"),
            d.get("rating_number"), " > ".join(cats), det.get("Date First Available"),
            (d.get("title") or "")[:120]]


def fetch(tag, name, size, i, lo, hi):
    dest = OUT / f"{tag}_{i:03d}.tsv.gz"
    if dest.exists():
        return tag, i, None
    for attempt in range(5):
        try:
            n = bad = 0
            # start one byte early: tells us whether a line begins exactly at lo
            start = max(lo - 1, 0)
            req = urllib.request.Request(BASE + name, headers={"Range": f"bytes={start}-{min(hi + 4_000_000, size) - 1}"})
            tmp = dest.with_suffix(".tmp")
            with urllib.request.urlopen(req, timeout=60) as r, \
                    gzip.open(tmp, "wt", encoding="utf8", newline="", compresslevel=3) as g:
                w = csv.writer(g, delimiter="\t")
                pos = start
                if lo:
                    pos += len(r.readline())
                while pos < hi:
                    line = r.readline()
                    if not line:
                        if pos < size:
                            raise IOError("connection ended early")
                        break
                    pos += len(line)
                    try:
                        w.writerow(row(json.loads(line)))
                        n += 1
                    except ValueError:
                        bad += 1
            tmp.replace(dest)
            return tag, i, (n, bad)
        except Exception as e:
            err = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{tag} {i}: {err}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rng, width = random.Random(SEED), SIZE // STRATA
    jobs = []
    for i in range(STRATA):
        lo = i * width + rng.randrange(width - SLICE)
        jobs.append(("clothing", CLOTHING, SIZE, i, lo, lo + SLICE))
    beauty = "meta_All_Beauty.jsonl"
    head = urllib.request.urlopen(urllib.request.Request(BASE + beauty, method="HEAD"), timeout=60)
    n = int(head.headers["Content-Length"])
    step = 32 * 1024 * 1024
    jobs += [("beauty", beauty, n, k, a, min(a + step, n)) for k, a in enumerate(range(0, n, step))]
    t0 = time.time()
    failed = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for k, f in enumerate(as_completed([ex.submit(fetch, *j) for j in jobs]), 1):
            try:
                print(k, len(jobs), *f.result(), f"{time.time()-t0:.0f}s", flush=True)
            except Exception as e:
                failed += 1
                print("FAILED", e, flush=True)
    sys.exit(1 if failed else 0)
