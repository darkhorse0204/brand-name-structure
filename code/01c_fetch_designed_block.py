"""Fetch the intended 8 MB block of fashion stratum 5. The file in amazon_parts came from an earlier download attempt (docs/sampling-note.md)."""
import importlib, random
m = importlib.import_module("01_fetch_amazon"); m.OUT = m.ROOT/"data/raw/amazon_parts_designed"; m.OUT.mkdir(parents=True, exist_ok=True)
rng, width = random.Random(m.SEED), m.SIZE // m.STRATA
lo = [i*width + rng.randrange(width - m.SLICE) for i in range(m.STRATA)][5]
print(m.fetch("clothing", m.CLOTHING, m.SIZE, 5, lo, lo + m.SLICE))
