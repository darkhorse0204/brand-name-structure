"""Download English Lexicon Project trial data from OSF and verify SHA-256."""
import hashlib, json, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "elp"
OUT.mkdir(parents=True, exist_ok=True)
def get(u):
    return urllib.request.urlopen(u, timeout=60).read()
def one(d):
    a = d["attributes"]; p = OUT / a["name"]
    if not p.exists() or p.stat().st_size != a["size"]:
        p.write_bytes(get(d["links"]["download"]))
    ok = hashlib.sha256(p.read_bytes()).hexdigest() == a["extra"]["hashes"]["sha256"]
    return a["name"], a["size"], "sha256 ok" if ok else "HASH MISMATCH"
files = json.loads(get("https://api.osf.io/v2/nodes/n63s2/files/osfstorage/"))["data"]
with ThreadPoolExecutor(5) as ex:
    for r in ex.map(one, files): print(*r)
