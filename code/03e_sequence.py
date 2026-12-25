"""Sequence baselines on the same folds as 03: GRU, a character+phoneme Transformer trained from scratch, a fine-tuned pretrained character model (CANINE),
and equal-weight ensembles. Pretrained weights have seen the words in text, so CANINE is a reference, not a form-only model. usage: 03e_sequence.py scratch|canine [target ...]"""
import gc, importlib, json, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import features as F
m3 = importlib.import_module("03_fluency_model"); nb = importlib.import_module("03b_neural"); n3 = importlib.import_module("03d_nonword_naming")
R = Path(__file__).resolve().parents[1]; D = R/"data/derived"; dev = "cuda" if torch.cuda.is_available() else "cpu"; TG = tuple(sys.argv[2:]) or ("naming_z","ldt_word_z","nonword_z","nonword_err")
class Tr(nn.Module):
    """letters and phonemes in one sequence, with position and type embeddings"""
    def __init__(s, nc, np_, h=128):
        super().__init__(); s.nc = nc; s.e = nn.Embedding(nc+np_+1, h, padding_idx=0); s.p = nn.Embedding(64, h); s.t = nn.Embedding(2, h); s.cls = nn.Parameter(torch.zeros(1,1,h))
        s.b = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 4*h, .1, "gelu", batch_first=True, norm_first=True), 4, enable_nested_tensor=False); s.o = nn.Sequential(nn.LayerNorm(h), nn.Dropout(.1), nn.Linear(h, 1))
    def forward(s, xs):
        z, m = [s.cls.expand(len(xs[0]), -1, -1)], [torch.zeros(len(xs[0]), 1, dtype=torch.bool, device=xs[0].device)]
        for k, x in enumerate(xs):
            i = torch.where(x > 0, x + k*s.nc, x); z.append(s.e(i) + s.p(torch.arange(x.shape[1], device=x.device)) + s.t.weight[k]); m.append(x == 0)
        return s.o(s.b(torch.cat(z, 1), src_key_padding_mask=torch.cat(m, 1))[:, 0]).squeeze(1)
def fit(mk, X, Y, a, b, seed=0, E=14, lr=3e-3, bs=256):
    torch.manual_seed(seed); n = mk().to(dev); o = torch.optim.AdamW(n.parameters(), lr, weight_decay=.01); mu, sd = Y[a].mean(), Y[a].std(); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=E*(len(a)//bs+1)); best = (9e9, None)
    for ep in range(E):
        n.train()
        for i in torch.tensor(np.random.default_rng(ep).permutation(a), device=dev).split(bs):
            with torch.autocast(dev, torch.float16, enabled=False): l = ((n([x[i] for x in X]) - (Y[i]-mu)/sd)**2).mean()
            o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(n.parameters(), 1); o.step(); sch.step()
        v = ((pred(n, X, b)*sd+mu - Y[torch.tensor(b, device=dev)])**2).mean().item()
        if v < best[0]: best = (v, {k: q.clone() for k, q in n.state_dict().items()})
    n.load_state_dict(best[1]); return n, mu, sd
def pred(n, X, idx):
    n.eval()
    with torch.no_grad(): return torch.cat([n([x[i] for x in X]) for i in torch.tensor(np.asarray(idx), device=dev).split(4096)])
PH = sorted({p for v in F.CMU.values() for q in v for p in ("".join(c for c in x if c.isalpha()) for x in q)}); PV = {p: i+1 for i, p in enumerate(PH)}; CV = {c: i+1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
def enc(ws): return [nb.pad(list(ws), CV), nb.pad([F.phones(w)[0] or ("AH",) for w in ws], PV)]
def nonwords():
    """item means of the two sets of nonwords read aloud (same filters as 03d)"""
    d = pd.read_excel(n3.RAW/"mousikou2017_mmc1.xlsx", keep_default_na=False); A = (d.Item.astype(str).str.lower().str.strip().tolist(), d.Human_RTs.astype(float).to_numpy())
    e = pd.read_csv(n3.RAW/"complex_nonwords_controls.csv", encoding="utf-8-sig", low_memory=False); e["rt"] = pd.to_numeric(e["real.RT"], errors="coerce")
    e = e[(e["item.type"] != "real word") & (pd.to_numeric(e["overall.error"], errors="coerce") == 0) & e.rt.between(200, 3000)]
    z = e.groupby("participant").rt; e = e[((e.rt - z.transform("mean"))/z.transform("std")).abs() < 3]; z = e.groupby("participant").rt; e["z"] = (e.rt - z.transform("mean"))/z.transform("std")
    i = e.groupby("item").agg(z=("z","mean"), n=("z","size")); i = i[(i.n >= 5) & i.index.str.fullmatch("[a-z]+")]; return {"mousikou": A, "external": (i.index.tolist(), i.z.to_numpy())}
def summary(t, d, y, P):
    """R2 of each model and paired cluster-bootstrap gain over LightGBM"""
    codes, U = pd.factorize(d.group); nG = len(U); rng = np.random.default_rng(0); W = np.stack([np.bincount(rng.integers(nG, size=nG), minlength=nG) for _ in range(1000)]); s1 = lambda v: W @ np.bincount(codes, v, nG)
    tss = s1(y*y) - s1(y)**2/s1(np.ones(len(y))); r = {}; L = P["LightGBM"]
    for k, q in P.items(): g = (s1((y-L)**2) - s1((y-q)**2))/tss; r[k] = dict(r2=1-((y-q)**2).sum()/((y-y.mean())**2).sum(), gain=[float(v) for v in np.percentile(g, [2.5, 97.5])])
    return r
if __name__ == "__main__":
    mode = sys.argv[1]; res = {}; NW = nonwords(); ext = {}
    for t in TG:
        t0 = time.time(); d = m3.data(t); y = d.y.to_numpy(float); g = d.group.to_numpy(); O = pd.read_csv(D/f"oof_{t}.csv", keep_default_na=False); assert (O.w.values == d.w.values).all()
        P = {"LightGBM": O["form (LightGBM)"].to_numpy(float)}; Y = torch.tensor(y.astype("f4"), device=dev); folds = list(GroupKFold(5).split(d, y, g)); sp = lambda tr: next(GroupShuffleSplit(1, test_size=.12, random_state=1).split(tr, y[tr], g[tr]))
        if mode == "scratch":
            F.prefill(list(d.w), procs=4); X = enc(d.w); MK = {"GRU": (lambda: nb.Net(len(CV)+1, len(PV)+1), 3e-3), "Transformer": (lambda: Tr(len(CV)+1, len(PV)+1), 1e-3)}
            for k, (mk, lr) in MK.items():
                p = np.empty(len(y))
                for tr, te in folds: a, b = sp(tr); n, mu, sd = fit(mk, X, Y, tr[a], tr[b], lr=lr); p[te] = (pred(n, X, te)*sd+mu).cpu().numpy()
                P[k] = p; print(t, k, f"{time.time()-t0:.0f}s", flush=True)
                if t == "naming_z":                    # refit on all words, then score nonwords the model has never seen
                    al = np.arange(len(y)); a, b = sp(al); n, mu, sd = fit(mk, X, Y, a, b, lr=lr)
                    for s, (ws, yy) in NW.items(): ext[f"{s}|{k}"] = (pred(n, enc(ws), np.arange(len(ws)))*sd+mu).cpu().numpy()
            P["LightGBM + GRU"] = (P["LightGBM"]+P["GRU"])/2; P["LightGBM + GRU + Transformer"] = (P["LightGBM"]+P["GRU"]+P["Transformer"])/3
            np.savez_compressed(D/f"oof_seq_{t}.npz", **{k: v for k, v in P.items()})
        else:
            from transformers import CanineModel
            class Ca(nn.Module):
                def __init__(s): super().__init__(); s.m = CanineModel.from_pretrained("google/canine-s", use_safetensors=False) if False else CanineModel.from_pretrained("google/canine-s"); s.o = nn.Linear(768, 1)
                def forward(s, x): h = s.m(x, attention_mask=(x > 0).long()).last_hidden_state; k = (x > 0).unsqueeze(-1); return s.o((h*k).sum(1)/k.sum(1)).squeeze(1)
            def ids(ws):
                m = max(8, 4*((max(map(len, ws))+2+3)//4)); a = np.zeros((len(ws), m), "i8")
                for i, w in enumerate(ws): c = [0xE000]+[ord(q) for q in w]+[0xE001]; a[i, :len(c)] = c
                return torch.tensor(a, device=dev)
            X = ids(d.w); p = np.empty(len(y)); E, bs = 3, 64
            def tune(tr):
                torch.manual_seed(0); n = Ca().to(dev); o = torch.optim.AdamW(n.parameters(), 5e-5, weight_decay=.01); mu, sd = Y[tr].mean(), Y[tr].std(); sch = torch.optim.lr_scheduler.OneCycleLR(o, 5e-5, total_steps=E*(len(tr)//bs+1), pct_start=.1); sc = torch.amp.GradScaler("cuda"); n.train()
                for ep in range(E):
                    for i in torch.tensor(np.random.default_rng(ep).permutation(tr), device=dev).split(bs):
                        with torch.autocast("cuda", torch.float16): l = ((n(X[i]) - (Y[i]-mu)/sd)**2).mean()
                        o.zero_grad(); sc.scale(l).backward(); sc.unscale_(o); nn.utils.clip_grad_norm_(n.parameters(), 1); sc.step(o); sc.update(); sch.step()
                n.eval(); return lambda Q: torch.cat([(n(q)*sd+mu).float() for q in Q.split(256)]).detach().cpu().numpy()
            with torch.no_grad(): pass
            for k, (tr, te) in enumerate(folds):       # each finished fold is saved, so a stopped run can continue; the old model is freed first
                ck = D/f"canine_{t}_fold{k}.npy"
                if ck.exists(): p[te] = np.load(ck); continue
                f = None; gc.collect(); torch.cuda.empty_cache(); f = tune(tr)
                with torch.no_grad(): p[te] = f(X[torch.tensor(te, device=dev)])
                np.save(ck, p[te])
                print(t, "fold", k, f"{time.time()-t0:.0f}s", flush=True)
            if t == "naming_z":
                f = None; gc.collect(); torch.cuda.empty_cache(); f = tune(np.arange(len(y)))
                with torch.no_grad():
                    for s, (ws, yy) in NW.items(): ext[f"{s}|CANINE"] = f(ids(ws))
            P["CANINE (pretrained)"] = p; np.savez_compressed(D/f"oof_canine_{t}.npz", p=p)
        res[t] = summary(t, d, y, P); print(t, {k: (round(v["r2"],4), [round(q,4) for q in v["gain"]]) for k, v in res[t].items()}, f"{time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(R/f"results/sequence_{mode}.json","w"), indent=1)
    # transfer: models trained only on words, scored on nonwords read aloud
    tr = {}
    for s, (ws, yy) in NW.items():
        S = {"LightGBM": n3.feats(ws).s_naming_z.to_numpy()}; S.update({k.split("|")[1]: v for k, v in ext.items() if k.startswith(s)})
        if mode == "scratch": S["LightGBM + GRU"] = (S["LightGBM"]+S["GRU"])/2; S["LightGBM + GRU + Transformer"] = (S["LightGBM"]+S["GRU"]+S["Transformer"])/3
        cl = pd.Series(ws).str[:4] if s == "external" else None; tr[s] = {k: dict(r=float(np.corrcoef(v, yy)[0,1]), ci=n3.boot(np.asarray(v, float), yy, cl)) for k, v in S.items()}
    np.savez_compressed(D/f"transfer_{mode}.npz", **ext)
    res["transfer"] = tr; json.dump(res, open(R/f"results/sequence_{mode}.json","w"), indent=1); print(json.dumps(tr, indent=0))
