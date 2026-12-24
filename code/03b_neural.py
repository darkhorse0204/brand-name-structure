"""Deep baseline: bidirectional GRUs over letters and phonemes, same stem-grouped folds as 03."""
import importlib, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import features as F
m3 = importlib.import_module("03_fluency_model")
R = Path(__file__).resolve().parents[1]; dev = "cuda" if torch.cuda.is_available() else "cpu"
class Net(nn.Module):
    def __init__(s, nc, np_, h=128):
        super().__init__(); s.e = nn.ModuleList([nn.Embedding(nc, 48, padding_idx=0), nn.Embedding(np_, 48, padding_idx=0)])
        s.g = nn.ModuleList([nn.GRU(48, h, batch_first=True, bidirectional=True) for _ in range(2)])
        s.o = nn.Sequential(nn.Dropout(.3), nn.Linear(8*h, 128), nn.GELU(), nn.Dropout(.3), nn.Linear(128, 1))
    def forward(s, xs):
        z = []
        for e, g, x in zip(s.e, s.g, xs):
            k = (x > 0).unsqueeze(-1); h = g(e(x))[0]*k; z += [h.sum(1)/k.sum(1).clamp(min=1), h.masked_fill(~k, -1e4).max(1).values]
        return s.o(torch.cat(z, 1)).squeeze(1)
def pad(seqs, v):
    a = np.zeros((len(seqs), max(map(len, seqs))), "i8")
    for i, q in enumerate(seqs): a[i, :len(q)] = [v[c] for c in q]
    return torch.tensor(a, device=dev)
if __name__ == "__main__":
    tg = sys.argv[1]; t0 = time.time(); torch.manual_seed(0); d = m3.data(tg); y = d.y.to_numpy("f4"); g = d.group.to_numpy()
    F.prefill(d.w, procs=4); ph = [F.phones(w)[0] or ("AH",) for w in d.w]
    cv = {c: i+1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}; pv = {p: i+1 for i, p in enumerate(sorted({p for s in ph for p in s}))}
    X = [pad(list(d.w), cv), pad(ph, pv)]; Y = torch.tensor(y, device=dev); oof = np.empty(len(y), "f4")
    def pred(n, idx):
        n.eval()
        with torch.no_grad(): return torch.cat([n([x[i] for x in X]) for i in torch.tensor(idx, device=dev).split(4096)])
    for tr, te in GroupKFold(5).split(d, y, g):
        a, b = next(GroupShuffleSplit(1, test_size=.12, random_state=1).split(tr, y[tr], g[tr])); a, b = tr[a], tr[b]
        n = Net(len(cv)+1, len(pv)+1).to(dev); o = torch.optim.AdamW(n.parameters(), 2e-3, weight_decay=.01); mu, sd = Y[a].mean(), Y[a].std()
        E = 14; sch = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=E*(len(a)//256+1)); best = (9e9, None)
        for ep in range(E):
            n.train()
            for i in torch.tensor(np.random.default_rng(ep).permutation(a), device=dev).split(256):
                l = ((n([x[i] for x in X]) - (Y[i]-mu)/sd)**2).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(n.parameters(), 1); o.step(); sch.step()
            v = ((pred(n, b)*sd+mu - Y[torch.tensor(b, device=dev)])**2).mean().item()
            if v < best[0]: best = (v, {k: q.clone() for k, q in n.state_dict().items()})
        n.load_state_dict(best[1]); oof[te] = (pred(n, te)*sd+mu).cpu().numpy()
    r2 = float(1-((y-oof)**2).sum()/((y-y.mean())**2).sum())
    out = dict(target=tg, r2=r2, rho=float(spearmanr(y, oof)[0]), params=sum(p.numel() for p in n.parameters()))
    json.dump(out, open(R/f"results/neural_{tg}.json", "w")); print(out, dev, f"{time.time()-t0:.0f}s")
