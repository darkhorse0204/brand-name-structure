"""All figures, drawn from results files. Widths match IEEE Access columns (3.4 in / 6.9 in)."""
import importlib, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch
R = Path(__file__).resolve().parents[1]; F = R/"figures"; J = lambda n: json.load(open(R/f"results/{n}.json"))
BL, OR, AQ, INK, MUT, GR = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.edgecolor":"#bdbdbd","axes.linewidth":.6,"axes.labelcolor":INK,"text.color":INK,"xtick.color":MUT,"ytick.color":INK,
    "xtick.major.size":0,"ytick.major.size":0,"axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":8.5,"axes.titleweight":"bold","axes.titlelocation":"left","legend.frameon":False,"savefig.dpi":400})
def save(f, n): f.savefig(F/f"{n}.png", bbox_inches="tight", pad_inches=.03); f.savefig(F/f"{n}.pdf", bbox_inches="tight", pad_inches=.03); plt.close(f)
OUTN = {"price":"Relative price (log points)","rating":"Relative rating (stars)","reviews":"Relative rating volume (log points)"}

def fig1():
    f, a = plt.subplots(figsize=(6.9, 2.5)); a.set_xlim(0, 100); a.set_ylim(0, 36); a.axis("off")
    def box(x, y, w, h, t, s, c):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc="white", ec=c, lw=1.2))
        a.text(x+w/2, y+h-2.6, t, ha="center", va="center", weight="bold", fontsize=7.8); a.text(x+w/2, (y+h-5)/2+y/2+.3, s, ha="center", va="center", fontsize=6.1, color=MUT, linespacing=1.3)
    b = J("brands_clothing"); be = J("brands_beauty")
    a.text(0, 34.6, "Stage 1: learn processing ease from human responses", weight="bold", color=BL); a.text(0, 14.6, "Stage 2: apply to brands and relate to the market", weight="bold", color="#b34a12")
    box(0, 19, 21, 13, "Human trials", "English Lexicon Project\nnaming, lexical decision\n39 k words, 39 k nonwords", BL)
    box(26, 19, 21, 13, "Form features", "23 spelling, sound and\nneighborhood features,\nno frequency or meaning", BL)
    box(52, 19, 21, 13, "Models", "ridge, splines, boosting,\nsequence models; grouped\ncross-validation", BL); box(79, 19, 21, 13, "Predicted ease", "higher = read aloud\nfaster than average", BL)
    box(0, 0, 21, 12.5, "Product listings", f"{b['unique_products']/1e6:.2f} M clothing, sampled\n{be['unique_products']/1e3:.0f} k beauty, replication", OR)
    box(26, 0, 21, 12.5, "Clean brands", f"{b['final_brands']:,} clothing\n{be['final_brands']:,} beauty", OR); box(52, 0, 21, 12.5, "Outcomes", "price, rating, volume\nnet of category and year", OR)
    box(79, 0, 21, 12.5, "Tests", "association, shape,\nword type; validated in\n4 unseen categories", OR)
    ar = dict(arrowstyle="-|>", color=MUT, lw=.9, shrinkA=0, shrinkB=0)
    for y in (25.5, 6.2):
        for x in (21, 47, 73): a.annotate("", (x+(5 if x < 73 else 6), y), (x, y), arrowprops=ar)
    a.annotate("", (89.5, 12.5), (89.5, 19), arrowprops=ar); save(f, "fig1_pipeline")

def fig2():
    T = [("naming_z","Naming latency, words"),("ldt_word_z","Lexical decision latency, words"),("nonword_z","Rejection latency, nonwords"),("nonword_err","False-alarm rate, nonwords")]
    M = [("letters only (linear)","Letters only",MUT,"s"),("form (spline ridge)","Form, spline ridge",AQ,"D"),("form (LightGBM)","Form, LightGBM",BL,"o"),("form + word frequency (LightGBM)","Form + word frequency",OR,"^")]
    f, a = plt.subplots(figsize=(3.4, 2.75)); rel = J("reliability")
    for i, (t, l) in enumerate(T):
        d = J(f"fluency_{t}")["models"]
        for j, (m, n, c, k) in enumerate(M):
            y = i + (j-1.5)*.17; v = d[m]; a.plot(v["ci"], [y, y], color=c, lw=1.2); a.plot(v["r2"], y, k, color=c, ms=4.5, mec="white", mew=.4, label=n if i == 0 else None)
        a.plot([rel[t]]*2, [i-.36, i+.36], color=INK, lw=1.2, ls=(0,(2,1.5)), label="Reliability of target" if i == 0 else None)
    a.set_yticks(range(4), [l.replace(", ", ",\n") for _, l in T]); a.invert_yaxis(); a.set_xlim(-.02, 1); a.set_xlabel("Cross-validated $R^2$ (95% CI)"); a.grid(axis="x", color=GR, lw=.6); a.set_axisbelow(True)
    a.legend(loc="upper center", bbox_to_anchor=(.38, -.2), ncol=2, fontsize=7, handletextpad=.4, columnspacing=1); save(f, "fig2_fluency")

def fig3():
    c = J("assoc_clothing")["outcomes"]; f, A = plt.subplots(1, 3, figsize=(6.9, 2.1), sharey=True); S = list(c["price"]["models"]); L = ["Words only","+ phoneme count","+ predicted ease","+ name type"]
    for a, y in zip(A, OUTN):
        for j, (k, n, col, mk) in enumerate((("w2","Two words",BL,"o"),("w3","Three words",OR,"D"))):
            for i, s in enumerate(S):
                v = c[y]["models"][s]["coef"][k]; yy = i+(j-.5)*.26; a.plot([v["lo"], v["hi"]], [yy, yy], color=col, lw=1.3); a.plot(v["b"], yy, mk, color=col, ms=5, mec="white", mew=.5, label=n if i == 0 else None)
        a.axvline(0, color=MUT, lw=.8); a.set_title(f"{'abc'['price rating reviews'.split().index(y)]}) {y.capitalize() if y != 'reviews' else 'Rating volume'}"); a.set_xlabel(OUTN[y].replace("Relative ","Difference in ").replace("Difference in rating volume","Difference")); a.grid(axis="x", color=GR, lw=.6); a.set_axisbelow(True)
    A[0].set_yticks(range(4), L); A[0].invert_yaxis(); h, l = A[0].get_legend_handles_labels(); f.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(.55, 1.08)); f.tight_layout(w_pad=1.2); save(f, "fig3_attenuation")

def fig4():
    f, A = plt.subplots(1, 3, figsize=(6.9, 2.35), sharey=True); R_ = ["coined1","coined2","coined3","lexical1","lexical2","lexical3","person"]
    N = ["Coined, 1 word (reference)","Coined, 2 words","Coined, 3 words","Dictionary, 1 word","Dictionary, 2 words","Dictionary, 3 words","Personal name"]
    for i, (a, y) in enumerate(zip(A, OUTN)):
        for j, (dom, n, col, mk) in enumerate((("clothing","Clothing",BL,"o"),("beauty","Beauty (replication)",OR,"D"))):
            c = J(f"lexicality_{dom}")[y]["cells"]
            for k, r in enumerate(R_):
                v = c[r]; yy = k+(j-.5)*.28
                if r != "coined1": a.plot([v["lo"], v["hi"]], [yy, yy], color=col, lw=1.3)
                a.plot(v["b"], yy, mk, color=col, ms=4.8, mec="white", mew=.5, label=n if k == 0 else None)
        a.axvline(0, color=MUT, lw=.8); a.set_title(f"{'abc'[i]}) {['Price','Rating','Rating volume'][i]}"); a.set_xlabel(["Difference in log price","Difference in stars","Difference in log ratings"][i]); a.grid(axis="x", color=GR, lw=.6); a.set_axisbelow(True)
        for q in (2.5, 5.5): a.axhline(q, color=GR, lw=.8)
    A[0].set_yticks(range(7), N); A[0].invert_yaxis(); h, l = A[0].get_legend_handles_labels(); f.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(.6, 1.07)); f.tight_layout(w_pad=1.2); save(f, "fig5_lexicality")

def fig5():
    m5 = importlib.import_module("05_market"); import statsmodels.formula.api as smf
    b = m5.table("clothing"); f, A = plt.subplots(1, 3, figsize=(6.9, 2.1))
    for i, (a, y) in enumerate(zip(A, OUTN)):
        d = m5.sample(b, y)
        for w, n, col, mk in ((1,"One word",BL,"o"),(2,"Two words",OR,"D")):
            g = d[d.words == w]; g = g.assign(r=smf.ols(f"{y} ~ dict_share + descriptor + person + ease_res + {m5.CTRL}", g).fit().resid + g[y].mean())
            s = g.groupby("n_phon").r.agg(["mean","sem","size"]); s = s[s["size"] >= 50]
            a.fill_between(s.index, s["mean"]-1.96*s["sem"], s["mean"]+1.96*s["sem"], color=col, alpha=.15, lw=0); a.plot(s.index, s["mean"], "-"+mk, color=col, lw=1.6, ms=4, mec="white", mew=.5, label=n)
        a.axvspan(2.5, 4.5, color="#f1f1f1", zorder=0, lw=0); a.set_title(f"{'abc'[i]}) {['Price','Rating','Rating volume'][i]}"); a.set_xlabel("Phonemes in name"); a.set_ylabel(["Adjusted log price","Adjusted stars","Adjusted log ratings"][i]); a.grid(axis="y", color=GR, lw=.6); a.set_axisbelow(True); a.tick_params(axis="y", colors=MUT)
    h, l = A[0].get_legend_handles_labels(); f.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(.52, 1.08)); f.tight_layout(w_pad=1); save(f, "fig4_shape")

def fig6():
    P = {y: J(f"predict_{y}") for y in OUTN}; f, a = plt.subplots(figsize=(3.4, 2.1))
    for i, y in enumerate(OUTN):
        for j, (m, col, mk) in enumerate((("ridge",MUT,"s"),("spline ridge",AQ,"D"),("LightGBM",BL,"o"))):
            v = P[y]["gain"][f"{m}|+ name type"]; yy = i+(j-1)*.22; a.plot(np.array(v[1:])*100, [yy, yy], color=col, lw=1.3); a.plot(v[0]*100, yy, mk, color=col, ms=5, mec="white", mew=.5, label={"ridge":"Ridge","spline ridge":"Spline ridge","LightGBM":"LightGBM"}[m] if i == 0 else None)
    a.axvline(0, color=MUT, lw=.8); a.set_yticks(range(3), ["Price","Rating","Rating volume"]); a.invert_yaxis(); a.set_xlim(-.2, 5); a.set_xlabel("Added held-out $R^2$ from name features\n(percentage points, 95% CI)"); a.grid(axis="x", color=GR, lw=.6); a.set_axisbelow(True)
    a.legend(loc="lower right", fontsize=7); save(f, "fig6_prediction")
def fig7():
    c = J("confirm")["outcomes"]["price"]; b = c["by_category"]; L = lambda d: J(f"lexicality_{d}")["price"]["interaction"]["w2:lex"]; AT = J("attestation_new")["price"]["2.0"]; U = lambda d: J(f"attestcheck_{d}")["outcomes"]["price"]["main"]["all_u"]
    rows = [("Fashion",L("clothing"),U("clothing"),MUT,"s"),("Beauty",L("beauty"),U("beauty"),MUT,"s")] + [(n,b[k]["inter"],AT[f"all_u|{k}"],BL,"o") for n, k in (("Home","home"),("Sports","sports"),("Toys","toys"),("Pet Supplies","pet"))] + [("New categories,\npooled",c["inter"],U("new"),OR,"D")]
    f, A = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=True)
    for a, k, t in zip(A, (1, 2), ("a) Two words \u00d7\ndictionary","b) No attested\nword")):
        for i, r in enumerate(rows): v, col, mk = r[k], r[3], r[4]; a.plot([v["lo"], v["hi"]], [i, i], color=col, lw=1.8 if mk == "D" else 1.3); a.plot(v["b"], i, mk, color=col, ms=6 if mk == "D" else 5, mec="white", mew=.5)
        a.axvline(0, color=MUT, lw=.8); [a.axhline(q, color=GR, lw=.8) for q in (1.5, 5.5)]; a.set_title(t, fontsize=8); a.set_xlabel("Log price (95% CI)"); a.grid(axis="x", color=GR, lw=.6); a.set_axisbelow(True); a.set_xlim(-.47, .17); a.set_xticks([-.4, -.2, 0])
    A[0].set_yticks(range(7), [r[0] for r in rows]); A[0].invert_yaxis(); f.tight_layout(w_pad=.8); save(f, "fig7_confirm")
if __name__ == "__main__":
    F.mkdir(exist_ok=True); [g() for g in (fig1, fig2, fig3, fig4, fig5, fig6, fig7)]
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in sorted(F.glob("fig*.png"))]; ims = [i.resize((1400, int(i.height*1400/i.width))) if i.width > 1800 else i.resize((760, int(i.height*760/i.width))) for i in ims]
    H = sum(i.height+15 for i in ims); s = Image.new("RGB", (1400, H), "white"); y = 0
    for i in ims: s.paste(i, (0, y)); y += i.height+15
    s.save(R/"data/derived/contact_sheet.png")
