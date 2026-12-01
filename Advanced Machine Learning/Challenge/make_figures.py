#!/usr/bin/env python3
"""Genera tutte le figure SVG del report (cartella ./figures).
Uso:  python make_figures.py [cartella_output]
I numeri sperimentali (curve dei fold, tempi, dimensioni) sono copiati dai log del notebook.
Le figure concettuali (label, softmax, decode, zoom) usano dati sintetici ma applicano
ESATTAMENTE le formule del notebook (gauss_labels, softmax con tau, decode_soft).
"""
import os, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"svg.fonttype": "path", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "figure.dpi": 100, "axes.titlesize": 11, "axes.titleweight": "bold"})
C = dict(blue="#2b6cb0", orange="#dd6b20", green="#2f855a", red="#c53030", purple="#6b46c1",
         grey="#718096", light="#edf2f7", yellow="#d69e2e", teal="#2c7a7b")

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.svg", bbox_inches="tight"); plt.close(fig); print("ok", name)

def box(ax, x, y, w, h, text, fc="#ebf8ff", ec=C["blue"], fs=9, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.4, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

def arrow(ax, x0, y0, x1, y1, color="#4a5568", style="-|>", lw=1.5, rad=0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))

def blank(ax, w=100, h=100):
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); ax.set_aspect("equal")

# ------------------------------------------------------------------ dati dai log
FOLD = {
 0: dict(n_val=625, val=[.261,.427,.496,.506,.502,.501,.502,.528,.522,.530,.531],
         f2={3:.717,4:.733,5:.736,6:.754,7:.754,8:.741,9:.750,10:.744}, best=6, f2best=.754,
         loss=[6.628,5.681,5.453,5.329,5.218,5.101,4.982,4.865,4.760,4.674]),
 1: dict(n_val=622, val=[.278,.453,.497,.495,.492,.500,.487,.502,.498,.505],
         f2={2:.638,3:.632,4:.641,5:.650,6:.641,7:.648,8:.650,9:.646}, best=5, f2best=.650,
         loss=[6.559,5.645,5.431,5.310,5.197,5.082,4.964,4.846,4.740]),
 2: dict(n_val=624, val=[.256,.393,.460,.479,.490,.500,.500,.495,.500,.495,.489,.486,.486],
         f2={5:.562,6:.543,7:.556,8:.564,9:.559,10:.562,11:.564,12:.564}, best=8, f2best=.564,
         loss=[6.542,5.652,5.452,5.334,5.224,5.111,4.992,4.876,4.770,4.685,4.628,4.609]),
 3: dict(n_val=624, val=[.239,.381,.446,.457,.466,.479,.489,.484,.487,.481,.489,.484],
         f2={6:.627,7:.623,8:.620,9:.623,10:.623,11:.615}, best=6, f2best=.627,
         loss=[6.595,5.651,5.437,5.315,5.203,5.089,4.971,4.857,4.751,4.666,4.611]),
}
FULL_LOSS = [6.526, 5.639, 5.439, 5.320, 5.207, 5.095]
E_STAR, EPOCHS = 6, 12
FCOL = [C["blue"], C["orange"], C["green"], C["purple"]]

# ------------------------------------------------------------------ fig01 pipeline
def fig01():
    fig, ax = plt.subplots(figsize=(11, 5.2)); blank(ax, 110, 52)
    row1 = [("1. Dati\ntrain 2495 query\ntest 577 query", "#ebf8ff", C["blue"]),
            ("2. Split senza leakage\ncomponenti connesse\n→ 4 fold", "#e6fffa", C["teal"]),
            ("3. K-fold (×4)\nF2 CV: argmax poi F2\n→ epoca migliore", "#fefcbf", C["yellow"]),
            ("4. E* = round(media)\n[6,5,8,6] → 6", "#fed7d7", C["red"])]
    row2 = [("5. Retrain su TUTTO\nstessa schedule (12 ep)\nstop a E* = 6", "#e9d8fd", C["purple"]),
            ("6. Inferenza F2\nsoft-argmax + multiscala\n+ zoom a 1 giro", "#c6f6d5", C["green"]),
            ("7. Clipping ai bordi\n+ submission.csv\n577 righe", "#bee3f8", C["blue"])]
    w, h = 22, 14
    for i, (t, fc, ec) in enumerate(row1):
        x = 3 + i * 26.5; box(ax, x, 33, w, h, t, fc, ec, 9)
        if i < 3: arrow(ax, x + w + .8, 40, x + 26.5 - .8, 40)
    for i, (t, fc, ec) in enumerate(row2):
        x = 17 + i * 29; box(ax, x, 8, w, h, t, fc, ec, 9)
        if i < 2: arrow(ax, x + w + .8, 15, x + 29 - .8, 15)
    arrow(ax, 3 + 3 * 26.5 + w / 2, 32, 17 + w / 2, 23.5, rad=0.0)
    ax.text(55, 50, "Pipeline complessiva del notebook (DINOv3-L, ricetta F2)", ha="center", fontsize=12, fontweight="bold")
    ax.text(55, 2, "Il fine-tuning tocca solo gli ultimi 4 blocchi del ViT-L + un piccolo modulo di raffinamento", ha="center", fontsize=9, color=C["grey"])
    save(fig, "fig01_pipeline")

# ------------------------------------------------------------------ fig02 split
def fig02():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    blank(a, 100, 60); a.set_title("Componenti connesse del grafo immagini", loc="left")
    comps = [([(10, 40), (25, 50), (25, 30), (40, 40)], [(0, 1), (0, 2), (1, 3), (2, 3)], C["blue"]),
             ([(60, 50), (75, 45)], [(0, 1)], C["orange"]),
             ([(55, 20), (70, 25), (85, 15), (75, 8)], [(0, 1), (1, 2), (1, 3)], C["green"])]
    for pts, ed, col in comps:
        for i, j in ed: a.plot(*zip(pts[i], pts[j]), color=col, lw=1.6)
        for p in pts: a.add_patch(Circle(p, 2.2, fc="white", ec=col, lw=2))
    a.text(25, 10, "componente A", color=C["blue"], ha="center"); a.text(68, 57, "componente B", color=C["orange"], ha="center")
    a.text(70, 1, "componente C", color=C["green"], ha="center")
    a.text(50, 55, "nodo = immagine, arco = coppia (source,target)", ha="center", fontsize=8, color=C["grey"])
    tr = [1870, 1873, 1871, 1871]; va = [625, 622, 624, 624]; x = np.arange(4); b.grid(axis="x", alpha=0)
    b.bar(x, tr, color=C["blue"], label="train fold"); b.bar(x, va, bottom=tr, color=C["orange"], label="validation fold")
    for i in range(4):
        b.text(i, tr[i] / 2, str(tr[i]), ha="center", color="white", fontweight="bold")
        b.text(i, tr[i] + va[i] / 2, str(va[i]), ha="center", color="white", fontweight="bold")
    b.set_xticks(x); b.set_xticklabels([f"fold {i}" for i in x]); b.set_ylabel("n. query"); b.set_ylim(0, 3000)
    b.set_title("Bilanciamento delle query (greedy LPT)", loc="left"); b.legend(loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout(); save(fig, "fig02_split_folds")

# ------------------------------------------------------------------ fig03 architettura
def fig03():
    fig, ax = plt.subplots(figsize=(12, 4.6)); blank(ax, 120, 46)
    box(ax, 1, 17, 11, 12, "Immagine\nresize →\n(gh·16)×(gw·16)", "#f7fafc", C["grey"], 8)
    box(ax, 16, 17, 14, 12, "Patch embed\n+ CLS + 4 reg\n+ RoPE", "#f7fafc", C["grey"], 8)
    box(ax, 35, 17, 24, 12, "Blocchi 1–20 (CONGELATI)\nfp16 autocast, no grad", "#e2e8f0", C["grey"], 9, True)
    box(ax, 64, 17, 22, 12, "Blocchi 21–24\nTRAINABILI (fp32)\nlr 4e-5, wd 0.1", "#fefcbf", C["yellow"], 9, True)
    box(ax, 90, 17, 12, 12, "LayerNorm\n− CLS − reg\n→ C×gh×gw", "#fefcbf", C["yellow"], 8)
    box(ax, 106, 17, 13, 12, "L2-norm\n↑×2 bilineare\n+ refine", "#c6f6d5", C["green"], 8, True)
    for x0, x1 in [(12.8, 15.2), (30.8, 34.2), (59.8, 63.2), (86.8, 89.2), (102.8, 105.2)]: arrow(ax, x0, 23, x1, 23)
    ax.add_patch(FancyBboxPatch((47, 5), 24, 7, boxstyle="round,pad=0.3", fc="#fed7d7", ec=C["red"], lw=1.4))
    ax.text(59, 8.5, "CACHE su disco: hidden_states[20] in bf16\n(orig + specchiata, per ogni scala)", ha="center", va="center", fontsize=8)
    arrow(ax, 59, 16.5, 59, 12.6, color=C["red"]); arrow(ax, 67, 12.6, 72, 16.4, color=C["red"], rad=.2)
    ax.add_patch(FancyBboxPatch((88, 32), 31, 10, boxstyle="round,pad=0.3", fc="white", ec=C["green"], lw=1.4, ls="--"))
    ax.text(103.5, 37, "refine (residuo, zero-init):\nConv1×1 1024→128 · GELU · DWConv3×3\n· GELU · Conv1×1 128→1024", ha="center", va="center", fontsize=7.5)
    arrow(ax, 112, 31.5, 112, 29.8, color=C["green"])
    ax.text(60, 44, "Architettura: tronco congelato + testa fine-tunable (≈ 50M parametri addestrati su 300M)", ha="center", fontweight="bold", fontsize=11)
    save(fig, "fig03_architettura")

# ------------------------------------------------------------------ fig04 costo/cache
def fig04():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    labels = ["Senza cache\n(24 blocchi fwd\nogni epoca)", "Con cache\n(20 blocchi 1 volta,\npoi 4 blocchi)"]
    a.bar([0], [24], color=C["grey"], label="blocchi congelati"); a.bar([1], [20 / EPOCHS], color=C["grey"])
    a.bar([1], [4], bottom=[20 / EPOCHS], color=C["yellow"], label="blocchi trainabili")
    a.bar([0], [0], color=C["yellow"]); a.set_xticks([0, 1]); a.set_xticklabels(labels, fontsize=8)
    a.set_ylabel("blocchi eseguiti per immagine per epoca (fwd, 12 ep)"); a.set_title("Perché la cache dei token conviene", loc="left")
    a.text(0, 24.5, "24", ha="center"); a.text(1, 20 / EPOCHS + 4.3, f"≈{4 + 20 / EPOCHS:.1f}", ha="center"); a.set_ylim(0, 28)
    a.legend(fontsize=8, loc="upper right"); a.grid(axis="x", alpha=0)
    blank(b, 100, 60); b.set_title("Cosa viene cache-ato", loc="left")
    box(b, 3, 38, 30, 14, "chiave:\n(spec, size, flip)\n+ K, 'bf16'", "#f7fafc", C["grey"], 8)
    box(b, 40, 38, 28, 14, "valore:\nbf16 → int16 .npz\n(gh·gw+5)×1024", "#fed7d7", C["red"], 8)
    box(b, 72, 38, 26, 14, "RAM: LRU 3000\nDisco: md5(chiave)", "#e6fffa", C["teal"], 8)
    arrow(b, 33.8, 45, 39.2, 45); arrow(b, 68.8, 45, 71.2, 45)
    b.text(50, 22, "Il flip è applicato ai PIXEL prima del tronco,\nquindi la versione specchiata ha una sua cache distinta.\n"
           "I ritagli (spec con '|box') sono cache-ati solo durante precache()\ne cancellati a fine fold (purge_crop_cache).", ha="center", fontsize=8.5)
    fig.tight_layout(); save(fig, "fig04_cache")

# ------------------------------------------------------------------ fig05 schedule
def fig05():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
    e = np.linspace(0, EPOCHS, 600); warm = np.minimum(1, e / 1.0); lr = warm * .5 * (1 + np.cos(np.pi * e / EPOCHS))
    a.plot(e, lr * 4e-5, color=C["blue"], lw=2, label="blocchi: 4e-5"); a.plot(e, lr * 3e-4, color=C["orange"], lw=2, label="refine: 3e-4")
    a.set_yscale("log"); a.set_ylim(1e-6, 5e-4); a.axvline(E_STAR, color=C["red"], ls="--"); a.text(E_STAR + .15, 2e-6, "stop retrain\nE*=6", color=C["red"], fontsize=8)
    a.set_xlabel("epoca (schedule calcolata su 12)"); a.set_ylabel("learning rate"); a.set_title("LR: warm-up 1 epoca + coseno", loc="left"); a.legend(fontsize=8)
    k = np.arange(1, EPOCHS + 1); sg = 2.0 + .5 * 1.0 * (1 + np.cos(np.pi * (k - 1) / (EPOCHS - 1)))
    b.plot(k, sg, "o-", color=C["green"], lw=2); b.axvline(E_STAR, color=C["red"], ls="--")
    for kk, s in zip(k, sg):
        if kk in (1, 6, 12): b.text(kk, s + .04, f"{s:.2f}", ha="center", fontsize=8)
    b.set_xlabel("epoca"); b.set_ylabel("σ (celle del feature map)"); b.set_ylim(1.9, 3.15)
    b.set_title("σ delle label gaussiane: 3.0 → 2.0", loc="left")
    fig.tight_layout(); save(fig, "fig05_schedule")

# ------------------------------------------------------------------ fig06 label / softmax
def fig06():
    h = w = 32; tx, ty = 20.3, 11.7; ii, jj = np.mgrid[0:h, 0:w]; rng = np.random.RandomState(3)
    def lab(sig, pts):
        L = sum(np.exp(-((jj - (x - .5)) ** 2 + (ii - (y - .5)) ** 2) / (2 * sig ** 2)) for x, y in pts); return L / L.sum()
    S = .15 * rng.randn(h, w); S = np.array([[np.convolve(r, np.ones(3) / 3, "same")[c] for c, _ in enumerate(r)] for r in S]) * 1.0
    S += .55 * np.exp(-((jj - tx) ** 2 + (ii - ty) ** 2) / (2 * 2.2 ** 2)); S += .30 * np.exp(-((jj - 6) ** 2 + (ii - 24) ** 2) / (2 * 2.5 ** 2))
    def sm(S, tau): z = np.exp((S - S.max()) / tau); return z / z.sum()
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.5))
    for a, (M, t) in zip(ax, [(lab(3.0, [(tx, ty)]), "label gaussiana σ=3 (inizio)"), (lab(2.0, [(tx, ty)]), "label σ=2 (fine)"),
                               (lab(2.5, [(tx, ty), (6, 24)]), "2 target → mistura normalizzata"), (sm(S, .05), "softmax(sim/τ), τ=0.05")]):
        a.imshow(M, cmap="magma"); a.set_title(t, fontsize=9); a.axis("off")
    ax[3].plot([tx], [ty], "c+", ms=10)
    fig.suptitle("Target di training (KL con la softmax delle similarità)", y=1.03, fontweight="bold"); fig.tight_layout(); save(fig, "fig06_labels")

# ------------------------------------------------------------------ fig07 effetto tau
def fig07():
    x = np.arange(40); s = .75 * np.exp(-(x - 20) ** 2 / (2 * 1.5 ** 2)) + .55 * np.exp(-(x - 8) ** 2 / (2 * 1.5 ** 2)) + .04 * np.random.RandomState(1).randn(40)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); ax[0].plot(x, s, color=C["grey"], lw=2); ax[0].set_title("similarità coseno (1D, 2 picchi)", loc="left")
    ax[0].set_xlabel("posizione"); ax[0].set_ylabel("cos")
    for tau, col in [(.01, C["red"]), (.05, C["orange"]), (.2, C["blue"]), (1.0, C["grey"])]:
        p = np.exp((s - s.max()) / tau); p /= p.sum(); ax[1].plot(x, p, lw=2, color=col, label=f"τ={tau}")
    ax[1].set_yscale("log"); ax[1].set_ylim(1e-5, 1.5); ax[1].legend(fontsize=8); ax[1].set_title("softmax a diversi τ (scala log)", loc="left")
    ax[1].set_xlabel("posizione"); fig.tight_layout(); save(fig, "fig07_tau")

# ------------------------------------------------------------------ fig08 soft-argmax
def fig08():
    n = 25; ii, jj = np.mgrid[0:n, 0:n]; ti, tj = 11.6, 12.4; rng = np.random.RandomState(5)
    S = .62 * np.exp(-((ii - ti) ** 2 + (jj - tj) ** 2) / (2 * 2.2 ** 2)) + .02 * rng.randn(n, n)
    i0, j0 = np.unravel_index(S.argmax(), S.shape); rad, tau = 3, .03
    i1, i2, j1, j2 = max(0, i0 - rad), min(n, i0 + rad + 1), max(0, j0 - rad), min(n, j0 + rad + 1)
    wgt = np.exp((S[i1:i2, j1:j2] - S[i0, j0]) / tau); wgt /= wgt.sum(); I, J = np.meshgrid(np.arange(i1, i2), np.arange(j1, j2), indexing="ij")
    si, sj = (wgt * I).sum(), (wgt * J).sum()
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3)); ax[0].imshow(S, cmap="viridis")
    ax[0].add_patch(Rectangle((j1 - .5, i1 - .5), j2 - j1, i2 - i1, fill=False, ec="white", lw=1.6, ls="--"))
    ax[0].plot(j0, i0, "rs", ms=8, label=f"argmax ({i0},{j0})"); ax[0].plot(sj, si, "w*", ms=13, mec="k", label=f"soft ({si:.2f},{sj:.2f})")
    ax[0].plot(tj, ti, "mx", ms=10, mew=2, label="verità"); ax[0].legend(fontsize=8, loc="lower left"); ax[0].grid(False)
    ax[0].set_title("mappa di similarità (griglia canonica) e finestra 7×7", loc="left", fontsize=10)
    ax[1].imshow(wgt, cmap="magma", extent=(j1 - .5, j2 - .5, i2 - .5, i1 - .5)); ax[1].grid(False)
    ax[1].plot(sj, si, "w*", ms=13, mec="k"); ax[1].set_title("pesi w ∝ exp((S−S_max)/τ), τ=0.03", loc="left", fontsize=10)
    fig.tight_layout(); save(fig, "fig08_softargmax")

# ------------------------------------------------------------------ fig09 zoom
def fig09():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6)); rng = np.random.RandomState(2)
    for a in ax: a.set_aspect("equal"); a.set_xlim(0, 100); a.set_ylim(75, 0); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    a, b = ax; a.add_patch(Rectangle((0, 0), 100, 75, fc="#f7fafc", ec="k")); b.add_patch(Rectangle((0, 0), 100, 75, fc="#f7fafc", ec="k"))
    sp = np.c_[rng.uniform(30, 55, 12), rng.uniform(25, 45, 12)]; a.plot(*sp.T, "o", color=C["blue"], ms=4)
    sb = (sp.min(0) - 10, sp.max(0) + 10); a.add_patch(Rectangle(sb[0], *(sb[1] - sb[0]), fill=False, ec=C["red"], lw=2, ls="--"))
    a.set_title("SORGENTE: box dai query (margin 0.3)", loc="left", fontsize=10)
    tp = np.c_[rng.uniform(55, 80, 12), rng.uniform(30, 52, 12)]; tp[0] = (10, 65); b.plot(*tp[1:].T, "o", color=C["orange"], ms=4); b.plot(*tp[:1].T, "x", color=C["red"], ms=8)
    lo, hi = np.percentile(tp, [10, 90], axis=0); b.add_patch(Rectangle(lo, *(hi - lo), fill=False, ec=C["green"], lw=1.5, ls=":"))
    tb = (lo - .3 * max(hi - lo), hi + .3 * max(hi - lo)); b.add_patch(Rectangle(tb[0], *(tb[1] - tb[0]), fill=False, ec=C["red"], lw=2, ls="--"))
    b.text(lo[0], lo[1] - 1.5, "core: percentili 10–90", color=C["green"], fontsize=8)
    b.set_title("TARGET: box dal 'core' delle predizioni (outlier ignorato)", loc="left", fontsize=10)
    fig.suptitle("Zoom a 1 giro: seconda passata sui ritagli a risoluzione maggiore (512 e 768)", fontweight="bold", y=1.0); fig.tight_layout(); save(fig, "fig09_zoom")

# ------------------------------------------------------------------ fig10 curve CV
def fig10():
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7), sharey=True)
    for k, a in enumerate(axs.ravel()):
        d = FOLD[k]; ep = np.arange(0, len(d["val"])); a.plot(ep, d["val"], "o-", color=C["grey"], lw=1.8, label="val argmax (EMA)")
        fe = sorted(d["f2"]); a.plot(fe, [d["f2"][e] for e in fe], "s-", color=FCOL[k], lw=2, label="F2 completo")
        a.axvline(d["best"], color=C["red"], ls="--", lw=1.3); a.text(d["best"] + .15, .12, f"best ep {d['best']}\nF2={d['f2best']:.3f}", color=C["red"], fontsize=8)
        a.set_title(f"fold {k}", loc="left"); a.set_ylim(.1, .85); a.set_xlim(-.3, 12.5); a.set_xlabel("epoca"); a.set_ylabel("PCK@0.10 (val)")
        if k == 0: a.legend(fontsize=8, loc="center right")
    fig.suptitle("Validazione per fold: l'argmax satura presto, la pipeline F2 aggiunge da +6 a +22 punti", fontweight="bold"); fig.tight_layout(); save(fig, "fig10_cv_curve")

# ------------------------------------------------------------------ fig11 loss
def fig11():
    fig, a = plt.subplots(figsize=(8.5, 4))
    for k in range(4): a.plot(np.arange(1, len(FOLD[k]["loss"]) + 1), FOLD[k]["loss"], "o-", color=FCOL[k], lw=1.5, ms=3, label=f"fold {k}")
    a.plot(np.arange(1, 7), FULL_LOSS, "k^-", lw=2, label="retrain completo")
    a.axvline(E_STAR, color=C["red"], ls="--"); a.set_xlabel("epoca"); a.set_ylabel("loss media per unità"); a.legend(fontsize=8)
    a.set_title("Loss di training: la discesa continua anche quando la validazione satura", loc="left", fontsize=10); fig.tight_layout(); save(fig, "fig11_loss")

# ------------------------------------------------------------------ fig12 epoche migliori e CI
def fig12():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9)); eps = [FOLD[k]["best"] for k in range(4)]
    a.bar(range(4), eps, color=FCOL); a.axhline(np.mean(eps), color=C["red"], ls="--"); a.text(3.45, np.mean(eps) + .15, f"media {np.mean(eps):.2f} → E*=6", ha="right", color=C["red"], fontsize=9)
    for i, e in enumerate(eps): a.text(i, e + .1, str(e), ha="center", fontweight="bold")
    a.set_xticks(range(4)); a.set_xticklabels([f"fold {i}" for i in range(4)]); a.set_ylabel("epoca migliore (su F2)"); a.set_title(f"Epoche migliori: {eps}, σ={np.std(eps):.2f}", loc="left"); a.grid(axis="x", alpha=0)
    p = np.array([FOLD[k]["f2best"] for k in range(4)]); n = np.array([FOLD[k]["n_val"] for k in range(4)]); se = np.sqrt(p * (1 - p) / n)
    b.bar(range(4), p, yerr=1.96 * se, color=FCOL, capsize=5); b.axhline(.648, color=C["red"], ls="--"); b.text(3.45, .655, "CV ponderato 0.648", ha="right", color=C["red"], fontsize=9)
    for i, v in enumerate(p): b.text(i, .30, f"{v:.3f}", ha="center", color="white", fontweight="bold")
    b.set_ylim(.25, .85); b.set_xticks(range(4)); b.set_xticklabels([f"fold {i}" for i in range(4)]); b.set_ylabel("PCK@0.10 F2"); b.grid(axis="x", alpha=0)
    b.set_title("F2 per fold, IC 95% binomiale (naïf)", loc="left"); fig.tight_layout(); save(fig, "fig12_best_epochs")

# ------------------------------------------------------------------ fig13 metrica
def fig13():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3)); a = ax[0]; a.set_aspect("equal"); a.set_xlim(0, 100); a.set_ylim(80, 0); a.grid(False)
    T = np.array([[30, 40], [72, 52]]); P = np.array([[36, 46]]); sc = 40
    for t in T: a.plot(*t, "o", color=C["green"], ms=9); a.add_patch(Circle(t, .1 * sc, fill=False, ec=C["green"], ls="--"))
    a.plot(*P[0], "x", color=C["red"], ms=10, mew=2); d = np.linalg.norm(T - P, axis=1); j = d.argmin()
    a.plot(*zip(P[0], T[j]), color=C["red"], lw=1.2); a.text(55, 8, f"err = min_j ‖t_j − p‖ / scale\n= {d[j]:.1f}/{sc} = {d[j] / sc:.2f}  ≤ 0.10 ✓", ha="center", fontsize=9)
    a.set_title("Errore normalizzato (più target ammessi)", loc="left"); a.set_xticks([]); a.set_yticks([])
    a.text(30, 62, "raggio 0.1·scale", color=C["green"], fontsize=8, ha="center")
    errs = np.sort(np.abs(np.random.RandomState(0).standard_t(2, 600)) * .06); b = ax[1]
    thr = np.linspace(0, .4, 200); b.plot(thr, [(errs <= t).mean() for t in thr], color=C["blue"], lw=2)
    for t in (.05, .10, .20): b.axvline(t, color=C["grey"], ls=":"); b.text(t + .003, .05, f"{t:.2f}", fontsize=8)
    b.set_xlabel("soglia"); b.set_ylabel("PCK(soglia)"); b.set_title("PCK = CDF empirica dell'errore (dati sintetici)", loc="left"); fig.tight_layout(); save(fig, "fig13_metrica")

# ------------------------------------------------------------------ fig14 tempi
def fig14():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
    t_arg, t_sw, t_f2 = 448, 566, 520; a.bar(["epoca solo\nargmax", "epoca di\npassaggio", "epoca con\nF2"], [t_arg, t_sw, t_f2], color=[C["blue"], C["red"], C["orange"]])
    for i, v in enumerate([t_arg, t_sw, t_f2]): a.text(i, v + 8, f"{v}s", ha="center")
    a.set_ylabel("secondi / epoca (fold 0)"); a.set_title("Costo per epoca nei fold", loc="left"); a.grid(axis="x", alpha=0); a.set_ylim(0, 650)
    tot = {"fold 0": 3 * 448 + 566 + 6 * 520, "fold 1": 2 * 457 + 577 + 6 * 532, "fold 2": 5 * 451 + 558 + 6 * 517, "fold 3": 6 * 444 + 559 + 4 * 516, "full retrain": 6 * 589}
    # approssimazioni dai log (somma tempi di epoca, valutazione F2 inclusa)
    b.barh(list(tot), [v / 3600 for v in tot.values()], color=FCOL + [C["red"]]); b.invert_yaxis(); b.set_xlabel("ore (stima dai log)")
    for i, v in enumerate(tot.values()): b.text(v / 3600 + .03, i, f"{v / 3600:.1f} h", va="center", fontsize=8)
    b.set_title(f"Tempo totale stimato ≈ {sum(tot.values()) / 3600:.1f} h", loc="left"); b.grid(axis="y", alpha=0); fig.tight_layout(); save(fig, "fig14_tempi")

# ------------------------------------------------------------------ fig15 unità di training
def fig15():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9)); rng = np.random.RandomState(4)
    for a in ax: a.set_aspect("equal"); a.set_xlim(0, 100); a.set_ylim(75, 0); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    pts = np.c_[rng.uniform(35, 65, 8), rng.uniform(25, 50, 8)]
    ax[0].add_patch(Rectangle((0, 0), 100, 75, fc="#f7fafc", ec="k")); ax[0].plot(*pts.T, "o", color=C["blue"], ms=4); ax[0].set_title("① unità intera (size 512)", loc="left", fontsize=10)
    ax[1].add_patch(Rectangle((0, 0), 100, 75, fc="#f7fafc", ec="k")); ax[1].plot(*pts.T, "o", color=C["blue"], ms=4)
    for col in (C["red"], C["orange"], C["green"]):
        m = rng.uniform(.15, .5); lo, hi = pts.min(0), pts.max(0); pad = m * max(hi - lo); j = rng.uniform(-.08, .08, 2) * (hi - lo)
        ax[1].add_patch(Rectangle(lo - pad + j, *(hi - lo + 2 * pad), fill=False, ec=col, lw=2))
    ax[1].set_title("② 3 ritagli per coppia (margin 0.15–0.5 + jitter 8%)", loc="left", fontsize=10)
    blank(ax[2], 100, 75); ax[2].set_ylim(75, 0)
    box(ax[2], 5, 10, 40, 14, "forward\nsrc → tgt", "#ebf8ff", C["blue"], 9); box(ax[2], 55, 10, 40, 14, "reverse\ntgt → src\n(solo 1 target)", "#fefcbf", C["yellow"], 9)
    box(ax[2], 5, 38, 40, 14, "flip orizzontale\np=0.5 (x→W−x)", "#e6fffa", C["teal"], 9); box(ax[2], 55, 38, 40, 14, "2495 query →\n2834 unità (full)\n(÷ crop)", "#fed7d7", C["red"], 9)
    ax[2].set_title("③ augmentation", loc="left", fontsize=10); fig.tight_layout(); save(fig, "fig15_unita")

if __name__ == "__main__":
    for f in (fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10, fig11, fig12, fig13, fig14, fig15): f()
    print("fatto →", os.path.abspath(OUT))
