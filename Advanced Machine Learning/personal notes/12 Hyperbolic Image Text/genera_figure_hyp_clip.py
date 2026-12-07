#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
genera_figure_hyp_clip.py
-------------------------
Genera TUTTE le figure SVG usate nella nota 8 (Hyperbolic Image-Text Alignment: CLIP, MERU, HyCoCLIP).
Uso:   python3 genera_figure_hyp_clip.py
       (scrive i file .svg nella STESSA cartella dello script e stampa i numeri calcolati)
Dipendenze: numpy, matplotlib.

Formule in sintassi LaTeX ($...$) rese da matplotlib con il font Computer Modern (mathtext):
nessuna installazione di TeX. Comandi non supportati da mathtext (\\big, \\text, \\operatorname) sono evitati.

Contenuto:
  * libreria del modello di LORENTZ (iperboloide): prodotto di Lorentz, mappa esponenziale in O, distanza d_L,
    proiezione sulla palla di Poincare, apertura del cono aper(x), angolo esterno ext(x,y), loss di entailment
    (MERU) e hCE (HyCoCLIP), con verifica numerica delle formule (ext confrontato con l'angolo geometrico);
  * esperimenti numerici: loss CLIP su un batch giocattolo, prompt ensembling (zero-shot) su dati sintetici,
    confronti dei risultati riportati nelle slide (tabelle trascritte, vittorie/pareggi/sconfitte, guadagni medi);
  * figure CALCOLATE, non disegnate a mano. Curvatura c=1 salvo dove indicato.
Le tabelle dei risultati (slide 43-47) sono trascritte nel dizionario RES in fondo alla libreria.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

OUT = os.path.dirname(os.path.abspath(__file__))
matplotlib.rcParams.update({
    "svg.fonttype": "path",            # le formule diventano tracciati: rendering identico ovunque
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "cm",          # Computer Modern = look LaTeX
    "axes.formatter.use_mathtext": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False,
})

# ------------------------------------------------------------------ palette
C = dict(blue="#d6e6ff", blue_d="#2b5fb4", green="#d8f0d6", green_d="#2e7d32",
         red="#fbd5d5", red_d="#b3261e", yellow="#fff1bf", yellow_d="#9a7400",
         gray="#eceff1", gray_d="#455a64", purple="#e8dcf7", purple_d="#6a3fa0",
         orange="#ffe2bd", orange_d="#d84b00", teal="#d0f0ee", teal_d="#00796b",
         white="#ffffff", ink="#1b1b1b", pink="#fbdcec", pink_d="#b0206b")
PAL = [C["blue_d"], C["orange_d"], C["green_d"], C["purple_d"], C["pink_d"], C["teal_d"],
       C["yellow_d"], C["red_d"]]

# ------------------------------------------------------------------ utilita' di disegno
def canvas(W, H, title=None, scale=13.0):
    """Tela in 'unita' dati' W x H (13 unita' = 1 pollice). Ritorna fig, ax."""
    fig = plt.figure(figsize=(W / scale, H / scale))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    if title:
        ax.text(W / 2, H - 2.6, title, ha="center", va="top", fontsize=15, weight="bold", color=C["ink"])
    return fig, ax

def sub(ax, x, y, w, h, **kw):
    """Assi annidati in coordinate della tela (angolo in basso a sinistra, larghezza, altezza)."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return ax.inset_axes([(x - x0) / (x1 - x0), (y - y0) / (y1 - y0), w / (x1 - x0), h / (y1 - y0)], **kw)

def box(ax, x, y, w, h, txt="", fc=None, ec=None, fs=11, lw=1.5, r=1.3, ls="-", tc=None, weight="normal", alpha=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=C["gray"] if fc is None else fc, ec=ec or C["gray_d"], lw=lw, ls=ls, alpha=alpha, zorder=2)
    ax.add_patch(p)
    if txt:
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc or C["ink"],
                weight=weight, zorder=4, linespacing=1.25)
    return p

def arrow(ax, p0, p1, color=None, lw=1.8, style="-|>", ls="-", rad=0.0, ms=14, z=3):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color or C["gray_d"],
                        ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a); return a

def txt(ax, x, y, s, fs=11, color=None, ha="center", va="center", weight="normal", **kw):
    return ax.text(x, y, s, fontsize=fs, color=color or C["ink"], ha=ha, va=va, weight=weight, zorder=5, **kw)

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), format="svg", bbox_inches=None, facecolor="white")
    if os.environ.get("PREVIEW"):
        fig.savefig("/tmp/prev_" + name.replace(".svg", ".png"), dpi=60, facecolor="white")
    plt.close(fig); print("  scritto", name)

def mpl_fig(w, h): return plt.figure(figsize=(w, h))

def softmax(z, axis=-1):
    z = z - np.max(z, axis=axis, keepdims=True); e = np.exp(z); return e / e.sum(axis=axis, keepdims=True)

def unit_disk(ax, lw=2.0, fc="#fbfcff", ec=None):
    ax.add_patch(Circle((0, 0), 1, fc=fc, ec=ec or C["gray_d"], lw=lw, zorder=1))
    ax.set_xlim(-1.06, 1.06); ax.set_ylim(-1.06, 1.06); ax.set_aspect("equal"); ax.axis("off")


# ==================================================================================== GEOMETRIA DI POINCARE (c=1)
EPS = 1e-9
def nrm(x, keep=True): return np.linalg.norm(x, axis=-1, keepdims=keep)

def mobius_add(x, y, c=1.0):
    xy = (x * y).sum(-1, keepdims=True); x2 = (x * x).sum(-1, keepdims=True); y2 = (y * y).sum(-1, keepdims=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    return num / (1 + 2 * c * xy + c ** 2 * x2 * y2)

def mobius_scalar(r, x, c=1.0):
    n = np.maximum(nrm(x), EPS); sc = np.sqrt(c)
    return np.tanh(r * np.arctanh(np.minimum(sc * n, 1 - 1e-12))) * x / (sc * n)

def dist(u, v):
    """Distanza di Poincare (c=1): arcosh(1 + 2||u-v||^2 / ((1-||u||^2)(1-||v||^2)))."""
    d2 = ((u - v) ** 2).sum(-1); a = 1 - (u ** 2).sum(-1); b = 1 - (v ** 2).sum(-1)
    return np.arccosh(1 + 2 * d2 / (a * b))

def geodesic(u, v, n=60):
    """Punti della geodetica u -> v: u (+) (t (x) ((-u) (+) v)), t in [0,1]."""
    u = np.asarray(u, float); v = np.asarray(v, float); w = mobius_add(-u, v)
    return np.array([mobius_add(u, mobius_scalar(t, w)) for t in np.linspace(0, 1, n)])

def exp0(v, c=1.0):
    n = np.maximum(nrm(v), EPS); sc = np.sqrt(c); return np.tanh(sc * n) * v / (sc * n)


# ==================================================================================== MODELLO DI LORENTZ (slide 23, 24)
# Punti x = [x_space, x_time] in R^{n+1};  <x,y>_L = <x_space,y_space> - x_time*y_time;  L^n = {<x,x>_L = -1/c, x_time>0}.
def lor_inner(x, y): return (x[..., :-1] * y[..., :-1]).sum(-1) - x[..., -1] * y[..., -1]

def lor_lift(xs, c=1.0):
    """Dalla parte spaziale al punto dell'iperboloide: x_time = sqrt(1/c + ||x_space||^2)."""
    return np.concatenate([xs, np.sqrt(1.0 / c + (xs * xs).sum(-1, keepdims=True))], -1)

def lor_origin(n, c=1.0):
    o = np.zeros(n + 1); o[-1] = 1.0 / np.sqrt(c); return o

def lor_exp0(v, c=1.0):
    """expm_O(v) per v tangente in O (v=[v_space,0]): x_space = sinh(sqrt(c)|v|)/(sqrt(c)|v|) v ; x_time = cosh(sqrt(c)|v|)/sqrt(c)."""
    sc = np.sqrt(c); n = np.maximum(nrm(v), EPS)
    return lor_lift(np.sinh(sc * n) / (sc * n) * v, c)

def lor_exp(x, v, c=1.0):
    """expm_x(v) = cosh(sqrt(c)|v|_L) x + sinh(sqrt(c)|v|_L)/(sqrt(c)|v|_L) v   (slide 23)."""
    sc = np.sqrt(c); nv = np.sqrt(np.maximum(lor_inner(v, v), 1e-18))
    return np.cosh(sc * nv) * x + np.sinh(sc * nv) / (sc * nv) * v

def lor_dist(x, y, c=1.0):
    """d_L(x,y) = (1/sqrt(c)) arcosh(-c <x,y>_L)   (slide 23)."""
    return np.arccosh(np.maximum(-c * lor_inner(x, y), 1.0)) / np.sqrt(c)

def lor_to_poincare(x, c=1.0):
    """Proiezione dall'iperboloide alla palla di raggio 1/sqrt(c): p = x_space / (1 + sqrt(c) x_time)."""
    return x[..., :-1] / (1 + np.sqrt(c) * x[..., -1:])

def poincare_to_lor(p, c=1.0):
    p2 = (p * p).sum(-1, keepdims=True)
    return np.concatenate([2 * p / (1 - c * p2), (1 + c * p2) / (np.sqrt(c) * (1 - c * p2))], -1)

def poincare_dist_c(u, v, c=1.0):
    d2 = ((u - v) ** 2).sum(-1); a = 1 - c * (u ** 2).sum(-1); b = 1 - c * (v ** 2).sum(-1)
    return np.arccosh(1 + 2 * c * d2 / (a * b)) / np.sqrt(c)

# ---- cono di entailment (slide 25, 42): aper = semi-apertura del cono del genitore x; ext = angolo esterno di (x,y)
def aper(x, c=1.0, K=0.1):
    """aper(x) = arcsin(2K / (sqrt(c) ||x_space||)); per ||x_space|| <= 2K/sqrt(c) l'argomento e' clippato a 1 (apertura pi/2)."""
    return np.arcsin(np.clip(2 * K / (np.sqrt(c) * np.maximum(np.linalg.norm(x[..., :-1], axis=-1), 1e-12)), -1.0, 1.0))

def ext(x, y, c=1.0):
    """Angolo esterno: ext(x,y) = arccos( (y_time + x_time c<x,y>_L) / (||x_space|| sqrt((c<x,y>_L)^2 - 1)) )."""
    cx = c * lor_inner(x, y); num = y[..., -1] + x[..., -1] * cx
    den = np.linalg.norm(x[..., :-1], axis=-1) * np.sqrt(np.maximum(cx ** 2 - 1, 1e-12))
    return np.arccos(np.clip(num / np.maximum(den, 1e-12), -1.0, 1.0))

def ext_geometric(x, y, c=1.0):
    """Stesso angolo per costruzione geometrica: angolo in x, nello spazio tangente, tra la direzione RADIALE USCENTE
    (opposta a quella verso O) e la direzione della geodetica x->y (proporzionale a y + c<x,y>_L x)."""
    O = lor_origin(len(x) - 1, c)
    d = O + c * lor_inner(x, O) * x                      # tangente in x, punta verso O
    out = -d
    v = y + c * lor_inner(x, y)[..., None] * x          # tangente in x, punta verso y
    num = lor_inner(out, v)
    den = np.sqrt(np.maximum(lor_inner(out, out), 1e-18)) * np.sqrt(np.maximum(lor_inner(v, v), 1e-18))
    return np.arccos(np.clip(num / den, -1.0, 1.0))

def ent_loss(x, y, c=1.0, K=0.1, eta=1.0):
    """L*_ent(y; x) = max(0, ext(x,y) - eta * aper(x)): x = GENITORE (vertice del cono), y = FIGLIO. (MERU: eta=1.)"""
    return np.maximum(0.0, ext(x, y, c) - eta * aper(x, c, K))

def hce(I, T, Ib, Tb, c=1.0, K=0.1, eta=0.7):
    """hCE = L*(Ib,Tb) + L*(I,T) [inter-modale] + L*(I,Ib) + L*(T,Tb) [intra-modale]; L*(figlio,genitore) (slide 44)."""
    terms = dict(Ib_Tb=ent_loss(Tb, Ib, c, K, eta), I_T=ent_loss(T, I, c, K, eta),
                 I_Ib=ent_loss(Ib, I, c, K, eta), T_Tb=ent_loss(Tb, T, c, K, eta))
    return sum(terms.values()), terms

def tangent_unit(x, alpha, c=1.0):
    """Vettore tangente unitario in x (n=2) a angolo alpha dall'asse radiale uscente."""
    O = lor_origin(2, c); d = O + c * lor_inner(x, O) * x; out = -d
    out = out / np.sqrt(lor_inner(out, out))
    perp = np.array([-x[1], x[0], 0.0]); perp = perp / np.sqrt(lor_inner(perp, perp))
    return np.cos(alpha) * out + np.sin(alpha) * perp

def pt_polar(r, deg, c=1.0):
    """Punto dell'iperboloide a raggio iperbolico r dall'origine e angolo deg (n=2): expm_O di un vettore di norma r."""
    a = np.radians(deg); return lor_exp0(r * np.array([np.cos(a), np.sin(a)]), c)


# ==================================================================================== TABELLE DELLE SLIDE (trascritte)
DS = ["ImageNet", "CIFAR-10", "CIFAR-100", "SUN397", "Caltech-101", "STL-10", "Food-101", "CUB", "Cars", "Aircraft",
      "Pets", "Flowers", "DTD", "EuroSAT", "RESISC45", "Country211"]
RES = dict(
    # slide 43-44, ViT-B/16, 20.5M campioni (zero-shot, accuratezza %)
    zs_clip=[40.6, 78.9, 48.3, 53.0, 76.7, 92.4, 48.6, 10.0, 9.0, 3.4, 45.9, 21.3, 23.4, 37.1, 42.7, 5.7],
    zs_meru=[40.1, 78.6, 49.3, 53.0, 72.8, 93.2, 51.5, 11.9, 8.6, 3.7, 48.5, 21.2, 22.2, 31.7, 44.2, 5.6],
    zs_hyco=[45.8, 88.8, 60.1, 57.2, 81.3, 95.0, 59.2, 16.4, 11.6, 3.7, 56.8, 23.9, 29.4, 35.8, 45.6, 6.5],
    # slide 45, ViT-B/16: testo->immagine ("text retrieval") COCO R@5,R@10, Flickr R@5,R@10; immagine->testo idem
    rt_names=["T COCO R@5", "T COCO R@10", "T Flickr R@5", "T Flickr R@10", "I COCO R@5", "I COCO R@10", "I Flickr R@5", "I Flickr R@10"],
    rt_clip=[71.4, 81.5, 93.6, 96.9, 57.4, 68.5, 83.5, 89.9],
    rt_meru=[72.3, 82.0, 93.5, 96.2, 57.4, 68.6, 84.0, 90.0],
    rt_hyco=[72.0, 82.0, 92.6, 95.4, 58.4, 69.3, 84.9, 90.3],
    # slide 46, metriche gerarchiche WordNet (TIE e LCA: piu' basso e' meglio)
    hier_S16=dict(CLIP=(4.02, 2.39), CLIP_box=(4.03, 2.38), MERU=(4.08, 2.39), MERU_box=(4.08, 2.39), HyCoCLIP=(3.55, 2.17)),
    hier_B16=dict(CLIP=(3.60, 2.21), MERU=(3.63, 2.22), HyCoCLIP=(3.17, 2.05)),
    # slide 47
    det_AP=dict(CLIP=51.2, MERU=55.8, RegionCLIP=65.2, HyCoCLIP=68.5),
    scene=dict(CLIP=(49.3, 63.3), MERU=(50.5, 61.8), HyCoCLIP=(59.8, 68.4)),   # (VL-CO, VG-A)
    # slide 26, MERU vs CLIP ViT-L/16, retrieval (tx->im COCO R5,R10, Flickr R5,R10; im->tx COCO R5,R10, Flickr R5,R10)
    L16_clip=[31.7, 42.2, 39.0, 49.3, 40.6, 51.3, 47.8, 58.5],
    L16_meru=[32.6, 43.0, 39.6, 50.3, 41.9, 53.3, 50.3, 60.6],
)

def wtl(a, b):
    """vittorie / pareggi / sconfitte di a contro b (confronto stretto sui valori stampati)."""
    a = np.array(a); b = np.array(b); return int((a > b).sum()), int((a == b).sum()), int((a < b).sum())


# ==================================================================================== ESPERIMENTI NUMERICI (senza grafica)
def clip_toy(N=6, d=16, tau=0.1, seed=1):
    """Batch giocattolo di N coppie (u_i immagine, v_i testo) normalizzate. Loss CLIP come nella slide 9 (somma sulle N coppie):
       sum_i -log softmax_j(<u_i,v_j>/tau)[i]  +  sum_i -log softmax_j(<u_j,v_i>/tau)[i]."""
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((N, d)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    V = U + 0.55 * rng.standard_normal((N, d)) / np.sqrt(d) * 2; V /= np.linalg.norm(V, axis=1, keepdims=True)
    S = U @ V.T / tau
    Pr = softmax(S, axis=1); Pc = softmax(S, axis=0)           # righe: immagine->testo ; colonne: testo->immagine
    l_i2t = -np.log(np.diag(Pr)).sum(); l_t2i = -np.log(np.diag(Pc)).sum()
    return dict(S=S, Pr=Pr, Pc=Pc, l_i2t=l_i2t, l_t2i=l_t2i, N=N, tau=tau,
                acc_i2t=float((Pr.argmax(1) == np.arange(N)).mean()), acc_t2i=float((Pc.argmax(0) == np.arange(N)).mean()))

def zeroshot_ensemble(Ms=(1, 2, 4, 8, 16, 32), d=32, K=20, n_img=1500, s_t=1.6, s_i=1.4, trials=20, seed=0):
    """Prompt ensembling su dati SINTETICI: per ogni classe k una direzione w_k; il template m dà un embedding testuale
       t_{k,m} = normalize(w_k + s_t * eps/sqrt(d)); un'immagine di classe y: u = normalize(w_y + s_i * eps/sqrt(d)).
       Classificatore zero-shot: W_k = normalize(mean_m t_{k,m}); predizione argmax_k <u,W_k>. Ritorna {M: (media, std)} dell'accuratezza."""
    rng = np.random.default_rng(seed); res = {M: [] for M in Ms}
    for _ in range(trials):
        W = rng.standard_normal((K, d)); W /= np.linalg.norm(W, axis=1, keepdims=True)
        y = rng.integers(0, K, n_img)
        U = W[y] + s_i * rng.standard_normal((n_img, d)) / np.sqrt(d); U /= np.linalg.norm(U, axis=1, keepdims=True)
        for M in Ms:
            T = W[:, None, :] + s_t * rng.standard_normal((K, M, d)) / np.sqrt(d); T /= np.linalg.norm(T, axis=-1, keepdims=True)
            cls = T.mean(1); cls /= np.linalg.norm(cls, axis=1, keepdims=True)
            res[M].append(float((np.argmax(U @ cls.T, 1) == y).mean()))
    return {M: (float(np.mean(v)), float(np.std(v))) for M, v in res.items()}

def lorentz_checks(c_list=(1.0, 0.5, 2.0), seed=0):
    """Verifiche: <x,x>_L=-1/c; distanza di Lorentz = distanza di Poincare (c generico); andata e ritorno; exp_x(...) resta sull'iperboloide."""
    rng = np.random.default_rng(seed); out = []
    for c in c_list:
        V = 1.3 * rng.standard_normal((200, 2)); X = lor_exp0(V, c); Y = lor_exp0(1.3 * rng.standard_normal((200, 2)), c)
        e1 = float(np.abs(lor_inner(X, X) + 1 / c).max())
        e2 = float(np.abs(lor_dist(X, Y, c) - poincare_dist_c(lor_to_poincare(X, c), lor_to_poincare(Y, c), c)).max())
        e3 = float(np.abs(poincare_to_lor(lor_to_poincare(X, c), c) - X).max())
        x = X[0]; v = tangent_unit(x, 0.7, c) * 0.9; z = lor_exp(x, v, c)
        e4 = float(abs(lor_inner(z, z) + 1 / c)); e5 = float(abs(lor_dist(x, z, c) - 0.9))
        e6 = float(np.abs(lor_dist(lor_origin(2, c), X, c) - np.linalg.norm(V, axis=1)).max())   # d_L(O, expm_O(v)) = |v|
        out.append((c, e1, e2, e3, e4, e5, e6))
    return out

def ext_checks(c=1.0, seed=2):
    """ext (formula) contro ext (costruzione geometrica); e ext(x, exp_x(rho u(alpha))) = alpha."""
    rng = np.random.default_rng(seed)
    x = pt_polar(1.4, 35.0, c); Y = lor_exp0(1.6 * rng.standard_normal((500, 2)), c)
    e1 = float(np.abs(ext(x, Y, c) - ext_geometric(x, Y, c)).max())
    e2 = 0.0
    for alpha in np.linspace(0.05, 3.0, 25):
        y = lor_exp(x, 1.7 * tangent_unit(x, alpha, c), c); e2 = max(e2, abs(float(ext(x, y, c)) - alpha))
    return e1, e2

def cone_vs_poincare(K=0.1, rs=(0.6, 1.0, 2.0, 3.0)):
    """aper di Lorentz (c=1) contro psi di Poincare = arcsin(K (1-|p|^2)/|p|) con p = tanh(r/2)."""
    out = []
    for r in rs:
        x = pt_polar(r, 0.0); p = np.tanh(r / 2)
        out.append((r, float(np.degrees(aper(x, 1.0, K))), float(np.degrees(np.arcsin(min(K * (1 - p ** 2) / p, 1.0))))))
    return out

def traversal_numbers(r0=0.9, thetas=(30, 60, 90, 120, 150, 180)):
    """Raggio minimo (euclideo) lungo la geodetica tra due punti a raggio r0 separati dall'angolo theta."""
    out = []
    for th in thetas:
        a = np.radians(th / 2); A = r0 * np.array([np.cos(-a), np.sin(-a)]); B = r0 * np.array([np.cos(a), np.sin(a)])
        g = geodesic(A, B, 401); out.append((th, float(np.linalg.norm(g, axis=1).min()), float(dist(A, B))))
    return out

def results_summary():
    """Vittorie/pareggi/sconfitte e guadagni medi dalle tabelle delle slide."""
    R = RES; out = {}
    out["zs_hyco_vs_clip"] = wtl(R["zs_hyco"], R["zs_clip"]); out["zs_hyco_vs_meru"] = wtl(R["zs_hyco"], R["zs_meru"])
    best_base = np.maximum(R["zs_clip"], R["zs_meru"]); out["zs_hyco_vs_best"] = wtl(R["zs_hyco"], best_base)
    out["zs_mean"] = {k: float(np.mean(R["zs_" + k])) for k in ("clip", "meru", "hyco")}
    out["zs_losses"] = [DS[i] for i in range(16) if R["zs_hyco"][i] < best_base[i]]
    out["zs_ties"] = [DS[i] for i in range(16) if R["zs_hyco"][i] == best_base[i]]
    out["rt_hyco_vs_clip"] = wtl(R["rt_hyco"], R["rt_clip"]); out["rt_hyco_vs_meru"] = wtl(R["rt_hyco"], R["rt_meru"])
    out["rt_mean"] = {k: float(np.mean(R["rt_" + k])) for k in ("clip", "meru", "hyco")}
    out["rt_text_mean"] = {k: float(np.mean(R["rt_" + k][:4])) for k in ("clip", "meru", "hyco")}
    out["rt_img_mean"] = {k: float(np.mean(R["rt_" + k][4:])) for k in ("clip", "meru", "hyco")}
    out["L16_gain"] = [round(b - a, 1) for a, b in zip(R["L16_clip"], R["L16_meru"])]
    out["L16_mean_gain"] = float(np.mean(np.array(R["L16_meru"]) - np.array(R["L16_clip"])))
    hs, hb = R["hier_S16"], R["hier_B16"]
    rel = lambda base, new: 100 * (base - new) / base
    out["tie_S16_vs_clip"] = rel(hs["CLIP"][0], hs["HyCoCLIP"][0]); out["lca_S16_vs_clip"] = rel(hs["CLIP"][1], hs["HyCoCLIP"][1])
    out["tie_B16_vs_clip"] = rel(hb["CLIP"][0], hb["HyCoCLIP"][0]); out["lca_B16_vs_clip"] = rel(hb["CLIP"][1], hb["HyCoCLIP"][1])
    out["tie_B16_vs_meru"] = rel(hb["MERU"][0], hb["HyCoCLIP"][0]); out["lca_B16_vs_meru"] = rel(hb["MERU"][1], hb["HyCoCLIP"][1])
    return out


# ==================================================================================== FIGURE 1: CLIP = SimCLR + testo
def fig_clip_objective():
    D = clip_toy(); N = D["N"]
    print(f"  [CLIP] batch giocattolo N={N}, tau={D['tau']}: loss immagine->testo (somma) = {D['l_i2t']:.3f}, testo->immagine = {D['l_t2i']:.3f}, "
          f"totale = {D['l_i2t'] + D['l_t2i']:.3f};  accuratezza di allineamento i->t {D['acc_i2t']:.2f}, t->i {D['acc_t2i']:.2f}")
    fig = mpl_fig(15, 5.0)
    panels = [(D["S"], r"logit $s_{ij}=\langle u_i,v_j\rangle/\tau$", "RdBu_r", None),
              (D["Pr"], r"softmax sulle RIGHE: immagine $\to$ testo" "\n" rf"$\sum_i-\log p_{{ii}}={D['l_i2t']:.2f}$", "Greens", (0, 1)),
              (D["Pc"], r"softmax sulle COLONNE: testo $\to$ immagine" "\n" rf"$\sum_i-\log p_{{ii}}={D['l_t2i']:.2f}$", "Purples", (0, 1))]
    for k, (M, ttl, cm, lim) in enumerate(panels):
        ax = fig.add_subplot(1, 3, k + 1)
        im = ax.imshow(M, cmap=cm, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1])
        for i in range(N): ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, fc="none", ec=C["ink"], lw=2.2))
        ax.set_xticks(range(N)); ax.set_yticks(range(N)); ax.set_xticklabels([f"$v_{j+1}$" for j in range(N)], fontsize=9); ax.set_yticklabels([f"$u_{j+1}$" for j in range(N)], fontsize=9)
        ax.set_title(ttl, fontsize=10.5); plt.colorbar(im, ax=ax, fraction=.046, pad=.03)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.suptitle(r"Obiettivo CLIP (slide 9): la diagonale e' il positivo, le altre $N-1$ celle di ogni riga/colonna sono i negativi", fontsize=13, weight="bold", y=1.02)
    fig.tight_layout(); save(fig, "fig_clip_objective.svg")

# ==================================================================================== FIGURE 2: CLIP come classificatore
def fig_clip_zeroshot():
    rng = np.random.default_rng(4)
    fig = mpl_fig(14.5, 5.4); ax = fig.add_subplot(121); ax.set_aspect("equal"); ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(th), np.sin(th), color=C["gray_d"], lw=1.2)
    names = ["Cat", "Dog", "Plane"]; angs = np.radians([75, 200, 320]); tmpl = [("photo", C["blue_d"]), ("drawing", C["orange_d"]), ("sketch", C["green_d"])]
    for k, a in enumerate(angs):
        w = np.array([np.cos(a), np.sin(a)]); P = []
        for (tn, col) in tmpl:
            p = w + 0.28 * rng.standard_normal(2); p /= np.linalg.norm(p); P.append(p); ax.scatter(*p, s=55, color=col, zorder=4, ec="white")
        P = np.array(P); cen = P.mean(0); cen_n = cen / np.linalg.norm(cen)
        for p in P: ax.plot([p[0], cen[0]], [p[1], cen[1]], color=C["gray_d"], lw=.9, ls=":")
        ax.scatter(*cen, s=190, marker="*", color=C["red_d"], zorder=5); ax.text(*(1.16 * w), names[k], ha="center", va="center", fontsize=11, weight="bold")
        ax.plot([0, cen_n[0]], [0, cen_n[1]], color=C["red_d"], lw=1.0, alpha=.6)
    u = np.array([np.cos(np.radians(190)), np.sin(np.radians(190))]) * 0.95; ax.scatter(*u, s=120, marker="s", color=C["ink"], zorder=6); ax.text(u[0] - .1, u[1] - .13, "immagine", fontsize=9.5, ha="right")
    ax.set_xlim(-1.5, 1.4); ax.set_ylim(-1.35, 1.35)
    ax.text(0, -1.3, r"punti: template ('A photo of a $\cdot$', 'A drawing of a $\cdot$', ...);  stella: media $\to$ $W_k$", ha="center", fontsize=9, color=C["gray_d"])
    ax.set_title(r"un embedding per classe: $W_k=\mathrm{normalize}\left(\frac{1}{M}\sum_m \mathrm{normalize}(f_T(\mathrm{template}_m(k)))\right)$", fontsize=9.3)
    ax = fig.add_subplot(122); R = zeroshot_ensemble(); Ms = list(R); m = np.array([R[M][0] for M in Ms]) * 100; s = np.array([R[M][1] for M in Ms]) * 100
    ax.errorbar(Ms, m, yerr=s, marker="o", color=C["red_d"], lw=2.4, capsize=3, label=r"media di $M$ template")
    ax.axhline(m[0], color=C["blue_d"], lw=1.6, ls="--", label="un solo template"); ax.set_xscale("log", base=2); ax.set_xticks(Ms); ax.set_xticklabels([str(M) for M in Ms])
    ax.set_xlabel("numero di template $M$", fontsize=11); ax.set_ylabel("accuratezza zero-shot [%]", fontsize=11); ax.grid(alpha=.3); ax.legend(fontsize=10, loc="lower right")
    ax.set_title("prompt ensembling su dati SINTETICI (20 prove)\n(l'effetto qualitativo delle slide 15-16: $+1.3\\%$, $+5.0\\%$ su ImageNet)", fontsize=10.5)
    print("  [zero-shot] accuratezza sintetica vs numero di template M: " + ", ".join(f"M={M}: {R[M][0]*100:.1f}%" for M in Ms))
    fig.suptitle("CLIP come classificatore zero-shot (slide 13-16)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_clip_zeroshot.svg")

# ==================================================================================== FIGURE 3: scala
def fig_clip_scale():
    fig = mpl_fig(12, 4.6)
    ax = fig.add_subplot(121); v = [44.5, 307.0]; ax.bar(["ResNet-101", "CLIP (ViT-L)"], v, color=[C["gray_d"], C["blue_d"]])
    for i, y_ in enumerate(v): ax.text(i, y_ * 1.03, f"{y_:g} M", ha="center", fontsize=11, weight="bold")
    ax.set_ylabel("parametri [M]", fontsize=11); ax.set_title(f"parametri: $\\times${v[1]/v[0]:.1f}", fontsize=11.5); ax.set_ylim(0, 360); ax.grid(alpha=.3, axis="y")
    ax = fig.add_subplot(122); d = [1.28, 400.0]; ax.bar(["ImageNet", "CLIP"], d, color=[C["gray_d"], C["orange_d"]]); ax.set_yscale("log")
    for i, y_ in enumerate(d): ax.text(i, y_ * 1.15, f"{y_:g} M", ha="center", fontsize=11, weight="bold")
    ax.set_ylabel("campioni di training [M] (scala log)", fontsize=11); ax.set_title(f"dati: $\\times${d[1]/d[0]:.0f}", fontsize=11.5); ax.set_ylim(0.5, 2000); ax.grid(alpha=.3, axis="y", which="both")
    fig.suptitle("Il «segreto» di CLIP e' la scala (slide 17-18)", fontsize=14, weight="bold", y=1.0)
    print(f"  [scala] parametri: {v[1]/v[0]:.2f}x ({v[0]}M -> {v[1]}M);  dati: {d[1]/d[0]:.1f}x ({d[0]}M -> {d[1]}M)")
    fig.tight_layout(); save(fig, "fig_clip_scale.svg")

# ==================================================================================== FIGURE 4: modello di Lorentz
def fig_lorentz_model():
    fig = mpl_fig(15, 5.3)
    ax = fig.add_subplot(131, projection="3d")
    u = np.linspace(0, 2 * np.pi, 48); rr = np.linspace(0, 2.0, 24); U, R = np.meshgrid(u, rr)
    ax.plot_surface(np.sinh(R) * np.cos(U), np.sinh(R) * np.sin(U), np.cosh(R), color=C["blue"], alpha=.5, edgecolor=C["blue_d"], lw=.25)
    ax.plot_surface(np.array([[-1.5, 1.5], [-1.5, 1.5]]), np.array([[-1.5, -1.5], [1.5, 1.5]]), np.ones((2, 2)), color=C["gray"], alpha=.5)
    rng = np.random.default_rng(1)
    for r_, a_ in [(0.9, 20), (1.4, 140), (1.9, 250), (1.2, 320)]:
        P = pt_polar(r_, a_); ax.scatter([P[0]], [P[1]], [P[2]], color=C["red_d"], s=30)
        ax.plot([0, P[0]], [0, P[1]], [1, P[2]], color=C["red_d"], lw=1.0, ls=":")
    ax.scatter([0], [0], [1], color="k", s=40); ax.set_title(r"$\mathcal{L}^n$: $\langle x,x\rangle_{\mathcal{L}}=-1/c$" "\n" r"piano grigio $=T_O\mathcal{L}$, $O=[\mathbf{0},1/\sqrt{c}]$", fontsize=10.5)
    ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$"); ax.set_zlabel(r"$x_{time}$"); ax.view_init(elev=18, azim=-58)
    ax = fig.add_subplot(132); r = np.linspace(0, 4, 300)
    ax.plot(r, np.cosh(r), color=C["red_d"], lw=2.6, label=r"$x_{time}=\cosh(\sqrt{c}\|v\|)/\sqrt{c}$"); ax.plot(r, np.sinh(r), color=C["blue_d"], lw=2.6, label=r"$\|x_{space}\|=\sinh(\sqrt{c}\|v\|)/\sqrt{c}$")
    ax.plot(r, np.exp(r) / 2, color=C["gray_d"], lw=1.4, ls="--", label=r"$e^{\|v\|}/2$"); ax.set_yscale("log"); ax.set_ylim(0.1, 30)
    ax.set_xlabel(r"norma $\|v\|$ del vettore tangente in $O$ ($c=1$)", fontsize=10.5); ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=.3, which="both")
    ax.set_title(r"$\mathrm{expm}_O$: crescita esponenziale della parte spaziale", fontsize=10.5)
    ax = fig.add_subplot(133); rng = np.random.default_rng(0); cs = [(1.0, C["blue_d"]), (0.5, C["orange_d"]), (2.0, C["green_d"])]
    for c_, col in cs:
        X = lor_exp0(1.3 * rng.standard_normal((300, 2)), c_); Y = lor_exp0(1.3 * rng.standard_normal((300, 2)), c_)
        ax.scatter(lor_dist(X, Y, c_), poincare_dist_c(lor_to_poincare(X, c_), lor_to_poincare(Y, c_), c_), s=7, color=col, alpha=.6, label=f"$c={c_}$")
    ax.plot([0, 8], [0, 8], color=C["ink"], lw=1.2, ls="--"); ax.set_xlabel(r"$d_{\mathcal{L}}(x,y)=\frac{1}{\sqrt{c}}\mathrm{arcosh}(-c\langle x,y\rangle_{\mathcal{L}})$", fontsize=10); ax.set_ylabel(r"distanza di Poincare dei punti proiettati", fontsize=10)
    ax.legend(fontsize=9); ax.grid(alpha=.3); ax.set_title(r"i due modelli sono isometrici: $p=x_{space}/(1+\sqrt{c}\,x_{time})$", fontsize=10.5)
    for (c_, e1, e2, e3, e4, e5, e6) in lorentz_checks():
        print(f"  [Lorentz] c={c_}: max|<x,x>_L+1/c|={e1:.1e};  max|d_L - d_Poincare|={e2:.1e};  andata/ritorno palla<->iperboloide={e3:.1e};  expm_x resta su L: {e4:.1e}, d_L(x,expm_x(v))=|v|: {e5:.1e};  d_L(O,expm_O(v))=|v|: {e6:.1e}")
    fig.suptitle("Il modello di Lorentz (iperboloide) usato da MERU e HyCoCLIP (slide 23)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_lorentz_model.svg")

# ==================================================================================== FIGURE 5: CLIP vs MERU (architettura)
def fig_meru_arch():
    fig, ax = canvas(150, 80, "CLIP contro MERU: stessa architettura, due differenze (slide 24)")
    def model(x0, kind):
        for j, (lbl, fc, ec) in enumerate([("Image\nEncoder", C["blue"], C["blue_d"]), ("Text\nEncoder", C["green"], C["green_d"])]):
            xx = x0 + j * 32
            box(ax, xx, 12, 26, 11, lbl, fc=fc, ec=ec, fs=9.5); box(ax, xx, 26, 26, 8, "Linear\nProjection", fc=C["gray"], fs=9)
            txt(ax, xx + 13, 6.5, "Images" if j == 0 else "Text", fs=10); arrow(ax, (xx + 13, 9), (xx + 13, 12)); arrow(ax, (xx + 13, 23), (xx + 13, 26))
            if kind == "clip":
                box(ax, xx, 38, 26, 8, "$L^2$-normalize", fc=C["red"], ec=C["red_d"], fs=9)
                ax.plot([xx, xx + 26], [38, 46], color=C["red_d"], lw=3, zorder=6); ax.plot([xx, xx + 26], [46, 38], color=C["red_d"], lw=3, zorder=6)
                arrow(ax, (xx + 13, 34), (xx + 13, 38)); arrow(ax, (xx + 13, 46), (xx + 13, 58))
            else:
                a_ = r"$\alpha_{img}$" if j == 0 else r"$\alpha_{txt}$"
                box(ax, xx, 38, 26, 7, f"$\\times$ {a_}", fc=C["orange"], ec=C["orange_d"], fs=9.5)
                box(ax, xx, 48, 26, 8, r"$\mathrm{expm}_O$", fc=C["yellow"], ec=C["yellow_d"], fs=10, weight="bold")
                arrow(ax, (xx + 13, 34), (xx + 13, 38)); arrow(ax, (xx + 13, 45), (xx + 13, 48)); arrow(ax, (xx + 13, 56), (xx + 13, 58))
    model(4, "clip"); model(84, "meru")
    box(ax, 4, 58, 58, 10, "Contrastive loss\n(cosine similarity)", fc=C["gray"], fs=9.5); txt(ax, 33, 70.8, "CLIP: sfera (embedding normalizzati)", fs=10.5, weight="bold", color=C["gray_d"])
    box(ax, 84, 58, 58, 10, "Contrastive loss (neg. Lorentzian distance)\n$+$ Entailment loss", fc=C["pink"], ec=C["pink_d"], fs=9.2); txt(ax, 113, 70.8, "MERU: iperboloide (curvatura $-c$)", fs=10.5, weight="bold", color=C["pink_d"])
    ax.plot([75, 75], [4, 70], color=C["gray_d"], lw=1, ls="--")
    save(fig, "fig_meru_arch.svg")

# ==================================================================================== FIGURE 6: coni di entailment nel modello di Lorentz
def _cone_mask(parent, K, eta, N=300, c=1.0):
    xs = np.linspace(-1, 1, N); X, Y = np.meshgrid(xs, xs); P = np.stack([X, Y], -1); inside = (X ** 2 + Y ** 2) < 0.985 ** 2
    L = poincare_to_lor(np.where(inside[..., None], P, 0.0), c)
    m = (ext(parent, L, c) <= eta * aper(parent, c, K)) & inside
    return X, Y, m.astype(float)

def fig_entailment_lorentz():
    K = 0.3; fig = mpl_fig(15, 5.4); ax = fig.add_subplot(131); unit_disk(ax)
    rng = np.random.default_rng(5); Yp = rng.uniform(-1, 1, (3000, 2)); Yp = Yp[(Yp ** 2).sum(1) < 0.97 ** 2]; Yl = poincare_to_lor(Yp)
    ax.scatter(Yp[:, 0], Yp[:, 1], s=2, color=C["gray_d"], alpha=.25, zorder=2)
    for k, (r_, ang) in enumerate([(1.0, 150.0), (1.6, 20.0), (2.2, 265.0)]):
        x = pt_polar(r_, ang); Xg, Yg, M = _cone_mask(x, K, 1.0)
        ax.contourf(Xg, Yg, np.where(M > 0, 1.0, np.nan), levels=[0.5, 1.5], colors=[PAL[k]], alpha=.35, zorder=3)
        p = lor_to_poincare(x); ax.scatter(*p, s=110, marker="*", color=PAL[k], zorder=6, ec="white")
        ins = ext(x, Yl) <= aper(x, 1.0, K); rO = lor_dist(lor_origin(2), Yl)
        print(f"  [coni] genitore a raggio iperbolico {r_}: aper = {np.degrees(aper(x, 1.0, K)):.1f} deg (K={K});  {int(ins.sum())} dei {len(Yl)} punti campionati cadono nel cono;  "
              f"tutti piu' lontani da O del genitore: {bool((rO[ins] > r_).all())} (min d_L(O,y) nel cono = {rO[ins].min():.3f})")
    ax.set_title(f"coni di entailment ($K={K}$): piu' il genitore e' lontano\ndall'origine, piu' il cono e' stretto", fontsize=10.5)
    ax = fig.add_subplot(132); rho = np.linspace(0.02, 4.0, 300)
    for Kk, col in zip([0.05, 0.1, 0.3], [C["green_d"], C["blue_d"], C["red_d"]]):
        xs_ = np.sinh(rho); ax.plot(rho, np.degrees(np.arcsin(np.clip(2 * Kk / xs_, 0, 1))), color=col, lw=2.6, label=f"$K={Kk}$")
    ax.set_xlabel(r"raggio iperbolico $\rho=d_{\mathcal{L}}(O,x)$ del genitore ($c=1$)", fontsize=10); ax.set_ylabel(r"$\mathrm{aper}(x)$ [gradi]", fontsize=11); ax.legend(fontsize=10); ax.grid(alpha=.3)
    ax.set_title(r"$\mathrm{aper}(x)=\sin^{-1}\!\left(\dfrac{2K}{\sqrt{c}\,\|x_{space}\|}\right)$", fontsize=11)
    ax = fig.add_subplot(133); x = pt_polar(1.0, 0.0); al = np.linspace(0, np.radians(60), 200); ys = np.array([lor_exp(x, 1.7 * tangent_unit(x, a_)) for a_ in al])
    Lv = ent_loss(x, ys, 1.0, K, 1.0); ap = float(aper(x, 1.0, K)); ax.plot(np.degrees(al), np.degrees(Lv), color=C["red_d"], lw=2.8, label=r"$\max(0,\ \mathrm{ext}-\mathrm{aper})$")
    ax.axvline(np.degrees(ap), color=C["gray_d"], ls="--", lw=1.4); ax.text(np.degrees(ap) + 0.8, 1.0, rf"$\mathrm{{aper}}={np.degrees(ap):.1f}^\circ$", fontsize=10, color=C["gray_d"])
    ax.set_xlabel(r"angolo $\mathrm{ext}(x,y)$ del figlio rispetto all'asse [gradi]", fontsize=10); ax.set_ylabel("loss [gradi]", fontsize=11); ax.legend(fontsize=10); ax.grid(alpha=.3)
    ax.set_title(f"hinge: zero dentro il cono (genitore a $\\rho=1$, $K={K}$)", fontsize=10.5)
    e1, e2 = ext_checks()
    print(f"  [coni] verifica: max|ext(formula) - ext(geometrico)| = {e1:.1e};  max|ext(x, exp_x(rho u(alpha))) - alpha| = {e2:.1e}")
    print("  [coni] aper di Lorentz (K=0.1) vs psi di Poincare (nota 7): " + "; ".join(f"rho={r_}: {a:.3f} deg / {b:.3f} deg" for r_, a, b in cone_vs_poincare()))
    fig.suptitle("Entailment cones nel modello di Lorentz (MERU, slide 25)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_entailment_lorentz.svg")

# ==================================================================================== FIGURE 7: ordine parziale immagine-testo
def _hce_config(kind):
    """Configurazione di 4 punti (n=2). 'ok': tutti e 4 i termini di hCE sono 0 (con K=1, eta=0.7); 'bad': gerarchia violata."""
    if kind == "ok": return dict(Tb=pt_polar(1.5, 0.0), T=pt_polar(2.0, 3.0), Ib=pt_polar(2.0, -3.0), I=pt_polar(3.8, 0.0))
    return dict(Tb=pt_polar(1.5, 0.0), T=pt_polar(0.7, 70.0), Ib=pt_polar(2.0, -3.0), I=pt_polar(3.8, 150.0))

def _diamond_points(): return _hce_config("ok")

_LABOFF = {"Tb": (-0.02, 0.09), "T": (0.03, 0.06), "Ib": (0.03, -0.12), "I": (0.03, 0.06)}

def fig_partial_order():
    fig, ax = canvas(150, 78, "La gerarchia immagine-testo di HyCoCLIP: un ordine parziale (non un albero)")
    nodes = {"Tb": (16, 36, "$T^{box}$\n(«fresh herbs»)", C["red"], C["red_d"]), "T": (52, 56, "$T$\n(didascalia intera)", C["yellow"], C["yellow_d"]),
             "Ib": (52, 14, "$I^{box}$\n(ritaglio)", C["teal"], C["teal_d"]), "I": (88, 36, "$I$\n(immagine intera)", C["blue"], C["blue_d"])}
    for k, (x, y, s, fc, ec) in nodes.items(): box(ax, x - 13, y - 7, 26, 14, s, fc=fc, ec=ec, fs=9.2)
    lab = [("Tb", "T", r"$L^*_{ent}(T,T^{box})$", (30, 51)), ("T", "I", r"$L^*_{ent}(I,T)$", (80, 51)), ("Tb", "Ib", r"$L^*_{ent}(I^{box},T^{box})$", (28, 19)), ("Ib", "I", r"$L^*_{ent}(I,I^{box})$", (80, 19))]
    for a, b, s, pos in lab:
        (xa, ya, *_), (xb, yb, *_) = nodes[a], nodes[b]; vx, vy = xb - xa, yb - ya; n_ = np.hypot(vx, vy)
        arrow(ax, (xa + 13 * vx / n_ * 1.05, ya + 7 * vy / n_ * 1.05), (xb - 13 * vx / n_ * 1.05, yb - 7 * vy / n_ * 1.05), color=C["gray_d"], lw=1.8)
        txt(ax, pos[0], pos[1], s, fs=8.6, color=C["pink_d"])
    txt(ax, 52, 36, "$T$ e $I^{box}$ non sono\nconfrontati nella loss", fs=8, color=C["gray_d"])
    txt(ax, 52, 5, r"freccia $a\to b$: $b$ sta nel cono di $a$ (generale $\to$ specifico)", fs=9, color=C["gray_d"])
    a2 = sub(ax, 104, 4, 44, 66); unit_disk(a2, lw=1.6); Pt = _diamond_points(); Pp = {k: lor_to_poincare(v) for k, v in Pt.items()}
    for a, b in [("Tb", "T"), ("T", "I"), ("Tb", "Ib"), ("Ib", "I")]:
        g = geodesic(Pp[a], Pp[b], 30); a2.plot(g[:, 0], g[:, 1], color=C["gray_d"], lw=1.3, zorder=2)
    for k, col in [("Tb", C["red_d"]), ("T", C["yellow_d"]), ("Ib", C["teal_d"]), ("I", C["blue_d"])]:
        a2.scatter(*Pp[k], s=40, color=col, zorder=4, ec="white"); a2.text(Pp[k][0] + _LABOFF[k][0], Pp[k][1] + _LABOFF[k][1], {"Tb": "$T^{box}$", "T": "$T$", "Ib": "$I^{box}$", "I": "$I$"}[k], fontsize=9)
    a2.scatter(0, 0, s=40, color="k", zorder=5); a2.text(-0.12, -0.14, "$O$", fontsize=9)
    txt(ax, 126, 74.5, "raggio iperbolico crescente", fs=8.8, color=C["gray_d"])
    r_ = {k: float(lor_dist(lor_origin(2), v)) for k, v in Pt.items()}
    print("  [ordine parziale] raggi iperbolici d_L(O,.) della configurazione: " + ", ".join(f"{k}={v:.2f}" for k, v in r_.items()))
    save(fig, "fig_partial_order.svg")

# ==================================================================================== FIGURE 8: HyCoCLIP, pipeline
def fig_hycoclip_pipeline():
    fig, ax = canvas(160, 84, "HyCoCLIP: dai box agli embedding nello spazio iperbolico (slide 36-41)")
    box(ax, 3, 60, 40, 14, "Testo $T$:\n«a dog in a field of flowers»", fc=C["yellow"], ec=C["yellow_d"], fs=8.8)
    box(ax, 50, 62, 32, 10, "spaCy:\nnoun chunks", fc=C["gray"], fs=8.8); box(ax, 88, 62, 34, 10, "scarta nomi astratti\n(life, humor, love)\n+ espandi i chunk", fc=C["gray"], fs=7.8)
    box(ax, 3, 6, 40, 14, "Immagine $I$", fc=C["blue"], ec=C["blue_d"], fs=9.5); box(ax, 50, 8, 32, 10, "GLIP: detection\n+ post-process", fc=C["gray"], fs=8.8)
    for a, b in [((43, 67), (50, 67)), ((82, 67), (88, 67)), ((43, 13), (50, 13))]: arrow(ax, a, b)
    box(ax, 88, 8, 34, 10, "box: «a dog» $[290,371,605,750]$\n«a field» $[0,264,919,921]$", fc=C["teal"], ec=C["teal_d"], fs=7.6); arrow(ax, (82, 13), (88, 13))
    arrow(ax, (105, 62), (105, 56), color=C["red_d"]); txt(ax, 105, 52.5, "$T^{box}$", fs=11, color=C["red_d"], weight="bold"); arrow(ax, (105, 18), (105, 26), color=C["teal_d"]); txt(ax, 105, 29.5, "$I^{box}$", fs=11, color=C["teal_d"], weight="bold")
    arrow(ax, (23, 60), (23, 54), color=C["yellow_d"]); txt(ax, 23, 50.5, "$T$", fs=11, color=C["yellow_d"], weight="bold"); arrow(ax, (23, 20), (23, 26), color=C["blue_d"]); txt(ax, 23, 29.5, "$I$", fs=11, color=C["blue_d"], weight="bold")
    box(ax, 30, 34, 70, 12, "4 embedding con due encoder (testo, immagine) $+$ $\\mathrm{expm}_O$:\n$T^{box},\\ T,\\ I^{box},\\ I$ nella STESSA iperboloide", fc=C["pink"], ec=C["pink_d"], fs=8.6)
    a2 = sub(ax, 126, 10, 32, 62); unit_disk(a2, lw=1.6); Pt = _diamond_points(); Pp = {k: lor_to_poincare(v) for k, v in Pt.items()}
    for a, b in [("Tb", "T"), ("T", "I"), ("Tb", "Ib"), ("Ib", "I")]:
        g = geodesic(Pp[a], Pp[b], 30); a2.plot(g[:, 0], g[:, 1], color=C["gray_d"], lw=1.2)
    for k, col in [("Tb", C["red_d"]), ("T", C["yellow_d"]), ("Ib", C["teal_d"]), ("I", C["blue_d"])]: a2.scatter(*Pp[k], s=30, color=col, zorder=4, ec="white")
    txt(ax, 142, 74.3, "hCE: entailment (4 termini)", fs=8.6, color=C["pink_d"]); txt(ax, 142, 7, "hCC: contrastivo su $(I,T)$ e $(I^{box},T^{box})$", fs=8.2, color=C["blue_d"])
    box(ax, 32, 22, 64, 6, r"$\mathcal{L}=\mathcal{L}_{hCC}+\gamma\,\mathcal{L}_{hCE}$  ($\gamma$ peso scalare)", fc="white", ec=C["gray_d"], fs=9.5)
    save(fig, "fig_hycoclip_pipeline.svg")

# ==================================================================================== FIGURE 9: hCE, configurazione rispettata / violata
def fig_hce():
    K, eta = 1.0, 0.7; fig = mpl_fig(14, 6.2); tab = []
    for k, (kind, ttl) in enumerate([("ok", "configurazione coerente con la gerarchia"), ("bad", "configurazione che viola la gerarchia")]):
        ax = fig.add_subplot(1, 2, k + 1); unit_disk(ax); P = _hce_config(kind)
        for key, col in [("Tb", C["red_d"]), ("T", C["yellow_d"]), ("Ib", C["teal_d"])]:
            Xg, Yg, M = _cone_mask(P[key], K, eta); ax.contourf(Xg, Yg, np.where(M > 0, 1.0, np.nan), levels=[0.5, 1.5], colors=[col], alpha=.28, zorder=3)
        Pp = {a: lor_to_poincare(v) for a, v in P.items()}
        for a, b in [("Tb", "T"), ("T", "I"), ("Tb", "Ib"), ("Ib", "I")]:
            g = geodesic(Pp[a], Pp[b], 30); ax.plot(g[:, 0], g[:, 1], color=C["gray_d"], lw=1.3, zorder=4, ls="-" if kind == "ok" else "--")
        for key, col, lab in [("Tb", C["red_d"], "$T^{box}$"), ("T", C["yellow_d"], "$T$"), ("Ib", C["teal_d"], "$I^{box}$"), ("I", C["blue_d"], "$I$")]:
            ax.scatter(*Pp[key], s=70, color=col, zorder=6, ec="white"); ax.text(Pp[key][0] + _LABOFF[key][0], Pp[key][1] + _LABOFF[key][1], lab, fontsize=11, zorder=7)
        tot, t = hce(P["I"], P["T"], P["Ib"], P["Tb"], 1.0, K, eta); tab.append(tot)
        ax.set_title(ttl + "\n" + rf"$h\mathrm{{CE}}={np.degrees(tot):.1f}^\circ$  ({', '.join(f'{n}: {np.degrees(v):.1f}' for n, v in t.items())})", fontsize=9.2)
        print(f"  [hCE] {kind}: " + ", ".join(f"L*({n.replace('_', ',')})={np.degrees(v):.2f} deg" for n, v in t.items()) + f";  hCE totale = {np.degrees(tot):.2f} deg")
    fig.suptitle(rf"hCE (slide 44): coni scalati da $\eta={eta}$, $K={K}$; ogni termine e' $\max(0,\ \varphi-\eta\,\omega)$", fontsize=13, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_hce.svg")

# ==================================================================================== FIGURE 10: risultati
def fig_results():
    R = RES; S = results_summary()
    fig = mpl_fig(15, 5.6); ax = fig.add_subplot(121); x = np.arange(16); w = 0.4
    dm = np.array(R["zs_meru"]) - np.array(R["zs_clip"]); dh = np.array(R["zs_hyco"]) - np.array(R["zs_clip"])
    ax.bar(x - w / 2, dm, w, color=C["orange_d"], label="MERU $-$ CLIP"); ax.bar(x + w / 2, dh, w, color=C["blue_d"], label="HyCoCLIP $-$ CLIP")
    ax.axhline(0, color=C["ink"], lw=1); ax.set_xticks(x); ax.set_xticklabels(DS, rotation=60, ha="right", fontsize=8.5); ax.set_ylabel("differenza di accuratezza zero-shot [punti %]", fontsize=10)
    ax.legend(fontsize=9.5); ax.grid(alpha=.3, axis="y"); ax.set_title("zero-shot, ViT-B/16 (slide 43)", fontsize=11.5)
    ax = fig.add_subplot(122); x = np.arange(8)
    dm = np.array(R["rt_meru"]) - np.array(R["rt_clip"]); dh = np.array(R["rt_hyco"]) - np.array(R["rt_clip"])
    ax.bar(x - w / 2, dm, w, color=C["orange_d"], label="MERU $-$ CLIP"); ax.bar(x + w / 2, dh, w, color=C["blue_d"], label="HyCoCLIP $-$ CLIP")
    ax.axhline(0, color=C["ink"], lw=1); ax.set_xticks(x); ax.set_xticklabels(R["rt_names"], rotation=40, ha="right", fontsize=9); ax.set_ylabel("differenza [punti %]", fontsize=10)
    ax.legend(fontsize=9.5); ax.grid(alpha=.3, axis="y"); ax.set_title("retrieval, ViT-B/16 (slide 45)", fontsize=11.5)
    w_, t_, l_ = S["zs_hyco_vs_clip"]; w2, t2, l2 = S["zs_hyco_vs_best"]
    print(f"  [risultati] zero-shot B/16, HyCoCLIP contro CLIP: {w_} vittorie, {t_} pareggi, {l_} sconfitte; contro il MIGLIORE tra CLIP e MERU: {w2} vittorie, {t2} pareggio/i ({', '.join(S['zs_ties'])}), {l2} sconfitta/e ({', '.join(S['zs_losses'])})")
    print("  [risultati] accuratezza media sui 16 dataset: " + ", ".join(f"{k}={v:.2f}" for k, v in S["zs_mean"].items()))
    print(f"  [risultati] retrieval B/16 HyCoCLIP vs CLIP: {S['rt_hyco_vs_clip']} (v,p,s); vs MERU: {S['rt_hyco_vs_meru']};  medie testo-retrieval " + ", ".join(f"{k}={v:.2f}" for k, v in S["rt_text_mean"].items()) + ";  medie image-retrieval " + ", ".join(f"{k}={v:.2f}" for k, v in S["rt_img_mean"].items()))
    print(f"  [risultati] MERU vs CLIP (ViT-L/16, retrieval): guadagni {S['L16_gain']}, media {S['L16_mean_gain']:.2f} punti")
    print(f"  [risultati] riduzione relativa di TIE/LCA: S/16 vs CLIP {S['tie_S16_vs_clip']:.1f}% / {S['lca_S16_vs_clip']:.1f}%;  B/16 vs CLIP {S['tie_B16_vs_clip']:.1f}% / {S['lca_B16_vs_clip']:.1f}%;  B/16 vs MERU {S['tie_B16_vs_meru']:.1f}% / {S['lca_B16_vs_meru']:.1f}%")
    fig.suptitle("HyCoCLIP e MERU rispetto a CLIP: guadagni e perdite (dati trascritti dalle slide)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_results.svg")

# ==================================================================================== FIGURE 11: traversal e geodetiche
def fig_traversal():
    fig = mpl_fig(15, 5.3); ax = fig.add_subplot(131); unit_disk(ax); r0 = 0.9
    for th, col in zip((40, 90, 140, 180), PAL):
        a = np.radians(th / 2); A = r0 * np.array([np.cos(-a), np.sin(-a)]) @ np.array([[0, 1], [-1, 0]]).T; B = r0 * np.array([np.cos(a), np.sin(a)]) @ np.array([[0, 1], [-1, 0]]).T
        g = geodesic(A, B, 120); ax.plot(g[:, 0], g[:, 1], color=col, lw=2.2, label=rf"$\theta={th}^\circ$"); ax.scatter([A[0], B[0]], [A[1], B[1]], s=28, color=col, zorder=5)
    ax.scatter(0, 0, s=50, color="k", zorder=6); ax.text(0.04, -0.09, "$O$", fontsize=10); ax.legend(fontsize=8.5, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    ax.set_title("geodetica tra due immagini: si piega verso $O$", fontsize=10.5)
    ax = fig.add_subplot(132); T = traversal_numbers(thetas=tuple(range(10, 181, 10)))
    ax.plot([t[0] for t in T], [t[1] for t in T], "o-", color=C["red_d"], lw=2.4, ms=4); ax.axhline(r0, color=C["blue_d"], lw=1.4, ls="--"); ax.text(12, r0 + 0.02, "raggio degli estremi $0.9$", fontsize=9, color=C["blue_d"])
    ax.set_xlabel(r"separazione angolare $\theta$ [gradi]", fontsize=10.5); ax.set_ylabel("raggio minimo lungo la geodetica", fontsize=10.5); ax.grid(alpha=.3); ax.set_ylim(-0.02, 1.0)
    ax.set_title("passare per concetti piu' generali: raggio $\\to0$ se $\\theta\\to180^\\circ$", fontsize=10.5)
    ax = fig.add_subplot(133); unit_disk(ax); A = np.array([0.6, 0.62]) / np.linalg.norm([0.6, 0.62]) * 0.9
    g = geodesic(A, np.zeros(2), 6); ax.plot(g[:, 0], g[:, 1], color=C["gray_d"], lw=1.5, ls="--", zorder=2)
    labs = ["immagine\nsorgente", "«A typical\npicture of NYC»", "«NYC skyline»", "«skyline»", "«The city»", "ROOT"]
    for k, p in enumerate(g):
        ax.scatter(*p, s=70, color=C["red_d"] if k == 0 else (C["ink"] if k == 5 else C["blue_d"]), zorder=5, ec="white")
        ax.text(p[0] - 0.07, p[1] + 0.06 if k % 2 == 0 else p[1] - 0.12, labs[k], fontsize=7.6, ha="right")
    ax.set_title("traversal sorgente $\\to$ radice: dal particolare al generale (slide 48-49)", fontsize=10.5)
    print("  [traversal] raggio minimo della geodetica tra due punti a raggio 0.9: " + "; ".join(f"theta={t}: {m:.3f} (d={d:.2f})" for t, m, d in traversal_numbers()))
    print("  [traversal] punti equispaziati (distanza iperbolica) sulla geodetica sorgente->O, raggi euclidei: " + ", ".join(f"{np.linalg.norm(p):.3f}" for p in g))
    fig.suptitle("Interpretabilita' dello spazio iperbolico: traversal e geodetiche", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_traversal.svg")

# ==================================================================================== FIGURE 12: mappa dei metodi
def fig_landscape_clip():
    rows = ["CLIP", "MERU", "HyCoCLIP"]; cols = ["spazio e similarita'", "unita' di training", "gerarchia imposta", "loss", "dati nella slide"]
    T = [["sfera: $\\langle u,v\\rangle$ (coseno)", "coppie $(I,T)$", "nessuna", "contrastiva simmetrica (InfoNCE)", "400M coppie web (alt-text)"],
         ["iperboloide: $-d_{\\mathcal{L}}$", "coppie $(I,T)$", "didascalia $\\succ$ immagine", "contrastiva $+$ entailment $L_{entail}$", "RedCaps (didascalie brevi)"],
         ["iperboloide: $-d_{\\mathcal{L}}$", "$(I,T)$ $+$ $(I^{box},T^{box})$", "$T^{box}\\succ T\\succ I$\ne $T^{box}\\succ I^{box}\\succ I$", "hCC $+$ hCE (4 termini)", "GRIT: 20.5M [35.9M con i box]"]]
    fig = plt.figure(figsize=(15, 4.8)); ax = fig.add_axes([0.02, 0.02, 0.96, 0.82]); ax.axis("off")
    colw = [1.0, 2.0, 2.0, 2.6, 2.3, 2.3]; xs = np.cumsum([0] + colw); ax.set_xlim(0, xs[-1]); ax.set_ylim(0, len(rows) + 1)
    for c, t in enumerate(["modello"] + cols): ax.text(xs[c] + colw[c] / 2, len(rows) + .45, t, ha="center", va="center", fontsize=10.5, weight="bold", color=C["blue_d"])
    fam = [C["gray"], C["yellow"], C["blue"]]
    for r, name in enumerate(rows):
        y = len(rows) - 1 - r
        ax.add_patch(Rectangle((0, y + .06), colw[0] - .05, .88, fc=fam[r], ec="white", lw=2)); ax.text(colw[0] / 2, y + .5, name, ha="center", va="center", fontsize=10, weight="bold")
        for c in range(5):
            ax.add_patch(Rectangle((xs[c + 1], y + .06), colw[c + 1] - .05, .88, fc="white", ec="#cfd8dc", lw=1.2)); ax.text(xs[c + 1] + colw[c + 1] / 2 - .02, y + .5, T[r][c], ha="center", va="center", fontsize=8.6)
    fig.suptitle("Mappa dei modelli della lezione: CLIP $\\to$ MERU $\\to$ HyCoCLIP", fontsize=14, weight="bold", y=0.97)
    save(fig, "fig_landscape_clip.svg")


if __name__ == "__main__":
    print("Genero le figure della nota 8 (Hyperbolic Image-Text Alignment):")
    fig_clip_objective(); fig_clip_zeroshot(); fig_clip_scale(); fig_lorentz_model(); fig_meru_arch(); fig_entailment_lorentz()
    fig_partial_order(); fig_hycoclip_pipeline(); fig_hce(); fig_results(); fig_traversal(); fig_landscape_clip()
