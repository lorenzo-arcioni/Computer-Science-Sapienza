#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
genera_figure_hyperbolic.py
---------------------------
Genera TUTTE le figure SVG usate nella nota 7 (Hyperbolic Deep Learning).
Uso:   python3 genera_figure_hyperbolic.py
       (scrive i file .svg nella STESSA cartella dello script e stampa i numeri calcolati)
Dipendenze: numpy, matplotlib.

Formule in sintassi LaTeX ($...$) rese da matplotlib con il font Computer Modern (mathtext):
nessuna installazione di TeX. Comandi non supportati da mathtext (\\big, \\text, \\operatorname) sono evitati.

Tutta la geometria (somma di Mobius, mappe exp/log, distanza di Poincare, geodetiche, MLR iperbolica,
coni di entailment, gradiente di HYSP, RSGD) e' implementata qui con le formule delle slide e le figure
sono CALCOLATE, non disegnate a mano. Curvatura c=1 salvo dove indicato.
"""
import os, itertools, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
from matplotlib.colors import LinearSegmentedColormap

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

def snowflake(ax, x, y, s=2.0):   # simbolo "congelato" (pesi fissi)
    txt(ax, x, y, r"$\ast$", fs=26, color=C["blue_d"])


# ==================================================================================== GEOMETRIA DI POINCARE (c generico, default 1)
EPS = 1e-9
def nrm(x, keep=True): return np.linalg.norm(x, axis=-1, keepdims=keep)

def mobius_add(x, y, c=1.0):
    xy = (x * y).sum(-1, keepdims=True); x2 = (x * x).sum(-1, keepdims=True); y2 = (y * y).sum(-1, keepdims=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    return num / (1 + 2 * c * xy + c ** 2 * x2 * y2)

def mobius_scalar(r, x, c=1.0):
    n = np.maximum(nrm(x), EPS); sc = np.sqrt(c)
    return np.tanh(r * np.arctanh(np.minimum(sc * n, 1 - 1e-12))) * x / (sc * n)

def lam(x, c=1.0): return 2.0 / (1 - c * (x * x).sum(-1, keepdims=True))      # fattore conforme

def expmap(x, v, c=1.0):
    n = np.maximum(nrm(v), EPS); sc = np.sqrt(c)
    return mobius_add(x, np.tanh(sc * lam(x, c) * n / 2) * v / (sc * n), c)

def logmap(x, y, c=1.0):
    w = mobius_add(-x, y, c); n = np.maximum(nrm(w), EPS); sc = np.sqrt(c)
    return (2 / (sc * lam(x, c))) * np.arctanh(np.minimum(sc * n, 1 - 1e-12)) * w / n

def exp0(v, c=1.0):
    n = np.maximum(nrm(v), EPS); sc = np.sqrt(c); return np.tanh(sc * n) * v / (sc * n)

def log0(x, c=1.0):
    n = np.maximum(nrm(x), EPS); sc = np.sqrt(c); return np.arctanh(np.minimum(sc * n, 1 - 1e-12)) * x / (sc * n)

def dist(u, v):
    """Distanza di Poincare (c=1): arcosh(1 + 2||u-v||^2 / ((1-||u||^2)(1-||v||^2)))."""
    d2 = ((u - v) ** 2).sum(-1); a = 1 - (u ** 2).sum(-1); b = 1 - (v ** 2).sum(-1)
    return np.arccosh(1 + 2 * d2 / (a * b))

def geodesic(u, v, n=60):
    """Punti della geodetica u -> v: u (+) (t (x) ((-u) (+) v)), t in [0,1]."""
    u = np.asarray(u, float); v = np.asarray(v, float); w = mobius_add(-u, v)
    return np.array([mobius_add(u, mobius_scalar(t, w)) for t in np.linspace(0, 1, n)])

def unit_disk(ax, lw=2.0, fc="#fbfcff", ec=None):
    ax.add_patch(Circle((0, 0), 1, fc=fc, ec=ec or C["gray_d"], lw=lw, zorder=1))
    ax.set_xlim(-1.06, 1.06); ax.set_ylim(-1.06, 1.06); ax.set_aspect("equal"); ax.axis("off")

def hyp_circle(d, rho, ang=0.0):
    """Cerchio di raggio IPERBOLICO rho centrato a distanza iperbolica d dall'origine: (centro, raggio) euclidei."""
    if d <= 1e-9: return np.array([0.0, 0.0]), np.tanh(rho / 2)
    r1, r2 = np.tanh(max(d - rho, 0) / 2) if d > rho else None, np.tanh((d + rho) / 2)
    if d <= rho: r1 = -np.tanh((rho - d) / 2)
    cen = (r1 + r2) / 2; return cen * np.array([np.cos(ang), np.sin(ang)]), (r2 - r1) / 2

def mpl_fig(w, h): return plt.figure(figsize=(w, h))

def softmax(z, axis=-1):
    z = z - np.max(z, axis=axis, keepdims=True); e = np.exp(z); return e / e.sum(axis=axis, keepdims=True)


# ==================================================================================== FIGURE 1
def fig_exponential_growth():
    fig = mpl_fig(13, 4.8)
    r = np.linspace(0, 5, 300)
    ax = fig.add_subplot(131)
    ax.plot(r, 2 * np.pi * r, color=C["blue_d"], lw=2.6, label=r"euclideo: $2\pi r$")
    ax.plot(r, 2 * np.pi * np.sinh(r), color=C["red_d"], lw=2.6, label=r"iperbolico: $2\pi\sinh r$")
    ax.set_ylim(0, 400); ax.set_xlabel("raggio $r$", fontsize=11); ax.set_ylabel("circonferenza", fontsize=11); ax.legend(fontsize=10); ax.grid(alpha=.3)
    ax.set_title("circonferenza: lineare vs esponenziale", fontsize=11)
    ax = fig.add_subplot(132)
    ax.plot(r, np.pi * r ** 2, color=C["blue_d"], lw=2.6, label=r"euclideo: $\pi r^2$")
    ax.plot(r, 2 * np.pi * (np.cosh(r) - 1), color=C["red_d"], lw=2.6, label=r"iperbolico: $2\pi(\cosh r-1)$")
    ax.set_ylim(0, 500); ax.set_xlabel("raggio $r$", fontsize=11); ax.set_ylabel("area del disco", fontsize=11); ax.legend(fontsize=10); ax.grid(alpha=.3)
    ax.set_title("area: quadratica vs esponenziale", fontsize=11)
    ax = fig.add_subplot(133); k = np.arange(0, 9); ax.bar(k, 2.0 ** k, color=C["green_d"], alpha=.85)
    ax.set_xlabel("profondita' $k$ nell'albero binario", fontsize=11); ax.set_ylabel("nodi a profondita' $k$: $2^k$", fontsize=11); ax.grid(alpha=.3, axis="y")
    ax.set_title("una gerarchia cresce come l'area iperbolica", fontsize=11)
    fig.suptitle("Gerarchie e geometria: crescita esponenziale (slide 5-6; curvatura $-1$)", fontsize=14, weight="bold", y=1.0)
    for rr in (1, 3, 5): print(f"  [crescita] r={rr}: circonferenza eucl {2*np.pi*rr:.1f} vs iperb {2*np.pi*np.sinh(rr):.1f}  (rapporto {np.sinh(rr)/rr:.2f})")
    fig.tight_layout(); save(fig, "fig_exponential_growth.svg")

# ==================================================================================== FIGURE 2
def _build_tree(D):
    nodes = [(0, 0.0, 2 * np.pi, -1)]           # (depth, a0, a1, parent)
    ang = [0.0]; dep = [0]; par = [-1]; idx = [0]
    sector = {0: (0.0, 2 * np.pi)}
    for i in range(10 ** 6):
        if i >= len(dep): break
        if dep[i] >= D: continue
        a0, a1 = sector[i]; m = (a0 + a1) / 2
        for ch, (b0, b1) in enumerate([(a0, m), (m, a1)]):
            j = len(dep); dep.append(dep[i] + 1); par.append(i); sector[j] = (b0, b1); ang.append((b0 + b1) / 2)
    return np.array(dep), np.array(par), np.array(ang)

def _tree_dist(par, dep):
    n = len(par); T = np.zeros((n, n), int)
    anc = []
    for i in range(n):
        a = [i]
        while par[a[-1]] >= 0: a.append(par[a[-1]])
        anc.append(a)
    for i in range(n):
        for j in range(i + 1, n):
            sa = set(anc[i]); l = next(x for x in anc[j] if x in sa)
            T[i, j] = T[j, i] = dep[i] + dep[j] - 2 * dep[l]
    return T

def _distortion(P, T, hyp):
    n = len(P); r = []
    for i in range(n):
        for j in range(i + 1, n):
            d = dist(P[i], P[j]) if hyp else np.linalg.norm(P[i] - P[j]); r.append(d / T[i, j])
    r = np.array(r); return r.max() / r.min()

def fig_tree_embedding():
    D = 6; dep, par, ang = _build_tree(D); T = _tree_dist(par, dep)
    n = len(dep)
    def pos_h(s): return np.stack([np.tanh(dep * s / 2) * np.cos(ang), np.tanh(dep * s / 2) * np.sin(ang)], 1)
    def pos_e(s): return np.stack([dep * s * np.cos(ang), dep * s * np.sin(ang)], 1)
    ss = np.linspace(0.4, 4.0, 37); dh = [_distortion(pos_h(s), T, True) for s in ss]; sbest = ss[int(np.argmin(dh))]
    de = _distortion(pos_e(1.0), T, False)
    print(f"  [albero] albero binario profondita' {D}: {n} nodi; distorsione (max/min del rapporto d_emb/d_albero): euclideo 2D = {de:.2f},  iperbolico (s={sbest:.2f}) = {min(dh):.2f}")
    fig = mpl_fig(14, 5.6)
    ax = fig.add_subplot(131); Pe = pos_e(1.0); ax.set_aspect("equal"); ax.axis("off")
    for i in range(1, n): ax.plot([Pe[par[i], 0], Pe[i, 0]], [Pe[par[i], 1], Pe[i, 1]], color=C["gray_d"], lw=.8)
    ax.scatter(Pe[:, 0], Pe[:, 1], s=14, c=dep, cmap="viridis", zorder=3); ax.set_title(rf"Euclideo 2D: distorsione $={de:.1f}$", fontsize=11.5)
    ax = fig.add_subplot(132); ph = pos_h(sbest); unit_disk(ax)
    for i in range(1, n):
        g = geodesic(ph[par[i]], ph[i], 25); ax.plot(g[:, 0], g[:, 1], color=C["gray_d"], lw=.9, zorder=2)
    ax.scatter(ph[:, 0], ph[:, 1], s=14, c=dep, cmap="viridis", zorder=3); ax.set_title(rf"Poincare: distorsione $={min(dh):.2f}$", fontsize=11.5)
    ax = fig.add_subplot(133); ax.plot(ss, dh, color=C["red_d"], lw=2.6, label="iperbolico (al variare del passo $s$)")
    ax.axhline(de, color=C["blue_d"], lw=2.6, label="euclideo (indipendente dalla scala)"); ax.set_yscale("log")
    ax.set_xlabel(r"passo radiale iperbolico $s$ (lungh. di ogni arco)", fontsize=10); ax.set_ylabel(r"distorsione $\max/\min\ (d_{emb}/d_{albero})$", fontsize=10)
    ax.legend(fontsize=9); ax.grid(alpha=.3, which="both"); ax.set_title("un albero entra con poca distorsione", fontsize=11.5)
    fig.suptitle(rf"Incorporare un albero binario ({n} nodi) in due dimensioni (slide 5-6, 20)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_tree_embedding.svg")

# ==================================================================================== FIGURE 3
def fig_curvature_models():
    fig = mpl_fig(14.5, 5.2)
    ax = fig.add_subplot(131); A = np.linspace(0, 3.0, 200)
    ax.plot(A, np.degrees(np.pi + A), color=C["red_d"], lw=2.6, label=r"$K=+1$ sfera: $\pi+A$")
    ax.plot(A, np.full_like(A, 180), color=C["gray_d"], lw=2.6, label=r"$K=0$ piano: $\pi$")
    ax.plot(A, np.degrees(np.pi - np.minimum(A, np.pi)), color=C["blue_d"], lw=2.6, label=r"$K=-1$ iperbolico: $\pi-A$")
    ax.set_xlabel("area del triangolo $A$", fontsize=11); ax.set_ylabel(r"$\alpha+\beta+\gamma$  [gradi]", fontsize=11); ax.legend(fontsize=9.5); ax.grid(alpha=.3)
    ax.set_title(r"somma degli angoli $=\pi+K\cdot A$ (Gauss-Bonnet)", fontsize=11)
    # iperboloide
    ax = fig.add_subplot(132, projection="3d")
    u = np.linspace(0, 2 * np.pi, 48); rr = np.linspace(0, 1.8, 24); U, R = np.meshgrid(u, rr)
    X, Y, Z = np.sinh(R) * np.cos(U), np.sinh(R) * np.sin(U), np.cosh(R)
    ax.plot_surface(X, Y, Z, color=C["blue"], alpha=.55, edgecolor=C["blue_d"], lw=.25)
    th = np.linspace(0, 2 * np.pi, 80); ax.plot(np.cos(th), np.sin(th), 0 * th, color=C["gray_d"], lw=2)
    for ang in (0.5, 2.0, 3.8):
        rh = 1.4; P = np.array([np.sinh(rh) * np.cos(ang), np.sinh(rh) * np.sin(ang), np.cosh(rh)])
        p = P[:2] / (1 + P[2])
        ax.plot([P[0], 0], [P[1], 0], [P[2], -1], color=C["red_d"], lw=1.2, ls=":"); ax.scatter([P[0]], [P[1]], [P[2]], color=C["red_d"], s=25); ax.scatter([p[0]], [p[1]], [0], color=C["green_d"], s=25)
    ax.scatter([0], [0], [-1], color="k", s=25); ax.set_title(r"iperboloide $\mathcal{H}^n:\ x_1^2+\dots+x_n^2-x_{n+1}^2=-1$" "\n" r"$\mathcal{H}^n\subset\mathbb{R}^{n+1}$ e proiezione sul disco", fontsize=10.5)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_zlabel("$x_3$"); ax.view_init(elev=20, azim=-60)
    ax = fig.add_subplot(133); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    rows = [("Poincare\n(ball)", "conforme", "numericamente instabile"), ("Beltrami-Klein", "rette diritte", "angoli non preservati"),
            ("Semipiano di\nPoincare", "conforme", "difficile da visualizzare"), ("Iperboloide\n(Lorentz)", "numericamente stabile", "difficile da interpretare")]
    ax.text(.5, .95, "Quattro modelli (slide 25-26)", ha="center", fontsize=11.5, weight="bold")
    ax.text(.60, .85, "pro", ha="center", fontsize=10, color=C["green_d"], weight="bold"); ax.text(.86, .85, "contro", ha="center", fontsize=10, color=C["red_d"], weight="bold")
    for k, (a, b, c_) in enumerate(rows):
        y = .70 - k * .19
        ax.add_patch(Rectangle((0, y - .07), 1, .15, fc=C["gray"] if k % 2 == 0 else "white", ec="none"))
        ax.text(.01, y, a, fontsize=8.6, va="center", weight="bold"); ax.text(.60, y, b.replace(" ", "\n", 1), fontsize=7.8, va="center", ha="center"); ax.text(.86, y, c_.replace(" ", "\n", 1), fontsize=7.8, va="center", ha="center")
    ax.text(.5, .02, r"proiezione: $p=\dfrac{(x_1,\dots,x_n)}{1+x_{n+1}}$ (iperboloide $\to$ palla di Poincare)", ha="center", fontsize=9.5, color=C["gray_d"])
    fig.suptitle("Curvatura e modelli dello spazio iperbolico (slide 22-26)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_curvature_models.svg")
    # verifica: punto dell'iperboloide -> palla -> dist coincide con arcosh(-<x,y>_L)
    a1, a2 = 0.5, 2.0; P = np.array([np.sinh(1.4) * np.cos(a1), np.sinh(1.4) * np.sin(a1), np.cosh(1.4)]); Q = np.array([np.sinh(0.7) * np.cos(a2), np.sinh(0.7) * np.sin(a2), np.cosh(0.7)])
    dL = np.arccosh(-(P[0] * Q[0] + P[1] * Q[1] - P[2] * Q[2])); dB = dist(P[:2] / (1 + P[2]), Q[:2] / (1 + Q[2]))
    print(f"  [modelli] distanza sull'iperboloide arcosh(-<x,y>_L) = {dL:.6f};  stessa distanza nella palla di Poincare = {dB:.6f}")

# ==================================================================================== FIGURE 4
def fig_poincare_disk():
    fig = mpl_fig(14, 6.2)
    ax = fig.add_subplot(121); unit_disk(ax)
    rng = np.random.default_rng(3)
    # geodetiche: diametri e archi ortogonali al bordo
    for a in np.linspace(0, np.pi, 4, endpoint=False): ax.plot([-np.cos(a), np.cos(a)], [-np.sin(a), np.sin(a)], color=C["blue_d"], lw=1.4)
    pts = [(0.75, 0.35), (-0.7, 0.55), (0.1, -0.8), (-0.5, -0.5), (0.8, -0.3), (0.0, 0.7), (-0.85, -0.05)]
    pts = np.array(pts)
    for i, j in [(0, 1), (1, 3), (3, 2), (2, 4), (4, 0), (5, 6), (0, 5), (6, 3)]:
        g = geodesic(pts[i], pts[j], 60); ax.plot(g[:, 0], g[:, 1], color=C["red_d"], lw=1.8)
    ax.scatter(pts[:, 0], pts[:, 1], s=40, color=C["ink"], zorder=4)
    ax.set_title("geodetiche: diametri (blu) e archi ortogonali al bordo (rosso)", fontsize=11)
    ax = fig.add_subplot(122); unit_disk(ax); rho = 0.55; rings = [0, 1.35, 2.7, 4.0]
    rows = []
    for k, d in enumerate(rings):
        n = 1 if d == 0 else max(4, int(np.floor(2 * np.pi * np.sinh(d) / (2.3 * rho))))
        for m in range(n):
            ang = 2 * np.pi * m / n + 0.4 * k; cen, rad = hyp_circle(d, rho, ang)
            ax.add_patch(Circle(cen, rad, fc=PAL[k % len(PAL)], ec="white", lw=.8, alpha=.55, zorder=2))
        cen, rad = hyp_circle(d, rho, 0.0); rows.append((d, rad, n))
    ax.set_title(r"cerchi di EGUALE raggio iperbolico $\rho=%.2f$ (Escher, slide 35)" % rho, fontsize=11)
    print("  [disco] cerchi di eguale raggio iperbolico rho=%.2f: " % rho + "; ".join(f"d={d:.2f}: raggio euclideo {r:.3f} ({n} cerchi)" for d, r, n in rows))
    fig.suptitle("Il modello a palla di Poincare: geodetiche e volume che cresce verso il bordo", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_poincare_disk.svg")

# ==================================================================================== FIGURE 5
def fig_poincare_distance():
    fig = mpl_fig(14, 5.0)
    ax = fig.add_subplot(121); x = np.linspace(0, 0.999, 500)
    dh = np.arccosh(1 + 2 * x ** 2 / (1 - x ** 2))
    ax.plot(x, x, color=C["red_d"], lw=2.6, label="distanza euclidea"); ax.plot(x, dh, color=C["blue_d"], lw=2.6, label="distanza iperbolica $d_{\\mathbb{D}}(0,x)=2\\,\\mathrm{artanh}\\|x\\|$")
    ax.set_ylim(0, 12); ax.set_xlabel(r"$\|x\|$ (raggio euclideo del punto)", fontsize=11); ax.set_ylabel("distanza dall'origine", fontsize=11); ax.legend(fontsize=9.5, loc="upper left"); ax.grid(alpha=.3)
    ax.set_title("Esplode verso il bordo (slide 34)", fontsize=11.5)
    chk = max(abs(dh - 2 * np.arctanh(x)))
    vals = {xx: float(2 * np.arctanh(xx)) for xx in (0.5, 0.9, 0.99, 0.999)}
    print("  [distanza] d(0,x)=2 artanh|x|: " + ", ".join(f"|x|={k}: {v:.3f}" for k, v in vals.items()) + f";  max|arcosh(...)-2artanh| = {chk:.1e}")
    ax = fig.add_subplot(122); unit_disk(ax)
    pairs = [((0.0, 0.0), (0.1, 0.0)), ((0.5, -0.5), (0.6, -0.5)), ((0.78, 0.0), (0.88, 0.0)), ((0.88, 0.40), (0.98, 0.40))]
    pairs = [((-0.05, 0.55), (0.05, 0.55)), ((0.45, 0.0), (0.55, 0.0)), ((-0.45, -0.55), (-0.45 + 0.1, -0.55)), ((0.0, -0.9), (0.1, -0.9))]
    for p, q in pairs:
        p = np.array(p); q = np.array(q); d = dist(p, q); g = geodesic(p, q, 20)
        ax.plot(g[:, 0], g[:, 1], color=C["orange_d"], lw=3); ax.scatter([p[0], q[0]], [p[1], q[1]], s=28, color=C["ink"], zorder=4)
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.07, rf"$d_{{\mathbb{{D}}}}={d:.2f}$", ha="center", fontsize=9.5, color=C["orange_d"])
        print(f"  [distanza] coppia a distanza euclidea 0.100 a raggio {np.linalg.norm((p+q)/2):.2f}: d_H = {d:.3f}")
    ax.set_title(r"stessa distanza euclidea $0.10$: distanza iperbolica sempre piu' grande", fontsize=11)
    fig.suptitle(r"$d_{\mathbb{D}}(u,v)=\mathrm{arcosh}\left(1+2\,\dfrac{\|u-v\|^2}{(1-\|u\|^2)(1-\|v\|^2)}\right)$", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.9]); save(fig, "fig_poincare_distance.svg")

# ==================================================================================== FIGURE 6
def fig_mobius():
    fig = mpl_fig(14, 5.6)
    ax = fig.add_subplot(121); unit_disk(ax)
    a = np.array([0.5, 0.0]); b = np.array([0.0, 0.5]); ab = mobius_add(a, b); ba = mobius_add(b, a); o = np.zeros(2)
    print(f"  [Mobius] a=(0.5,0), b=(0,0.5): a(+)b={np.round(ab,4)},  b(+)a={np.round(ba,4)}  (somma euclidea {a+b})  -> non commutativa")
    for (p, q, col) in [(o, a, C["blue_d"]), (a, ab, C["blue_d"]), (o, b, C["orange_d"]), (b, ba, C["orange_d"])]:
        g = geodesic(p, q, 40); ax.plot(g[:, 0], g[:, 1], color=col, lw=2.4)
    ax.scatter(*zip(o, a, b, ab, ba), s=40, color=C["ink"], zorder=4)
    for p, s, off in [(a, "$a$", (0.04, -0.07)), (b, "$b$", (-0.1, 0.02)), (ab, r"$a\oplus b$", (0.05, 0.02)), (ba, r"$b\oplus a$", (-0.28, 0.03))]:
        ax.text(p[0] + off[0], p[1] + off[1], s, fontsize=11)
    ax.plot([a[0] + b[0]], [a[1] + b[1]], "x", color=C["gray_d"], ms=9); ax.text(0.5, 0.52, "somma euclidea", fontsize=8, color=C["gray_d"], ha="left")
    ax.set_title(r"$a\oplus_c b\neq b\oplus_c a$: il «parallelogramma» non si chiude (slide 28-29)", fontsize=10.5)
    ax = fig.add_subplot(122); unit_disk(ax)
    x = np.array([0.5, 0.0])
    for k, (r_, col) in enumerate(zip([0.25, 0.5, 1, 2, 3], PAL)):
        p = mobius_scalar(r_, x); ax.scatter([p[0]], [p[1]], s=55, color=col, zorder=4); ax.text(p[0], p[1] + (0.07 if k % 2 == 0 else -0.1), rf"$r={r_}$", ha="center", fontsize=9, color=col)
    ax.plot([0, 1], [0, 0], color=C["gray_d"], lw=1.4)
    ax.set_title(r"$r\otimes_c x=\tanh(r\,\mathrm{artanh}\|x\|)\,x/\|x\|$ (slide 28)", fontsize=10.5)
    sc = [float(mobius_scalar(r_, x)[0]) for r_ in (0.25, 0.5, 1, 2, 3)]
    print("  [Mobius] r (x) x con |x|=0.5: " + ", ".join(f"r={r_}: {v:.4f}" for r_, v in zip((0.25, 0.5, 1, 2, 3), sc)))
    xx = np.array([0.1, 0.3]); yy = np.array([-0.4, 0.5]); aa = np.array([0.6, -0.1])
    print(f"  [Mobius] isometria: d(x,y) = {dist(xx,yy):.6f},  d(a(+)x, a(+)y) = {dist(mobius_add(aa,xx), mobius_add(aa,yy)):.6f}")
    fig.suptitle("Gyrovector space di Ungar: la somma di Mobius sostituisce la somma tra vettori", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_mobius.svg")

# ==================================================================================== FIGURE 7
def fig_exp_log():
    fig = mpl_fig(14.5, 5.2)
    ax = fig.add_subplot(131); ax.set_aspect("equal"); ax.set_xlim(-5.4, 5.4); ax.set_ylim(-5.4, 5.4); ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 200); rhos = [1, 2, 3, 4, 5]
    for rho, col in zip(rhos, PAL): ax.plot(rho * np.cos(th), rho * np.sin(th), color=col, lw=1.8)
    for a in np.linspace(0, 2 * np.pi, 9)[:-1]: ax.plot([0, 5.4 * np.cos(a)], [0, 5.4 * np.sin(a)], color=C["gray_d"], lw=.8, ls=":")
    ax.set_title(r"spazio tangente in $0$ (euclideo): $\tilde x\in T_0\mathbb{D}$", fontsize=11)
    ax = fig.add_subplot(132); unit_disk(ax)
    for rho, col in zip(rhos, PAL): ax.plot(np.tanh(rho) * np.cos(th), np.tanh(rho) * np.sin(th), color=col, lw=1.8, label=rf"$\|\tilde x\|={rho}\to{np.tanh(rho):.4f}$")
    for a in np.linspace(0, 2 * np.pi, 9)[:-1]: ax.plot([0, np.cos(a)], [0, np.sin(a)], color=C["gray_d"], lw=.8, ls=":")
    ax.set_title(r"$\tilde h=\mathrm{Exp}_0^c(\tilde x)=\tanh(\sqrt{c}\|\tilde x\|)\dfrac{\tilde x}{\sqrt{c}\|\tilde x\|}$,  $c=1$", fontsize=10.5)
    ax.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    print("  [expmap] tanh(rho): " + ", ".join(f"{rho}: {np.tanh(rho):.5f}" for rho in rhos))
    ax = fig.add_subplot(133); n = np.linspace(0, 6, 400)
    for c, col in zip([0.25, 1.0, 4.0], [C["green_d"], C["blue_d"], C["red_d"]]):
        ax.plot(n, np.tanh(np.sqrt(c) * n) / np.sqrt(c), color=col, lw=2.6, label=rf"$c={c}$: raggio della palla $1/\sqrt{{c}}={1/np.sqrt(c):.1f}$"); ax.axhline(1 / np.sqrt(c), color=col, lw=.8, ls=":")
    ax.set_xlabel(r"$\|\tilde x\|$ nello spazio tangente", fontsize=11); ax.set_ylabel(r"$\|\mathrm{Exp}_0^c(\tilde x)\|$", fontsize=11); ax.legend(fontsize=8.5, loc="center right"); ax.grid(alpha=.3)
    ax.set_title("curvatura $-c$: la palla ha raggio $1/\\sqrt{c}$ e satura", fontsize=11)
    fig.suptitle("Mappa esponenziale: dallo spazio tangente (euclideo) alla varieta'; la mappa logaritmica fa l'inverso (slide 31-37)", fontsize=13, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_exp_log.svg")

# ==================================================================================== MLR iperbolica (slide 40-42)
def hyp_mlr_logits(X, P, A, c=1.0):
    """logit_k = lambda_{p_k} ||a_k|| asinh( 2 <(-p_k)(+)x, a_k> / ((1-||(-p_k)(+)x||^2) ||a_k||) )   (c=1)"""
    out = []
    for p, a in zip(P, A):
        z = mobius_add(-p, X, c); na = np.linalg.norm(a)
        arg = 2 * (z * a).sum(-1) / ((1 - (z * z).sum(-1)) * na)
        out.append(lam(p, c).item() * na * np.arcsinh(arg))
    return np.stack(out, -1)

def gyroplane(p, a, smax=8, n=200):
    """Gyropiano (iperpiano): geodetica per p ortogonale ad a: Exp_p(s w), w perpendicolare ad a."""
    w = np.array([-a[1], a[0]]) / np.linalg.norm(a); s = np.linspace(-smax, smax, n)[:, None]
    return np.array([expmap(p, si * w) for si in s])

_P4 = np.array([[0.55 * np.cos(t), 0.55 * np.sin(t)] for t in np.radians([45, 135, 225, 315])])
_A4 = np.array([[np.cos(t), np.sin(t)] for t in np.radians([45, 135, 225, 315])])

# ==================================================================================== FIGURE 8
def fig_hyp_mlr():
    fig = mpl_fig(14, 6.4); n = 360
    xs = np.linspace(-1.05, 1.05, n); XX, YY = np.meshgrid(xs, xs); X = np.stack([XX, YY], -1); inside = (XX ** 2 + YY ** 2) < 1
    cols = [C["blue"], C["orange"], C["green"], C["purple"]]; cmap = LinearSegmentedColormap.from_list("c4", cols, N=4)
    # euclideo: logit = <a_k,x> - b_k
    b = np.array([0.35, 0.35, 0.35, 0.35]); Le = np.stack([X @ _A4[k] - b[k] for k in range(4)], -1); Re = Le.argmax(-1).astype(float); Re[~inside] = np.nan
    ax = fig.add_subplot(121); unit_disk(ax); ax.imshow(Re, extent=(-1.05, 1.05, -1.05, 1.05), origin="lower", cmap=cmap, vmin=-.5, vmax=3.5, alpha=.9, zorder=2)
    ax.add_patch(Circle((0, 0), 1, fc="none", ec=C["gray_d"], lw=2, zorder=5))
    for k in range(4):
        pt = _A4[k] * b[k] / (np.linalg.norm(_A4[k]) ** 2); w = np.array([-_A4[k][1], _A4[k][0]]); L = np.array([pt + t * w for t in np.linspace(-1.5, 1.5, 2)])
        ln, = ax.plot(L[:, 0], L[:, 1], color="k", lw=1.3, zorder=3); ln.set_clip_path(Circle((0, 0), 1, transform=ax.transData))
    ax.set_title("MLR euclidea: colori = argmax dei logit;\nrette $\\langle a_k,x\\rangle-b_k=0$ (distanza con segno $=0$)", fontsize=11)
    Lh = hyp_mlr_logits(X, _P4, _A4); Rh = Lh.argmax(-1).astype(float); Rh[~inside] = np.nan
    ax = fig.add_subplot(122); unit_disk(ax); ax.imshow(Rh, extent=(-1.05, 1.05, -1.05, 1.05), origin="lower", cmap=cmap, vmin=-.5, vmax=3.5, alpha=.9, zorder=2)
    ax.add_patch(Circle((0, 0), 1, fc="none", ec=C["gray_d"], lw=2, zorder=5))
    for k in range(4):
        g = gyroplane(_P4[k], _A4[k]); ax.plot(g[:, 0], g[:, 1], color="k", lw=1.3, zorder=3); ax.scatter([_P4[k, 0]], [_P4[k, 1]], s=35, color="k", zorder=4)
        ax.annotate("", xy=_P4[k] + 0.18 * _A4[k], xytext=_P4[k], arrowprops=dict(arrowstyle="-|>", color=C["red_d"], lw=1.8), zorder=6)
    ax.set_title("MLR iperbolica: colori = argmax dei logit;\ngyropiani = geodetiche per $p_k$, $\\perp a_k$ (distanza con segno $=0$)", fontsize=11)
    xq = np.array([0.2, 0.1]); lg = hyp_mlr_logits(xq, _P4, _A4)
    print(f"  [MLR iperbolica] logit nel punto x=(0.2,0.1): {np.round(lg,3)}  -> p={np.round(softmax(lg),3)}")
    pk = _P4[0]; ak = _A4[0]; z = mobius_add(-pk, xq); dd = np.arcsinh(2 * (z * ak).sum() / ((1 - (z * z).sum()) * np.linalg.norm(ak)))
    print(f"  [MLR iperbolica] distanza con segno di x dal gyropiano 0 = {dd:.4f};  logit = lambda_p ||a|| * dist = {lam(pk).item()*dd:.4f}")
    fig.suptitle("Dalla regressione logistica multinomiale euclidea a quella iperbolica (Ganea et al., 2018; slide 40-42)", fontsize=13, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_hyp_mlr.svg")

# ==================================================================================== FIGURE 9
def fig_hnn_layers():
    fig, ax = canvas(150, 92, "Layer di una rete iperbolica: HNN (Ganea) e HNN++ (Shimizu)")
    # pipeline in alto
    box(ax, 3, 66, 22, 14, "Backbone\neuclideo $f_\\theta$", fc=C["blue"], ec=C["blue_d"], fs=10.5)
    box(ax, 32, 66, 18, 14, r"$\mathrm{Exp}_0^c$", fc=C["yellow"], ec=C["yellow_d"], fs=12); box(ax, 57, 62, 52, 22, "", fc="#f7fbff", ec=C["blue_d"], lw=1.2, ls="--")
    for k, (lbl, x0) in enumerate([("lineare\n$\\mathbb{D}$", 60), ("attivaz.\n$f^{\\otimes_c}$", 76), ("conv\n$\\beta$-concat", 92)]):
        box(ax, x0, 66, 14, 14, lbl, fc=C["green"], ec=C["green_d"], fs=8.6)
    for a_, b_ in [(25, 32), (50, 57), (74, 76), (90, 92), (106, 116)]: arrow(ax, (a_, 73), (b_, 73))
    box(ax, 116, 66, 31, 14, "MLR iperbolica\n(logit = dist. a gyropiani)", fc=C["orange"], ec=C["orange_d"], fs=8.8)
    txt(ax, 83, 59.3, "spazio di Poincare $\\mathbb{D}_c^n$", fs=9.5, color=C["blue_d"]); txt(ax, 15, 62.5, "spazio euclideo", fs=9, color=C["gray_d"])
    # formule
    forms = [("Layer lineare (slide 43)", r"$y=\mathrm{Exp}_0^c\!\left(A\,\mathrm{Log}_0^c(x)\right)\oplus_c b$", "matrice nel tangente in 0, poi bias con somma di Mobius"),
             ("Attivazione (slide 44)", r"$f^{\otimes_c}(x)=\mathrm{Exp}_0^c\!\left(f\left(\mathrm{Log}_0^c(x)\right)\right)$", "applicata nel tangente in 0: non usa la geometria"),
             ("$\\beta$-concatenazione (slide 45-46)", r"$x_i\mapsto v_i=\mathrm{Log}_0^c(x_i)$;  $v=\left(\beta_n\beta_{n_1}^{-1}v_1^{\top},\dots,\beta_n\beta_{n_N}^{-1}v_N^{\top}\right)^{\top}$;  $y=\mathrm{Exp}_0^c(v)$", "mantiene la media delle norme degli ingressi")]
    for k, (t_, f_, n_) in enumerate(forms):
        y = 51 - k * 14.5; box(ax, 3, y - 5.5, 144, 12.5, "", fc="#fffdf2", ec=C["yellow_d"], lw=1.0)
        txt(ax, 6, y + 3, t_, fs=9.5, weight="bold", color=C["yellow_d"], ha="left"); txt(ax, 82, y + 0.3, f_, fs=11.5); txt(ax, 6, y - 2.9, n_, fs=8.3, color=C["gray_d"], ha="left")
    box(ax, 3, 3, 144, 11, "", fc=C["gray"], ec=C["gray_d"], lw=1.0)
    txt(ax, 75, 10, r"Poincare ResNet (slide 47): lineare/conv $\to$ versioni HNN++;  batch-norm $\to$ versione di Lou et al.;  skip-connection $\to$ somma di Mobius", fs=9.3)
    txt(ax, 75, 5.2, r"libreria: HypLL (pip install hypll)", fs=9, color=C["gray_d"])
    save(fig, "fig_hnn_layers.svg")
    # esempio numerico
    x = np.array([0.3, 0.4]); A = np.array([[1.5, 0.0], [0.0, 0.5]]); bb = np.array([0.2, -0.1])
    v = log0(x); y1 = exp0(A @ v); y = mobius_add(y1, bb)
    print(f"  [layer] x={x} (|x|={np.linalg.norm(x):.3f});  log0(x)={np.round(v,4)};  A log0(x)={np.round(A@v,4)};  exp0(.)={np.round(y1,4)};  (+)b -> y={np.round(y,4)}  (|y|={np.linalg.norm(y):.4f} < 1)")
    for nn in (1, 2, 4):
        from math import gamma
        print(f"  [beta] beta_{nn} = B({nn}/2, 1/2) = {gamma(nn/2)*gamma(0.5)/gamma(nn/2+0.5):.4f}")

# ==================================================================================== FIGURE 10
def _grad_dist_E(h, t):
    """Gradiente EUCLIDEO di d_P(h,t) rispetto a h (formula derivata dalla distanza di Poincare)."""
    A = 1 - (h * h).sum(-1, keepdims=True); B = 1 - (t * t).sum(-1, keepdims=True); de = np.maximum(nrm(h - t), 1e-12)
    return 2 / np.sqrt(A * B + de ** 2) * ((h - t) / de + de * h / A)

def fig_rsgd():
    t = np.array([0.9, 0.1]); x0 = np.array([-0.6, 0.3])
    def run(mode, eta, T=150):
        x = x0.copy(); tr = [x.copy()]; ds = [float(dist(x, t))]
        for _ in range(T):
            gE = 2 * dist(x, t) * _grad_dist_E(x, t)                       # grad_E d^2
            if mode == "rsgd": x = expmap(x, -eta * (1 - (x * x).sum()) ** 2 / 4 * gE)   # grad_R = (1-|x|^2)^2/4 * grad_E
            else:
                x = x - eta * gE; n = np.linalg.norm(x)
                if n > 1 - 1e-3: x = x / n * (1 - 1e-3)                       # proiezione sulla palla
            tr.append(x.copy()); ds.append(float(dist(x, t)))
        return np.array(tr), np.array(ds)
    # verifica gradiente per differenze finite
    h = np.array([0.4, -0.2]); eps = 1e-6; num = np.array([(dist(h + eps * e, t) - dist(h - eps * e, t)) / (2 * eps) for e in np.eye(2)])
    print(f"  [RSGD] gradiente euclideo di d_P: analitico {np.round(_grad_dist_E(h,t),6)}, differenze finite {np.round(num,6)}")
    R, dR = run("rsgd", 0.3)
    best = None; rows = []
    for eta in (0.2, 0.05, 0.01, 0.002):
        E, dE = run("sgd", eta); first = int(np.argmax(dE < 0.05)) if (dE < 0.05).any() else None
        rows.append((eta, first, dE[-1])); 
        if best is None or dE[-1] < best[2][-1]: best = (eta, E, dE)
    fR = int(np.argmax(dR < 0.05))
    print(f"  [RSGD] d iniziale = {dR[0]:.3f};  RSGD (eta=0.3): d<0.05 al passo {fR}, d finale {dR[-1]:.2e};  SGD euclideo+proiezione: " + "; ".join(f"eta={e}: passo {f if f is not None else 'mai'} (d finale {d:.2e})" for e, f, d in rows))
    fig = mpl_fig(14, 5.4); ax = fig.add_subplot(121); unit_disk(ax)
    ax.plot(R[:, 0], R[:, 1], "o-", color=C["green_d"], ms=3, lw=1.8, label="RSGD (Exp, gradiente riemanniano)")
    ax.plot(best[1][:, 0], best[1][:, 1], "o-", color=C["red_d"], ms=3, lw=1.4, label=rf"SGD euclideo, $\eta={best[0]}$ (lento ma converge)")
    Ed, _ = run("sgd", 0.05); ax.plot(Ed[:, 0], Ed[:, 1], "o-", color=C["orange_d"], ms=3, lw=1.2, alpha=.8, label=r"SGD euclideo, $\eta=0.05$ (si blocca sul bordo)")
    ax.scatter(*x0, s=50, color=C["ink"], zorder=5); ax.scatter(*t, s=90, marker="*", color=C["orange_d"], zorder=5); ax.legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.1)); ax.set_title(r"minimizzare $d_{\mathbb{D}}(x,t)^2$ (slide 63)", fontsize=11.5)
    ax = fig.add_subplot(122); ax.semilogy(dR + 1e-12, color=C["green_d"], lw=2.6, label="RSGD ($\\eta=0.3$)")
    for eta, col in zip((0.2, 0.05, 0.01, 0.002), [C["red_d"], C["orange_d"], C["purple_d"], C["gray_d"]]):
        _, dE = run("sgd", eta); ax.semilogy(dE + 1e-12, color=col, lw=1.6, label=rf"SGD euclideo, $\eta={eta}$")
    ax.set_xlabel("iterazione", fontsize=11); ax.set_ylabel(r"$d_{\mathbb{D}}(x,t)$", fontsize=11); ax.legend(fontsize=8.5); ax.grid(alpha=.3, which="both"); ax.set_ylim(1e-6, 20)
    ax.set_title(r"$\nabla_R\mathcal{L}=\dfrac{(1-\|x\|^2)^2}{4}\,\nabla_E\mathcal{L}$,  $x\leftarrow\mathrm{Exp}_x(-\eta\nabla_R\mathcal{L})$", fontsize=11)
    fig.suptitle("Riemannian SGD: il gradiente si riscala con la metrica e il passo resta sulla varieta'", fontsize=13.5, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_rsgd.svg")

# ==================================================================================== FIGURE 11
def fig_learning_paradigms():
    rng = np.random.default_rng(8)
    fig = mpl_fig(15, 5.6)
    # (a) sample-to-gyroplane
    ax = fig.add_subplot(131); unit_disk(ax)
    n = 260; xs = np.linspace(-1.05, 1.05, n); XX, YY = np.meshgrid(xs, xs); X = np.stack([XX, YY], -1); inside = XX ** 2 + YY ** 2 < 1
    cols = [C["blue"], C["orange"], C["green"], C["purple"]]; cmap = LinearSegmentedColormap.from_list("c4", cols, N=4)
    R = hyp_mlr_logits(X, _P4, _A4).argmax(-1).astype(float); R[~inside] = np.nan
    ax.imshow(R, extent=(-1.05, 1.05, -1.05, 1.05), origin="lower", cmap=cmap, vmin=-.5, vmax=3.5, alpha=.8, zorder=2); ax.add_patch(Circle((0, 0), 1, fc="none", ec=C["gray_d"], lw=2, zorder=5))
    for k in range(4):
        g = gyroplane(_P4[k], _A4[k]); ax.plot(g[:, 0], g[:, 1], "k", lw=1.2, zorder=3)
        for _ in range(7):
            v = 0.5 * rng.standard_normal(2) + 0.0; y = expmap(np.zeros(2), 0.5 * _A4[k] * 1.6 + 0.35 * rng.standard_normal(2)); ax.scatter(*y, s=22, color=PAL[k], ec="white", zorder=6)
    ax.set_title("sample-to-gyroplane\n(regressione logistica iperbolica)", fontsize=11)
    # (b) sample-to-prototype
    ax = fig.add_subplot(132); unit_disk(ax)
    root = np.zeros(2); mids = [0.45 * np.array([np.cos(a), np.sin(a)]) for a in np.radians([90, 210, 330])]
    leaves = []
    for m_, a in zip(mids, np.radians([90, 210, 330])):
        for da in (-0.5, 0.5): leaves.append(0.88 * np.array([np.cos(a + da * 0.9), np.sin(a + da * 0.9)]))
    for k, m_ in enumerate(mids):
        g = geodesic(root, m_, 20); ax.plot(g[:, 0], g[:, 1], color=C["gray_d"], lw=1.4)
        for lf in leaves[2 * k:2 * k + 2]: g = geodesic(m_, lf, 30); ax.plot(g[:, 0], g[:, 1], color=C["gray_d"], lw=1.4)
    for lf in leaves:
        for _ in range(4):
            y = expmap(lf, 0.04 * rng.standard_normal(2)); ax.scatter(*y, s=12, color=C["blue_d"], zorder=4)
            ax.plot([y[0], lf[0]], [y[1], lf[1]], color=C["blue_d"], lw=.6, alpha=.6)
    for p_ in [root] + mids + leaves: ax.scatter(*p_, s=95, marker="*", color=C["orange_d"], zorder=5)
    ax.set_title("sample-to-prototype\n(prototipi = gerarchia: radice al centro)", fontsize=11)
    # (c) sample-to-sample
    ax = fig.add_subplot(133); unit_disk(ax)
    anc = np.array([0.3, 0.35]); pos = np.array([0.62, 0.45]); negs = np.array([[-0.5, 0.2], [0.1, -0.7], [-0.2, 0.8]])
    g = geodesic(anc, pos, 30); ax.plot(g[:, 0], g[:, 1], color=C["green_d"], lw=2.8); ax.annotate("", xy=mobius_add(anc, mobius_scalar(0.4, mobius_add(-anc, pos))), xytext=pos, arrowprops=dict(arrowstyle="-|>", color=C["green_d"], lw=2))
    for q in negs:
        g = geodesic(anc, q, 30); ax.plot(g[:, 0], g[:, 1], color=C["red_d"], lw=1.6, ls="--")
    ax.scatter(*anc, s=110, color=C["blue_d"], zorder=5); ax.scatter(*pos, s=80, color=C["green_d"], zorder=5); ax.scatter(negs[:, 0], negs[:, 1], s=80, color=C["red_d"], zorder=5)
    ax.text(anc[0] - .02, anc[1] + .08, "$x$", fontsize=12); ax.text(pos[0] + .02, pos[1] + .05, "$x^+$", fontsize=11, color=C["green_d"])
    ax.set_title("sample-to-sample\n(contrastivo/metric learning con $d_{\\mathbb{D}}$)", fontsize=11)
    fig.suptitle("Apprendimento supervisionato in spazio iperbolico: tre modi di usare la geometria (slide 52-55)", fontsize=13.5, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save(fig, "fig_learning_paradigms.svg")

# ==================================================================================== FIGURE 12
def fig_entailment_cones():
    rng = np.random.default_rng(5); K = 0.15
    psi = lambda r: np.arcsin(np.minimum(K * (1 - r ** 2) / r, 1.0))
    fig = mpl_fig(15, 5.8); ax = fig.add_subplot(131); unit_disk(ax)
    parents = [0.30 * np.array([np.cos(np.radians(110)), np.sin(np.radians(110))]), 0.62 * np.array([np.cos(np.radians(10)), np.sin(np.radians(10))]), 0.62 * np.array([np.cos(np.radians(235)), np.sin(np.radians(235))])]
    Y = exp0(rng.standard_normal((2500, 2)) * 1.6)
    for k, x in enumerate(parents):
        r = np.linalg.norm(x); ps = float(psi(r)); ax_dir = x / r; tot = 0; inn = 0
        for sgn in (-1, 1):
            c_, s_ = np.cos(sgn * ps), np.sin(sgn * ps); u = np.array([c_ * ax_dir[0] - s_ * ax_dir[1], s_ * ax_dir[0] + c_ * ax_dir[1]])
            pts = np.array([expmap(x, t * u) for t in np.linspace(0, 8, 80)]); ax.plot(pts[:, 0], pts[:, 1], color=PAL[k], lw=1.8)
        v = logmap(x, Y); ext = np.arccos(np.clip((v @ ax_dir) / np.maximum(np.linalg.norm(v, axis=1), 1e-12), -1, 1)); ins = ext <= ps
        ax.scatter(Y[ins, 0], Y[ins, 1], s=4, color=PAL[k], alpha=.55, zorder=3); ax.scatter(*x, s=70, color=PAL[k], marker="*", zorder=6)
        print(f"  [coni] genitore a raggio {r:.2f}: semi-apertura psi = {np.degrees(ps):.1f} deg (K={K});  {ins.sum()} dei {len(Y)} punti campionati cadono nel cono")
    ax.scatter(Y[:, 0], Y[:, 1], s=1, color=C["gray_d"], alpha=.25, zorder=2); ax.set_title("coni delimitati da geodetiche (Exp$_x$ dei raggi a $\\pm\\psi$)", fontsize=10.5)
    ax = fig.add_subplot(132); r = np.linspace(0.16, 0.99, 300)
    for Kk, col in zip([0.05, 0.15, 0.3], [C["green_d"], C["blue_d"], C["red_d"]]): ax.plot(r, np.degrees(np.arcsin(np.minimum(Kk * (1 - r ** 2) / r, 1))), color=col, lw=2.6, label=rf"$K={Kk}$")
    ax.set_xlabel(r"$\|x\|$ del genitore", fontsize=11); ax.set_ylabel(r"semi-apertura $\psi(x)$ [gradi]", fontsize=11); ax.legend(fontsize=10); ax.grid(alpha=.3)
    ax.set_title(r"$\psi(x)=\arcsin\!\left(K\,\dfrac{1-\|x\|^2}{\|x\|}\right)$: dipende solo da $\|x\|$", fontsize=10.5)
    ax = fig.add_subplot(133); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(.5, .93, "Loss di entailment (slide 66-67)", ha="center", fontsize=11.5, weight="bold")
    ax.text(.5, .74, r"$\mathcal{L}(x,y)=\max\left(0,\ \mathrm{ext}(x,y)-\psi(x)\right)$", ha="center", fontsize=13)
    ax.text(.5, .52, "$\\mathrm{ext}(x,y)$: angolo tra l'asse del cono\n(direzione radiale in $x$) e la geodetica $x\\to y$\n$\\Rightarrow$ $0$ se $y$ e' dentro il cono di $x$", ha="center", fontsize=10.2, va="center")
    ax.text(.5, .25, "Versione MERU (Desai et al., 2023; modello iperboloide):\n" r"$\mathrm{aper}(x)=\sin^{-1}\!\left(\dfrac{2K}{\sqrt{c}\,\|x_{space}\|}\right)$", ha="center", fontsize=10, va="center", color=C["gray_d"])
    fig.suptitle("Entailment cones: i discendenti stanno in un cono con vertice nel genitore", fontsize=13.5, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_entailment_cones.svg")

# ==================================================================================== FIGURE 13
def fig_hypad():
    fig, ax = canvas(150, 84, "HypAD: anomaly detection con incertezza iperbolica (Flaborea et al., CVPRw 2023)")
    box(ax, 3, 52, 10, 14, "$x$", fc=C["gray"], fs=13)
    box(ax, 19, 50, 22, 18, "Encoder", fc=C["blue"], ec=C["blue_d"], fs=11, weight="bold"); box(ax, 47, 50, 22, 18, "Decoder", fc=C["green"], ec=C["green_d"], fs=11, weight="bold")
    box(ax, 75, 52, 10, 14, r"$\tilde{x}$", fc=C["gray"], fs=13)
    for a_, b_ in [(13, 19), (41, 47), (69, 75)]: arrow(ax, (a_, 59), (b_, 59))
    box(ax, 91, 58, 14, 10, r"$\mathrm{Exp}$ map", fc=C["yellow"], ec=C["yellow_d"], fs=8.8); box(ax, 91, 40, 14, 10, r"$\mathrm{Exp}$ map", fc=C["yellow"], ec=C["yellow_d"], fs=8.8)
    arrow(ax, (8, 66), (8, 78)); arrow(ax, (8, 78), (98, 78)); arrow(ax, (98, 78), (98, 68)); arrow(ax, (80, 52), (80, 45)); arrow(ax, (80, 45), (91, 45))
    txt(ax, 110, 63, r"$h$", fs=13, color=C["blue_d"]); txt(ax, 110, 45, r"$\tilde{h}$", fs=13, color=C["orange_d"])
    box(ax, 118, 46, 29, 16, r"$Z_{RE}=d_{\mathbb{D}}(h,\tilde{h})$" "\n(errore di ricostruzione\niperbolico)", fc=C["pink"], ec=C["pink_d"], fs=9)
    arrow(ax, (105, 63), (118, 57)); arrow(ax, (105, 45), (118, 51))
    box(ax, 47, 34, 22, 8, r"critic $C$ (TadGAN)", fc=C["purple"], ec=C["purple_d"], fs=9); arrow(ax, (58, 50), (58, 42), style="<|-|>", color=C["purple_d"])
    box(ax, 3, 4, 70, 24, "", fc="#fffdf2", ec=C["yellow_d"], lw=1.2)
    txt(ax, 38, 24, "Score di anomalia (slide 79-84)", fs=10.5, weight="bold", color=C["yellow_d"])
    txt(ax, 38, 17.5, r"TadGAN:  $\epsilon_{recon}=\mathrm{Dist}(x,\tilde{x})$,   anomalia $=\epsilon_{recon}\cdot C$", fs=10)
    txt(ax, 38, 10.5, r"HypAD:  anomalia $=\epsilon_{recon}\cdot C\cdot\|\tilde{h}\|$", fs=11.5)
    txt(ax, 38, 6.4, r"$\|\tilde h\|$ grande $\Rightarrow$ campione certo $\Rightarrow$ ci si fida dell'errore", fs=8.6, color=C["gray_d"])
    a = sub(ax, 84, 6, 60, 29)
    r = np.array([0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]); eps = 0.05
    Z = np.array([dist(np.array([x, 0.0]), np.array([x - eps if x >= eps else x + eps, 0.0])) for x in r])
    a.bar(range(len(r)), Z, color=C["blue_d"], alpha=.85); a.set_xticks(range(len(r))); a.set_xticklabels([f"{x:g}" for x in r], fontsize=8)
    a.set_xlabel(r"raggio $\|h\|$", fontsize=9); a.set_ylabel(r"$Z_{RE}$", fontsize=9.5); a.tick_params(labelsize=8)
    a.set_title(r"stesso errore euclideo $0.05$: perdita iperbolica esponenzialmente piu' grande", fontsize=8.3)
    print("  [HypAD] Z_RE per errore euclideo fisso 0.05 al variare del raggio: " + ", ".join(f"r={x:g}: {z:.3f}" for x, z in zip(r, Z)) + f";  rapporto 0.98 / 0.0 = {Z[-1]/Z[0]:.1f}")
    save(fig, "fig_hypad.svg")

# ==================================================================================== FIGURE 14
def _L_poin(h, hh): return dist(h, hh)

def fig_hysp():
    h = np.array([0.6, 0.0]); de = 0.3; phi = np.linspace(0, np.pi, 300)
    H = h + de * np.stack([np.cos(phi), np.sin(phi)], 1); rr = np.linalg.norm(H, axis=1)
    A = 1 - (h * h).sum(); B = 1 - rr ** 2
    def grad_poin(h, hh):
        A = 1 - (h * h).sum(); B = 1 - (hh * hh).sum(); d = np.linalg.norm(h - hh)
        return A ** 2 / (2 * np.sqrt(A * B + d ** 2)) * ((h - hh) / d + d * h / A)        # formula di slide 90 (gradiente riemanniano)
    G = np.array([np.linalg.norm(grad_poin(h, hh)) for hh in H]); L = np.array([_L_poin(h, hh) for hh in H])
    # verifica: gradiente riemanniano = (1-|h|^2)^2/4 * gradiente euclideo (differenze finite)
    err = 0.0
    for hh in H[::30]:
        e = 1e-6; num = np.array([(dist(h + e * v, hh) - dist(h - e * v, hh)) / (2 * e) for v in np.eye(2)]); err = max(err, np.linalg.norm(A ** 2 / 4 * num - grad_poin(h, hh)))
    print(f"  [HYSP] errore max tra formula di slide 90 e (1-|h|^2)^2/4 * gradiente numerico: {err:.2e}")
    pref = A ** 2 / (2 * np.sqrt(A * B + de ** 2))                           # fattore scalare evidenziato in verde nella slide
    i0, i1 = int(np.argmin(rr)), int(np.argmax(rr))
    print(f"  [HYSP] h=(0.6,0), |h-h^|=0.3 fissa: fattore A^2/(2 sqrt(AB+d^2)) = {pref[i0]:.3f} se |h^|={rr[i0]:.2f}  ->  {pref[i1]:.3f} se |h^|={rr[i1]:.2f} (x{pref[i1]/pref[i0]:.2f});  "
          f"norma TOTALE del gradiente riemanniano = {G.min():.3f}..{G.max():.3f} = (1-|h|^2)/2 = {A/2:.3f} (costante)")
    fig, ax = canvas(150, 80, "HYSP: self-paced SSL con incertezza iperbolica (Franco et al., ICLR 2023)")
    box(ax, 3, 52, 78, 20, "", fc="#f7fbff", ec=C["blue_d"], lw=1.2, ls="--"); txt(ax, 8, 69.3, "ramo online", fs=9.2, color=C["blue_d"], weight="bold", ha="left")
    box(ax, 3, 28, 78, 20, "", fc="#fffaf2", ec=C["orange_d"], lw=1.2, ls="--"); txt(ax, 8, 45.3, "ramo target (momentum, stop-grad)", fs=9.2, color=C["orange_d"], weight="bold", ha="left")
    rows_ = [(55, [("$f$", C["blue"], C["blue_d"]), ("$g$", C["purple"], C["purple_d"]), ("$p$", C["pink"], C["pink_d"]), (r"$\mathrm{Exp}_0$", C["yellow"], C["yellow_d"])], "$h$", C["blue_d"]),
             (31, [("$f$", C["orange"], C["orange_d"]), ("$g$", C["purple"], C["purple_d"]), (r"$\mathrm{Exp}_0$", C["yellow"], C["yellow_d"])], r"$\hat{h}$", C["orange_d"])]
    for y, blks, lab, colr in rows_:
        for k, (t_, fc_, ec_) in enumerate(blks):
            box(ax, 6 + k * 17, y, 13, 9, t_, fc=fc_, ec=ec_, fs=9.5)
            if k: arrow(ax, (6 + k * 17 - 4, y + 4.5), (6 + k * 17, y + 4.5), lw=1.2)
        arrow(ax, (6 + len(blks) * 17 - 4, y + 4.5), (6 + len(blks) * 17 + 1.5, y + 4.5), lw=1.2); txt(ax, 6 + len(blks) * 17 + 4.5, y + 4.5, lab, fs=13, color=colr)
    box(ax, 28, 18, 34, 8, r"$\mathcal{L}_{poin}(h,\hat{h})$", fc=C["pink"], ec=C["pink_d"], fs=11)
    arrow(ax, (75, 55), (62, 24), lw=1.2, color=C["blue_d"], rad=0.1); arrow(ax, (58, 31), (50, 26.2), lw=1.2, color=C["orange_d"])
    txt(ax, 3, 12, r"$\mathcal{L}_{poin}(h,\hat h)=\mathrm{arcosh}\!\left(1+2\,\dfrac{\|h-\hat h\|^2}{(1-\|h\|^2)(1-\|\hat h\|^2)}\right)$", fs=10, ha="left")
    txt(ax, 3, 4.5, r"$\nabla\mathcal{L}_{poin}=\dfrac{(1-\|h\|^2)^2}{2\sqrt{(1-\|h\|^2)(1-\|\hat h\|^2)+\|h-\hat h\|^2}}\left(\dfrac{h-\hat h}{\|h-\hat h\|}+\dfrac{h\,\|h-\hat h\|}{1-\|h\|^2}\right)$", fs=8.8, ha="left")
    a = sub(ax, 92, 12, 54, 52)
    o = np.argsort(rr)
    a.plot(rr[o], pref[o], color=C["red_d"], lw=2.8, label=r"fattore $\dfrac{(1-\|h\|^2)^2}{2\sqrt{\cdots}}$ (verde nella slide)")
    a.plot(rr[o], G[o], color=C["gray_d"], lw=2.2, ls="--", label=r"norma totale $\|\nabla\mathcal{L}_{poin}\|=\dfrac{1-\|h\|^2}{2}$")
    a.set_xlabel(r"raggio del target $\|\hat h\|$ (certezza)", fontsize=9.5); a.set_ylabel("coefficiente / norma", fontsize=9.5); a.grid(alpha=.3); a.tick_params(labelsize=8); a.legend(fontsize=7.6, loc="upper left")
    a.set_ylim(0, 1.0); a.set_title(r"$h=(0.6,0)$, $\|h-\hat h\|=0.3$ fissa", fontsize=9)
    save(fig, "fig_hysp.svg")

# ==================================================================================== FIGURE 15
def fig_radius_meanings():
    fig, ax = canvas(160, 76, "Il raggio iperbolico: quattro interpretazioni (e il segno dipende dall'obiettivo)")
    items = [("1  Certezza (SSL, anomalie)", "HYSP, HypAD", "raggio grande $\\Rightarrow$ campione\npiu' certo", C["green_d"]),
             ("2  Gerarchia", "classificazione gerarchica, cono di entailment", "genitori a raggio piccolo,\nfoglie vicino al bordo", C["blue_d"]),
             ("3  Complessita' della classe", "HALO (segmentazione)", "raggio grande $\\Rightarrow$ errore\npiu' grande, meno pixel etichettati", C["red_d"]),
             ("4  Complessita' della scena", "Hyp2Nav (navigazione)", "raggio piccolo $\\Rightarrow$ situazione\npiu' complessa, piu' incerta", C["purple_d"])]
    rng = np.random.default_rng(2)
    for k, (t_, s_, d_, col) in enumerate(items):
        x0 = 3 + k * 39.5
        box(ax, x0, 4, 37, 66, "", fc="white", ec=col, lw=1.6, ls="--")
        txt(ax, x0 + 18.5, 65, t_, fs=9.2, weight="bold", color=col); txt(ax, x0 + 18.5, 60.3, s_, fs=7.6, color=C["gray_d"])
        a = sub(ax, x0 + 4, 20, 29, 36); unit_disk(a, lw=1.5)
        if k == 0:
            for r_, ang in [(0.25, 2.2), (0.55, 0.6), (0.85, -1.0)]: a.scatter(r_ * np.cos(ang), r_ * np.sin(ang), s=60 + 300 * r_, color=col, zorder=4); a.annotate("", xy=(0.95 * np.cos(-1.8), 0.95 * np.sin(-1.8)), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=C["gray_d"], lw=1.2))
            a.text(0, -1.25, "incerto $\\to$ certo", ha="center", fontsize=8)
        elif k == 1:
            root = np.zeros(2); mids = [0.4 * np.array([np.cos(t), np.sin(t)]) for t in (1.0, 3.3, 5.3)]
            for m_ in mids:
                g = geodesic(root, m_, 15); a.plot(g[:, 0], g[:, 1], color=C["gray_d"], lw=1)
                for da in (-0.5, 0.5):
                    ang = np.arctan2(m_[1], m_[0]) + da; lf = 0.88 * np.array([np.cos(ang), np.sin(ang)]); g = geodesic(m_, lf, 20); a.plot(g[:, 0], g[:, 1], color=C["gray_d"], lw=1); a.scatter(*lf, s=22, color=col, zorder=4)
                a.scatter(*m_, s=40, color=col, zorder=4)
            a.scatter(0, 0, s=70, color=col, zorder=4)
        elif k == 2:
            for r_, n_, lab in [(0.82, 3, "classi difficili"), (0.35, 8, "classi comuni")]:
                for j in range(n_): ang = 2 * np.pi * j / n_ + r_; a.scatter(r_ * np.cos(ang), r_ * np.sin(ang), s=26, color=col if r_ > .5 else C["green_d"], zorder=4)
            a.text(0, -1.25, "(radius $\\leftrightarrow$ errore)", ha="center", fontsize=8)
        else:
            for r_, ang in [(0.2, 1.0), (0.3, 2.9), (0.7, 5.0), (0.85, 0.2)]: a.scatter(r_ * np.cos(ang), r_ * np.sin(ang), s=70, color=col, zorder=4)
            a.text(0, -1.25, "folla densa $\\to$ raggio piccolo", ha="center", fontsize=8)
        txt(ax, x0 + 18.5, 13, d_, fs=8.4)
    txt(ax, 80, 1.5, "Nota: in HALO (3) il raggio NON misura l'incertezza del pixel; (1) e (4) hanno segni opposti per il raggio: dipende da come e' addestrato.", fs=8.2, color=C["gray_d"])
    save(fig, "fig_radius_meanings.svg")

# ==================================================================================== FIGURE 16
def fig_hyp2nav():
    fig, ax = canvas(150, 86, "Hyp2Nav: pianificazione e curiosita' iperboliche tra la folla (IROS 2024)")
    box(ax, 3, 56, 30, 18, "Stato corrente\n$s_h^i=(p_x^i,p_y^i,v_x^i,v_y^i,r)$\n$s^r=(p_x,p_y,v_x,v_y,\\theta,v_M,r)$", fc=C["gray"], fs=8.2)
    box(ax, 42, 52, 52, 26, "", fc="#f7fbff", ec=C["blue_d"], lw=1.4, ls="--"); txt(ax, 68, 75, "HyperPlanner", fs=10.5, weight="bold", color=C["blue_d"])
    for k, (lbl, x0) in enumerate([("$\\mathrm{Exp}_0$", 45), ("h-MLP", 61), ("rete\nvalore/policy", 77)]):
        box(ax, x0, 58, 14, 12, lbl, fc=C["green"] if k else C["yellow"], ec=C["green_d"] if k else C["yellow_d"], fs=8.6)
    arrow(ax, (33, 65), (42, 65)); arrow(ax, (59, 64), (61, 64), lw=1.2); arrow(ax, (75, 64), (77, 64), lw=1.2)
    box(ax, 103, 56, 44, 18, "Azione: 16 direzioni $\\times$ 5 velocita'\n$+$ [STOP]  ($=81$)", fc=C["orange"], ec=C["orange_d"], fs=9); arrow(ax, (94, 65), (103, 65))
    box(ax, 42, 22, 52, 24, "", fc="#fff8fb", ec=C["pink_d"], lw=1.4, ls="--"); txt(ax, 68, 43, "HyperCuriosity (estende ICM)", fs=10, weight="bold", color=C["pink_d"])
    box(ax, 46, 26, 20, 11, "Forward\nnetwork", fc=C["pink"], ec=C["pink_d"], fs=8.8); box(ax, 70, 26, 20, 11, "Inverse\nnetwork", fc=C["pink"], ec=C["pink_d"], fs=8.8)
    box(ax, 103, 24, 44, 22, r"ricompensa intrinseca" "\n" r"$r^{int}\propto d_{\mathbb{D}}\!\left(h_{t+1},\widehat{h}_{t+1}\right)$" "\n(discrepanza stato reale / predetto)", fc=C["yellow"], ec=C["yellow_d"], fs=8.8)
    arrow(ax, (94, 34), (103, 34)); arrow(ax, (18, 56), (18, 34)); arrow(ax, (18, 34), (42, 34))
    box(ax, 3, 3, 144, 14, "", fc=C["gray"], ec=C["gray_d"], lw=1.0)
    txt(ax, 75, 12.5, "Esperimenti (slide 106): Semplice (train 5 / test 5 ostacoli) - Complesso (10 / 10) - Complesso+ (10 / 20)", fs=9)
    txt(ax, 75, 7, r"Raggio iperbolico $=$ misura interpretabile della certezza dell'agente: raggio PICCOLO $\Rightarrow$ scena complessa, piu' attenzione alle collisioni (slide 111)", fs=8.6, color=C["gray_d"])
    save(fig, "fig_hyp2nav.svg")

# ==================================================================================== FIGURE 17
def fig_landscape_hyp():
    rows = ["HNN / HNN++", "Poincare ResNet", "Hyp. image embeddings\n(Khrulkov, Ermolov)", "Entailment cones /\nMERU", "HypAD", "HYSP", "HALO", "Hyp2Nav"]
    cols = ["cosa e' iperbolico", "obiettivo / loss", "significato del raggio", "task"]
    T = [["layer: lineare, attiv., conv", "MLR iperbolica", "(non usato)", "classificazione"],
         ["tutta la rete (+ batch-norm, skip)", "cross-entropy iperbolica", "(non usato)", "classificazione"],
         ["embedding $=\\mathrm{Exp}_0$(backbone)", "MLR / contrastivo con $d_{\\mathbb{D}}$", "gerarchia / certezza", "classificazione, retrieval"],
         ["embedding di concetti", "$\\max(0,\\mathrm{ext}-\\psi)$", "genitore $\\to$ piccolo", "tassonomie, immagine-testo"],
         ["errore di ricostruzione", "$d_{\\mathbb{D}}(h,\\tilde h)$", "certezza (peso $\\|\\tilde h\\|$)", "anomaly detection"],
         ["target BYOL (skeleton)", "$\\mathcal{L}_{poin}$ self-paced", "certezza $\\Rightarrow$ gradiente", "SSL su azioni"],
         ["pixel embedding (MLR)", "MLR iperbolica", "complessita' della classe", "segmentazione, active DA"],
         ["stato / ricompensa intrinseca", "RL + $d_{\\mathbb{D}}$", "complessita' della scena", "navigazione"]]
    fig = plt.figure(figsize=(15, 7.6)); ax = fig.add_axes([0.02, 0.02, 0.96, 0.86]); ax.axis("off")
    colw = [1.6, 2.3, 2.1, 2.0, 1.9]; xs = np.cumsum([0] + colw); ax.set_xlim(0, xs[-1]); ax.set_ylim(0, len(rows) + 1)
    for c, t in enumerate(["metodo"] + cols): ax.text(xs[c] + colw[c] / 2, len(rows) + .45, t, ha="center", va="center", fontsize=10.5, weight="bold", color=C["blue_d"])
    fam = [C["blue"], C["blue"], C["blue"], C["yellow"], C["green"], C["green"], C["red"], C["purple"]]
    for r, name in enumerate(rows):
        y = len(rows) - 1 - r
        ax.add_patch(Rectangle((0, y + .06), colw[0] - .05, .88, fc=fam[r], ec="white", lw=2)); ax.text(colw[0] / 2, y + .5, name, ha="center", va="center", fontsize=9, weight="bold")
        for c in range(4):
            ax.add_patch(Rectangle((xs[c + 1], y + .06), colw[c + 1] - .05, .88, fc="white", ec="#cfd8dc", lw=1.2)); ax.text(xs[c + 1] + colw[c + 1] / 2 - .02, y + .5, T[r][c], ha="center", va="center", fontsize=8.7)
    fig.suptitle("Mappa dei metodi della lezione: cosa viene reso iperbolico e come si legge il raggio", fontsize=14, weight="bold", y=0.97)
    save(fig, "fig_landscape_hyp.svg")

if __name__ == "__main__":
    print("Genero le figure della nota 7 (Hyperbolic Deep Learning):")
    fig_exponential_growth(); fig_tree_embedding(); fig_curvature_models(); fig_poincare_disk(); fig_poincare_distance(); fig_mobius(); fig_exp_log()
    fig_hyp_mlr(); fig_hnn_layers(); fig_rsgd(); fig_learning_paradigms(); fig_entailment_cones()
    fig_hypad(); fig_hysp(); fig_radius_meanings(); fig_hyp2nav(); fig_landscape_hyp()
