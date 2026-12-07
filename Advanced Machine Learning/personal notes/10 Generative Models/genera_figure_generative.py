#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
genera_figure_generative.py
---------------------------
Genera TUTTE le figure SVG usate nella nota 8 (Generative Models: autoregressivi, VAE, GAN).
Uso:   python3 genera_figure_generative.py
       (scrive i file fig_*.svg nella STESSA cartella dello script e stampa i numeri calcolati)
Dipendenze: numpy, matplotlib.

Formule in sintassi LaTeX ($...$) rese da matplotlib con il font Computer Modern (mathtext):
nessuna installazione di TeX. Comandi non supportati da mathtext (\\text, \\big, \\operatorname,
\\boldsymbol) sono evitati.

Organizzazione del file
  1. helper di disegno (stessi della nota 7)
  2. NUMERICA: funzioni pure (nessun disegno) che calcolano TUTTI i numeri citati nella nota
     (PCA esatta, esempio discriminativo/generativo, MLE, regola della catena, costi autoregressivi,
     modello gaussiano lineare per l'ELBO, KL in forma chiusa, riparametrizzazione, JS e D* della GAN,
     saturazione, gioco bilineare, parametri del DC-GAN)
  3. figure (fig_*), che usano le funzioni della sezione 2 e stampano i numeri
Il modello "giocattolo" dell'ELBO e' lineare-gaussiano: li' log p(x), il posterior vero e l'ELBO
sono calcolabili in forma chiusa, quindi la disuguaglianza log p(x) >= ELBO e l'identita'
log p(x) - ELBO = KL(q || p(z|x)) si possono verificare numericamente (slide 91-101).
"""
import os, math, statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Ellipse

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


def diag_ax(fig, rect, W, H):
    """Assi a coordinate 'diagramma' (0..W, 0..H) in un rettangolo [x,y,w,h] della figura (frazioni)."""
    ax = fig.add_axes(rect); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    return ax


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


def P(*a): print("   ", *a)


# ==================================================================================================
# 2. NUMERICA (funzioni pure: nessun disegno)
# ==================================================================================================
def npdf(x, mu=0.0, s=1.0):
    return np.exp(-0.5 * ((np.asarray(x, float) - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def lnpdf(x, mu=0.0, s=1.0):
    return -0.5 * ((np.asarray(x, float) - mu) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))


def sigmoid(t): return 1.0 / (1.0 + np.exp(-t))


def kl_gauss(m1, s1, m2, s2):
    """KL( N(m1, s1^2) || N(m2, s2^2) ) in forma chiusa (1D)."""
    return np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5


def kl_diag_to_std(mu, sig):
    """KL( N(mu, diag(sig^2)) || N(0, I) ) = 1/2 sum_j (mu_j^2 + sig_j^2 - 1 - ln sig_j^2)  (slide 98)."""
    mu = np.atleast_1d(np.asarray(mu, float)); sig = np.atleast_1d(np.asarray(sig, float))
    return 0.5 * np.sum(mu ** 2 + sig ** 2 - 1 - 2 * np.log(sig))


# ---------------------------------------------------------------- (1) PCA esatta (slide 9, 64-65)
SIG_PCA = np.array([[2.0, 1.2], [1.2, 1.0]])


def num_pca():
    w, V = np.linalg.eigh(SIG_PCA); w, V = w[::-1], V[:, ::-1]
    v1 = V[:, 0] * np.sign(V[0, 0])
    return dict(eig=w, ratio=w[0] / w.sum(), v1=v1, angle=float(np.degrees(np.arctan2(v1[1], v1[0]))))


# ---------------------------------------------------------------- (2) discriminativo vs generativo (slide 17-31)
CAT, DOG = (-2.0, 1.0), (2.0, 1.0)      # p(x|gatto) = N(-2,1),  p(x|cane) = N(2,1),  p(y) = 1/2


def num_disc_gen(xs=(0.0, 2.0, 8.0)):
    out = {}
    for x in xs:
        pc, pd_ = float(npdf(x, *CAT)), float(npdf(x, *DOG)); px = 0.5 * (pc + pd_)
        out[x] = dict(p_x_cat=pc, p_x_dog=pd_, p_x=px, post_dog=0.5 * pd_ / px,
                      post_cat_8=1.0 / (1.0 + np.exp(32.0)) if x == 8.0 else None)
    return out


# ---------------------------------------------------------------- (3) ambiguita' (slide 32-34)
def num_ambiguity(m=1.5, s=0.3):
    dens = lambda x: 0.5 * npdf(x, -m, s) + 0.5 * npdf(x, m, s)
    var = m ** 2 + s ** 2
    return dict(m=m, s=s, mean=0.0, var=var, dens0=float(dens(0.0)), dens_mode=float(dens(m)),
                mse_mean=var, mse_mode=var + m ** 2, dens=dens)


# ---------------------------------------------------------------- (4) MLE (slide 43-46)
DATA_MLE = np.array([2.1, 1.9, 3.2, 2.7, 2.3])


def num_mle():
    x = DATA_MLE; mu = x.mean(); var = ((x - mu) ** 2).mean()
    ll = lambda m, v: float(np.sum(-0.5 * np.log(2 * np.pi * v) - (x - m) ** 2 / (2 * v)))
    p = np.cumprod(np.full(400, 0.1)); n0 = int(np.argmax(p == 0.0)) + 1
    pd_ = np.array([0.5, 0.3, 0.2]); q = np.array([0.4, 0.4, 0.2])
    H = float(-(pd_ * np.log(pd_)).sum()); CE = float(-(pd_ * np.log(q)).sum())
    return dict(mu=mu, var=var, sd=np.sqrt(var), ll_hat=ll(mu, var), ll_at2=ll(2.0, var), ll=ll,
                underflow_n=n0, logsum_1000=1000 * np.log(0.1), pd=pd_, q=q, H=H, CE=CE, KL=CE - H)


# ---------------------------------------------------------------- (5) regola della catena (slide 47-50)
JOINT = {"000": .20, "001": .05, "010": .10, "011": .15, "100": .05, "101": .10, "110": .05, "111": .30}


def num_chain():
    J = JOINT
    m = lambda pre: sum(v for k, v in J.items() if k.startswith(pre))
    c1 = m("1")
    c2 = {a: m(a + "1") / m(a) for a in "01"}                       # p(x2=1 | x1=a)
    c3 = {ab: J[ab + "1"] / m(ab) for ab in ("00", "01", "10", "11")}  # p(x3=1 | x1x2=ab)
    prod = {}
    for k in J:
        p1 = c1 if k[0] == "1" else 1 - c1
        p2 = c2[k[0]] if k[1] == "1" else 1 - c2[k[0]]
        p3 = c3[k[:2]] if k[2] == "1" else 1 - c3[k[:2]]
        prod[k] = p1 * p2 * p3
    return dict(c1=c1, c2=c2, c3=c3, prod=prod)


# ---------------------------------------------------------------- (6) costi autoregressivi (slide 51-53)
def num_costs():
    H = W = 1024; sub = H * W * 3; tile = 16; tok = (H // tile) * (W // tile)
    return dict(dim_250=250 * 250 * 3, subpix=sub, MiB=sub / 2 ** 20, tiles=tok, pairs_sub=sub ** 2,
                pairs_tiles=tok ** 2, ratio=(sub / tok) ** 2, log10_images=sub * np.log10(256.0))


# ---------------------------------------------------------------- (7) varieta' curva vs PCA (slide 64, 66)
def num_manifold(n=300):
    th = np.linspace(0, np.pi, n); X = np.c_[np.cos(th), np.sin(th)]
    mu = X.mean(0); Xc = X - mu; Cv = Xc.T @ Xc / n; w, V = np.linalg.eigh(Cv); v = V[:, -1]
    Xh = mu + (Xc @ v)[:, None] * v[None]
    return dict(eig=w[::-1], mse_pca=float(((X - Xh) ** 2).sum(1).mean()), th=th, X=X, Xh=Xh,
                var2_exact=0.5 - 4 / np.pi ** 2)


# ---------------------------------------------------------------- (8) configurazioni dello spazio latente (slide 110-112)
LATENT_CFG = {"solo ricostruzione": (6.0, 0.15), "solo KL": (0.0, 1.0), "ricostruzione + KL": (1.3, 0.55)}
_ANG = np.radians([90, 210, 330])


def latent_centers(r): return r * np.c_[np.cos(_ANG), np.sin(_ANG)]


def num_latent_configs(seed=0, n=20000):
    rng = np.random.default_rng(seed); z = rng.standard_normal((n, 2)); out = {}
    for name, (r, s) in LATENT_CFG.items():
        cen = latent_centers(r)
        kl = 0.5 * (r ** 2 + 2 * (s ** 2 - 1 - 2 * np.log(s)))
        d = np.sqrt(((z[:, None, :] - cen[None]) ** 2).sum(-1)).min(1)
        out[name] = dict(r=r, s=s, kl=float(kl), hit=float((d < 2 * s).mean()), sep=float(r * np.sqrt(3) / s))
    return out


# ---------------------------------------------------------------- (9) modello lineare-gaussiano (slide 91-101)
#   p(z) = N(0,1),  p(x|z) = N(a z + b, sig^2)   =>   p(x) = N(b, a^2 + sig^2),  p(z|x) = N(a(x-b)/(a^2+sig^2), sig^2/(a^2+sig^2))
TOY = dict(a=1.5, b=0.0, sig=0.5, x=2.0)


def toy_logpx():
    a, b, sg, x = TOY["a"], TOY["b"], TOY["sig"], TOY["x"]; v = a * a + sg * sg
    return float(-0.5 * np.log(2 * np.pi * v) - (x - b) ** 2 / (2 * v))


def toy_post():
    a, b, sg, x = TOY["a"], TOY["b"], TOY["sig"], TOY["x"]; v = a * a + sg * sg
    return a * (x - b) / v, np.sqrt(sg * sg / v)          # media, deviazione standard


def toy_recon(m, s):
    """E_{z~N(m,s^2)}[ log p(x|z) ] in forma chiusa (decoder lineare)."""
    a, b, sg, x = TOY["a"], TOY["b"], TOY["sig"], TOY["x"]
    return -0.5 * np.log(2 * np.pi * sg * sg) - ((x - b - a * m) ** 2 + a * a * s * s) / (2 * sg * sg)


def toy_kl_prior(m, s): return kl_gauss(m, s, 0.0, 1.0)


def toy_elbo(m, s): return toy_recon(m, s) - toy_kl_prior(m, s)


def toy_gap(m, s):
    pm, ps = toy_post(); return kl_gauss(m, s, pm, ps)       # KL( q || p(z|x) )


def num_toy():
    pm, ps = toy_post(); lp = toy_logpx(); out = dict(logpx=lp, pm=pm, ps=ps, pv=ps ** 2, rows={})
    for name, (m, s) in {"q = prior N(0,1)": (0.0, 1.0), "q = posterior vero": (pm, ps),
                         "q = N(1.0, 0.5^2)": (1.0, 0.5)}.items():
        out["rows"][name] = dict(recon=float(toy_recon(m, s)), kl=float(toy_kl_prior(m, s)), elbo=float(toy_elbo(m, s)),
                                 gap=float(toy_gap(m, s)), check=float(lp - toy_elbo(m, s) - toy_gap(m, s)))
    return out


# ---------------------------------------------------------------- (10) KL in forma chiusa e riparametrizzazione (slide 98, 106)
def num_kl_check():
    pairs = [(0.0, 1.0), (1.0, 0.5), (-0.5, 2.0), (2.0, 1.0), (0.3, 0.2)]
    x = np.linspace(-20, 20, 400001); dx = x[1] - x[0]; rows = []
    for mu, s in pairs:
        q = npdf(x, mu, s); num = float(np.sum(q * (lnpdf(x, mu, s) - lnpdf(x, 0.0, 1.0))) * dx)
        rows.append((mu, s, float(kl_gauss(mu, s, 0.0, 1.0)), num))
    return rows


def num_reparam(M=200000, seed=0, mu=1.0, s=0.5):
    """Gradiente di E_{z~N(mu,s^2)}[z^2] = mu^2 + s^2  rispetto a mu (vero: 2 mu) e s (vero: 2 s)."""
    rng = np.random.default_rng(seed); eps = rng.standard_normal(M); z = mu + s * eps
    g_rep_mu = 2 * z                                         # d f(mu + s eps)/d mu
    g_rep_s = 2 * z * eps                                    # d f(mu + s eps)/d s
    g_sf_mu = z ** 2 * (z - mu) / s ** 2                     # stimatore score-function
    g_sf_s = z ** 2 * ((z - mu) ** 2 / s ** 3 - 1 / s)
    st = lambda g: (float(g.mean()), float(g.std()))
    return dict(true_mu=2 * mu, true_s=2 * s, rep_mu=st(g_rep_mu), rep_s=st(g_rep_s), sf_mu=st(g_sf_mu),
                sf_s=st(g_sf_s), g_rep=g_rep_mu, g_sf=g_sf_mu)


# ---------------------------------------------------------------- (11) GAN: D*, JS, valore del gioco (slide 128-141)
def js_gauss(d, s=1.0):
    """JSD (in nat) tra N(0,s^2) e N(d,s^2), per quadratura."""
    x = np.linspace(-20, 20 + d, 80001); dx = x[1] - x[0]
    lp, lq = lnpdf(x, 0.0, s), lnpdf(x, d, s); p, q = np.exp(lp), np.exp(lq)
    lm = np.log(0.5) + np.logaddexp(lp, lq)
    return float(0.5 * np.sum(p * (lp - lm)) * dx + 0.5 * np.sum(q * (lq - lm)) * dx)


def value_V(logit_fn, d=2.0, s=1.0):
    """V(G,D) = int [ p_data log D + p_G log(1-D) ] dx  con p_data = N(0,s^2), p_G = N(d,s^2), D = sigmoid(logit_fn)."""
    x = np.linspace(-20, 20 + d, 80001); dx = x[1] - x[0]; t = logit_fn(x)
    return float(np.sum(npdf(x, 0.0, s) * (-np.logaddexp(0, -t)) + npdf(x, d, s) * (-np.logaddexp(0, t))) * dx)


def num_gan():
    d = 2.0
    cands = {"D*": lambda x: -2 * x + 2, "D = 1/2": lambda x: 0 * x, "meno ripido": lambda x: -x + 1,
             "piu' ripido": lambda x: -4 * x + 4}
    V = {k: value_V(f, d) for k, f in cands.items()}
    js = {dd: js_gauss(dd) for dd in (0.0, 1.0, 2.0, 4.0, 6.0)}
    return dict(V=V, js=js, C=-np.log(4) + 2 * js[2.0], minus_log4=-np.log(4), ln2=np.log(2))


def num_saturation(a_list=(-5.0, 0.0, 3.0)):
    out = {}
    for a in a_list:
        s = float(sigmoid(a)); out[a] = dict(D=s, g_sat=-s, g_ns=-(1 - s), ratio=(1 - s) / s)
    return out


def num_bilinear(eta=0.1, steps=100, x0=(1.0, 0.0)):
    sim = [np.array(x0, float)]; alt = [np.array(x0, float)]
    for _ in range(steps):
        x, y = sim[-1]; sim.append(np.array([x - eta * y, y + eta * x]))
        x, y = alt[-1]; xn = x - eta * y; alt.append(np.array([xn, y + eta * xn]))
    sim, alt = np.array(sim), np.array(alt)
    return dict(sim=sim, alt=alt, r_sim=float(np.hypot(*sim[-1])), r_alt_max=float(np.hypot(alt[:, 0], alt[:, 1]).max()),
                r_alt_min=float(np.hypot(alt[:, 0], alt[:, 1]).min()), factor=float((1 + eta ** 2) ** (steps / 2)))


# ---------------------------------------------------------------- (12) DC-GAN (slide 142)
def num_dcgan():
    ch = [1024, 512, 256, 128, 3]; k = 5; sizes = [4, 8, 16, 32, 64]
    proj = 100 * 4 * 4 * 1024
    convs = [ch[i] * ch[i + 1] * k * k for i in range(4)]
    outs = [(n - 1) * 2 - 2 * 2 + 5 + 1 for n in sizes[:-1]]           # (n-1)s - 2p + k + p_out, con k=5, s=2, p=2, p_out=1
    return dict(ch=ch, sizes=sizes, proj=proj, convs=convs, total=proj + sum(convs), outs=outs)


# ---------------------------------------------------------------- utilita' statistiche
def phi_inv(u): return statistics.NormalDist().inv_cdf(u)


def kmeans(X, k, it=20, seed=0):
    rng = np.random.default_rng(seed); Cn = X[rng.choice(len(X), k, replace=False)]
    for _ in range(it):
        lab = ((X[:, None] - Cn[None]) ** 2).sum(-1).argmin(1)
        Cn = np.array([X[lab == j].mean(0) if np.any(lab == j) else Cn[j] for j in range(k)])
    lab = ((X[:, None] - Cn[None]) ** 2).sum(-1).argmin(1)
    return Cn, lab, float(((X - Cn[lab]) ** 2).sum())


# ==================================================================================================
# 3. FIGURE
# ==================================================================================================
# ------------------------------------------------------------------ FIGURA 1: supervisionato vs non supervisionato (slide 2-10)
def fig_sup_vs_unsup():
    rng = np.random.default_rng(1)
    fig = mpl_fig(16, 4.7)
    # (a) supervisionato: dati (x, y)
    ax = fig.add_subplot(141)
    A = rng.normal([-1.2, -0.8], 0.7, (40, 2)); B = rng.normal([1.2, 0.9], 0.7, (40, 2))
    ax.scatter(*A.T, color=C["blue_d"], s=26, label="y = gatto"); ax.scatter(*B.T, color=C["orange_d"], s=26, label="y = cane")
    xs = np.linspace(-3, 3, 10); ax.plot(xs, 0.05 - (2.4 / 1.7) * xs, color=C["ink"], lw=1.6, ls="--")
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal"); ax.legend(fontsize=9, loc="upper left", frameon=False)
    ax.set_title("supervisionato: dati $(x,y)$\nimpara $p(y\\mid x)$ o $f:x\\to y$", fontsize=11)
    # (b) k-means
    ax = fig.add_subplot(142)
    cen_t = np.array([[0.0, 0.0], [3.0, 0.5], [1.2, 3.0]])
    X = np.vstack([rng.normal(c, 0.55, (40, 2)) for c in cen_t])
    Cn, lab, inertia = kmeans(X, 3)
    for j in range(3): ax.scatter(*X[lab == j].T, color=PAL[j], s=24)
    ax.scatter(*Cn.T, marker="*", s=240, color="k", zorder=5)
    ax.set_aspect("equal"); ax.set_title("non supervisionato: dati $x$\nclustering (k-means)", fontsize=11)
    P(f"[k-means] inerzia = {inertia:.2f} (3 cluster, 120 punti)")
    # (c) PCA
    ax = fig.add_subplot(143)
    Lc = np.linalg.cholesky(SIG_PCA); Xp = rng.standard_normal((150, 2)) @ Lc.T
    pc = num_pca(); v1 = pc["v1"]; t = np.array([-4.0, 4.0])
    ax.scatter(*Xp.T, s=14, color=C["gray_d"], alpha=.6); ax.plot(t * v1[0], t * v1[1], color=C["red_d"], lw=2.2)
    for p_ in Xp[:25]:
        q = (p_ @ v1) * v1; ax.plot([p_[0], q[0]], [p_[1], q[1]], color=C["blue_d"], lw=.8)
    ax.set_aspect("equal"); ax.set_xlim(-4, 4); ax.set_ylim(-3, 3)
    ax.set_title(f"riduzione di dimensione (PCA)\n$\\lambda_1={pc['eig'][0]:.1f},\\ \\lambda_2={pc['eig'][1]:.1f}$: {100 * pc['ratio']:.1f}% della varianza", fontsize=11)
    P(f"[pca] autovalori {pc['eig']}, varianza spiegata {pc['ratio']:.4f}, asse a {pc['angle']:.2f} gradi, v1 = {np.round(v1, 4)}")
    # (d) densita'
    ax = fig.add_subplot(144)
    xm = np.r_[rng.normal(-1.5, 0.5, 150), rng.normal(1.5, 0.7, 150)]; g = np.linspace(-4, 4, 400)
    ax.hist(xm, bins=28, density=True, color=C["blue"], ec="white")
    ax.plot(g, 0.5 * npdf(g, -1.5, 0.5) + 0.5 * npdf(g, 1.5, 0.7), color=C["red_d"], lw=2.2, label="densita' vera")
    ax.legend(fontsize=9, frameon=False); ax.set_title("stima di densita': modellare $p(x)$\n$p(x)\\geq0,\\ \\int p(x)\\,dx=1$", fontsize=11)
    fig.suptitle("Apprendimento supervisionato e non supervisionato (slide 2-10)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save(fig, "fig_sup_vs_unsup.svg")


# ------------------------------------------------------------------ FIGURA 2: discriminativo vs generativo (slide 17-31)
def fig_disc_vs_gen():
    fig = mpl_fig(16, 4.9)
    # (a) tabella: le etichette competono per ogni immagine
    ax = fig.add_subplot(131); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 8.2)
    names = ["gatto", "cane", "scimmia", "astratta"]
    Pm = np.array([[0.93, 0.07], [0.12, 0.88], [0.46, 0.54], [0.62, 0.38]])
    for j, h in enumerate(["$P(\\mathrm{gatto}\\mid x)$", "$P(\\mathrm{cane}\\mid x)$", "somma"]):
        ax.text(3.2 + j * 2.3, 7.4, h, ha="center", va="center", fontsize=9.5, weight="bold")
    for i in range(4):
        y = 6.0 - i * 1.45; ax.text(0.2, y, f"immagine: {names[i]}", va="center", fontsize=10)
        for j in range(2):
            v = Pm[i, j]; ax.add_patch(Rectangle((2.3 + j * 2.3, y - .55), 1.8, 1.1, fc=plt.cm.Blues(0.15 + 0.7 * v), ec="white"))
            ax.text(3.2 + j * 2.3, y, f"{v:.2f}", ha="center", va="center", fontsize=10.5)
        ax.add_patch(Rectangle((6.9, y - .55), 1.8, 1.1, fc=C["yellow"], ec="white")); ax.text(7.8, y, f"{Pm[i].sum():.2f}", ha="center", va="center", fontsize=10.5)
    ax.text(5, 0.55, "ogni riga somma a 1: scimmia e immagine astratta\nricevono comunque una distribuzione sulle etichette", ha="center", va="center", fontsize=9, color=C["red_d"])
    ax.set_title("discriminativo $p(y\\mid x)$ (slide 20-21)\nle etichette competono, le immagini no", fontsize=11)
    # (b) densita' condizionate e outlier
    xs = np.linspace(-7, 10, 900); pc, pdg = npdf(xs, *CAT), npdf(xs, *DOG)
    ax = fig.add_subplot(132)
    ax.plot(xs, pc, color=C["blue_d"], lw=2, label="$p(x\\mid\\mathrm{gatto})$"); ax.plot(xs, pdg, color=C["orange_d"], lw=2, label="$p(x\\mid\\mathrm{cane})$")
    ax.plot(xs, 0.5 * (pc + pdg), color="k", lw=1.6, ls="--", label="$p(x)$")
    ax.axvline(8, color=C["red_d"], lw=1.4); ax.text(7.7, 0.30, "$x=8$\noutlier", color=C["red_d"], ha="right", fontsize=10)
    ax.legend(fontsize=9, frameon=False, loc="upper left"); ax.set_xlabel("$x$")
    ax.set_title("generativo $p(x)$, $p(x\\mid y)$ (slide 22-25)\nogni densita' integra a 1", fontsize=11)
    # (c) posterior contro evidenza
    ax = fig.add_subplot(133)
    ax.plot(xs, sigmoid(4 * xs), color=C["blue_d"], lw=2.2); ax.set_ylabel("$p(\\mathrm{cane}\\mid x)$ (discriminativo)", color=C["blue_d"], fontsize=10)
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True); ax2.semilogy(xs, 0.5 * (pc + pdg), color=C["orange_d"], lw=2.2)
    ax2.set_ylabel("$p(x)$ (generativo, scala log)", color=C["orange_d"], fontsize=10); ax2.set_ylim(1e-12, 1)
    ax.axvline(8, color=C["red_d"], lw=1.4); ax.set_xlabel("$x$")
    ax.set_title("in $x=8$: il classificatore e' sicurissimo,\nil modello generativo lo 'rifiuta' (slide 24)", fontsize=11)
    fig.suptitle("Discriminativo e generativo: dove si 'spende' la probabilita'", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save(fig, "fig_disc_vs_gen.svg")
    for x, v in num_disc_gen().items():
        P(f"[disc/gen] x={x:>3}: p(x|gatto)={v['p_x_cat']:.3e}  p(x|cane)={v['p_x_dog']:.3e}  p(x)={v['p_x']:.3e}  p(cane|x)={v['post_dog']:.10f}")


# ------------------------------------------------------------------ FIGURA 3: ambiguita' e regressione L2 (slide 32-34)
def fig_ambiguity():
    A = num_ambiguity(); rng = np.random.default_rng(4)
    fig = mpl_fig(14, 4.8)
    ax = fig.add_subplot(121); xs = np.linspace(-3, 3, 800)
    ax.plot(xs, A["dens"](xs), color=C["blue_d"], lw=2.4, label="$p(x\\mid y)$ (due modi)")
    comp = rng.integers(0, 2, 14); smp = np.where(comp == 0, -A["m"], A["m"]) + A["s"] * rng.standard_normal(14)
    ax.scatter(smp, np.zeros(14) + 0.02, color=C["green_d"], s=40, zorder=4, label="campioni da $p(x\\mid y)$")
    ax.scatter([0], [A["dens0"]], color=C["red_d"], s=110, zorder=5, marker="X", label="uscita di una regressione $L_2$")
    ax.annotate(f"media $=0$, densita' $={A['dens0']:.1e}$", (0, A["dens0"]), (0.15, 0.25), fontsize=10, color=C["red_d"], arrowprops=dict(arrowstyle="->", color=C["red_d"]))
    ax.legend(fontsize=9, frameon=False, loc="upper center"); ax.set_xlabel("$x$")
    ax.set_title("molti output possibili per lo stesso input $y$", fontsize=11.5)
    ax = fig.add_subplot(122)
    vals = [A["mse_mean"], A["mse_mode"], 2 * A["var"]]; labs = ["predire la\nmedia (0)", "predire un\nmodo (1.5)", "campione\ncasuale"]
    b = ax.bar(labs, vals, color=[C["red"], C["yellow"], C["green"]], ec=C["gray_d"])
    for r_, v in zip(b, vals): ax.text(r_.get_x() + r_.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=11)
    ax.set_ylabel("errore quadratico atteso $E[(x-\\hat x)^2]$"); ax.set_ylim(0, 5.4)
    ax.set_title("l'$L_2$ premia la media (la piu' 'sfocata'):\nmodellare $p(x\\mid y)$ evita il problema", fontsize=11.5)
    fig.suptitle("Perche' servono modelli generativi: modellare l'ambiguita' (slide 32-34)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); save(fig, "fig_ambiguity.svg")
    P(f"[ambiguita'] E[x]=0, Var={A['var']:.2f}, densita' in 0 = {A['dens0']:.3e}, in un modo = {A['dens_mode']:.4f}; MSE media={A['mse_mean']:.2f}, modo={A['mse_mode']:.2f}, campione={2 * A['var']:.2f}")


# ------------------------------------------------------------------ FIGURA 4: tassonomia (slide 35-41)
def fig_taxonomy():
    fig, ax = canvas(150, 92, "Tassonomia dei modelli generativi (slide 35-41, da Goodfellow 2017)")
    box(ax, 50, 74, 50, 9, "Modelli generativi", fc=C["gray"], fs=12.5, weight="bold")
    box(ax, 8, 55, 62, 12, "Densita' ESPLICITA\nil modello puo' calcolare $p(x)$", fc=C["blue"], ec=C["blue_d"], fs=11)
    box(ax, 80, 55, 62, 12, "Densita' IMPLICITA\nnon calcola $p(x)$ ma sa campionare da $p(x)$", fc=C["orange"], ec=C["orange_d"], fs=10.5)
    arrow(ax, (68, 74), (39, 67)); arrow(ax, (82, 74), (111, 67))
    leaves = [(4, "Trattabile\nAUTOREGRESSIVI", C["blue"], C["blue_d"]), (40, "Approssimata\nVAE", C["blue"], C["blue_d"]),
              (78, "Diretta\nGAN", C["orange"], C["orange_d"]), (114, "Indiretta\nDIFFUSION", C["orange"], C["orange_d"])]
    for x0, lab, fc, ec in leaves: box(ax, x0, 35, 32, 11, lab, fc=fc, ec=ec, fs=10.5, weight="bold")
    for (xs_, ys_) in [((39, 55), (20, 46)), ((39, 55), (56, 46)), ((111, 55), (94, 46)), ((111, 55), (130, 46))]: arrow(ax, xs_, ys_)
    objs = ["calcola $p(x)$ davvero:\n$\\sum_t\\log p(x_t\\mid x_{<t})$", "limite inferiore\n(ELBO) su $\\log p(x)$", "gioco a due: $G$ contro $D$\ncampiona con $x=G(z)$", "procedura iterativa che\napprossima i campioni"]
    for (x0, _, fc, ec), o in zip(leaves, objs):
        box(ax, x0, 14, 32, 15, o, fc="#ffffff", ec=ec, fs=8.6, lw=1.2); arrow(ax, (x0 + 16, 35), (x0 + 16, 29), lw=1.2)
    box(ax, 3, 2, 144, 8, "Prima parte: modelli con densita' (autoregressivi, VAE); poi GAN: rinunciano a $p(x)$ ma permettono di campionare (slide 122).", fc=C["yellow"], ec=C["yellow_d"], fs=9.5)
    save(fig, "fig_taxonomy.svg")


# ------------------------------------------------------------------ FIGURA 5: massima verosimiglianza (slide 43-46)
def fig_mle():
    M = num_mle(); fig = mpl_fig(15.5, 4.8)
    ax = fig.add_subplot(131); mus = np.linspace(0.8, 4.0, 300)
    ll = np.array([M["ll"](m, M["var"]) for m in mus])
    ax.plot(mus, np.exp(ll), color=C["blue_d"], lw=2.4); ax.set_ylabel("verosimiglianza $L(\\mu)=\\prod_i p(x^{(i)})$", color=C["blue_d"], fontsize=10)
    a2 = ax.twinx(); a2.spines["right"].set_visible(True); a2.plot(mus, ll, color=C["red_d"], lw=2.4); a2.set_ylabel("$\\log L(\\mu)$", color=C["red_d"], fontsize=10)
    ax.axvline(M["mu"], color="k", ls="--", lw=1.2); ax.set_xlabel("$\\mu$"); ax.scatter(DATA_MLE, np.zeros(5), marker="|", s=300, color="k")
    ax.set_title(f"stesso massimo per $L$ e $\\log L$:\n$\\hat\\mu={M['mu']:.2f}$ (media campionaria)", fontsize=11)
    ax = fig.add_subplot(132); n = np.arange(1, 401); p = np.cumprod(np.full(400, 0.1)); ok = p > 0
    ax.plot(n, -n.astype(float), color=C["green_d"], lw=5, alpha=.5, label="$\\log_{10}$ esatto $=-n$ (somma dei log)")
    ax.plot(n[ok], np.log10(p[ok]), color=C["red_d"], lw=2, label="$\\log_{10}$ del prodotto in float64")
    ax.axvline(M["underflow_n"], color="k", ls=":"); ax.text(M["underflow_n"] - 4, -380, f"da $n={M['underflow_n']}$\nil prodotto vale 0.0", ha="right", fontsize=9.5)
    ax.set_ylim(-420, 15); ax.set_xlabel("numero di fattori $n$ (ciascuno $0.1$)"); ax.legend(fontsize=8.8, frameon=False, loc="upper right")
    ax.set_title("perche' il 'log trick' (slide 45): il prodotto va in underflow", fontsize=11)
    ax = fig.add_subplot(133); w = 0.36; idx = np.arange(3)
    ax.bar(idx - w / 2, M["pd"], w, color=C["blue"], ec=C["blue_d"], label="$p_{data}$"); ax.bar(idx + w / 2, M["q"], w, color=C["orange"], ec=C["orange_d"], label="$p_\\theta$")
    ax.set_xticks(idx); ax.set_xticklabels(["a", "b", "c"]); ax.legend(frameon=False, fontsize=10)
    ax.text(1.0, 0.52, f"$H(p_{{data}})={M['H']:.4f}$\n$H(p_{{data}},p_\\theta)={M['CE']:.4f}$\n$D_{{KL}}={M['KL']:.4f}$", ha="center", va="top", fontsize=10.5)
    ax.set_ylim(0, 0.62); ax.set_title("MLE = minimizzare l'entropia incrociata\n= minimizzare $D_{KL}(p_{data}\\Vert p_\\theta)$ + costante", fontsize=11)
    fig.suptitle("Massima verosimiglianza (slide 43-46)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save(fig, "fig_mle.svg")
    P(f"[mle] dati={DATA_MLE}: mu_hat={M['mu']:.2f}, var_MLE={M['var']:.4f}, sd={M['sd']:.4f}; log L(mu_hat)={M['ll_hat']:.4f}; log L(mu=2.0)={M['ll_at2']:.4f}")
    P(f"[mle] prodotto di n fattori 0.1: = 0.0 da n={M['underflow_n']}; log della somma per n=1000: {M['logsum_1000']:.3f}")
    P(f"[mle] categorica: H={M['H']:.4f}, CE={M['CE']:.4f}, KL={M['KL']:.4f}")


# ------------------------------------------------------------------ FIGURA 6: autoregressivi (slide 47-53)
def fig_autoregressive():
    ch = num_chain(); K = num_costs(); fig = mpl_fig(16, 5.0)
    ax = fig.add_subplot(131); ks = sorted(JOINT); xi = np.arange(8)
    ax.bar(xi - 0.2, [JOINT[k] for k in ks], 0.4, color=C["blue"], ec=C["blue_d"], label="tabella congiunta")
    ax.bar(xi + 0.2, [ch["prod"][k] for k in ks], 0.4, color=C["orange"], ec=C["orange_d"], hatch="//", label="$p(x_1)p(x_2\\mid x_1)p(x_3\\mid x_1,x_2)$")
    ax.set_xticks(xi); ax.set_xticklabels(ks, fontsize=9); ax.set_xlabel("$(x_1x_2x_3)$"); ax.legend(frameon=False, fontsize=8.6, loc="upper left")
    ax.set_title("regola della catena: esatta, nessuna ipotesi\n(slide 48)", fontsize=11)
    ax = fig.add_subplot(132); ax.set_xlim(0, 8); ax.set_ylim(0, 6); ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")
    cur = 21
    for r_ in range(6):
        for c_ in range(8):
            k = r_ * 8 + c_; fc = C["blue"] if k < cur else (C["red"] if k == cur else "#ffffff")
            ax.add_patch(Rectangle((c_, r_), 1, 1, fc=fc, ec=C["gray_d"], lw=.8)); ax.text(c_ + .5, r_ + .5, str(k + 1), ha="center", va="center", fontsize=7.5)
    ax.set_title("immagine come sequenza di subpixel (slide 51)\nazzurro = contesto, rosso = da predire (256 classi)", fontsize=11)
    ax = fig.add_subplot(133)
    vals = [K["subpix"], K["tiles"], K["pairs_sub"], K["pairs_tiles"]]
    lab = ["token:\nsubpixel", "token:\ntile 16x16", "coppie di\nattention:\nsubpixel", "coppie di\nattention:\ntile"]
    b = ax.bar(lab, vals, color=[C["red"], C["green"], C["red"], C["green"]], ec=C["gray_d"]); ax.set_yscale("log")
    for r_, v in zip(b, vals): ax.text(r_.get_x() + r_.get_width() / 2, v * 1.6, f"{v:.2e}", ha="center", fontsize=9.5)
    ax.set_ylim(1, 1e15); ax.tick_params(axis="x", labelsize=8.6)
    ax.set_title(f"immagine $1024\\times1024\\times3$ (slide 52-53)\ncoppie: {K['ratio']:,.0f} volte meno con i tile", fontsize=11)
    fig.suptitle("Modelli autoregressivi (slide 47-53)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save(fig, "fig_autoregressive.svg")
    P("[catena] p(x1=1)=%.2f; p(x2=1|x1=0)=%.2f, p(x2=1|x1=1)=%.2f; p(x3=1|00,01,10,11)=%s" % (ch["c1"], ch["c2"]["0"], ch["c2"]["1"], [round(ch["c3"][k], 4) for k in ("00", "01", "10", "11")]))
    P(f"[catena] max |congiunta - prodotto| = {max(abs(JOINT[k] - ch['prod'][k]) for k in JOINT):.2e};  somma = {sum(ch['prod'].values()):.6f}")
    P(f"[costi] 250x250x3 = {K['dim_250']};  1024x1024x3 = {K['subpix']} = {K['MiB']:.1f} MiB (a 8 bit);  tile 16x16: {K['tiles']} token")
    P(f"[costi] coppie di attention: {K['pairs_sub']:.4e} contro {K['pairs_tiles']:.4e}  (rapporto {K['ratio']:,.0f});  numero di immagini possibili = 10^{K['log10_images']:,.0f}")


# ------------------------------------------------------------------ FIGURA 7: autoencoder e PCA (slide 57-67)
def fig_autoencoder_pca():
    fig = mpl_fig(16, 5.2); rng = np.random.default_rng(2)
    ax = diag_ax(fig, [0.01, 0.10, 0.34, 0.76], 70, 40)
    box(ax, 1, 15, 9, 10, "$x$", fc=C["blue"], ec=C["blue_d"], fs=13); box(ax, 13, 12, 13, 16, "Encoder\n$f_\\phi$", fc=C["green"], ec=C["green_d"], fs=10.5)
    box(ax, 29, 17, 7, 6, "$z$", fc=C["yellow"], ec=C["yellow_d"], fs=12); box(ax, 39, 12, 13, 16, "Decoder\n$g_\\theta$", fc=C["orange"], ec=C["orange_d"], fs=10.5)
    box(ax, 55, 15, 12, 10, "$\\hat x$", fc=C["blue"], ec=C["blue_d"], fs=13)
    for a_, b_ in [(10, 13), (26, 29), (36, 39), (52, 55)]: arrow(ax, (a_, 20), (b_, 20))
    box(ax, 22, 31, 28, 7, "perdita $\\Vert x-\\hat x\\Vert_2^2$", fc="#ffffff", ec=C["red_d"], fs=10.5)
    arrow(ax, (5.5, 25), (22, 34), color=C["red_d"], ls="--", lw=1.2); arrow(ax, (61, 25), (50, 34), color=C["red_d"], ls="--", lw=1.2)
    txt(ax, 32.5, 11, "collo di bottiglia: $\\dim z<\\dim x$", fs=9.5, color=C["gray_d"]); txt(ax, 35, 5, "nessuna etichetta: solo dati grezzi (slide 59-60)", fs=9.5, color=C["gray_d"])
    txt(ax, 35, 38.8, "autoencoder", fs=12, weight="bold")
    # PCA lineare
    ax = fig.add_axes([0.38, 0.10, 0.27, 0.74]); Lc = np.linalg.cholesky(SIG_PCA); Xp = rng.standard_normal((90, 2)) @ Lc.T; pc = num_pca(); v1 = pc["v1"]
    ax.scatter(*Xp.T, s=14, color=C["gray_d"], alpha=.6); t = np.array([-4, 4]); ax.plot(t * v1[0], t * v1[1], color=C["red_d"], lw=2.2)
    for p_ in Xp[:22]:
        q = (p_ @ v1) * v1; ax.plot([p_[0], q[0]], [p_[1], q[1]], color=C["blue_d"], lw=.8)
    ax.set_aspect("equal"); ax.set_xlim(-4, 4); ax.set_ylim(-3, 3)
    ax.set_title(f"PCA: $z=W^\\top x,\\ \\hat x=Wz$ (slide 64)\nerrore atteso $=\\lambda_2={pc['eig'][1]:.1f}$", fontsize=11)
    # varieta' curva
    ax = fig.add_axes([0.71, 0.10, 0.27, 0.74]); Mf = num_manifold()
    ax.scatter(*Mf["X"].T, s=10, color=C["gray_d"]); ax.plot(*Mf["Xh"].T, color=C["red_d"], lw=2.2, label=f"PCA 1D: errore {Mf['mse_pca']:.3f}")
    ax.plot(*Mf["X"].T, color=C["green_d"], lw=1.4, ls="--", label="AE non lineare ($z=\\theta$): errore 0")
    for k in range(0, 300, 25): ax.plot([Mf["X"][k, 0], Mf["Xh"][k, 0]], [Mf["X"][k, 1], Mf["Xh"][k, 1]], color=C["blue_d"], lw=.8)
    ax.set_aspect("equal"); ax.legend(fontsize=8.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.04))
    ax.set_title("iperpiani lineari: le correlazioni non lineari\nsfuggono (slide 64)", fontsize=11)
    fig.suptitle("Autoencoder e PCA (slide 57-67)", fontsize=14, weight="bold", y=0.99); save(fig, "fig_autoencoder_pca.svg")
    P(f"[manifold] semicirconferenza: autovalori {np.round(Mf['eig'], 4)}; errore PCA 1D = {Mf['mse_pca']:.4f} (esatto 1/2-4/pi^2 = {Mf['var2_exact']:.4f}); AE non lineare = 0")


# ------------------------------------------------------------------ FIGURA 8: spazio latente, AE contro VAE (slide 66-68, 109-112)
def fig_vae_latent():
    S = num_latent_configs(); rng = np.random.default_rng(3); fig = mpl_fig(15.5, 5.9)
    prior = rng.standard_normal((500, 2))
    for k, (name, (r_, s_)) in enumerate(LATENT_CFG.items()):
        ax = fig.add_subplot(1, 3, k + 1); lim = 8.0 if r_ > 3 else 3.4; cen = latent_centers(r_)
        ax.scatter(*prior.T, s=7, color="#b0bec5", alpha=.8, label="campioni del prior $\\mathcal{N}(0,I)$")
        for j in range(3):
            pts = cen[j] + s_ * rng.standard_normal((80, 2)); ax.scatter(*pts.T, s=13, color=PAL[j])
            ax.add_patch(Circle(cen[j], 2 * s_, fc="none", ec=PAL[j], lw=1.8))
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_title(name + {0: "\n(slide 110; come l'AE, slide 68)", 1: "\n(slide 111)", 2: "\n(slide 112)"}[k], fontsize=11.5)
        ax.set_xlabel(f"KL medio $={S[name]['kl']:.2f}$,  separazione $={S[name]['sep']:.1f}$\nprior dentro un cluster: {100 * S[name]['hit']:.1f}%", fontsize=9.5)
    fig.suptitle("Le perdite del VAE 'litigano' (slide 109): tre classi nello spazio latente 2D (configurazioni illustrative)", fontsize=13.5, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save(fig, "fig_vae_latent.svg")
    for name, v in S.items(): P(f"[latente] {name}: centri a raggio {v['r']}, sigma {v['s']}: KL medio {v['kl']:.4f}, prior dentro 2 sigma di un centro {100 * v['hit']:.2f}%, separazione {v['sep']:.2f}")


# ------------------------------------------------------------------ FIGURA 9: architettura del VAE (slide 84-90, 102-109, 113)
def fig_vae_architecture():
    fig, ax = canvas(160, 100, "Architettura e addestramento del VAE (slide 84-90, 102-109, 113)")
    box(ax, 3, 66, 12, 12, "$x$", fc=C["blue"], ec=C["blue_d"], fs=14); box(ax, 21, 62, 24, 20, "Encoder\n$q_\\phi(z\\mid x)$", fc=C["green"], ec=C["green_d"], fs=11)
    box(ax, 51, 73, 13, 8, "$\\mu_{z|x}$", fc=C["yellow"], ec=C["yellow_d"], fs=11); box(ax, 51, 63, 13, 8, "$\\sigma_{z|x}$", fc=C["yellow"], ec=C["yellow_d"], fs=11)
    box(ax, 70, 63, 32, 18, "campiona $z$\n$z=\\mu+\\sigma\\odot\\epsilon$\n$\\epsilon\\sim\\mathcal{N}(0,I)$", fc=C["purple"], ec=C["purple_d"], fs=9.8)
    box(ax, 108, 62, 24, 20, "Decoder\n$p_\\theta(x\\mid z)$", fc=C["orange"], ec=C["orange_d"], fs=11); box(ax, 138, 66, 19, 12, "$\\hat x=\\mu_{x|z}$", fc=C["blue"], ec=C["blue_d"], fs=11.5)
    for p0, p1 in [((15, 72), (21, 72)), ((45, 77), (51, 77)), ((45, 67), (51, 67)), ((64, 77), (70, 76)), ((64, 67), (70, 68)), ((102, 72), (108, 72)), ((132, 72), (138, 72))]: arrow(ax, p0, p1)
    box(ax, 12, 42, 80, 10, "perdita sul prior: $D_{KL}\\left(q_\\phi(z\\mid x)\\,\\Vert\\,\\mathcal{N}(0,I)\\right)$", fc="#ffffff", ec=C["red_d"], fs=9.8)
    arrow(ax, (57, 63), (55, 52), color=C["red_d"], ls="--", lw=1.3)
    box(ax, 98, 42, 58, 10, "ricostruzione: $\\Vert x-\\hat x\\Vert^2/(2\\sigma^2)$", fc="#ffffff", ec=C["red_d"], fs=9.8)
    arrow(ax, (147, 66), (147, 52), color=C["red_d"], ls="--", lw=1.3)
    box(ax, 12, 27, 144, 10, "$-\\mathrm{ELBO}=\\mathrm{ricostruzione}+D_{KL}$: si minimizza con SGD, $\\mathbb{E}_q$ stimato con 1 campione di $\\epsilon$", fc=C["yellow"], ec=C["yellow_d"], fs=10)
    arrow(ax, (52, 42), (52, 37), lw=1.2); arrow(ax, (127, 42), (127, 37), lw=1.2)
    txt(ax, 3, 91, "ADDESTRAMENTO", fs=11, weight="bold", color=C["gray_d"], ha="left"); txt(ax, 3, 18.5, "GENERAZIONE (slide 113)", fs=11, weight="bold", color=C["gray_d"], ha="left")
    box(ax, 6, 3, 30, 11, "$z\\sim\\mathcal{N}(0,I)$", fc=C["purple"], ec=C["purple_d"], fs=11.5); box(ax, 46, 3, 30, 11, "Decoder (lo stesso)", fc=C["orange"], ec=C["orange_d"], fs=11)
    box(ax, 86, 3, 66, 11, "$x\\sim p_\\theta(x\\mid z)$, di solito si mostra la media $\\mu_{x|z}$", fc=C["blue"], ec=C["blue_d"], fs=10)
    arrow(ax, (36, 8.5), (46, 8.5)); arrow(ax, (76, 8.5), (86, 8.5))
    save(fig, "fig_vae_architecture.svg")


# ------------------------------------------------------------------ FIGURA 10: ELBO sul modello lineare-gaussiano (slide 91-101)
def fig_elbo():
    T = num_toy(); pm, ps = T["pm"], T["ps"]; lp = T["logpx"]; fig = mpl_fig(16, 5.0)
    ax = fig.add_subplot(131); ms = np.linspace(-1.0, 3.0, 300); el = toy_elbo(ms, ps)
    ax.plot(ms, el, color=C["blue_d"], lw=2.4, label="ELBO$(m,s^*)$"); ax.axhline(lp, color=C["red_d"], ls="--", lw=1.8, label=f"$\\log p(x)={lp:.3f}$")
    ax.fill_between(ms, el, lp, color=C["red"], alpha=.5); ax.axvline(pm, color="k", ls=":", lw=1.2)
    ax.text(pm + 0.1, -9.0, f"$m^*={pm:.1f}$ (media del\nposterior vero)", fontsize=9.8); ax.text(-0.9, -4.2, "area rossa:\n$D_{KL}(q\\Vert p(z\\mid x))\\geq0$", fontsize=9.8, color=C["red_d"])
    ax.set_ylim(-12, 0.5); ax.set_xlabel("media $m$ di $q=\\mathcal{N}(m,s^{*2})$"); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax.set_title("ELBO $\\leq\\log p(x)$, uguale solo se $q=p(z\\mid x)$ (slide 100)", fontsize=10.5)
    ax = fig.add_subplot(132); ss = np.linspace(0.06, 1.4, 300)
    ax.plot(ss, toy_recon(pm, ss), color=C["orange_d"], lw=2, label="ricostruzione $E_q[\\log p(x\\mid z)]$"); ax.plot(ss, -toy_kl_prior(pm, ss), color=C["green_d"], lw=2, label="$-D_{KL}(q\\Vert p(z))$")
    ax.plot(ss, toy_elbo(pm, ss), color=C["blue_d"], lw=2.8, label="ELBO"); ax.axhline(lp, color=C["red_d"], ls="--", lw=1.4); ax.axvline(ps, color="k", ls=":", lw=1.2)
    ax.text(ps + 0.03, -6.8, f"$s^*={ps:.3f}$\n(dev. std del posterior)", fontsize=9.5); ax.set_ylim(-8, 0.5)
    ax.set_xlabel("deviazione standard $s$ di $q$ (con $m=m^*$)"); ax.legend(frameon=False, fontsize=8.8, loc="lower right")
    ax.set_title("la ricostruzione vuole $s$ piccolo, il prior vuole $s=1$ (slide 109)", fontsize=10.5)
    ax = fig.add_subplot(133); names = list(T["rows"]); w = 0.24; xi = np.arange(len(names))
    for k, (key, col, lab) in enumerate([("recon", C["orange_d"], "ricostruzione"), ("kl", C["green_d"], "$-D_{KL}$ dal prior"), ("elbo", C["blue_d"], "ELBO")]):
        vals = [(-1 if key == "kl" else 1) * T["rows"][n][key] for n in names]; ax.bar(xi + (k - 1) * w, vals, w, color=col, label=lab)
    ax.axhline(lp, color=C["red_d"], ls="--", lw=1.6)
    for i, n in enumerate(names): ax.text(i, 0.7, f"gap $={T['rows'][n]['gap']:.2f}$", ha="center", fontsize=9.5, color=C["red_d"])
    ax.set_xticks(xi); ax.set_xticklabels([n.replace("q = ", "q =\n") for n in names], fontsize=8.8); ax.set_ylim(-14, 2.6); ax.legend(frameon=False, fontsize=8.8, loc="lower right")
    ax.set_title(f"tre scelte di $q$ per $x=2$ (linea: $\\log p(x)={lp:.3f}$)", fontsize=10.5)
    fig.suptitle("ELBO nel modello lineare-gaussiano ($p(z)=\\mathcal{N}(0,1)$, $p(x\\mid z)=\\mathcal{N}(1.5z,0.5^2)$): tutto in forma chiusa", fontsize=13, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); save(fig, "fig_elbo.svg")
    P(f"[elbo] log p(x)={lp:.4f};  posterior vero N({pm:.2f}, {T['pv']:.2f}) (sd {ps:.4f})")
    for n, r_ in T["rows"].items(): P(f"[elbo] {n}: ricostruzione={r_['recon']:.4f}, KL(q||prior)={r_['kl']:.4f}, ELBO={r_['elbo']:.4f}, KL(q||posterior)={r_['gap']:.4f}, controllo log p - ELBO - gap = {r_['check']:.1e}")


# ------------------------------------------------------------------ FIGURA 11: KL chiusa e riparametrizzazione (slide 98, 106)
def fig_kl_reparam():
    R = num_reparam(); rows = num_kl_check(); fig = mpl_fig(16, 5.0)
    ax = fig.add_subplot(131); xs = np.linspace(-3.5, 3.5, 500); mu, s = 1.0, 0.5
    ax.plot(xs, npdf(xs, 0, 1), color=C["gray_d"], lw=2, label="prior $\\mathcal{N}(0,1)$"); ax.plot(xs, npdf(xs, mu, s), color=C["blue_d"], lw=2.4, label="$q=\\mathcal{N}(1,0.5^2)$")
    ax.fill_between(xs, npdf(xs, mu, s), color=C["blue"], alpha=.6); ax.legend(frameon=False, fontsize=9.5)
    ax.text(-3.3, 0.55, f"$D_{{KL}}=\\frac{{1}}{{2}}(\\mu^2+\\sigma^2-1-\\ln\\sigma^2)$\n$=\\frac{{1}}{{2}}(1+0.25-1+1.386)={kl_gauss(mu, s, 0, 1):.4f}$", fontsize=10.2)
    ax.set_ylim(0, 0.95); ax.set_title("KL in forma chiusa tra gaussiane (slide 98)", fontsize=11)
    ax = fig.add_subplot(132); xi = np.arange(len(rows)); w = 0.38
    ax.bar(xi - w / 2, [r_[2] for r_ in rows], w, color=C["blue"], ec=C["blue_d"], label="formula"); ax.bar(xi + w / 2, [r_[3] for r_ in rows], w, color=C["orange"], ec=C["orange_d"], hatch="//", label="integrazione numerica")
    ax.set_xticks(xi); ax.set_xticklabels([f"({r_[0]:g}, {r_[1]:g})" for r_ in rows], fontsize=9); ax.set_xlabel("$(\\mu,\\sigma)$ di $q$"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title(f"verifica: errore massimo {max(abs(r_[2] - r_[3]) for r_ in rows):.1e}", fontsize=11)
    ax = fig.add_subplot(133); bins = np.linspace(-14, 18, 90)
    ax.hist(np.clip(R["g_sf"], -14, 18), bins=bins, density=True, color=C["orange"], alpha=.75, label=f"score-function: dev. std {R['sf_mu'][1]:.2f}")
    ax.hist(R["g_rep"], bins=bins, density=True, color=C["blue"], alpha=.85, label=f"riparametrizzazione: dev. std {R['rep_mu'][1]:.2f}")
    ax.axvline(R["true_mu"], color="k", ls="--", lw=1.4); ax.set_xlabel("stima di $\\partial E_{z\\sim q}[z^2]/\\partial\\mu$ (vero: 2)"); ax.legend(frameon=False, fontsize=8.8, loc="upper right")
    ax.set_title("perche' riparametrizzare (slide 106): stesso valore atteso,\nvarianza molto minore", fontsize=11)
    fig.suptitle("Due ingredienti tecnici del VAE", fontsize=14, weight="bold", y=1.0); fig.tight_layout(rect=[0, 0, 1, 0.92]); save(fig, "fig_kl_reparam.svg")
    for mu_, s_, f_, n_ in rows: P(f"[KL] N({mu_},{s_}^2) contro N(0,1): formula {f_:.6f}, numerica {n_:.6f}")
    P(f"[KL] mu=(0.5,-1.0), sigma=(0.8,0.5) in dimensione 2: KL = {kl_diag_to_std([0.5, -1.0], [0.8, 0.5]):.4f}")
    P(f"[reparam] f(z)=z^2, mu=1, s=0.5: vero d/dmu={R['true_mu']}, d/ds={R['true_s']};  riparam. d/dmu {R['rep_mu'][0]:.3f} (sd {R['rep_mu'][1]:.3f}), d/ds {R['rep_s'][0]:.3f} (sd {R['rep_s'][1]:.3f});  score-function d/dmu {R['sf_mu'][0]:.3f} (sd {R['sf_mu'][1]:.3f}), d/ds {R['sf_s'][0]:.3f} (sd {R['sf_s'][1]:.3f})")


# ------------------------------------------------------------------ FIGURA 12: campionamento e disentangling (slide 113-114)
def fig_disentangle():
    fig = mpl_fig(14, 6.2); n = 9; u = (np.arange(n) + 0.5) / n; z = np.array([phi_inv(v) for v in u])
    ax = fig.add_subplot(121); Z1, Z2 = np.meshgrid(z, z, indexing="ij")
    ax.scatter(Z2.ravel(), Z1.ravel(), s=26, color=C["blue_d"])
    for rr in (1, 2): ax.add_patch(Circle((0, 0), rr, fc="none", ec=C["gray_d"], ls="--", lw=1))
    ax.set_xlabel("$z_2$"); ax.set_ylabel("$z_1$"); ax.set_aspect("equal"); ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4)
    ax.set_title("griglia di visita: $z_j=\\Phi^{-1}(u_j)$, $u\\in\\{\\frac{1}{18},\\frac{3}{18},\\dots\\}$", fontsize=11)
    ax = fig.add_subplot(122); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-0.8, n + 0.2); ax.set_ylim(-n - 0.2, 1.0)
    for i in range(n):
        for j in range(n):
            wd = 0.46 * np.exp(0.35 * z[j]); hg = 0.46 * np.exp(-0.35 * z[j]); ang = 30.0 * z[i]
            ax.add_patch(Ellipse((j + 0.5, -i - 0.5), wd, hg, angle=ang, fc=plt.cm.viridis((z[i] + 2) / 4), ec="k", lw=.6))
    ax.annotate("", xy=(-0.5, -n + 0.3), xytext=(-0.5, -0.3), arrowprops=dict(arrowstyle="-|>", color=C["red_d"], lw=2)); ax.text(-0.75, -n / 2, "varia $z_1$ (rotazione)", rotation=90, va="center", ha="center", fontsize=10, color=C["red_d"])
    ax.annotate("", xy=(n - 0.3, 0.55), xytext=(0.3, 0.55), arrowprops=dict(arrowstyle="-|>", color=C["red_d"], lw=2)); ax.text(n / 2, 0.85, "varia $z_2$ (allungamento)", ha="center", fontsize=10, color=C["red_d"])
    ax.set_title("decoder illustrativo (non addestrato): $z_1\\to$ angolo, $z_2\\to$ forma", fontsize=11)
    fig.suptitle("Campionamento e 'disentangling' (slide 113-114): un prior diagonale rende le coordinate indipendenti", fontsize=13, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save(fig, "fig_disentangle.svg")
    P(f"[griglia] z_j = Phi^-1((j+0.5)/9) = {np.round(z, 3)}")


# ------------------------------------------------------------------ FIGURA 13: setup GAN (slide 123-127)
def fig_gan_setup():
    fig = mpl_fig(15, 7.4); ax = diag_ax(fig, [0.01, 0.40, 0.98, 0.56], 150, 52)
    box(ax, 3, 32, 18, 10, "$z\\sim p(z)$\n(es. gaussiana)", fc=C["purple"], ec=C["purple_d"], fs=10); box(ax, 28, 29, 22, 16, "Generatore\n$G_\\theta$", fc=C["orange"], ec=C["orange_d"], fs=11.5)
    box(ax, 57, 32, 18, 10, "$G(z)$\n(finto)", fc=C["red"], ec=C["red_d"], fs=10.5); box(ax, 57, 8, 18, 10, "$x\\sim p_{data}$\n(vero)", fc=C["green"], ec=C["green_d"], fs=10.5)
    box(ax, 84, 17, 24, 18, "Discriminatore\n$D_\\phi$", fc=C["blue"], ec=C["blue_d"], fs=11.5); box(ax, 116, 22, 30, 8, "$D(x)\\in[0,1]$", fc=C["yellow"], ec=C["yellow_d"], fs=11)
    for p0, p1 in [((21, 37), (28, 37)), ((50, 37), (57, 37)), ((75, 37), (84, 30)), ((75, 13), (84, 22)), ((108, 26), (116, 26))]: arrow(ax, p0, p1)
    arrow(ax, (96, 35), (39, 45), color=C["red_d"], ls="--", rad=0.25); txt(ax, 70, 50, "gradiente per $G$ attraverso $D$", fs=9.5, color=C["red_d"])
    txt(ax, 131, 15, "$D$ vuole: $D(\\mathrm{vero})\\to1$, $D(\\mathrm{finto})\\to0$", fs=10, color=C["blue_d"]); txt(ax, 131, 9, "$G$ vuole: $D(G(z))\\to1$ (ingannare $D$)", fs=10, color=C["orange_d"])
    txt(ax, 3, 50, "Generatore e discriminatore (slide 123-127)", fs=12, weight="bold", ha="left")
    xs = np.linspace(-6, 6, 500); stages = [(-3.0, 0.6, "inizio: $p_G$ lontana da $p_{data}$,\n$D$ separa facilmente"), (-1.0, 1.4, "durante: $p_G$ si avvicina"), (0.0, 1.0, "ideale: $p_G=p_{data}$, $D^*=1/2$")]
    for k, (m_, s_, tt) in enumerate(stages):
        a = fig.add_axes([0.06 + k * 0.32, 0.07, 0.26, 0.26]); pg = npdf(xs, m_, s_); pdd = npdf(xs, 0, 1)
        a.plot(xs, pdd, color=C["green_d"], lw=2, label="$p_{data}$"); a.plot(xs, pg, color=C["orange_d"], lw=2, label="$p_G$")
        a2 = a.twinx(); a2.spines["right"].set_visible(True); a2.plot(xs, pdd / (pdd + pg), color=C["blue_d"], lw=1.6, ls="--", label="$D^*(x)$"); a2.set_ylim(0, 1.05)
        a.set_title(tt, fontsize=9.8); a.set_yticks([])
        if k == 0: a.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.text(0.5, 0.01, "tre fasi illustrative: $p_G$ e' fissata a mano, $D^*=p_{data}/(p_{data}+p_G)$ e' calcolata (slide 139)", ha="center", fontsize=9.5, color=C["gray_d"])
    save(fig, "fig_gan_setup.svg")


# ------------------------------------------------------------------ FIGURA 14: D ottimo e valore del gioco (slide 128-141)
def fig_gan_optimal_d():
    G = num_gan(); fig = mpl_fig(16, 5.0)
    ax = fig.add_subplot(131); xs = np.linspace(-4, 6, 600)
    ax.plot(xs, npdf(xs, 0, 1), color=C["green_d"], lw=2.2, label="$p_{data}=\\mathcal{N}(0,1)$"); ax.plot(xs, npdf(xs, 2, 1), color=C["orange_d"], lw=2.2, label="$p_G=\\mathcal{N}(2,1)$")
    a2 = ax.twinx(); a2.spines["right"].set_visible(True); a2.plot(xs, sigmoid(-2 * xs + 2), color=C["blue_d"], lw=2.4, ls="--", label="$D^*(x)$"); a2.set_ylim(0, 1.05); a2.set_ylabel("$D^*(x)$", color=C["blue_d"])
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_xlabel("$x$"); ax.set_title("$D^*(x)=\\frac{p_{data}(x)}{p_{data}(x)+p_G(x)}$ (slide 139)", fontsize=11)
    ax = fig.add_subplot(132); ds = np.linspace(0, 6, 25); cg = np.array([-np.log(4) + 2 * js_gauss(d_) for d_ in ds])
    ax.plot(ds, cg, color=C["blue_d"], lw=2.4); ax.axhline(-np.log(4), color=C["red_d"], ls="--", lw=1.4); ax.axhline(0, color=C["gray_d"], ls=":", lw=1.2)
    ax.scatter([0, 2], [-np.log(4), G["C"]], color=C["red_d"], zorder=5)
    ax.text(0.15, -np.log(4) + 0.06, "$-\\log4=-1.386$ (minimo, $p_G=p_{data}$)", fontsize=9.3, color=C["red_d"]); ax.text(2.1, G["C"] - 0.13, f"$\\delta=2$: {G['C']:.3f}", fontsize=9.5)
    ax.set_xlabel("distanza $\\delta$ tra le medie di $p_G$ e $p_{data}$"); ax.set_ylabel("$\\max_D V(G,D)=-\\log4+2\\,\\mathrm{JSD}$"); ax.set_ylim(-1.5, 0.15)
    ax.set_title("l'obiettivo esterno e' minimo se $p_G=p_{data}$ (slide 140)", fontsize=11)
    ax = fig.add_subplot(133); labs = list(G["V"]); vals = [G["V"][k] for k in labs]
    b = ax.bar(labs, vals, color=[C["blue"], C["gray"], C["yellow"], C["yellow"]], ec=C["gray_d"])
    for r_, v in zip(b, vals): ax.text(r_.get_x() + r_.get_width() / 2, v - 0.07, f"{v:.3f}", ha="center", va="top", fontsize=10)
    ax.set_ylim(-1.7, 0.1); ax.set_ylabel("$V(G,D)$ con $G$ fisso"); ax.tick_params(axis="x", labelsize=9)
    ax.set_title("nessun altro $D$ supera $D^*$ (slide 139)", fontsize=11)
    fig.suptitle("Perche' il minimax e' un buon obiettivo (slide 138-141)", fontsize=14, weight="bold", y=1.0); fig.tight_layout(rect=[0, 0, 1, 0.92]); save(fig, "fig_gan_optimal_d.svg")
    P(f"[gan] p_data=N(0,1), p_G=N(2,1): V(G,D*)={G['V']['D*']:.4f};  -log4+2 JSD = {G['C']:.4f} con JSD={G['js'][2.0]:.4f} nat (max ln2={G['ln2']:.4f})")
    P(f"[gan] V per altri D: " + ", ".join(f"{k}: {v:.4f}" for k, v in G["V"].items() if k != "D*") + f";  -log4={G['minus_log4']:.4f}")
    P("[gan] JSD contro distanza tra le medie: " + ", ".join(f"d={k:g}: {v:.4f}" for k, v in G["js"].items()))
    P(f"[gan] D*(0)={sigmoid(2.0):.4f}, D*(1)=0.5, D*(2)={sigmoid(-2.0):.4f}")


# ------------------------------------------------------------------ FIGURA 15: saturazione (slide 135-137)
def fig_gan_saturation():
    S = num_saturation(); fig = mpl_fig(16, 4.9)
    ax = fig.add_subplot(131); d = np.linspace(0.002, 0.998, 500)
    ax.plot(d, np.log(1 - d), color=C["red_d"], lw=2.4, label="saturante: $\\log(1-D(G(z)))$"); ax.plot(d, -np.log(d), color=C["green_d"], lw=2.4, label="non saturante: $-\\log D(G(z))$")
    ax.set_ylim(-4, 5); ax.set_xlabel("$D(G(z))$"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("perdita di $G$ contro $D(G(z))$", fontsize=11)
    ax = fig.add_subplot(132); a = np.linspace(-8, 8, 400); sg = sigmoid(a)
    ax.plot(a, -sg, color=C["red_d"], lw=2.4, label="saturante: $-\\sigma(a)$"); ax.plot(a, -(1 - sg), color=C["green_d"], lw=2.4, label="non saturante: $-(1-\\sigma(a))$")
    ax.axvspan(-8, 0, color=C["yellow"], alpha=.5); ax.text(-7.6, -0.18, "inizio: $D(G(z))\\approx0$", fontsize=9.5)
    ax.set_xlabel("logit $a$ di $D$ su $G(z)$ ($D=\\sigma(a)$)"); ax.set_ylabel("$\\partial\\,\\mathrm{perdita}/\\partial a$"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("gradiente rispetto al logit: sparisce solo quello saturante", fontsize=11)
    ax = fig.add_subplot(133); keys = list(S); xi = np.arange(len(keys)); w = 0.36
    ax.bar(xi - w / 2, [abs(S[k]["g_sat"]) for k in keys], w, color=C["red"], ec=C["red_d"], label="saturante"); ax.bar(xi + w / 2, [abs(S[k]["g_ns"]) for k in keys], w, color=C["green"], ec=C["green_d"], label="non saturante")
    for i, k in enumerate(keys): ax.text(i, 1.04, f"$D={S[k]['D']:.3f}$", ha="center", fontsize=9.5)
    ax.set_xticks(xi); ax.set_xticklabels([f"$a={k:g}$" for k in keys]); ax.set_ylim(0, 1.2); ax.legend(frameon=False, fontsize=9, loc="center right"); ax.set_ylabel("$|\\partial\\,\\mathrm{perdita}/\\partial a|$")
    ax.set_title("in $a=-5$ il rapporto e' $e^5\\approx148$", fontsize=11)
    fig.suptitle("Il problema dei gradienti all'inizio dell'addestramento e la sua soluzione (slide 135-137)", fontsize=13.5, weight="bold", y=1.0); fig.tight_layout(rect=[0, 0, 1, 0.92]); save(fig, "fig_gan_saturation.svg")
    for k, v in S.items(): P(f"[saturazione] a={k:>4}: D={v['D']:.4f}, grad saturante={v['g_sat']:.4f}, grad non saturante={v['g_ns']:.4f}, rapporto (1-D)/D={v['ratio']:.3f}")


# ------------------------------------------------------------------ FIGURA 16: dinamica del gioco, nessuna curva di loss (slide 132-134, 141)
def fig_gan_dynamics():
    Bl = num_bilinear(); fig = mpl_fig(16, 5.0)
    g = np.linspace(-1.8, 1.8, 200); X, Y = np.meshgrid(g, g)
    for k, (key, ttl, col) in enumerate([("sim", "aggiornamenti simultanei", C["red_d"]), ("alt", "aggiornamenti alternati", C["green_d"])]):
        ax = fig.add_subplot(1, 3, k + 1); ax.contour(X, Y, X * Y, levels=15, colors="#cfd8dc", linewidths=.8); path = Bl[key]; ax.plot(path[:, 0], path[:, 1], color=col, lw=1.8)
        ax.scatter(*path[0], color="k", zorder=5); ax.scatter(*path[-1], color=col, marker="*", s=130, zorder=5); ax.scatter(0, 0, color="k", marker="x", s=60, zorder=5)
        ax.set_aspect("equal"); ax.set_xlabel("$x$ (minimizza)"); ax.set_ylabel("$y$ (massimizza)"); ax.set_title(ttl + "\n(" + ("il raggio cresce" if key == "sim" else "il raggio resta limitato") + ")", fontsize=11)
    ax = fig.add_subplot(133); t = np.arange(len(Bl["sim"]))
    ax.plot(t, np.hypot(Bl["sim"][:, 0], Bl["sim"][:, 1]), color=C["red_d"], lw=2.2, label="simultanei"); ax.plot(t, np.hypot(Bl["alt"][:, 0], Bl["alt"][:, 1]), color=C["green_d"], lw=2.2, label="alternati")
    ax.axhline(1, color="k", ls=":", lw=1); ax.set_xlabel("passo"); ax.set_ylabel("distanza dall'equilibrio $(0,0)$"); ax.legend(frameon=False, fontsize=10)
    ax.set_title("gioco $V=xy$, $\\eta=0.1$: nessuna 'loss' che scenda (slide 134)", fontsize=11)
    fig.suptitle("Un minimax non e' una minimizzazione: la discesa del gradiente puo' orbitare o divergere (slide 132-134, 141)", fontsize=13, weight="bold", y=1.0); fig.tight_layout(rect=[0, 0, 1, 0.92]); save(fig, "fig_gan_dynamics.svg")
    P(f"[bilineare] eta=0.1, 100 passi da (1,0): raggio simultaneo = {Bl['r_sim']:.4f} (teoria (1+eta^2)^(passi/2) = {Bl['factor']:.4f});  alternato: raggio in [{Bl['r_alt_min']:.4f}, {Bl['r_alt_max']:.4f}]")


# ------------------------------------------------------------------ FIGURA 17: DC-GAN (slide 142-143)
def fig_dcgan():
    D = num_dcgan(); fig, ax = canvas(160, 92, "DC-GAN: il generatore e' una pila di convoluzioni trasposte (slide 142)")
    box(ax, 2, 53, 14, 10, "$z$\n$\\mathbb{R}^{100}$", fc=C["purple"], ec=C["purple_d"], fs=10)
    xs0 = 33.0; step = 26.0; hs = [8 + 0.55 * s_ for s_ in D["sizes"]]
    arrow(ax, (16, 58), (xs0 - 1, 58)); txt(ax, 25, 63.5, "proietta e\nrimodella", fs=8.3, color=C["gray_d"]); txt(ax, 25, 51.8, f"{D['proj'] / 1e6:.2f} M", fs=8.6, color=C["red_d"])
    for i, (s_, c_) in enumerate(zip(D["sizes"], D["ch"])):
        x0 = xs0 + i * step; fc = C["green"] if i < 4 else C["blue"]
        box(ax, x0, 58 - hs[i] / 2, 15, hs[i], f"${s_}\\times{s_}$\n$\\times{c_}$", fc=fc, ec=C["green_d"] if i < 4 else C["blue_d"], fs=9.2)
        if i < 4:
            arrow(ax, (x0 + 15, 58), (x0 + step - 1, 58)); txt(ax, x0 + 20.5, 63.5, "ConvT $5\\times5$\nstride 2", fs=8.2, color=C["gray_d"]); txt(ax, x0 + 20.5, 51.8, f"{D['convs'][i] / 1e6:.2f} M", fs=8.6, color=C["red_d"])
    box(ax, 3, 18, 74, 14, "dimensione dell'uscita (nota 5): $n_{out}=(n-1)s-2p+k+p_{out}$\ncon $k=5,\\ s=2,\\ p=2,\\ p_{out}=1$:  $4\\to8\\to16\\to32\\to64$", fc=C["yellow"], ec=C["yellow_d"], fs=9.3)
    box(ax, 82, 18, 74, 14, f"parametri (solo pesi): {D['total'] / 1e6:.2f} M totali\n(proiezione {D['proj'] / 1e6:.2f} M + convoluzioni {sum(D['convs']) / 1e6:.2f} M)", fc=C["gray"], ec=C["gray_d"], fs=9.8)
    box(ax, 3, 3, 153, 12, "Discriminatore: specchio del generatore (convoluzioni con stride 2, leaky ReLU, uscita sigmoide).\nRadford et al., ICLR 2016: primo GAN che funziona su dati non giocattolo (slide 142).", fc="#ffffff", ec=C["gray_d"], fs=9.2)
    save(fig, "fig_dcgan.svg")
    P(f"[dcgan] dimensioni: {D['sizes']}, uscite della formula: {D['outs']} (da 4,8,16,32)")
    P(f"[dcgan] parametri: proiezione {D['proj']:,}; convoluzioni {D['convs']} (somma {sum(D['convs']):,}); totale {D['total']:,}")


# ==================================================================================================
if __name__ == "__main__":
    print("Genero le figure della nota 8 (Generative Models: autoregressivi, VAE, GAN):")
    for fn in (fig_sup_vs_unsup, fig_disc_vs_gen, fig_ambiguity, fig_taxonomy, fig_mle, fig_autoregressive, fig_autoencoder_pca,
               fig_vae_latent, fig_vae_architecture, fig_elbo, fig_kl_reparam, fig_disentangle, fig_gan_setup, fig_gan_optimal_d,
               fig_gan_saturation, fig_gan_dynamics, fig_dcgan):
        fn()
