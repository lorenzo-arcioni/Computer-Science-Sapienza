#!/usr/bin/env python3
"""
Genera tutte le figure SVG usate nella nota "AMLCV - Machine Unlearning".

Uso:   python genera_figure_unlearning.py      (crea la cartella ./img con gli SVG)
Requisiti: numpy, matplotlib
Nota: gli esempi numerici (memorizzazione, Amnesiac, entropy maximization, toy di
      unlearning, MIA) sono SIMULAZIONI reali con seed fisso scritte in numpy puro
      (nessun framework di deep learning): non sono valori copiati dalle slide,
      ma riproducono qualitativamente i fenomeni mostrati nelle slide.
"""
import copy
import os
from math import erf, sqrt

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "svg.fonttype": "path",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

BLUE, ORANGE, GREEN, RED, GRAY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f"
GOLD, PINK = "#bf9000", "#ea9999"
CLASS_COL = [BLUE, ORANGE, GREEN]          # cat, dog, cow (nelle figure "toy")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), format="svg", bbox_inches="tight")
    plt.close(fig)
    print("creato", name)


def box(ax, x, y, w, h, text, fc, ec="k", fs=9, tc="k", lw=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, p, q, color="k", lw=1.5, style="->", ls="-"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls))


# ============================================================================
# Piccola libreria numpy: softmax, MLP con backprop manuale, Adam, AUC
# ============================================================================
def softmax(s):
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def onehot(y, C):
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def mlp_init(sizes, rng):
    """Inizializzazione di He (nota 2, sez. 4): std = sqrt(2/fan_in)."""
    return [[rng.normal(0, np.sqrt(2.0 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]


def mlp_forward(P, X):
    hs, h = [X], X
    for l, (W, b) in enumerate(P):
        s = h @ W + b
        h = np.maximum(0, s) if l < len(P) - 1 else s      # ReLU negli strati nascosti
        hs.append(h)
    return hs                                               # hs[-1] = logit


def mlp_backward(P, hs, dlog):
    """Backprop (nota 1, sez. 9): dlog = dL/d(logit)."""
    G, d = [None] * len(P), dlog
    for l in reversed(range(len(P))):
        W, _ = P[l]
        G[l] = [hs[l].T @ d, d.sum(0)]
        if l > 0:
            d = (d @ W.T) * (hs[l] > 0)
    return G


class Adam:
    def __init__(self, P, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = [[np.zeros_like(a) for a in p] for p in P]
        self.v = [[np.zeros_like(a) for a in p] for p in P]

    def step(self, P, G):
        self.t += 1
        for l in range(len(P)):
            for j in range(2):
                self.m[l][j] = self.b1 * self.m[l][j] + (1 - self.b1) * G[l][j]
                self.v[l][j] = self.b2 * self.v[l][j] + (1 - self.b2) * G[l][j] ** 2
                mh = self.m[l][j] / (1 - self.b1 ** self.t)
                vh = self.v[l][j] / (1 - self.b2 ** self.t)
                P[l][j] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def train_ce(P, X, y, steps, lr, C):
    """Full-batch Adam sulla cross-entropy."""
    opt = Adam(P, lr)
    for _ in range(steps):
        hs = mlp_forward(P, X)
        p = softmax(hs[-1])
        opt.step(P, mlp_backward(P, hs, (p - onehot(y, C)) / len(y)))


def train_gd(P, X, y, steps, lr, C):
    """Full-batch gradient descent 'liscio' (serve per la figura di Zhang et al.)."""
    losses = []
    for _ in range(steps):
        hs = mlp_forward(P, X)
        p = softmax(hs[-1])
        losses.append(float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()))
        G = mlp_backward(P, hs, (p - onehot(y, C)) / len(y))
        for l in range(len(P)):
            for j in range(2):
                P[l][j] -= lr * G[l][j]
    return np.array(losses)


def unlearn_entropy(P, Xr, yr, Xf, lam, steps, lr, C):
    """Unlearning approssimato: CE sul retain + lam * (-H(p)) sul forget (nota, sez. 9).
    Gradiente di  g = sum_k p_k log p_k = -H  rispetto al logit s_j:   p_j (log p_j + H)."""
    opt = Adam(P, lr)
    X = np.vstack([Xr, Xf])
    nr, nf = len(Xr), len(Xf)
    for _ in range(steps):
        hs = mlp_forward(P, X)
        p = softmax(hs[-1])
        d = np.zeros_like(p)
        d[:nr] = (p[:nr] - onehot(yr, C)) / nr
        pf = p[nr:]
        lp = np.log(pf + 1e-12)
        H = -(pf * lp).sum(1, keepdims=True)
        d[nr:] = lam * pf * (lp + H) / nf
        opt.step(P, mlp_backward(P, hs, d))


def per_sample_loss(P, X, y):
    p = softmax(mlp_forward(P, X)[-1])
    return -np.log(p[np.arange(len(y)), y] + 1e-12)


def auc_score(pos, neg):
    """AUC = P(score_pos > score_neg) (Mann-Whitney, ranghi mediati sui pareggi)."""
    s = np.concatenate([pos, neg])
    order = s.argsort(kind="mergesort")
    ss = s[order]
    ranks = np.arange(1, len(s) + 1, dtype=float)
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[i:j + 1] = ranks[i:j + 1].mean()
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ============================================================================
# Toy di unlearning (usato da fig_toy_unlearning e fig_mia_loss)
# ============================================================================
CENTERS = np.array([[-1.5, -0.8], [1.5, -0.8], [0.0, 1.7]])


def blobs(n_per, rng, std=1.3):
    X = np.vstack([c + rng.normal(0, std, (n_per, 2)) for c in CENTERS])
    y = np.repeat(np.arange(3), n_per)
    return X, y


def toy(seed, n_train=120, n_test=600, n_forget=30, width=64, steps=1500, lam=1.0, usteps=400, ulr=5e-3):
    """M = modello pre-addestrato su tutto D; R = retrain su D_r; U = M + unlearning (entropy max)."""
    rng = np.random.default_rng(seed)
    X, y = blobs(n_train // 3, rng)
    Xt, yt = blobs(n_test // 3, rng)
    perm = rng.permutation(len(X))
    f, r = perm[:n_forget], perm[n_forget:]
    sizes = [2, width, width, 3]
    M = mlp_init(sizes, rng)
    train_ce(M, X, y, steps, 1e-2, 3)
    R = mlp_init(sizes, rng)
    train_ce(R, X[r], y[r], steps, 1e-2, 3)
    U = copy.deepcopy(M)
    unlearn_entropy(U, X[r], y[r], X[f], lam, usteps, ulr, 3)
    return dict(X=X, y=y, Xt=Xt, yt=yt, f=f, r=r, M=M, R=R, U=U)


_TOY_CACHE = {}


def toy_runs(n_seeds=10):
    if n_seeds not in _TOY_CACHE:
        _TOY_CACHE[n_seeds] = [toy(s) for s in range(n_seeds)]
    return _TOY_CACHE[n_seeds]


def toy_metrics(P, d, ref=None):
    Xf, yf = d["X"][d["f"]], d["y"][d["f"]]
    pred = mlp_forward(P, Xf)[-1].argmax(1)
    lf = per_sample_loss(P, Xf, yf)
    lt = per_sample_loss(P, d["Xt"], d["yt"])
    out = dict(acc_f=(pred == yf).mean(),
               py_f=np.exp(-lf).mean(),
               auc=auc_score(-lf, -lt),              # score di membership = -loss; forget vs test
               lf=lf, lt=lt)
    if ref is not None:
        out["agree"] = (pred == mlp_forward(ref, Xf)[-1].argmax(1)).mean()
    return out


# ----------------------------------------------------------------------------
# 1. Setting: M, R, U (slide 19-23, 38)
# ----------------------------------------------------------------------------
def fig_unl_setting():
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.6); ax.set_axis_off()
    # riga alta: pipeline originale + unlearning
    box(ax, 0.2, 3.5, 1.7, 1.2, "Dataset $D$\n($D_r$ ∪ $D_f$)", "#eeeeee")
    box(ax, 2.5, 3.7, 1.4, 0.8, "training\n$\\mathcal{A}$", "white")
    box(ax, 4.5, 3.7, 1.5, 0.8, "modello\npre-addestrato $M$", "#f6b26b")
    box(ax, 6.6, 3.6, 2.3, 1.0, "unlearning\n$\\mathcal{U}(M,\\,D_f\\ [,D_r])$", "white")
    box(ax, 9.5, 3.7, 2.2, 0.8, "modello\nunlearned $U$", PINK)
    for a, b in (((1.9, 4.1), (2.5, 4.1)), ((3.9, 4.1), (4.5, 4.1)), ((6.0, 4.1), (6.6, 4.1)), ((8.9, 4.1), (9.5, 4.1))):
        arrow(ax, a, b)
    box(ax, 7.0, 5.5, 1.5, 0.7, "forget set $D_f$", "#d9ead3", ec=GREEN)
    arrow(ax, (7.75, 5.5), (7.75, 4.6), color=GREEN)
    ax.text(0.2, 5.0, "richiesta di cancellazione (Art. 17 GDPR)", color=GREEN, fontsize=9, style="italic")
    # riga bassa: retraining
    box(ax, 0.2, 0.9, 1.7, 0.9, "retain set\n$D_r=D\\setminus D_f$", "#cfe2f3", ec=BLUE)
    box(ax, 2.5, 0.95, 1.4, 0.8, "training\n$\\mathcal{A}$", "white")
    box(ax, 9.5, 0.95, 2.2, 0.8, "modello\nritrainato $R$", GOLD, tc="white")
    arrow(ax, (1.9, 1.35), (2.5, 1.35))
    arrow(ax, (3.9, 1.35), (9.5, 1.35))
    ax.text(6.7, 1.5, "retraining da zero su $D_r$: gold standard, ma troppo costoso", ha="center", fontsize=9, style="italic")
    # confronto U ~ R
    ax.annotate("", xy=(10.6, 1.85), xytext=(10.6, 3.6), arrowprops=dict(arrowstyle="<->", color=RED, lw=2))
    ax.text(10.8, 2.7, "$U\\approx R$\n(esatto: uguali\nin distribuzione)", color=RED, fontsize=9, va="center")
    save(fig, "fig_unl_setting.svg")


# ----------------------------------------------------------------------------
# 2. Le reti profonde fittano etichette casuali (slide 7)
# ----------------------------------------------------------------------------
def fig_random_labels():
    rng = np.random.default_rng(0)
    n, d, C = 500, 10, 3
    X = rng.normal(size=(n, d))
    Wt = rng.normal(size=(d, C))
    y_true = (X @ Wt).argmax(1)
    y_rand = rng.integers(0, C, n)
    curves = {}
    for name, y in (("etichette vere", y_true), ("etichette casuali", y_rand)):
        P = mlp_init([d, 256, 256, C], np.random.default_rng(1))
        curves[name] = train_gd(P, X, y, 3000, 0.05, C)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, logy in zip(axs, (False, True)):
        for (name, c), col in zip(curves.items(), (BLUE, RED)):
            ax.plot(c, color=col, lw=2, label=name)
        ax.axhline(np.log(C), color=GRAY, ls=":", lw=1)
        ax.set_xlabel("passi di gradient descent")
        ax.set_ylabel("loss di training")
        if logy:
            ax.set_yscale("log")
            ax.set_title("stessi dati, scala logaritmica")
        else:
            ax.set_title("MLP 10-256-256-3, n=500: la loss va a ≈0 anche con label casuali")
            ax.text(2900, np.log(C) + 0.03, "log 3 (predittore uniforme)", ha="right", fontsize=8, color=GRAY)
        ax.legend()
    fig.tight_layout()
    save(fig, "fig_random_labels.svg")


# ----------------------------------------------------------------------------
# 3. Il "gioco" di slide 12: regola + eccezione
# ----------------------------------------------------------------------------
def fig_game():
    seq = list(range(1, 15)) + [16, 17, 18, 19, 20, 15] + list(range(21, 31))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.set_xlim(-0.5, 5.1 + 3.3); ax.set_ylim(-0.6, 6.0); ax.set_axis_off()
    for i, v in enumerate(seq):
        r, c = divmod(i, 5)
        if v == 15:
            fc, ec = "#f4cccc", RED
        elif 16 <= v <= 20:
            fc, ec = "#fff2cc", ORANGE
        else:
            fc, ec = "#f3f3f3", "#bbbbbb"
        ax.add_patch(Rectangle((c, 5 - r - 0.0), 0.92, 0.82, fc=fc, ec=ec, lw=1.2))
        ax.text(c + 0.46, 5 - r + 0.41, str(v), ha="center", va="center", fontsize=13)
    ax.text(5.35, 4.3, "regola: «ogni numero\n= precedente + 1»\nspiega 29 celle su 30\n(lettura riga per riga)", fontsize=9.5, va="center")
    ax.text(5.35, 2.4, "il 15 è spostato:\nnessuna regola breve lo\nspiega → bisogna\nmemorizzarne la posizione", fontsize=9.5, va="center", color=RED)
    ax.text(5.35, 0.7, "(in giallo: i 5 valori\nanticipati di una posizione)", fontsize=8.5, va="center", color=ORANGE)
    save(fig, "fig_game.svg")


# ----------------------------------------------------------------------------
# 4. Memorizzazione e coda lunga (slide 10-13): simulazione con 1-NN
# ----------------------------------------------------------------------------
def memorization_sim(seed, K=150, n=400, zipf=1.0, m=3000, sigma=0.2):
    """K sottopopolazioni con frequenze alla Zipf; ognuna ha un'etichetta binaria 'arbitraria'.
    Per il classificatore 1-NN la memorizzazione di Feldman e' calcolabile in forma ESATTA:
        mem_i = 1 - 1[ label del vicino piu' vicino di x_i in S\\i  ==  y_i ]
    (con x_i in S il 1-NN predice y_i con probabilita' 1)."""
    rng = np.random.default_rng(seed)
    cen = rng.uniform(-10, 10, (K, 2))
    lab = rng.integers(0, 2, K)
    fr = 1.0 / np.arange(1, K + 1) ** zipf
    fr /= fr.sum()
    sub = rng.choice(K, n, p=fr)
    X = cen[sub] + rng.normal(0, sigma, (n, 2))
    y = lab[sub]
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(D, np.inf)
    mem = (y[D.argmin(1)] != y).astype(float)
    count = np.bincount(sub, minlength=K)[sub]            # dimensione della sottopopolazione in S
    st = rng.choice(K, m, p=fr)                           # test dalla stessa distribuzione
    Xt = cen[st] + rng.normal(0, sigma, (m, 2))
    yt = lab[st]
    Dt = np.linalg.norm(Xt[:, None] - X[None], axis=2)

    def acc(keep):
        return float((y[keep][Dt[:, keep].argmin(1)] == yt).mean())

    qs = (0.0, 0.05, 0.1, 0.2, 0.3)
    out = []
    for q in qs:
        k = int(q * n)
        idx_m = np.lexsort((rng.random(n), -mem))[:k]            # rimuovo i k piu' memorizzati
        idx_r = rng.choice(n, k, replace=False)                  # rimuovo k a caso
        out.append((acc(np.setdiff1d(np.arange(n), idx_m)), acc(np.setdiff1d(np.arange(n), idx_r))))
    return mem, count, np.array(out), qs


def fig_memorization():
    runs = [memorization_sim(s) for s in range(20)]
    mem = np.concatenate([r[0] for r in runs])
    cnt = np.concatenate([r[1] for r in runs])
    acc = np.mean([r[2] for r in runs], axis=0)
    qs = runs[0][3]
    bins = [(1, 1, "1"), (2, 3, "2-3"), (4, 9, "4-9"), (10, 10 ** 6, "≥10")]
    vals = [mem[(cnt >= lo) & (cnt <= hi)].mean() for lo, hi, _ in bins]
    ns = [int(((cnt >= lo) & (cnt <= hi)).sum()) for lo, hi, _ in bins]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axs[0]
    ax.bar([b[2] for b in bins], vals, color=[RED, ORANGE, "#e6b800", BLUE])
    for i, (v, nn) in enumerate(zip(vals, ns)):
        ax.text(i, v + 0.01, f"{v:.2f}\n(n={nn})", ha="center", fontsize=8.5)
    ax.set_ylim(0, 0.65)
    ax.set_xlabel("# esempi della sua sottopopolazione in $S$")
    ax.set_ylabel("memorizzazione media  $\\mathrm{mem}$")
    ax.set_title("la memorizzazione vive nella coda lunga")
    ax = axs[1]
    ax.plot(np.array(qs) * 100, acc[:, 0], "-o", color=RED, label="rimuovo i più memorizzati")
    ax.plot(np.array(qs) * 100, acc[:, 1], "-o", color=GREEN, label="rimuovo a caso (stesso numero)")
    ax.set_xlabel("% esempi di training rimossi")
    ax.set_ylabel("accuratezza di test (1-NN)")
    ax.set_title("togliere i memorizzati costa di più (cf. slide 13)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_memorization.svg")


# ----------------------------------------------------------------------------
# 5. Tipi di forget set (slide 27-31)
# ----------------------------------------------------------------------------
def fig_unl_types():
    rng = np.random.default_rng(3)
    cen = np.array([[0.0, 3.0], [-3.0, -1.5], [3.0, -1.5]])           # cat, dog, cow
    off = np.array([[-0.9, 0.0], [0.9, 0.0]])                          # 2 sottoclassi per classe
    pts, cls, sub = [], [], []
    for c in range(3):
        for s in range(2):
            pts.append(cen[c] + off[s] + rng.normal(0, 0.35, (8, 2)))
            cls += [c] * 8
            sub += [s] * 8
    P = np.vstack(pts); cls = np.array(cls); sub = np.array(sub)
    names = ["gatto", "cane", "mucca"]
    settings = [
        ("random unlearning", rng.choice(len(P), 8, replace=False), False),
        ("class unlearning\n(tutta la classe «cane»)", np.where(cls == 1)[0], False),
        ("subclass unlearning\n(una sottoclasse di «mucca»)", np.where((cls == 2) & (sub == 0))[0], False),
        ("retaining-free\n(il retain set non è accessibile)", rng.choice(len(P), 8, replace=False), True),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, (title, f, hide_retain) in zip(axs, settings):
        mask = np.zeros(len(P), bool)
        mask[f] = True
        for c in range(3):
            sel = (~mask) & (cls == c)
            ax.scatter(P[sel, 0], P[sel, 1], s=38, color=CLASS_COL[c], alpha=0.15 if hide_retain else 0.9,
                       edgecolor="k" if not hide_retain else "none", lw=0.5, label=names[c])
        ax.scatter(P[mask, 0], P[mask, 1], s=95, facecolor="none", edgecolor=RED, lw=2, label="forget")
        ax.scatter(P[mask, 0], P[mask, 1], s=24, color=[CLASS_COL[c] for c in cls[mask]])
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_xlim(-5.5, 5.5); ax.set_ylim(-3.5, 4.8)
    axs[0].legend(fontsize=8, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "fig_unl_types.svg")


# ----------------------------------------------------------------------------
# 6. Exact unlearning con sottomoduli / shard (slide 39-41)
# ----------------------------------------------------------------------------
def fig_exact_shards():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.set_axis_off()
    cols = ["#cfe2f3", "#cfe2f3", "#cfe2f3"]
    hit = [True, True, False]
    ax.text(0.1, 5.6, "1) split in chunk + un modello per chunk", fontsize=9.5, weight="bold")
    for i in range(3):
        y = 3.9 - i * 1.25
        box(ax, 0.2, y, 2.0, 0.85, f"chunk $D_{i+1}$", "#eeeeee", ec=RED if hit[i] else "k", lw=2 if hit[i] else 1)
        arrow(ax, (2.2, y + 0.42), (3.1, y + 0.42))
        box(ax, 3.1, y, 1.8, 0.85, f"modello $M_{i+1}$", "#f6b26b" if not hit[i] else "#f4cccc",
            ec=RED if hit[i] else "k", lw=2 if hit[i] else 1)
        arrow(ax, (4.9, y + 0.42), (6.0, 2.55))
    box(ax, 6.0, 2.1, 1.7, 0.9, "aggregazione\n(voto / media)", "white")
    arrow(ax, (7.7, 2.55), (8.4, 2.55))
    ax.text(8.45, 2.55, "output", va="center", fontsize=9.5)
    ax.text(0.1, 0.55, "2) richiesta su dati in $D_1$, $D_2$ (rosso): si riaddestrano da zero\n    solo $M_1$, $M_2$; $M_3$ resta congelato", fontsize=9.5, color=RED)
    ax.set_title("schema a sottomoduli (tipo SISA / ARCANE)", fontsize=10)

    ax = axs[1]
    S = np.arange(1, 129)
    ax.axhline(1.0, color=GRAY, ls="--", label="retraining completo")
    for k, col in ((1, GREEN), (10, ORANGE), (100, RED)):
        ax.plot(S, 1 - (1 - 1 / S) ** k, color=col, lw=2, label=f"{k} punt{'o' if k == 1 else 'i'} da cancellare")
    ax.set_xscale("log")
    ax.set_xlabel("numero di shard $S$")
    ax.set_ylabel("frazione di shard da riaddestrare")
    ax.set_title("$1-(1-1/S)^k$: ottimo per richieste piccole")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_exact_shards.svg")


# ----------------------------------------------------------------------------
# 7. Amnesiac ML: "annullare" gli aggiornamenti (slide 42-44)
# ----------------------------------------------------------------------------
def _sig(z):
    return 1 / (1 + np.exp(-z))


def amnesiac_data(seed=0, n=25):
    rng = np.random.default_rng(seed)
    wstar = np.array([1.5, -1.0])
    mus = [np.array([-1.5, 0.5]), np.array([1.5, 1.5]), np.array([0.0, -1.5])]   # tre "utenti" non-iid
    B = []
    for mu in mus:
        X = mu + rng.normal(0, 0.7, (n, 2))
        y = (rng.random(n) < _sig(2 * X @ wstar)).astype(float)
        B.append((X, y))
    return B


def amnesiac_run(B, eta, E, skip=None):
    """Gradient descent su 'batch utente' in ordine ciclico 0,1,2,0,1,2,... Restituisce w, traiettoria, aggiornamenti."""
    w = np.zeros(2)
    traj, upd = [w.copy()], []
    for _ in range(E):
        for b in (0, 1, 2):
            if b == skip:
                continue
            X, y = B[b]
            d = -eta * X.T @ (_sig(X @ w) - y) / len(y)
            w = w + d
            traj.append(w.copy())
            upd.append((b, d))
    return w, np.array(traj), upd


def fig_amnesiac():
    B = amnesiac_data()
    eta, E = 0.2, 10
    wM, tM, upd = amnesiac_run(B, eta, E)
    wR, tR, _ = amnesiac_run(B, eta, E, skip=1)
    wA = wM - sum(d for b, d in upd if b == 1)               # theta_M' = theta_M - sum Delta_sb
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axs[0]
    ax.plot(tM[:, 0], tM[:, 1], "-", color=GRAY, lw=1, alpha=0.7, label="traiettoria di training (cicli sui 3 utenti)")
    ax.plot(tR[:, 0], tR[:, 1], "--", color=GOLD, lw=1, alpha=0.9, label="traiettoria di retraining (senza utente 2)")
    pts = {"$\\theta_{init}$": (np.zeros(2), "k"), "$\\theta_M$ (pre-addestrato)": (wM, ORANGE),
           "$\\theta_{M'}$ (Amnesiac)": (wA, RED), "$\\theta_R$ (retrain)": (wR, GOLD)}
    for lab, (p, col) in pts.items():
        ax.scatter(*p, s=90, color=col, zorder=5, label=lab)
    ax.plot([wM[0], wA[0]], [wM[1], wA[1]], color=RED, lw=1.5, ls=":")
    ax.set_xlabel("$w_1$"); ax.set_ylabel("$w_2$")
    eM, eA = np.linalg.norm(wM - wR), np.linalg.norm(wA - wR)
    ax.set_title(f"$\\eta$={eta}:  $\\|\\theta_M-\\theta_R\\|$={eM:.2f},  $\\|\\theta_{{M'}}-\\theta_R\\|$={eA:.2f}")
    ax.legend(fontsize=7.5, loc="best")
    ax = axs[1]
    etas = np.logspace(-2, 0.5, 18)
    eMs, eAs = [], []
    for e in etas:
        wM_, _, u_ = amnesiac_run(B, e, E)
        wR_, _, _ = amnesiac_run(B, e, E, skip=1)
        wA_ = wM_ - sum(d for b, d in u_ if b == 1)
        eMs.append(np.linalg.norm(wM_ - wR_))
        eAs.append(np.linalg.norm(wA_ - wR_))
    ax.loglog(etas, eMs, "-o", color=ORANGE, ms=4, label="non faccio nulla: $\\|\\theta_M-\\theta_R\\|$")
    ax.loglog(etas, eAs, "-o", color=RED, ms=4, label="Amnesiac: $\\|\\theta_{M'}-\\theta_R\\|$")
    ax.set_xlabel("learning rate $\\eta$")
    ax.set_ylabel("distanza dal modello ritrainato")
    ax.set_title("sottrarre gli aggiornamenti è esatto solo al primo ordine")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_amnesiac.svg")


# ----------------------------------------------------------------------------
# 8. Random labeling = entropy maximization (slide 48-54)
# ----------------------------------------------------------------------------
def fig_entropy_dynamics():
    names = ["gatto", "cane", "mucca"]
    s0 = np.array([[0.5, -1.0, 2.0]])
    T, eta = 1500, 0.02
    rng = np.random.default_rng(0)
    s_det, s_sto = s0.copy(), s0.copy()
    Pdet, Psto = [softmax(s_det)[0]], [softmax(s_sto)[0]]
    for _ in range(T):
        s_det = s_det - eta * (softmax(s_det) - 1.0 / 3.0)                      # gradiente atteso: p - u
        y = rng.integers(0, 3)
        s_sto = s_sto - eta * (softmax(s_sto) - onehot([y], 3))                 # una label casuale per passo
        Pdet.append(softmax(s_det)[0]); Psto.append(softmax(s_sto)[0])
    Pdet, Psto = np.array(Pdet), np.array(Psto)
    ent = lambda P: -(P * np.log(P + 1e-12)).sum(1)
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.6))
    for ax, P_, ttl in ((axs[0, 0], Pdet[0], "prima (immagine di una mucca)"), (axs[0, 1], Pdet[-1], "dopo: distribuzione uniforme")):
        ax.bar(names, P_, color="#b6d7a8", edgecolor="k")
        ax.set_ylim(0, 1); ax.set_ylabel("prob"); ax.set_title(ttl)
        ax.axhline(1 / 3, color=GRAY, ls=":")
    ax = axs[1, 0]
    for k, col in enumerate(CLASS_COL):
        ax.plot(Psto[:, k], color=col, alpha=0.5, lw=1)
        ax.plot(Pdet[:, k], color=col, lw=2, label=names[k])
    ax.axhline(1 / 3, color=GRAY, ls=":")
    ax.set_xlabel("passo"); ax.set_ylabel("$p_k$")
    ax.set_title("tratto sottile: SGD con 1 label casuale/passo\ntratto spesso: gradiente atteso $p-u$")
    ax.legend(fontsize=8.5)
    ax = axs[1, 1]
    ax.plot(ent(Psto), color=GRAY, alpha=0.6, lw=1, label="SGD con label casuali")
    ax.plot(ent(Pdet), color=RED, lw=2, label="gradiente atteso")
    ax.axhline(np.log(3), color="k", ls="--", lw=1)
    ax.text(T, np.log(3) + 0.015, "$\\log C$", ha="right", fontsize=9)
    ax.set_xlabel("passo"); ax.set_ylabel("entropia $H(p)$ [nat]")
    ax.set_title("l'entropia cresce fino al massimo")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_entropy_dynamics.svg")


# ----------------------------------------------------------------------------
# 9. I tre termini della loss di SCRUB (slide 55)
# ----------------------------------------------------------------------------
def fig_scrub_terms():
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.4); ax.set_axis_off()
    box(ax, 0.2, 3.9, 2.4, 0.9, "modello originale $w^o$\n(teacher, congelato)", "#f6b26b")
    box(ax, 0.2, 0.5, 2.4, 0.9, "modello $w^u$\n(studente, da ottimizzare)", PINK)
    box(ax, 4.2, 4.0, 2.3, 0.7, "retain set $D_r$", "#cfe2f3", ec=BLUE)
    box(ax, 4.2, 0.6, 2.3, 0.7, "forget set $D_f$", "#d9ead3", ec=GREEN)
    box(ax, 7.4, 3.9, 4.4, 1.0, "$\\frac{\\alpha}{N_r}\\sum_{D_r} d(x_r;w^u)$\nrimani vicino al vecchio modello", "#cfe2f3", ec=BLUE)
    box(ax, 7.4, 2.45, 4.4, 1.0, "$\\frac{\\gamma}{N_r}\\sum_{D_r}\\ell(f(x_r;w^u),y_r)$\nloss di task sul retain", "#cfe2f3", ec=BLUE)
    box(ax, 7.4, 0.5, 4.4, 1.0, "$-\\frac{1}{N_f}\\sum_{D_f} d(x_f;w^u)$\nallontanati dal vecchio modello", "#d9ead3", ec=GREEN)
    arrow(ax, (2.6, 4.35), (4.2, 4.35), color=BLUE)
    arrow(ax, (6.5, 4.35), (7.4, 4.35), color=BLUE)
    arrow(ax, (6.5, 4.1), (7.4, 3.1), color=BLUE)
    arrow(ax, (2.6, 0.95), (4.2, 0.95), color=GREEN)
    arrow(ax, (6.5, 0.95), (7.4, 1.0), color=GREEN)
    arrow(ax, (1.4, 3.9), (1.4, 1.4), color="k", ls="--")
    ax.text(1.6, 2.6, r"$d(x;w^u)=D_{KL}\left(f(x;w^o)\,\|\,f(x;w^u)\right)$", fontsize=8.5, color="k")
    ax.set_title("$\\min_{w^u}\\ \\ \\alpha\\,\\mathrm{KL}_{retain}+\\gamma\\,\\mathrm{CE}_{retain}-\\mathrm{KL}_{forget}$", fontsize=11)
    save(fig, "fig_scrub_terms.svg")


# ----------------------------------------------------------------------------
# 10. Toy: M vs R vs U (desiderata slide 46 / 58)
# ----------------------------------------------------------------------------
def fig_toy_unlearning():
    runs = toy_runs(10)
    d0 = runs[0]
    gx, gy = np.meshgrid(np.linspace(-5, 5, 220), np.linspace(-4, 5, 220))
    grid = np.c_[gx.ravel(), gy.ravel()]
    fig = plt.figure(figsize=(13, 7.6))
    gs = fig.add_gridspec(2, 12)
    light = np.array([[0.75, 0.85, 0.95], [1.0, 0.87, 0.72], [0.75, 0.92, 0.75]])
    for j, (key, ttl) in enumerate((("M", "pre-addestrato $M$"), ("R", "ritrainato $R$ (gold standard)"), ("U", "unlearned $U$ (entropy max)"))):
        ax = fig.add_subplot(gs[0, 4 * j:4 * j + 4])
        pred = mlp_forward(d0[key], grid)[-1].argmax(1).reshape(gx.shape)
        ax.imshow(light[pred], extent=(-5, 5, -4, 5), origin="lower", aspect="auto")
        r, f = d0["r"], d0["f"]
        ax.scatter(d0["X"][r, 0], d0["X"][r, 1], c=[CLASS_COL[c] for c in d0["y"][r]], s=16, edgecolor="k", lw=0.3)
        ax.scatter(d0["X"][f, 0], d0["X"][f, 1], facecolor="none", edgecolor=RED, s=70, lw=1.6)
        ax.scatter(d0["X"][f, 0], d0["X"][f, 1], c=[CLASS_COL[c] for c in d0["y"][f]], s=14)
        ax.set_title(ttl, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ms = {k: [toy_metrics(d[k], d, ref=d["R"]) for d in runs] for k in "MRU"}
    panels = [("acc_f", "accuratezza sul forget set"), ("py_f", "media di $p(y|x)$ sul forget set"),
              ("auc", "AUC MIA (forget vs test)"), ("agree", "accordo con $R$ sul forget set")]
    for j, (key, ttl) in enumerate(panels):
        ax = fig.add_subplot(gs[1, 3 * j:3 * j + 3])
        for i, (k, col) in enumerate(zip("MRU", (ORANGE, GOLD, PINK))):
            v = np.array([m[key] for m in ms[k]])
            ax.bar(i, v.mean(), yerr=v.std(), color=col, edgecolor="k", capsize=3)
            ax.text(i, v.mean() + v.std() + 0.02, f"{v.mean():.2f}", ha="center", fontsize=8.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["M", "R", "U"])
        ax.set_ylim(0, 1.25); ax.set_title(ttl, fontsize=9.5)
        if key == "auc":
            ax.axhline(0.5, color=GRAY, ls=":")
    fig.suptitle("toy 2D, 3 classi: 120 esempi di training, forget = 30 punti casuali (barre: media ± std su 10 seed)", y=0.995, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_toy_unlearning.svg")


# ----------------------------------------------------------------------------
# 11. L'accuratezza non misura l'unlearning (slide 59-60)
# ----------------------------------------------------------------------------
def fig_accuracy_pitfall():
    ret = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    unl = 1 - ret
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(-2.8, 10.6); ax.set_ylim(-0.4, 3.0); ax.set_axis_off()
    for row, (lab, v, y) in enumerate((("modello ritrainato $R$", ret, 2.0), ("modello unlearned $U$", unl, 0.9))):
        ax.text(-0.2, y + 0.4, lab, ha="right", va="center", fontsize=10)
        for i, c in enumerate(v):
            ax.add_patch(Rectangle((i, y), 0.9, 0.8, fc="#b6d7a8" if c else "#ea9999", ec="k"))
            ax.text(i + 0.45, y + 0.4, "✓" if c else "✗", ha="center", va="center", fontsize=12)
        ax.text(10.1, y + 0.4, f"acc = {v.mean():.0%}", va="center", fontsize=10)
    ax.text(5, 0.25, "stessa accuratezza (50%), ma $R$ e $U$ sbagliano su esempi diversi: accordo = 0%", ha="center", fontsize=10, color=RED)
    ax.text(5, 2.95, "10 esempi del forget set: ✓ = predetto correttamente", ha="center", fontsize=9, color=GRAY)
    save(fig, "fig_accuracy_pitfall.svg")


# ----------------------------------------------------------------------------
# 12. Membership inference: shadow models (slide 61-62)
# ----------------------------------------------------------------------------
def fig_mia_shadow():
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.2); ax.set_axis_off()
    box(ax, 0.2, 4.9, 2.6, 0.8, "private training set", "#eeeeee")
    box(ax, 3.6, 4.9, 2.2, 0.8, "target model", "#fff2cc")
    arrow(ax, (2.8, 5.3), (3.6, 5.3)); ax.text(3.2, 5.45, "train", ha="center", fontsize=8)
    for i, y in enumerate((3.4, 2.3, 0.8)):
        lab = f"shadow set {i+1}" if i < 2 else "shadow set $k$"
        mod = f"shadow model {i+1}" if i < 2 else "shadow model $k$"
        box(ax, 0.2, y, 2.6, 0.8, lab, "#eeeeee")
        box(ax, 3.6, y, 2.2, 0.8, mod, "#d9d9d9")
        arrow(ax, (2.8, y + 0.4), (3.6, y + 0.4))
    ax.text(4.7, 1.8, "⋮", ha="center", fontsize=14)
    box(ax, 7.4, 1.9, 2.0, 1.2, "dati dello shadow:\n(predizione, label,\n«in»/«out»)", "white", fs=8.5)
    for y in (3.8, 2.7, 1.2):
        arrow(ax, (5.8, y), (7.4, 2.5), color=GRAY)
    box(ax, 10.0, 1.9, 1.8, 1.2, "attack model\n(classificatore\nin / out)", PINK, fs=8.5)
    arrow(ax, (9.4, 2.5), (10.0, 2.5))
    arrow(ax, (5.8, 5.3), (10.9, 5.3), color=BLUE)
    arrow(ax, (10.9, 5.3), (10.9, 3.1), color=BLUE)
    ax.text(8.3, 5.45, "predizione sul record $(x,y)$ da testare", ha="center", fontsize=8.5, color=BLUE)
    ax.text(11.0, 4.2, "$x\\in$ training?", fontsize=9, color=BLUE)
    save(fig, "fig_mia_shadow.svg")


# ----------------------------------------------------------------------------
# 13. MIA basato su loss sul toy (slide 61-64)
# ----------------------------------------------------------------------------
def fig_mia_loss():
    runs = toy_runs(10)
    tr = lambda x: np.log10(x + 1e-6)
    lt = {k: np.concatenate([toy_metrics(d[k], d)["lt"] for d in runs]) for k in "MRU"}
    lf = {k: np.concatenate([toy_metrics(d[k], d)["lf"] for d in runs]) for k in "MRU"}
    auc = {k: auc_score(-lf[k], -lt[k]) for k in "MRU"}
    bins = np.linspace(-6, 1, 40)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True)
    for ax, k, ttl, col in zip(axs, "MRU", ("$M$ pre-addestrato", "$R$ ritrainato", "$U$ unlearned"), (ORANGE, GOLD, PINK)):
        ax.hist(tr(lf[k]), bins=bins, density=True, histtype="stepfilled", alpha=0.55, color=col, edgecolor="k", label="forget set")
        ax.hist(tr(lt[k]), bins=bins, density=True, histtype="step", color=BLUE, lw=2, label="test (non-membri)")
        ax.set_xlabel("$\\log_{10}$ (loss per esempio)")
        ax.set_title(f"{ttl}:  AUC MIA = {auc[k]:.2f}")
        ax.legend(fontsize=8.5, loc="upper left")
    axs[0].set_ylabel("densità")
    fig.suptitle("MIA con soglia sulla loss: $M$ separa forget e test; $R$ no; $U$ solo in parte  (10 seed aggregati)", y=1.02, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_mia_loss.svg")


# ----------------------------------------------------------------------------
# 14. MIA su LLM: aggregare punteggi (slide 73)
# ----------------------------------------------------------------------------
def fig_mia_scale():
    dprime, reps = 0.1, 300
    rng = np.random.default_rng(0)
    ns = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
    emp = []
    for n in ns:
        mem = rng.normal(dprime, 1.0, (reps, n)).mean(1)
        non = rng.normal(0.0, 1.0, (reps, n)).mean(1)
        emp.append(auc_score(mem, non))
    nn = np.logspace(0, 6, 200)
    theo = 0.5 * (1 + np.vectorize(erf)(dprime * np.sqrt(nn) / 2.0))     # Phi(d' sqrt(n)/sqrt(2))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.semilogx(nn, theo, color=RED, lw=2, label="teoria: $\\Phi(d'\\sqrt{n}/\\sqrt{2})$")
    ax.semilogx(ns, emp, "o", color=BLUE, label="simulazione (300 vs 300 collezioni)")
    ax.axhline(0.5, color=GRAY, ls=":")
    ax.set_xlabel("# documenti $n$ aggregati nel test (punteggio medio)")
    ax.set_ylabel("AUROC")
    ax.set_title("$d'=0.1$ per documento: quasi invisibile da solo,\nmolto distinguibile su una collezione")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, "fig_mia_scale.svg")


def main():
    fig_unl_setting()
    fig_random_labels()
    fig_game()
    fig_memorization()
    fig_unl_types()
    fig_exact_shards()
    fig_amnesiac()
    fig_entropy_dynamics()
    fig_scrub_terms()
    fig_toy_unlearning()
    fig_accuracy_pitfall()
    fig_mia_shadow()
    fig_mia_loss()
    fig_mia_scale()


if __name__ == "__main__":
    main()
