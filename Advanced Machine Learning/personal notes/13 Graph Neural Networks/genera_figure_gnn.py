#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
genera_figure_gnn.py
--------------------
Genera TUTTE le figure SVG usate nella nota 8 (Graph Neural Networks: GCN, GAT, STS-GCN).
Uso:   python3 genera_figure_gnn.py
       (scrive i file .svg nella STESSA cartella dello script e stampa i numeri calcolati)
Dipendenze: numpy, matplotlib.

Formule in sintassi LaTeX ($...$) rese da matplotlib con il font Computer Modern (mathtext):
nessuna installazione di TeX. Comandi non supportati da mathtext (\\big, \\text, \\operatorname) sono evitati.

Tutta la parte numerica (grafo giocattolo delle slide 17-20, layer di media, GCN, GAT, GATv2, receptive field,
over-smoothing, skip connection, STS-GCN con A^s e A^t) e' implementata qui con le formule delle slide
e le figure sono CALCOLATE, non disegnate a mano. I dati delle tabelle (TrajNet, ETH+UCY, Human3.6M, parametri)
sono copiati dalle slide 6 e 64 e sono indicati come tali.
"""
import os, math, itertools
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
PAL = [C["blue_d"], C["orange_d"], C["green_d"], C["purple_d"], C["pink_d"], C["teal_d"], C["yellow_d"], C["red_d"]]


# ------------------------------------------------------------------ utilita' di disegno
def canvas(W, H, title=None, scale=13.0):
    """Tela in 'unita' dati' W x H (13 unita' = 1 pollice). Ritorna fig, ax."""
    fig = plt.figure(figsize=(W / scale, H / scale))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    if title:
        ax.text(W / 2, H - 2.6, title, ha="center", va="top", fontsize=14, weight="bold", color=C["ink"])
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


# ==================================================================================== LIBRERIA NUMERICA
# ---- grafo giocattolo delle slide 17-20 (A,B,C,D,E,F); coordinate ricavate dal disegno della slide 17
NAMES = list("ABCDEF")
EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 4), (2, 5), (4, 5)]
POS = np.array([[0.0, 0.0], [1.55, 1.0], [2.08, -0.12], [-0.43, -1.2], [1.17, -1.58], [2.41, -0.87]])
NODE_COL = ["#c9a227", "#cc2a10", "#0b8a3a", "#1565c0", "#7b3fa0", "#ff3d9a"]

def toy_adj():
    A = np.zeros((6, 6))
    for i, j in EDGES: A[i, j] = A[j, i] = 1.0
    return A

def add_self(A): return A + np.eye(len(A))                       # A' = A + I   (slide 28)
def row_norm(A): return A / A.sum(1, keepdims=True)              # D^-1 A       (slide 26-28)
def sym_norm(A):                                                 # D^-1/2 A D^-1/2 (Kipf & Welling)
    d = A.sum(1); return A / np.sqrt(np.outer(d, d))

def sage_layer(H, A, W, B, act=lambda z: z):
    """Slide 23/27: H' = act( D^-1 A H W^T + H B^T ),  H in R^{n x d},  W,B in R^{d' x d}."""
    return act(row_norm(A) @ H @ W.T + H @ B.T)

def gcn_layer(H, A, W, act=np.tanh, norm="row"):
    """Slide 28: H' = act( A~' H W^T ),  A~' = D'^-1 (A+I)  (norm='row')  oppure  D'^-1/2 (A+I) D'^-1/2  (norm='sym')."""
    Ap = add_self(A); An = row_norm(Ap) if norm == "row" else sym_norm(Ap)
    return act(An @ H @ W.T)

def all_dist(A):
    """Matrice delle distanze (numero di archi) con Floyd-Warshall; inf se non connessi."""
    n = len(A); D = np.where(A > 0, 1.0, np.inf); np.fill_diagonal(D, 0.0)
    for k in range(n): D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D

def comp_tree(A, root, L):
    """Albero di computazione (slide 17-19): lista di (profondita', nodo, indice_padre). Figli = tutti i vicini."""
    T = [(0, root, -1)]; frontier = [0]
    for d in range(1, L + 1):
        new = []
        for idx in frontier:
            for u in np.flatnonzero(A[T[idx][1]]):
                T.append((d, int(u), idx)); new.append(len(T) - 1)
        frontier = new
    return T

def tree_size(A, v, L):
    """Numero di nodi dell'albero di computazione = somma_{k=0..L} (A^k 1)_v  (cammini di lunghezza k da v)."""
    x = np.ones(len(A)); tot = 1.0
    for _ in range(L): x = A @ x; tot += x[v]
    return int(round(tot))

def rand_graph(n=80, p=0.06, seed=3):
    """Grafo di Erdos-Renyi reso connesso (collega il nodo 0 a un nodo non raggiungibile finche' serve)."""
    rng = np.random.default_rng(seed); U = np.triu(rng.random((n, n)) < p, 1); A = (U | U.T).astype(float)
    while True:
        out = np.flatnonzero(np.isinf(all_dist(A)[0]))
        if len(out) == 0: break
        A[0, out[0]] = A[out[0], 0] = 1.0
    return A

def fr_layout(A, iters=300, seed=1):
    """Layout di Fruchterman-Reingold minimale (solo per disegnare il grafo casuale)."""
    rng = np.random.default_rng(seed); n = len(A); P = rng.random((n, 2)); k = np.sqrt(1.0 / n); t = 0.1
    for _ in range(iters):
        d = P[:, None, :] - P[None, :, :]; r = np.linalg.norm(d, axis=-1) + 1e-9
        F = (d * (k * k / r ** 2)[..., None]).sum(1) - (d * (A * r / k)[..., None]).sum(1)
        L = np.linalg.norm(F, axis=1, keepdims=True) + 1e-9
        P = P + F / L * np.minimum(L, t); t *= 0.985
    P = P - P.mean(0); return P / np.abs(P).max()

def tree_layout(T):
    """Posizioni (x,y) per disegnare un albero di computazione: foglie equispaziate, genitori al centro dei figli."""
    n = len(T); kids = [[] for _ in range(n)]
    for i, (d, u, p) in enumerate(T):
        if p >= 0: kids[p].append(i)
    x = np.zeros(n); cnt = [0]
    def rec(i):
        if not kids[i]: x[i] = cnt[0]; cnt[0] += 1
        else:
            for c in kids[i]: rec(c)
            x[i] = np.mean([x[c] for c in kids[i]])
    rec(0); return x, np.array([-T[i][0] for i in range(n)], float)

# ---- equivarianza alle permutazioni e controllo del gradiente (sez. 2 e 6 della nota)
def perm_equivariance(seed=0):
    rng = np.random.default_rng(seed); A = toy_adj(); H = rng.normal(size=(6, 4)); W = rng.normal(size=(3, 4))
    P = np.eye(6)[rng.permutation(6)]
    return np.abs(gcn_layer(P @ H, P @ A @ P.T, W) - P @ gcn_layer(H, A, W)).max()

def gcn_grad_check(seed=0):
    """Gradiente analitico di L=sum(C*tanh(A~' H W^T)) contro differenze finite centrali (errore relativo massimo)."""
    rng = np.random.default_rng(seed); An = row_norm(add_self(toy_adj()))
    H = rng.normal(size=(6, 4)); W = rng.normal(size=(3, 4)); Cc = rng.normal(size=(6, 3))
    f = lambda H_, W_: (Cc * np.tanh(An @ H_ @ W_.T)).sum()
    Z = An @ H @ W.T; GZ = Cc * (1 - np.tanh(Z) ** 2); dW = GZ.T @ (An @ H); dH = An.T @ GZ @ W
    eps = 1e-6; worst = 0.0
    for M, G, which in ((W, dW, "W"), (H, dH, "H")):
        for idx in np.ndindex(*M.shape):
            Mp = M.copy(); Mm = M.copy(); Mp[idx] += eps; Mm[idx] -= eps
            num = (f(H, Mp) - f(H, Mm)) / (2 * eps) if which == "W" else (f(Mp, W) - f(Mm, W)) / (2 * eps)
            worst = max(worst, abs(num - G[idx]) / max(1e-8, abs(num) + abs(G[idx])))
    return worst

# ---- receptive field, over-smoothing, skip connection (sez. 9 e 11)
def ball(D, v, L): return D[v] <= L

def spectrum_sym(A):
    """Autovalori (decrescenti) di D'^-1/2 A' D'^-1/2, simile a D'^-1 A'."""
    return np.sort(np.linalg.eigvalsh(sym_norm(add_self(A))))[::-1]

def stationary(A):
    d = add_self(A).sum(1); return d / d.sum()

def rho(H):
    """Disaccordo relativo fra i nodi: ||H - 1 mean(H)||_F / ||H||_F  (invariante di scala)."""
    Hc = H - H.mean(0, keepdims=True); return np.linalg.norm(Hc) / np.linalg.norm(H)

def dmin(H):
    d = np.linalg.norm(H[:, None, :] - H[None, :, :], axis=-1); d[np.diag_indices(len(H))] = np.inf; return d.min()

def smoothing_curves(A, X, Lmax=30):
    """Mediazione lineare (sigma=id, W=I) con A~' = D'^-1(A+I): plain, residua (A~'+I) e jumping-knowledge (concat)."""
    An = row_norm(add_self(A)); H = X.copy(); R = X.copy(); cat = [X.copy()]
    out = {k: [] for k in ("rho_plain", "rho_res", "dmin_plain", "dmin_jk")}
    def log():
        out["rho_plain"].append(rho(H)); out["rho_res"].append(rho(R))
        out["dmin_plain"].append(dmin(H)); out["dmin_jk"].append(dmin(np.concatenate(cat, 1)))
    log()
    for _ in range(Lmax):
        H = An @ H; R = An @ R + R; R = R / np.linalg.norm(R); cat.append(H.copy()); log()
    return {k: np.array(v) for k, v in out.items()}

# ---- attention (sez. 7)
def leaky(x, s=0.2): return np.where(x > 0, x, s * x)

def softmax_masked(E, M):
    E = np.where(M > 0, E, -np.inf); E = E - E.max(1, keepdims=True); P = np.exp(E); return P / P.sum(1, keepdims=True)

def gat_logits(H, W, a):
    """GAT: e_vu = LeakyReLU(a1^T W h_v + a2^T W h_u),  a=[a1;a2] in R^{2d'}  (= Linear(Concat(Wh_v, Wh_u)) + LeakyReLU)."""
    Z = H @ W.T; d = W.shape[0]; s = Z @ a[:d]; t = Z @ a[d:]
    return leaky(s[:, None] + t[None, :])

def gatv2_logits(H, Wl, Wr, a):
    """GATv2: e_vu = a^T LeakyReLU(Wl h_v + Wr h_u)  (attenzione dinamica)."""
    Zl = H @ Wl.T; Zr = H @ Wr.T
    return (leaky(Zl[:, None, :] + Zr[None, :, :]) * a).sum(-1)

def ranking_consistency(E, M):
    """Frazione di coppie (v,w) di interrogazioni e coppie (i,j) di vicini comuni per cui v e w ordinano i,j allo stesso modo."""
    n = len(M); ok = tot = 0
    for v in range(n):
        for w in range(v + 1, n):
            Cm = np.flatnonzero((M[v] > 0) & (M[w] > 0))
            for i, j in itertools.combinations(Cm, 2):
                tot += 1; ok += int(np.sign(E[v, i] - E[v, j]) == np.sign(E[w, i] - E[w, j]))
    return ok / max(tot, 1), tot

# ---- STS-GCN (sez. 12): As[w,k,v] (V,T,V),  At[k,v,m] (T,V,T)  -> indici come nella formula di Einstein, slide 57
def sts_sequential(As, At, H):
    """out[w,k,c] = sum_v As[w,k,v] * sum_m At[k,v,m] * H[v,m,c]   con H[v,m,c]."""
    Ht = np.einsum("kvm,vmc->kvc", At, H)
    return np.einsum("wkv,kvc->wkc", As, Ht)

def sts_full_matrix(As, At):
    """A^st[(w,k),(v,m)] = As[w,k,v] * At[k,v,m]; indice di riga/colonna (v,t) -> v*T + t."""
    V, T = As.shape[0], As.shape[1]
    return np.einsum("wkv,kvm->wkvm", As, At).reshape(V * T, V * T)

def sts_block_ops(As, At):
    """S (diagonale a blocchi sui frame, blocchi V x V) e Tm (diagonale a blocchi sui giunti, blocchi T x T)."""
    V, T = As.shape[0], As.shape[1]; S = np.zeros((V * T, V * T)); Tm = np.zeros((V * T, V * T))
    for k in range(T):
        for w in range(V):
            for v in range(V): S[w * T + k, v * T + k] = As[w, k, v]
    for v in range(V):
        for k in range(T):
            for m in range(T): Tm[v * T + k, v * T + m] = At[k, v, m]
    return S, Tm

def sts_check(V=22, T=10, C_=3, seed=0):
    rng = np.random.default_rng(seed); As = rng.normal(size=(V, T, V)); At = rng.normal(size=(T, V, T))
    H = rng.normal(size=(V, T, C_)); Af = sts_full_matrix(As, At); S, Tm = sts_block_ops(As, At)
    seq = sts_sequential(As, At, H).reshape(V * T, C_); full = Af @ H.reshape(V * T, C_)
    return np.abs(seq - full).max(), np.abs(S @ Tm - Af).max()

def sts_params(V=22, T=10):
    """Parametri di adiacenza per layer: A^st piena contro A^s (T V^2) piu' A^t (V T^2)."""
    return (V * T) ** 2, T * V * V, V * T * T

def vel_op(T):    # operatore temporale con segno: (A x)_k = x_k - x_{k-1}  (velocita'); riga 0 nulla
    A = np.zeros((T, T))
    for k in range(1, T): A[k, k] = 1.0; A[k, k - 1] = -1.0
    return A

def avg_op(T):    # operatore temporale non negativo e normalizzato per riga: media su {k-1,k,k+1}
    A = np.zeros((T, T))
    for k in range(T):
        for m in (k - 1, k, k + 1):
            if 0 <= m < T: A[k, m] = 1.0
    return row_norm(A)

def attn_scores(Hin, Wq, Wk):
    """Attenzione temporale per un giunto: softmax(Q K^T / sqrt(d)) con Q=Hin Wq, K=Hin Wk (dipende dall'input)."""
    Q = Hin @ Wq; K = Hin @ Wk; return softmax(Q @ K.T / math.sqrt(Q.shape[1]), axis=1)

# ---- dati copiati dalle slide
TRAJNET = [  # (metodo, rank, Avg, FAD, MAD, contesto: 's' = sociale, '/' = non sociale)   slide 6
    ("Ikg-TnT", 1, 0.769, 1.183, 0.356, "s"), ("TF (ours)", 2, 0.776, 1.197, 0.356, "/"),
    ("REDv3", 3, 0.781, 1.201, 0.360, "/"), ("SR-LSTM", 7, 0.816, 1.261, 0.370, "s"),
    ("S.Forces", 9, 0.819, 1.266, 0.371, "s"), ("TCN", 15, 0.841, 1.301, 0.381, "/"),
    ("TF_q (ours)", 16, 0.858, 1.300, 0.416, "/"), ("N-Linear", 17, 0.860, 1.331, 0.390, "/"),
    ("MX-LSTM", 18, 0.887, 1.374, 0.399, "s"), ("LSTM", 34, 1.140, 1.793, 0.491, "/"), ("S-GAN", 36, 1.334, 2.107, 0.561, "s")]
ETH_DET = [("Interp.", 0.79, 1.59), ("LSTM", 0.70, 1.52), ("S-GAN-ind", 0.74, 1.54), ("Social LSTM", 0.72, 1.54),
           ("Soc. Att.", 0.30, 2.59), ("Trajectron++", 0.37, 0.95), ("TF (ours)", 0.54, 1.17)]      # riga 'avg', slide 6
ETH_MM = [("S-GAN-ind", 0.58, 1.18), ("S-GAN", 0.61, 1.21), ("Trajectron++", 0.20, 0.39),
          ("Soc-BIGAT", 0.48, 1.00), ("TF_q (ours)", 0.31, 0.55)]                                    # riga 'Avg', slide 6 (20 futuri)
H36M = [("DCT-RNN-GCN", 58.3, 112.1), ("MSR-GCN", 62.9, 114.1), ("STS-GCN", 65.8, 117.0)]           # slide 64 (400 ms, 1000 ms)
PARAMS64 = [("DCT-RNN-GCN", 3.4e6), ("Distinct $G^s,G^t$", 59.8e3), ("Full $G^{st}$", 222.9e3),
            ("Separable shared", 36.4e3), ("Separable (proposed)", 57.5e3)]                           # slide 64


# ==================================================================================== AR (sez. 1.1)
def make_stress(N, P=50, seed=0):
    """Sforzo di taglio sintetico 'stick-slip': carico lento a dente di sega con ampiezza modulata (MPa)."""
    rng = np.random.default_rng(seed); t = np.arange(N)
    amp = 1.0 + 0.35 * np.sin(2 * np.pi * t / (3.3 * P))
    return 4.9 + 0.2 * amp * ((t / P) % 1.0) + 0.01 * rng.normal(size=N)

def ar_fit(x, p):
    """AR(p) lineare con intercetta, minimi quadrati: x_{t+1} ~ w[:p] . x_{t-p+1..t} + w[p]."""
    N = len(x); X = np.stack([x[i:N - p + i] for i in range(p)], 1); y = x[p:]
    return np.linalg.lstsq(np.c_[X, np.ones(len(X))], y, rcond=None)[0]

def ar_rollout(w, hist, n):
    """Previsione autoregressiva: ogni predizione rientra come ingresso del passo successivo."""
    p = len(w) - 1; buf = list(hist[-p:]); out = []
    for _ in range(n):
        v = float(np.dot(w[:p], buf[-p:]) + w[p]); out.append(v); buf.append(v)
    return np.array(out)

def ar_errors(x, w, start, n, step=7):
    """RMSE per orizzonte k=1..n: rollout autoregressivo e baseline 'persistenza' (ripeti l'ultimo valore)."""
    p = len(w) - 1; E = []; Pe = []
    for s in range(start, len(x) - n, step):
        E.append(ar_rollout(w, x[:s], n) - x[s:s + n]); Pe.append(x[s - 1] - x[s:s + n])
    return np.sqrt((np.array(E) ** 2).mean(0)), np.sqrt((np.array(Pe) ** 2).mean(0))

def ar_one_step_rmse(x, w, start):
    p = len(w) - 1; xs = x[start - p:]; N = len(xs); X = np.stack([xs[i:N - p + i] for i in range(p)], 1)
    return float(np.sqrt(((X @ w[:p] + w[p] - xs[p:]) ** 2).mean()))


# ==================================================================================== FIGURA 1
def fig_autoregressive():
    N, p, ntr, n = 2400, 60, 1500, 100
    x = make_stress(N); w = ar_fit(x[:ntr], p)
    rm, rp = ar_errors(x, w, ntr + p, n); one = ar_one_step_rmse(x, w, ntr + p)
    t0 = 1800; fc = ar_rollout(w, x[:t0], n)
    fig = mpl_fig(14, 4.8)
    ax = fig.add_subplot(121)
    ax.plot(np.arange(t0 - 200, t0), x[t0 - 200:t0], color=C["blue_d"], lw=2, label="Stress Input")
    ax.plot(np.arange(t0, t0 + n), fc, color=C["orange_d"], lw=2, label="Stress Output (rollout AR)")
    ax.plot(np.arange(t0, t0 + n), x[t0:t0 + n], color=C["green_d"], lw=2, label="Stress Ground Truth")
    ax.axvline(t0, color=C["gray_d"], ls=":"); ax.text(t0 + 2, ax.get_ylim()[0] + 0.005, "$t$", fontsize=13)
    ax.set_xlabel("passi di tempo"); ax.set_ylabel("sforzo di taglio (MPa)"); ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=.3)
    ax.set_title("previsione autoregressiva di una serie stick-slip (slide 2)", fontsize=11)
    ax = fig.add_subplot(122); k = np.arange(1, n + 1)
    ax.plot(k, rm, color=C["orange_d"], lw=2.6, label="rollout autoregressivo")
    ax.plot(k, rp, color=C["gray_d"], lw=2.2, ls="--", label="persistenza (ripeti l'ultimo valore)")
    ax.axhline(one, color=C["blue_d"], lw=2, ls=":", label=f"un passo con storia vera: {one:.4f}")
    ax.set_xlabel("orizzonte $k$ (passi nel futuro)"); ax.set_ylabel("RMSE (MPa)"); ax.set_yscale("log"); ax.legend(fontsize=8.5); ax.grid(alpha=.3, which="both")
    ax.set_title("l'errore si accumula con l'orizzonte", fontsize=11)
    fig.suptitle("Forecasting autoregressivo: $\\hat s_{t+k}=f_\\theta(\\tilde s_{t+k-p-1:t+k-1})$ (slide 2)", fontsize=14, weight="bold", y=1.0)
    for kk in (1, 10, 50, 100): print(f"  [AR] orizzonte {kk:3d}: RMSE rollout {rm[kk-1]:.4f}  persistenza {rp[kk-1]:.4f}")
    print(f"  [AR] RMSE a un passo con storia vera = {one:.4f}")
    fig.tight_layout(); save(fig, "fig_autoregressive.svg")


# ==================================================================================== FIGURA 2
def fig_trajectory_results():
    fig = mpl_fig(15, 5.4)
    ax = fig.add_subplot(131); R = TRAJNET[::-1]
    col = [C["red_d"] if "TF" in m else (C["blue_d"] if c == "s" else C["gray_d"]) for (m, r, a, f, mm, c) in R]
    ax.barh(range(len(R)), [a for (_, _, a, _, _, _) in R], color=col, alpha=.85)
    ax.set_yticks(range(len(R))); ax.set_yticklabels([f"#{r} {m}" for (m, r, _, _, _, _) in R], fontsize=8.5)
    for i, (_, _, a, _, _, _) in enumerate(R): ax.text(a + .01, i, f"{a:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.6); ax.set_xlabel("Avg = (FAD + MAD)/2"); ax.grid(alpha=.3, axis="x")
    ax.set_title("TrajNet (slide 6)\nrosso: Transformer; blu: metodi sociali; grigio: non sociali", fontsize=10)
    dif = max(abs((f + mm) / 2 - a) for (_, _, a, f, mm, _) in TRAJNET)
    print(f"  [TrajNet] max |Avg - (FAD+MAD)/2| sulle 11 righe = {dif:.4f}")
    for k, (data, ttl, ax) in enumerate([(ETH_DET, "ETH+UCY, media: previsione singola", fig.add_subplot(132)),
                                         (ETH_MM, "ETH+UCY, media: 20 futuri possibili (multimodale)", fig.add_subplot(133))]):
        x = np.arange(len(data)); wd = .38
        ax.bar(x - wd / 2, [d[1] for d in data], wd, color=C["blue_d"], alpha=.85, label="ADE")
        ax.bar(x + wd / 2, [d[2] for d in data], wd, color=C["orange_d"], alpha=.85, label="FDE")
        for i, d in enumerate(data):
            ax.text(i - wd / 2, d[1] + .03, f"{d[1]:.2f}", ha="center", fontsize=7.5); ax.text(i + wd / 2, d[2] + .03, f"{d[2]:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([d[0] for d in data], rotation=28, ha="right", fontsize=8.5); ax.set_ylabel("errore (metri)")
        ax.legend(fontsize=8.5); ax.grid(alpha=.3, axis="y"); ax.set_title(ttl, fontsize=10)
    fig.suptitle("Traiettorie di persone: un Transformer per persona, senza interazioni sociali (slide 4-6)", fontsize=14, weight="bold", y=1.0)
    fig.tight_layout(); save(fig, "fig_trajectory_results.svg")


# ==================================================================================== FIGURA 3
def fig_cnn_to_gnn():
    fig, ax = canvas(150, 82, "Da CNN a GNN: trasforma i messaggi dei vicini e sommali (slide 15)")
    x0, y0, s = 12, 16, 9
    txt(ax, 30, 70, "Immagine: la griglia ha un ordine,\nquindi 9 pesi distinti $W_\\delta$", fs=10.5, weight="bold", color=C["blue_d"])
    for i in range(5):
        for j in range(5):
            inw = abs(i - 2) <= 1 and abs(j - 2) <= 1
            ax.add_patch(Circle((x0 + j * s, y0 + (4 - i) * s), 3.1, fc=C["blue"] if inw else "white",
                                ec=C["blue_d"] if inw else C["gray_d"], lw=1.6 if inw else 1.0, zorder=3))
            if inw:
                di, dj = i - 2, j - 2; txt(ax, x0 + j * s, y0 + (4 - i) * s, rf"$W_{{{di},{dj}}}$", fs=6.3, color=C["blue_d"])
    arrow(ax, (52, 40), (70, 40), lw=2.4)
    txt(ax, 61, 46, "stessa idea,\nniente ordine", fs=9, color=C["gray_d"])
    txt(ax, 112, 70, "Grafo: nessun ordine dei vicini,\nquindi lo stesso $W$ per tutti", fs=10.5, weight="bold", color=C["green_d"])
    cx, cy = 112, 38
    nb = [(92, 56), (124, 60), (138, 38), (126, 18), (96, 22)]
    for (px, py) in nb:
        ax.add_patch(Circle((px, py), 3.1, fc="white", ec=C["green_d"], lw=1.6, zorder=3))
        arrow(ax, (px + (cx - px) * .12, py + (cy - py) * .12), (cx - (cx - px) * .12, cy - (cy - py) * .12), color=C["gray_d"], lw=1.6)
        txt(ax, (px + cx) / 2 + 2, (py + cy) / 2 + 2, "$W$", fs=9, color=C["green_d"])
    ax.add_patch(Circle((cx, cy), 3.4, fc=C["green"], ec=C["green_d"], lw=2, zorder=3))
    ax.add_patch(Circle((cx, cy + 7.5), 3.4, fc="none", ec=C["orange_d"], lw=1.8, zorder=3)); txt(ax, cx, cy + 12.5, "$B\\,h_v$ (self)", fs=8.5, color=C["orange_d"])
    err = perm_equivariance()
    box(ax, 5, 3, 140, 11, "", fc=C["gray"], ec=C["gray_d"], lw=1.0)
    txt(ax, 75, 10.2, r"parametri per layer: CNN $3\times3$: $9\,d\,d'$ $\quad$ GNN: $2\,d\,d'$ ($W$ vicini $+\,B$ self), oppure $d\,d'$ con $B=W$", fs=9)
    txt(ax, 75, 5.6, rf"somma sui vicini $=$ invariante all'ordine: un layer GCN permuta con i nodi, errore massimo $={err:.1e}$", fs=9, color=C["gray_d"])
    print(f"  [CNN->GNN] equivarianza alle permutazioni: errore massimo = {err:.2e};  parametri 3x3: 9dd', GNN: 2dd'")
    save(fig, "fig_cnn_to_gnn.svg")


# ==================================================================================== FIGURA 4
def fig_computation_graph():
    A = toy_adj(); fig = mpl_fig(15.5, 5.2)
    ax = fig.add_subplot(131); ax.set_aspect("equal"); ax.axis("off")
    for i, j in EDGES: ax.plot(POS[[i, j], 0], POS[[i, j], 1], color=C["gray_d"], lw=1.6, zorder=1)
    ax.scatter(POS[:, 0], POS[:, 1], s=900, c=NODE_COL, zorder=3, edgecolors="white")
    for i in range(6): ax.text(POS[i, 0], POS[i, 1], NAMES[i], color="white", ha="center", va="center", fontsize=13, weight="bold", zorder=4)
    ax.set_xlim(-1, 3); ax.set_ylim(-2.1, 1.5); ax.set_title("grafo di input (slide 17)", fontsize=11)
    T = comp_tree(A, 0, 2); tx, ty = tree_layout(T)
    ax = fig.add_subplot(132); ax.axis("off")
    for i, (d, u, p_) in enumerate(T):
        if p_ >= 0: ax.plot([tx[p_], tx[i]], [ty[p_], ty[i]], color=C["gray_d"], lw=1.1, zorder=1)
    ax.scatter(tx, ty, s=520, c=[NODE_COL[u] for (_, u, _) in T], zorder=3, edgecolors="white")
    for i, (d, u, _) in enumerate(T): ax.text(tx[i], ty[i], NAMES[u], color="white", ha="center", va="center", fontsize=10, weight="bold", zorder=4)
    for d, lab in enumerate(["layer 2 (uscita: $h_A^{(2)}$)", "layer 1", "layer 0 ($x_u$)"]): ax.text(tx.max() + .8, -d, lab, fontsize=8.5, va="center", color=C["gray_d"])
    ax.set_xlim(-.5, tx.max() + 4.8); ax.set_ylim(-2.5, .6)
    ax.set_title(f"albero di computazione di A, $L=2$: {len(T)} nodi (slide 17-20)", fontsize=11)
    ax = fig.add_subplot(133); w = .26
    for k, L in enumerate((1, 2, 3)):
        ax.bar(np.arange(6) + (k - 1) * w, [tree_size(A, v, L) for v in range(6)], w, color=PAL[k], alpha=.85, label=f"$L={L}$")
    ax.set_xticks(range(6)); ax.set_xticklabels(NAMES); ax.set_ylabel("nodi dell'albero"); ax.legend(fontsize=9); ax.grid(alpha=.3, axis="y")
    ax.set_title(r"dimensione $=\sum_{k=0}^{L}(A^{k}\mathbf{1})_v$", fontsize=11)
    fig.suptitle("Ogni nodo definisce il proprio grafo di computazione (slide 16-20)", fontsize=14, weight="bold", y=1.0)
    for v in range(6): print(f"  [alberi] nodo {NAMES[v]}: dimensioni L=1,2,3 = {[tree_size(A, v, L) for L in (1, 2, 3)]}  (albero L=2 costruito: {len(comp_tree(A, v, 2))})")
    fig.tight_layout(); save(fig, "fig_computation_graph.svg")


# ==================================================================================== FIGURA 5
def _heat(ax, M, title, cmap="Blues"):
    ax.imshow(M, cmap=cmap, vmin=0, vmax=max(M.max(), 1e-9))
    ax.set_xticks(range(6)); ax.set_xticklabels(NAMES, fontsize=8); ax.set_yticks(range(6)); ax.set_yticklabels(NAMES, fontsize=8)
    for i in range(6):
        for j in range(6):
            v = M[i, j]
            if v > 1e-12:
                ax.text(j, i, "1" if abs(v - 1) < 1e-9 else f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=7.5,
                        color="white" if v > .6 * M.max() else C["ink"])
    ax.set_title(title, fontsize=10); ax.spines[:].set_visible(False)

def fig_gcn_matrix():
    A = toy_adj(); Ap = add_self(A); x = np.arange(1, 7, dtype=float)[:, None]
    fig = mpl_fig(14, 8.6); axs = [fig.add_subplot(2, 3, i + 1) for i in range(6)]
    _heat(axs[0], A, r"$A$ (binaria, simmetrica)"); _heat(axs[1], row_norm(A), r"$\tilde A=D^{-1}A$ (righe a somma 1)")
    _heat(axs[2], Ap, r"$A'=A+I$"); _heat(axs[3], row_norm(Ap), r"$\tilde A'=D'^{-1}A'$ (slide 28)")
    _heat(axs[4], sym_norm(Ap), r"$\hat A=D'^{-1/2}A'D'^{-1/2}$ (Kipf-Welling)")
    ax = axs[5]; ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    h1 = sage_layer(x, A, np.ones((1, 1)), np.ones((1, 1))).ravel(); h2 = (row_norm(Ap) @ x).ravel(); h3 = (sym_norm(Ap) @ x).ravel()
    lines = [r"esempio con $x=(1,2,3,4,5,6)$, $d=1$, $\sigma=\mathrm{id}$:",
             "", r"media + self ($W=B=1$, slide 23):", "$h=$ " + ", ".join(f"{v:g}" for v in h1),
             "", r"$\tilde A'x$ (media su $N(v)\cup\{v\}$):", "$h=$ " + ", ".join(f"{v:.2f}" for v in h2),
             "", r"$\hat A x$ (normalizzazione simmetrica):", "$h=$ " + ", ".join(f"{v:.2f}" for v in h3)]
    for i, l in enumerate(lines): ax.text(0.02, .95 - i * .095, l, fontsize=9.3, va="top")
    fig.suptitle("Forma matriciale del layer di aggregazione (slide 26-28) sul grafo giocattolo", fontsize=14, weight="bold", y=1.0)
    lam = spectrum_sym(A); print("  [GCN] autovalori di D'^-1 A' (grafo giocattolo):", np.round(lam, 4))
    print("  [GCN] media+self (W=B=1):", h1, "| A~' x:", np.round(h2, 3), "| A^ x:", np.round(h3, 3))
    print(f"  [GCN] riga A di A~': {row_norm(Ap)[0]};  A^_AB = {sym_norm(Ap)[0, 1]:.4f} = 1/sqrt(12)")
    fig.tight_layout(); save(fig, "fig_gcn_matrix.svg")


# ==================================================================================== FIGURA 6
def fig_gat():
    A = toy_adj(); M = add_self(A); rng = np.random.default_rng(5)
    fig = mpl_fig(15.5, 5.2)
    ax = fig.add_subplot(131); ax.set_aspect("equal"); ax.axis("off")
    e = np.array([1.0, 2.0, 0.0]); al = softmax(e); nb = [1, 2, 3]
    for u, a_ in zip(nb, al):
        ax.annotate("", xy=POS[0], xytext=POS[u], arrowprops=dict(arrowstyle="-|>", lw=1 + 9 * a_, color=NODE_COL[u], shrinkA=14, shrinkB=14))
        m = (POS[0] + POS[u]) / 2; ax.text(m[0] + .12, m[1] + .12, rf"$\alpha_{{A{NAMES[u]}}}={a_:.3f}$", fontsize=9.5, color=NODE_COL[u], weight="bold")
    ax.scatter(POS[:4, 0], POS[:4, 1], s=800, c=NODE_COL[:4], zorder=3, edgecolors="white")
    for i in range(4): ax.text(POS[i, 0], POS[i, 1], NAMES[i], color="white", ha="center", va="center", fontsize=12, weight="bold", zorder=4)
    ax.set_xlim(-1, 2.6); ax.set_ylim(-1.8, 1.6)
    ax.set_title("softmax dei punteggi $e_{AB}=1,\\ e_{AC}=2,\\ e_{AD}=0$ (slide 32)", fontsize=10)
    n = 80; G = rand_graph(n, 0.06, 3); MG = add_self(G); Hh = rng.normal(size=(n, 8)); W = rng.normal(size=(8, 8))
    a = rng.normal(size=16); Wl = rng.normal(size=(8, 8)); Wr = rng.normal(size=(8, 8)); a2 = rng.normal(size=8)
    c1, tot = ranking_consistency(gat_logits(Hh, W, a), MG); c2, _ = ranking_consistency(gatv2_logits(Hh, Wl, Wr, a2), MG)
    ax = fig.add_subplot(132); ax.bar([0, 1], [c1, c2], color=[C["red_d"], C["green_d"]], alpha=.85, width=.55)
    for i, v in enumerate((c1, c2)): ax.text(i, v + .02, f"{v:.3f}", ha="center", fontsize=11, weight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["GAT\n(Linear + LeakyReLU)", "GATv2\n(LeakyReLU poi Linear)"], fontsize=9); ax.set_ylim(0, 1.15)
    ax.set_ylabel("frazione di coppie di vicini ordinate\nallo stesso modo da due nodi diversi"); ax.grid(alpha=.3, axis="y")
    ax.set_title(f"attenzione statica o dinamica? ({tot} confronti, $n={n}$)", fontsize=10)
    Ht = rng.normal(size=(6, 4)); Wt = rng.normal(size=(4, 4)); at = rng.normal(size=8)
    P = softmax_masked(gat_logits(Ht, Wt, at), M)
    ax = fig.add_subplot(133); _heat(ax, P, r"matrice dei pesi $\alpha_{vu}$ (GAT, grafo giocattolo)")
    ax.set_xlabel("$u$ (vicino)"); ax.set_ylabel("$v$ (nodo)")
    fig.suptitle("Graph Attention: pesi di aggregazione appresi (slide 30-35)", fontsize=14, weight="bold", y=1.0)
    print(f"  [GAT] softmax(1,2,0) = {np.round(al, 4)}")
    print(f"  [GAT] coerenza dell'ordinamento dei vicini: GAT = {c1:.4f}, GATv2 = {c2:.4f}  ({tot} confronti)")
    print("  [GAT] righe di alpha a somma 1:", np.allclose(P.sum(1), 1.0))
    fig.tight_layout(); save(fig, "fig_gat.svg")


# ==================================================================================== FIGURA 7
def fig_gnn_layer():
    fig, ax = canvas(155, 84, "Il layer GNN in pratica e come impilarlo (slide 36-38, 44-46)")
    # ---- colonna sinistra: anatomia del layer
    txt(ax, 24, 74, "Layer GNN suggerito (slide 36)", fs=10.5, weight="bold", color=C["blue_d"])
    names = ["Linear", "BatchNorm", "Dropout", "Activation", "Attention", "Aggregation"]
    for i, nm in enumerate(names):
        y = 62 - i * 11.5
        box(ax, 8, y, 34, 8.5, nm, fc=C["yellow"] if i == 5 else C["blue"], ec=C["yellow_d"] if i == 5 else C["blue_d"], fs=10)
        if i < 5: arrow(ax, (25, y), (25, y - 3), lw=1.5, ms=10)
    ax.plot([5.5, 5.5], [41.5, 70.5], color=C["gray_d"], lw=2); txt(ax, 2.2, 56, "Transformation", fs=8.5, color=C["gray_d"], rotation=90)
    # ---- colonna centrale: pila di layer
    txt(ax, 68, 74, "Come impilarli (slide 38, 44-46)", fs=10.5, weight="bold", color=C["blue_d"])
    box(ax, 50, 51.5, 36, 20.5, "", fc="#fff8f8", ec=C["red_d"], lw=1.2, ls="--"); txt(ax, 68, 69.3, "pre-process", fs=8, color=C["red_d"])
    box(ax, 55, 60.2, 26, 6, "MLP layer", fc=C["white"], fs=8.5); box(ax, 55, 53.2, 26, 6, "MLP layer", fc=C["white"], fs=8.5)
    arrow(ax, (68, 60.2), (68, 59.2), lw=1.2, ms=8)
    ys = [40.0, 31.0, 22.0]
    for y in ys: box(ax, 55, y, 26, 6.5, "GNN layer", fc=C["blue"], ec=C["blue_d"], fs=9.5)
    arrow(ax, (68, 51.5), (68, 46.5), lw=1.3, ms=9)
    for a, b in ((ys[0], ys[1]), (ys[1], ys[2])): arrow(ax, (68, a), (68, b + 6.5), lw=1.3, ms=9)
    for a, b in ((ys[0], ys[1]), (ys[1], ys[2])):                      # skip: dall'ingresso del layer l alla sua uscita
        ax.plot([81, 85, 85], [a + 3.2, a + 3.2, b + 3.2], color=C["red_d"], lw=1.5, ls=":"); arrow(ax, (85, b + 3.2), (81.2, b + 3.2), color=C["red_d"], lw=1.5, ls=":", ms=9)
    txt(ax, 91, 36, "skip", fs=8.5, color=C["red_d"])
    box(ax, 50, 2, 36, 17.5, "", fc="#f8fff8", ec=C["green_d"], lw=1.2, ls="--"); txt(ax, 68, 17.2, "post-process", fs=8, color=C["green_d"])
    box(ax, 55, 9.2, 26, 5.5, "MLP layer", fc=C["white"], fs=8.5); box(ax, 55, 3.2, 26, 5.2, "MLP layer", fc=C["white"], fs=8.5)
    arrow(ax, (68, 22), (68, 19.5), lw=1.3, ms=9)
    # ---- colonna destra: forma generale dei messaggi
    txt(ax, 126, 74, "Forma generale: messaggi", fs=10.5, weight="bold", color=C["blue_d"])
    rows = [(r"$h_v^{(l+1)}=\mathrm{UPD}\,(h_v^{(l)},\ \mathrm{AGG}_{u\in N(v)}\ m_{u\to v})$", C["gray"], C["gray_d"]),
            (r"GCN: $m_{u\to v}=\dfrac{h_u}{|N(v)|}$, AGG $=\sum$", C["blue"], C["blue_d"]),
            (r"GAT: $m_{u\to v}=\alpha_{vu}\,W h_u$, AGG $=\sum$", C["green"], C["green_d"]),
            (r"pratica: $m_{u\to v}=\alpha_{vu}\,\mathrm{Drop}(\mathrm{Act}(\mathrm{BN}(W h_u)))$", C["yellow"], C["yellow_d"]),
            (r"con skip: $h_v^{(l)}=\sigma(\dots)+h_v^{(l-1)}$", C["red"], C["red_d"])]
    for i, (s_, fc, ec) in enumerate(rows):
        y = 60 - i * 13; box(ax, 97, y, 56, 10.5, "", fc=fc, ec=ec, lw=1.3); txt(ax, 125, y + 5.2, s_, fs=8.0)
    save(fig, "fig_gnn_layer.svg")


# ==================================================================================== FIGURA 8
def fig_receptive_field():
    n = 80; G = rand_graph(n, 0.06, 3); D = all_dist(G); diam = int(D.max()); P = fr_layout(G)
    pair = None
    for u in range(n):
        for v in range(u + 1, n):
            if D[u, v] == 2 and (G[u] * G[v]).sum() == 1: pair = (u, v); break
        if pair: break
    u, v = pair; fig = mpl_fig(15.5, 5.2)
    ax = fig.add_subplot(131); ax.axis("off"); ax.set_aspect("equal")
    for i in range(n):
        for j in range(i + 1, n):
            if G[i, j]: ax.plot(P[[i, j], 0], P[[i, j], 1], color=C["gray_d"], lw=.4, alpha=.5, zorder=1)
    rf = ball(D, u, 2); ax.scatter(P[:, 0], P[:, 1], s=24, c=np.where(rf, C["red_d"], "#d0d7db"), zorder=2, edgecolors="none")
    ax.scatter(P[[u, v], 0], P[[u, v], 1], s=110, c=C["yellow"], edgecolors=C["ink"], zorder=3)
    ax.set_title(f"grafo casuale ($n={n}$, diametro {diam}): in rosso il\nreceptive field di un nodo giallo con $L=2$ ({int(rf.sum())} nodi)", fontsize=10)
    ax = fig.add_subplot(132); Ks = np.arange(0, diam + 1); bf = []; ov = []
    for K in Ks:
        B = (D <= K).astype(float); O = B @ B.T; bf.append(B.sum(1).mean() / n); ov.append(O[~np.eye(n, dtype=bool)].mean() / n)
    ax.plot(Ks, bf, "o-", color=C["red_d"], lw=2.4, label=r"$|R_L(v)|/n$ (media sui nodi)")
    ax.plot(Ks, ov, "s-", color=C["blue_d"], lw=2.4, label=r"$|R_L(u)\cap R_L(v)|/n$ (media sulle coppie)")
    ax.axvline(diam, color=C["gray_d"], ls=":"); ax.text(diam - .1, .5, "diametro", rotation=90, ha="right", fontsize=9, color=C["gray_d"])
    ax.set_xlabel("numero di layer $L$ (hop)"); ax.set_ylabel("frazione dei nodi"); ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=.3)
    ax.set_title("receptive field e sovrapposizione crescono in fretta", fontsize=10)
    ax = fig.add_subplot(133); K3 = [1, 2, 3]; cnt = [int((ball(D, u, K) & ball(D, v, K)).sum()) for K in K3]
    ax.bar(K3, cnt, color=[C["green_d"], C["orange_d"], C["red_d"]], alpha=.85, width=.55)
    for K, c_ in zip(K3, cnt): ax.text(K, c_ + 1, str(c_), ha="center", fontsize=11, weight="bold")
    ax.set_xticks(K3); ax.set_xticklabels(["1-hop", "2-hop", "3-hop"]); ax.set_ylim(0, n); ax.axhline(n, color=C["gray_d"], ls=":")
    ax.text(3.45, n - 4, f"$n={n}$", ha="right", fontsize=9, color=C["gray_d"]); ax.set_ylabel("nodi condivisi dalle due receptive field"); ax.grid(alpha=.3, axis="y")
    ax.set_title("overlap per la coppia in giallo (slide 41)", fontsize=10)
    fig.suptitle("Receptive field di una GNN: la palla di raggio $L$ (slide 40-41)", fontsize=14, weight="bold", y=1.0)
    print(f"  [RF] n={n}, archi={int(G.sum() / 2)}, diametro={diam}; coppia ({u},{v}) a distanza 2; overlap K=1,2,3 = {cnt}")
    print("  [RF] frazione media |R_L|/n per L=0..diam:", np.round(bf, 3)); print("  [RF] overlap medio per coppia per L=0..diam:", np.round(ov, 3))
    fig.tight_layout(); save(fig, "fig_receptive_field.svg")


# ==================================================================================== FIGURA 9
def fig_oversmoothing():
    A = toy_adj(); An = row_norm(add_self(A)); x = np.arange(1, 7, dtype=float); pi = stationary(A); lim = float(pi @ x)
    Ls = 12; Hs = [x.copy()]
    for _ in range(Ls): Hs.append(An @ Hs[-1])
    Hs = np.array(Hs)
    G = rand_graph(80, 0.06, 3); X = np.random.default_rng(11).normal(size=(80, 8)); cur = smoothing_curves(G, X, 30)
    lam = spectrum_sym(G); l2, ln = lam[1], lam[-1]; r_pl = max(abs(l2), abs(ln)); r_re = (1 + l2) / 2
    fig = mpl_fig(15.5, 5.2)
    ax = fig.add_subplot(131)
    for i in range(6): ax.plot(range(Ls + 1), Hs[:, i], "o-", color=NODE_COL[i], lw=2, ms=4, label=NAMES[i])
    ax.axhline(lim, color=C["ink"], ls="--", lw=1.4); ax.text(Ls, lim + .15, rf"$\pi^{{T}}x={lim:.1f}$", ha="right", fontsize=10)
    ax.set_xlabel("numero di layer $L$"); ax.set_ylabel("embedding scalare $h_v^{(L)}$"); ax.legend(fontsize=8.5, ncol=3); ax.grid(alpha=.3)
    ax.set_title(r"grafo giocattolo, $x=(1,\dots,6)$: tutti convergono a $\pi^{T}x$", fontsize=10)
    Ls_ = np.arange(31); ax = fig.add_subplot(132)
    ax.semilogy(Ls_, cur["rho_plain"], color=C["red_d"], lw=2.6, label="mediazione semplice $\\tilde A'^{L}X$")
    ax.semilogy(Ls_, cur["rho_res"], color=C["green_d"], lw=2.6, label="con skip: $(\\tilde A'+I)^{L}X$")
    Lr = np.arange(8, 31)
    ax.semilogy(Lr, cur["rho_plain"][8] * r_pl ** (Lr - 8), color=C["red_d"], ls=":", lw=1.6, label=rf"$|\lambda|_*^{{L}}$, $|\lambda|_*={r_pl:.3f}$")
    ax.semilogy(Lr, cur["rho_res"][8] * r_re ** (Lr - 8), color=C["green_d"], ls=":", lw=1.6, label=rf"$((1+\lambda_2)/2)^{{L}}$, $={r_re:.3f}$")
    ax.set_xlabel("numero di layer $L$"); ax.set_ylabel(r"disaccordo $\rho=\Vert H-\mathbf{1}\bar h^{T}\Vert_F/\Vert H\Vert_F$".replace(r"\Vert", "||")); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
    ax.set_title("grafo casuale ($n=80$): i nodi diventano indistinguibili", fontsize=10)
    ax = fig.add_subplot(133)
    ax.semilogy(Ls_, cur["dmin_plain"], color=C["red_d"], lw=2.6, label="ultimo layer $h^{(L)}$ (mediazione semplice)")
    ax.semilogy(Ls_, cur["dmin_jk"], color=C["blue_d"], lw=2.6, label="jumping knowledge: $[h^{(0)}\\Vert\\dots\\Vert h^{(L)}]$".replace("\\Vert", "|"))
    ax.axhline(cur["dmin_plain"][0], color=C["gray_d"], ls=":", lw=1.4); ax.text(30, cur["dmin_plain"][0] * 1.08, "distanza minima in ingresso", ha="right", fontsize=8.5, color=C["gray_d"])
    ax.set_xlabel("numero di layer $L$"); ax.set_ylabel("distanza minima fra due embedding"); ax.legend(fontsize=8.5, loc="center right"); ax.grid(alpha=.3, which="both")
    ax.set_title("rimedio: collegare i layer iniziali all'uscita (slide 49)", fontsize=10)
    fig.suptitle("Over-smoothing: molti layer rendono tutti gli embedding uguali (slide 39-43)", fontsize=14, weight="bold", y=1.0)
    print("  [over-smoothing] grafo giocattolo: spettro", np.round(spectrum_sym(A), 4), " pi =", np.round(pi, 3), f" limite pi.x = {lim:.3f}")
    print(f"  [over-smoothing] grafo giocattolo, L=12: h = {np.round(Hs[-1], 4)}")
    print(f"  [over-smoothing] grafo casuale: lambda_2={l2:.4f}, lambda_n={ln:.4f}, tasso semplice={r_pl:.4f}, tasso residuo={r_re:.4f}")
    for L in (0, 1, 5, 10, 20, 30):
        print(f"    L={L:2d}: rho semplice {cur['rho_plain'][L]:.4f}  rho skip {cur['rho_res'][L]:.4f}  dmin semplice {cur['dmin_plain'][L]:.5f}  dmin JK {cur['dmin_jk'][L]:.4f}")
    fig.tight_layout(); save(fig, "fig_oversmoothing.svg")


# ==================================================================================== FIGURA 10
def fig_skip_connections():
    fig, ax = canvas(155, 96, "Skip connection e jumping knowledge (slide 46-49)")
    txt(ax, 22, 86, "Blocco residuo (slide 46, 48)", fs=10.5, weight="bold", color=C["blue_d"])
    txt(ax, 20, 78, "$x$", fs=12); arrow(ax, (20, 75), (20, 67))
    box(ax, 5, 57, 30, 10, "$F(x)$: layer GNN", fc=C["blue"], ec=C["blue_d"], fs=9.5)
    arrow(ax, (20, 57), (20, 49.5)); ax.add_patch(Circle((20, 46), 3.4, fc="white", ec=C["gray_d"], lw=1.6, zorder=3)); txt(ax, 20, 46, "+", fs=14)
    ax.plot([20, 41, 41], [75, 75, 46], color=C["red_d"], lw=1.8); arrow(ax, (41, 46), (23.6, 46), color=C["red_d"], lw=1.8); txt(ax, 44, 61, "identita'", fs=8.5, color=C["red_d"], ha="left")
    arrow(ax, (20, 42.5), (20, 36)); txt(ax, 20, 33, "$F(x)+x$", fs=11)
    txt(ax, 24, 24, r"$h_v^{(l)}=\sigma\,(\sum_u W^{(l)}h_u^{(l-1)}/|N(v)|)$", fs=7.6)
    txt(ax, 24, 17, r"$h_v^{(l)}=\sigma\,(\sum_u W^{(l)}h_u^{(l-1)}/|N(v)|\ +\ h_v^{(l-1)})$", fs=7.6, color=C["red_d"])
    txt(ax, 76, 86, "$2^N$ cammini (N=3: 8)", fs=10.5, weight="bold", color=C["blue_d"])
    paths = np.array(list(itertools.product([0, 1], repeat=3)), float)
    a1 = sub(ax, 62, 36, 28, 44); a1.imshow(paths, cmap="Blues", vmin=0, vmax=1.4, aspect="auto")
    a1.set_xticks(range(3)); a1.set_xticklabels(["$f_1$", "$f_2$", "$f_3$"]); a1.set_yticks(range(8)); a1.set_yticklabels([str(int(p.sum())) for p in paths], fontsize=8)
    a1.set_ylabel("moduli attraversati", fontsize=8.5); a1.spines[:].set_visible(False)
    txt(ax, 128, 86, "lunghezza dei cammini", fs=10.5, weight="bold", color=C["blue_d"])
    a2 = sub(ax, 108, 38, 40, 42)
    for N, col in ((3, C["blue_d"]), (6, C["orange_d"]), (10, C["green_d"])):
        k = np.arange(N + 1); a2.plot(k / N, [math.comb(N, int(i)) / 2 ** N for i in k], "o-", color=col, lw=2, ms=4, label=f"$N={N}$")
    a2.set_xlabel("$k/N$ (frazione di moduli)", fontsize=8.5); a2.set_ylabel("frazione di cammini $\\binom{N}{k}/2^N$", fontsize=8.5); a2.legend(fontsize=8); a2.grid(alpha=.3)
    txt(ax, 101, 30, "Jumping knowledge (slide 49)", fs=10.5, weight="bold", color=C["blue_d"])
    for i in range(4):
        x0 = 64 + i * 20; box(ax, x0, 14, 14, 9, rf"$h_v^{{({i})}}$", fc=C["blue"], ec=C["blue_d"], fs=9.5); arrow(ax, (x0 + 7, 14), (x0 + 7, 8.5), lw=1.4, ms=10)
        if i < 3: arrow(ax, (x0 + 14, 18.5), (x0 + 20, 18.5), lw=1.4, ms=10)
    box(ax, 62, 2.5, 78, 6, "layer aggregation: Concat / Pooling / LSTM", fc=C["yellow"], ec=C["yellow_d"], fs=9); arrow(ax, (140, 5.5), (146, 5.5)); txt(ax, 151, 5.5, "$h_v^{fin}$", fs=9)
    n_ = 3; print("  [skip] cammini per N=3:", [math.comb(n_, k) for k in range(n_ + 1)], "(somma", 2 ** n_, ")  N=10: lunghezza media", sum(k * math.comb(10, k) for k in range(11)) / 2 ** 10)
    save(fig, "fig_skip_connections.svg")


# ==================================================================================== FIGURA 11
def fig_sts_pipeline():
    fig, ax = canvas(160, 80, "STS-GCN: encoder solo-GCN, decoder TCN (slide 54-56)")
    box(ax, 3, 30, 26, 30, "Storia della posa\n$X_{in}=[X_1,\\dots,X_T]$\n$X_i\\in\\mathbb{R}^{3\\times V}$\n\n$T$ frame osservati", fc=C["gray"], fs=8.6)
    arrow(ax, (29, 45), (35, 45), lw=2); box(ax, 35, 30, 28, 30, "Grafo spazio-temporale\n$VT$ nodi $x_{vt}\\in\\mathbb{R}^3$\n\narchi: cinematica del\ncorpo e tempo", fc=C["blue"], ec=C["blue_d"], fs=8.6)
    arrow(ax, (63, 45), (69, 45), lw=2)
    box(ax, 69, 26, 52, 38, "", fc="#f7fbff", ec=C["blue_d"], lw=1.6, ls="--"); txt(ax, 95, 60.5, "ENCODER: STS-GCN (4 layer)", fs=10, weight="bold", color=C["blue_d"])
    for i in range(4):
        x0 = 72 + i * 12.2; box(ax, x0, 40, 10, 13, f"L{i + 1}", fc=C["blue"], ec=C["blue_d"], fs=10)
        if i < 3: arrow(ax, (x0 + 10, 46.5), (x0 + 12.2, 46.5), lw=1.3, ms=8)
    txt(ax, 95, 33, r"$\mathcal{H}^{(l+1)}=\sigma\,(A^{s(l)}A^{t(l)}\mathcal{H}^{(l)}W^{(l)})$", fs=8.8)
    arrow(ax, (121, 45), (127, 45), lw=2)
    box(ax, 127, 30, 30, 30, "DECODER: TCN $\\times4$\nconv $1\\times1$ sul tempo,\nper ogni giunto e canale:\n$T$ frame osservati $\\to$ $K$ futuri", fc=C["green"], ec=C["green_d"], fs=8.4)
    arrow(ax, (142, 30), (142, 21), lw=2)
    box(ax, 127, 9, 30, 12, "$X_{out}=[X_{T+1},\\dots,X_{T+K}]$\n$\\in\\mathbb{R}^{3\\times V\\times K}$", fc=C["gray"], fs=8.4)
    txt(ax, 70, 14, "Autosupervisionato: il bersaglio e' il futuro della stessa sequenza (nessuna etichetta di azione)", fs=9.2, color=C["gray_d"])
    txt(ax, 70, 7, "forma dei tensori durante l'encoder: $\\mathcal{H}^{(l)}\\in\\mathbb{R}^{VT\\times C^{(l)}}$, con $C^{(1)}=3$ e $\\mathcal{H}^{(1)}=X_{in}$ (slide 60)", fs=9.2, color=C["gray_d"])
    save(fig, "fig_sts_pipeline.svg")


# ==================================================================================== FIGURA 12
def fig_sts_factorization():
    V, T, L = 22, 10, 4; full, sa, st = sts_params(V, T); sep = sa + st; e1, e2 = sts_check(V, T)
    prop, other = 57.5e3, 57.5e3 - L * sep
    fig = mpl_fig(15.5, 5.4)
    ax = fig.add_subplot(131); Vd, Td = 5, 4
    for v in range(Vd):
        for t in range(Td): ax.scatter(t, Vd - 1 - v, s=330, c="white", edgecolors=C["gray_d"], zorder=2)
    ax.scatter([0], [1], s=330, c=C["blue_d"], zorder=3); ax.scatter([2], [1], s=330, c=C["purple_d"], zorder=3); ax.scatter([2], [4], s=330, c=C["green_d"], zorder=3)
    ax.annotate("", xy=(1.85, 1), xytext=(.15, 1), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=C["blue_d"], ls=":"))
    ax.annotate("", xy=(2, 3.85), xytext=(2, 1.15), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=C["orange_d"]))
    ax.text(1.0, .55, r"$A^{t}_{kvm}$: stesso giunto", ha="center", fontsize=9.5, color=C["blue_d"]); ax.text(2.1, 2.5, r"$A^{s}_{wkv}$: stesso frame", ha="left", fontsize=9.5, color=C["orange_d"])
    ax.text(0, 1.38, "$(v,m)$", ha="center", fontsize=9); ax.text(2, .62, "$(v,k)$", ha="center", fontsize=9); ax.text(2, 4.35, "$(w,k)$", ha="center", fontsize=9)
    ax.set_xticks(range(Td)); ax.set_xticklabels([f"$t={i + 1}$" for i in range(Td)], fontsize=8.5); ax.set_yticks(range(Vd)); ax.set_yticklabels([f"giunto {Vd - i}" for i in range(Vd)], fontsize=8.5)
    ax.set_xlim(-.6, 3.8); ax.set_ylim(-.4, 4.8); ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ax.set_title("un layer STS: prima il tempo, poi lo spazio", fontsize=10.5)
    ax = fig.add_subplot(132)
    ax.bar([0], [full], color=C["red_d"], alpha=.85, width=.55); ax.bar([1], [sa], color=C["blue_d"], alpha=.85, width=.55, label=r"$A^s$: $T V^2$"); ax.bar([1], [st], bottom=[sa], color=C["orange_d"], alpha=.85, width=.55, label=r"$A^t$: $V T^2$")
    ax.text(0, full + 900, f"{full:,}", ha="center", fontsize=10, weight="bold"); ax.text(1, sep + 900, f"{sep:,}", ha="center", fontsize=10, weight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels([r"$A^{st}$ piena", r"$A^{s}A^{t}$"], fontsize=10); ax.set_ylim(0, full * 1.16); ax.set_ylabel("parametri di adiacenza per layer"); ax.legend(fontsize=9, loc="upper right"); ax.grid(alpha=.3, axis="y")
    ax.set_title(f"$V={V}$, $T={T}$: riduzione di {full / sep:.3f}x $=VT/(V+T)$", fontsize=10.5)
    ax = fig.add_subplot(133); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    lines = [f"V = {V} giunti, T = {T} frame, {L} layer (slide 54, 61, 62)", "",
             f"A^st piena: (VT)^2 = {full:,}   |   A^s A^t: {sep:,}", "",
             f"resto (W, TCN, ...): 57.5k - {L}*{sep:,} = {other:,.0f}", "",
             f"Full:   {other:,.0f} + {L}*{full:,} = {other + L * full:,.0f}  (slide: 222.9k)",
             f"Shared: {other:,.0f} + 1*{sep:,} = {other + sep:,.0f}  (slide: 36.4k)", "",
             f"57.5k / 3.4M = {57.5e3 / 3.4e6 * 100:.2f}%  (slide: 1.7%)", "",
             f"verifica: max|A^s(A^t H) - A^st H| = {e1:.1e}", f"verifica: max|S Tm - A^st| = {e2:.1e}"]
    for i, l in enumerate(lines): ax.text(0.0, .97 - i * .075, l, fontsize=8.8, va="top", family="DejaVu Sans Mono")
    ax.set_title("i numeri della tabella di slide 64", fontsize=10.5)
    fig.suptitle("Space-Time-Separable GCN: $A^{st}=A^{s}A^{t}$ (slide 56-57, 64)", fontsize=14, weight="bold", y=1.0)
    print(f"  [STS] parametri di adiacenza per layer: piena {full:,}; separabile {sep:,} (A^s {sa:,} + A^t {st:,}); rapporto {full / sep:.3f}")
    print(f"  [STS] ricostruzione slide 64 ({L} layer): resto = {other:,.0f}; Full = {other + L * full:,.0f} (222.9k); Shared = {other + sep:,.0f} (36.4k); 57.5k/3.4M = {prop / 3.4e6 * 100:.2f}%")
    print(f"  [STS] verifica: sequenziale vs piena = {e1:.2e};  S@Tm vs piena = {e2:.2e}")
    fig.tight_layout(); save(fig, "fig_sts_factorization.svg")


# ==================================================================================== FIGURA 13
def fig_sts_learned():
    T = 10; rng = np.random.default_rng(2)
    t = np.arange(T + 2, dtype=float); xt = 0.5 * t + 0.25 * np.sin(1.2 * t)
    Aa = avg_op(T + 2); Av = vel_op(T + 2)
    fig = mpl_fig(15, 8.6)
    ax = fig.add_subplot(231)
    ax.plot(t, xt, "o-", color=C["gray_d"], lw=2, label="posizione $x_t$"); ax.plot(t, Aa @ xt, "s-", color=C["blue_d"], lw=2, label="$A^t$ non negativa: media")
    ax.plot(t[1:], (Av @ xt)[1:], "^-", color=C["orange_d"], lw=2, label="$A^t$ con segno: $x_k-x_{k-1}$")
    ax.set_xlabel("frame $t$"); ax.legend(fontsize=8.2); ax.grid(alpha=.3); ax.set_title("un $A^t$ con segno puo' derivare, uno normalizzato solo mediare", fontsize=9.5)
    for k, (M, ttl) in enumerate(((Aa, "media (righe a somma 1)"), (Av, "differenza finita (segno)"))):
        a_ = fig.add_subplot(2, 3, 2 + k); im = a_.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1); a_.set_title(f"$A^t$: {ttl}", fontsize=9.5)
        a_.set_xlabel("$m$"); a_.set_ylabel("$k$"); a_.spines[:].set_visible(False)
    H1 = rng.normal(size=(T, 3)); H2 = rng.normal(size=(T, 3)); Wq = rng.normal(size=(3, 4)); Wk = rng.normal(size=(3, 4)); S1 = attn_scores(H1, Wq, Wk); S2 = attn_scores(H2, Wq, Wk)
    Astat = 0.7 * rng.normal(size=(T, T))
    for k, (M, ttl, cm, lim) in enumerate(((S1, "attenzione $A^{QK-t}$, ingresso 1", "Blues", None), (S2, "attenzione $A^{QK-t}$, ingresso 2", "Blues", None), (Astat, "$A^t$ di STS-GCN: appreso, uguale per ogni ingresso", "RdBu_r", 2))):
        a_ = fig.add_subplot(2, 3, 4 + k)
        if lim: a_.imshow(M, cmap=cm, vmin=-lim, vmax=lim)
        else: a_.imshow(M, cmap=cm, vmin=0, vmax=M.max())
        a_.set_title(ttl, fontsize=9.5); a_.set_xlabel("$m$"); a_.set_ylabel("$k$"); a_.spines[:].set_visible(False)
    fig.suptitle("Segno, direzione e relazione con l'attenzione (slide 57, 61-62)", fontsize=14, weight="bold", y=1.0)
    print(f"  [signed] velocita' su traiettoria lineare x_t=0.5 t: A_vel x = {np.round((Av @ (0.5 * t))[1:4], 4)} (costante 0.5); media: {np.round((Aa @ (0.5 * t))[1:4], 4)}")
    print(f"  [signed] attenzione: righe a somma 1 = {np.allclose(S1.sum(1), 1) and np.allclose(S2.sum(1), 1)};  differenza fra ingresso 1 e 2: {np.abs(S1 - S2).max():.3f};  righe di A^t statico: somma = {np.round(Astat.sum(1)[:3], 2)} (non 1)")
    fig.tight_layout(); save(fig, "fig_sts_learned.svg")


# ==================================================================================== FIGURA 14
def fig_sts_results():
    fig = mpl_fig(14, 5.2)
    ax = fig.add_subplot(121); x = np.arange(2); w = .26
    for k, (m, a400, a1000) in enumerate(H36M):
        ax.bar(x + (k - 1) * w, [a400, a1000], w, color=PAL[k], alpha=.88, label=m)
        for i, v in enumerate((a400, a1000)): ax.text(i + (k - 1) * w, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["400 ms", "1000 ms"]); ax.set_ylabel("errore medio (mm)"); ax.set_ylim(0, 135); ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=.3, axis="y")
    ax.set_title("Human3.6M, media sulle azioni (slide 64)", fontsize=10.5)
    ax = fig.add_subplot(122); names = [n for n, _ in PARAMS64]; vals = [v for _, v in PARAMS64]
    cols = [C["gray_d"], C["blue_d"], C["red_d"], C["teal_d"], C["green_d"]]
    ax.barh(range(5), vals, color=cols, alpha=.88); ax.set_xscale("log"); ax.set_yticks(range(5)); ax.set_yticklabels(names, fontsize=9)
    for i, v in enumerate(vals): ax.text(v * 1.12, i, f"{v / 1e6:.1f}M" if v >= 1e6 else f"{v / 1e3:.1f}k", va="center", fontsize=9)
    ax.set_xlim(1e4, 2e7); ax.set_xlabel("parametri (scala log)"); ax.grid(alpha=.3, axis="x", which="both")
    ax.set_title(f"parametri: STS-GCN = {57.5e3 / 3.4e6 * 100:.1f}% del SoA (slide 64)", fontsize=10.5)
    fig.suptitle("Valutazione di STS-GCN (slide 64)", fontsize=14, weight="bold", y=1.0)
    s = H36M[2]; d, m_ = H36M[0], H36M[1]
    print(f"  [H36M] STS-GCN contro DCT-RNN-GCN: +{(s[1] / d[1] - 1) * 100:.1f}% a 400 ms, +{(s[2] / d[2] - 1) * 100:.1f}% a 1000 ms")
    print(f"  [H36M] STS-GCN contro MSR-GCN:     +{(s[1] / m_[1] - 1) * 100:.1f}% a 400 ms, +{(s[2] / m_[2] - 1) * 100:.1f}% a 1000 ms")
    fig.tight_layout(); save(fig, "fig_sts_results.svg")


# ==================================================================================== FIGURA 15
def fig_landscape_gnn():
    rows = ["media (SAGE-like)\nslide 23", "GCN classica\nslide 28", "GAT\nslide 32-35", "layer pratico\nslide 36", "skip / JK\nslide 48-49", "STS-GCN\nslide 56-57"]
    cols = ["aggregazione", "pesi dei vicini", "parametri", "limite / rimedio"]
    T = [[r"$\sigma(\tilde A H W^{T}+H B^{T})$", r"fissi: $1/|N(v)|$", r"$2dd'$ per layer", "non conta i vicini"],
         [r"$\sigma(\tilde A' H W^{T})$", r"fissi: $1/(d_v+1)$ o simmetrici", r"$dd'$ per layer", "over-smoothing"],
         [r"$\sigma(\sum\alpha_{vu}Wh_u)$", r"appresi, softmax, dipendono da $h$", r"$dd'+2d'$ per testa", "statica (GAT) / GATv2"],
         ["Lin+BN+Drop+Act+Att", "come GCN o GAT", "MLP pre/post opzionali", "scegliere $L$ dal diametro"],
         [r"$F(x)+x$ ; $\mathrm{AGG}(h^{(0)},\dots,h^{(L)})$", "invariati", "nessuno (concat: dim. maggiore)", "rimedio all'over-smoothing"],
         [r"$\sigma(A^sA^t\mathcal{H}W)$", "appresi, con segno, diretti", r"$TV^2+VT^2$ per layer", "bottleneck spazio-tempo"]]
    fig = plt.figure(figsize=(15, 7.0)); ax = fig.add_axes([0.02, 0.02, 0.96, 0.86]); ax.axis("off")
    colw = [1.8, 2.6, 2.4, 2.0, 2.1]; xs = np.cumsum([0] + colw); ax.set_xlim(0, xs[-1]); ax.set_ylim(0, len(rows) + 1)
    for c, t in enumerate(["metodo"] + cols): ax.text(xs[c] + colw[c] / 2, len(rows) + .45, t, ha="center", va="center", fontsize=10.5, weight="bold", color=C["blue_d"])
    fam = [C["blue"], C["blue"], C["green"], C["yellow"], C["red"], C["purple"]]
    for r, name in enumerate(rows):
        y = len(rows) - 1 - r
        ax.add_patch(Rectangle((0, y + .06), colw[0] - .05, .88, fc=fam[r], ec="white", lw=2)); ax.text(colw[0] / 2, y + .5, name, ha="center", va="center", fontsize=9, weight="bold")
        for c in range(4):
            ax.add_patch(Rectangle((xs[c + 1], y + .06), colw[c + 1] - .05, .88, fc="white", ec="#cfd8dc", lw=1.2)); ax.text(xs[c + 1] + colw[c + 1] / 2 - .02, y + .5, T[r][c], ha="center", va="center", fontsize=8.7)
    fig.suptitle("Mappa dei modelli della lezione: come aggregano e quanto costano", fontsize=14, weight="bold", y=0.97)
    save(fig, "fig_landscape_gnn.svg")


if __name__ == "__main__":
    print("Genero le figure della nota 8 (Graph Neural Networks):")
    fig_autoregressive(); fig_trajectory_results(); fig_cnn_to_gnn(); fig_computation_graph(); fig_gcn_matrix(); fig_gat(); fig_gnn_layer()
    fig_receptive_field(); fig_oversmoothing(); fig_skip_connections(); fig_sts_pipeline(); fig_sts_factorization()
    fig_sts_learned(); fig_sts_results(); fig_landscape_gnn()
    print(f"  controllo del gradiente di un layer GCN (analitico contro differenze finite): errore relativo massimo = {gcn_grad_check():.2e}")
