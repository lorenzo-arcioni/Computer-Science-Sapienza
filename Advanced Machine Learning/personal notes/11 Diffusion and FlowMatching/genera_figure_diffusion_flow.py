#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Genera tutte le figure SVG della nota 6 (Diffusion & Flow Matching).
Uso:  python3 genera_figure_diffusion_flow.py
Scrive i file fig_*.svg nella stessa cartella dello script e stampa i numeri calcolati.
Dipendenze: solo numpy. Tutti i seed sono fissi: i numeri citati nella nota sono riproducibili.

Struttura: ogni figura ha una funzione exp_*  (solo calcolo, nessun disegno)
                         e una funzione  fig_*  (disegna l'SVG e stampa i numeri).
"""
import os, math
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, RED, GREEN, ORANGE, GRAY, PURP = '#2b6cb0', '#c53030', '#2f855a', '#dd6b20', '#718096', '#6b46c1'
LBLUE, LRED, LGREEN, LORANGE, LGRAY, YEL, LPURP = '#bee3f8', '#fed7d7', '#c6f6d5', '#feebc8', '#edf2f7', '#fefcbf', '#e9d8fd'
MAG = '#d53f8c'


def esc(t):
    return str(t).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


class Svg:
    def __init__(self, w, h, title=None):
        self.w, self.h, self.e = w, h, []
        if title:
            self.text(w / 2, 26, title, 16, anchor='middle', bold=True)

    def rect(self, x, y, w, h, fill='#fff', stroke='#333', sw=1.2, rx=3, dash=None, op=1):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.e.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                      f'stroke="{stroke}" stroke-width="{sw}" opacity="{op}"{d}/>')

    def text(self, x, y, t, size=12, color='#222', anchor='start', bold=False, italic=False):
        b = ' font-weight="bold"' if bold else ''
        i = ' font-style="italic"' if italic else ''
        self.e.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}"{b}{i}>{esc(t)}</text>')

    def lines(self, x, y, ls, size=12, color='#222', anchor='start', dy=None, bold=False):
        dy = dy or size * 1.45
        for k, l in enumerate(ls):
            self.text(x, y + k * dy, l, size, color, anchor, bold)

    def line(self, x1, y1, x2, y2, color='#333', sw=1.5, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.e.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>')

    def arrow(self, x1, y1, x2, y2, color='#333', sw=1.6, dash=None, head=9):
        self.line(x1, y1, x2, y2, color, sw, dash)
        a = math.atan2(y2 - y1, x2 - x1)
        p = [(x2, y2), (x2 - head * math.cos(a - 0.4), y2 - head * math.sin(a - 0.4)),
             (x2 - head * math.cos(a + 0.4), y2 - head * math.sin(a + 0.4))]
        self.e.append('<polygon points="' + ' '.join(f'{px:.1f},{py:.1f}' for px, py in p) + f'" fill="{color}"/>')

    def circle(self, x, y, r, fill='#fff', stroke='#333', sw=1.2, op=1):
        self.e.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}"/>')

    def poly(self, pts, stroke='#333', sw=2, fill='none', dash=None, op=1):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.e.append('<polyline points="' + ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts) +
                      f'" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}"{d}/>')

    def box(self, x, y, w, h, label, fill=LGRAY, stroke='#333', size=12, color='#222'):
        self.rect(x, y, w, h, fill, stroke)
        ls = label if isinstance(label, list) else [label]
        y0 = y + h / 2 - (len(ls) - 1) * size * 0.7 + size * 0.35
        for k, l in enumerate(ls):
            self.text(x + w / 2, y0 + k * size * 1.4, l, size, color, 'middle')

    def mat(self, x, y, M, cell=32, fills=None, fs=12, fmt='{:g}', stroke='#444', bold=None):
        for i, row in enumerate(M):
            for j, v in enumerate(row):
                f = fills[i][j] if fills is not None else '#fff'
                self.rect(x + j * cell, y + i * cell, cell, cell, f, stroke, 1, 0)
                t = v if isinstance(v, str) else fmt.format(v)
                self.text(x + j * cell + cell / 2, y + i * cell + cell / 2 + fs * 0.35, t, fs, anchor='middle',
                          bold=bool(bold and bold[i][j]))

    def save(self, name):
        s = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
             f'font-family="Helvetica, Arial, sans-serif"><rect width="100%" height="100%" fill="#ffffff"/>' + ''.join(self.e) + '</svg>')
        with open(os.path.join(OUT, name), 'w', encoding='utf-8') as f:
            f.write(s)
        print('scritto', name)


class Ax:
    """Assi cartesiani dentro un Svg: converte coordinate dati -> pixel e disegna curve, istogrammi, punti, frecce."""

    def __init__(self, s, x, y, w, h, xlim, ylim, xticks=(), yticks=(), title=None, xlabel=None, ylabel=None, grid=False):
        self.s, self.x, self.y, self.w, self.h, self.xlim, self.ylim = s, x, y, w, h, xlim, ylim
        s.rect(x, y, w, h, '#fff', '#a0aec0', 1, 0)
        if title:
            s.text(x + w / 2, y - 8, title, 11.5, anchor='middle', bold=True)
        for v in xticks:
            px = self.X(v)
            if grid:
                s.line(px, y, px, y + h, '#e2e8f0', 0.8)
            s.line(px, y + h, px, y + h + 4, '#4a5568', 1)
            s.text(px, y + h + 16, f'{v:g}', 10, '#4a5568', 'middle')
        for v in yticks:
            py = self.Y(v)
            if grid:
                s.line(x, py, x + w, py, '#e2e8f0', 0.8)
            s.line(x - 4, py, x, py, '#4a5568', 1)
            s.text(x - 7, py + 3.5, f'{v:g}', 10, '#4a5568', 'end')
        if xlabel:
            s.text(x + w / 2, y + h + 31, xlabel, 10.5, '#4a5568', 'middle')
        if ylabel:
            s.text(x - 8, y - 8, ylabel, 10.5, '#4a5568', 'end')

    def X(self, v):
        return self.x + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def Y(self, v):
        return self.y + self.h - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def curve(self, xs, ys, color=BLUE, sw=2, dash=None, op=1):
        lo, hi = self.ylim
        pts = [(self.X(a), self.Y(min(max(b, lo), hi))) for a, b in zip(xs, ys)]
        self.s.poly(pts, color, sw, dash=dash, op=op)

    def bars(self, edges, dens, color=LBLUE, stroke=BLUE, op=0.75):
        lo, hi = self.ylim
        for k in range(len(dens)):
            top = min(dens[k], hi)
            x0, x1 = self.X(edges[k]), self.X(edges[k + 1])
            y1, y0 = self.Y(top), self.Y(max(lo, 0))
            if y0 - y1 > 0.2:
                self.s.rect(x0, y1, x1 - x0, y0 - y1, color, stroke, 0.5, 0, op=op)

    def dots(self, xs, ys, r=2.0, color=BLUE, op=0.6):
        for a, b in zip(xs, ys):
            if self.xlim[0] <= a <= self.xlim[1] and self.ylim[0] <= b <= self.ylim[1]:
                self.s.circle(self.X(a), self.Y(b), r, color, color, 0, op)

    def arr(self, x1, y1, x2, y2, color='#333', sw=1.4, head=6):
        self.s.arrow(self.X(x1), self.Y(y1), self.X(x2), self.Y(y2), color, sw, head=head)

    def seg(self, x1, y1, x2, y2, color='#333', sw=1.2, dash=None):
        self.s.line(self.X(x1), self.Y(y1), self.X(x2), self.Y(y2), color, sw, dash)


def P(*a):
    print(*a)


def sstd(v):
    return float(np.std(v)) if len(v) > 1 else float('nan')


def hist_density(x, lo, hi, nb):
    edges = np.linspace(lo, hi, nb + 1)
    c, _ = np.histogram(x, bins=edges)
    return edges, c / (len(x) * (edges[1] - edges[0]))


# ---------- mistura di gaussiane 1D: pdf, posterior, score (usata ovunque) ----------
def mix_post(x, w, m, v):
    x = np.asarray(x, float)[..., None]
    lp = np.log(w) - 0.5 * np.log(2 * np.pi * v) - 0.5 * (x - m) ** 2 / v
    lp = lp - lp.max(-1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(-1, keepdims=True)


def mix_pdf(x, w, m, v):
    x = np.asarray(x, float)[..., None]
    return (w * np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)).sum(-1)


def mix_score(x, w, m, v):
    x = np.asarray(x, float)
    return (mix_post(x, w, m, v) * (m - x[..., None]) / v).sum(-1)


# ----------------------------------------------------------------------------------------------
# 1. Box-Muller (slide 12)
# ----------------------------------------------------------------------------------------------
def exp_boxmuller(seed=0, n=200_000):
    rng = np.random.default_rng(seed)
    u1 = 1.0 - rng.random(n); u2 = rng.random(n)
    r = np.sqrt(-2 * np.log(u1)); th = 2 * np.pi * u2
    z1, z2 = r * np.cos(th), r * np.sin(th)
    xs = np.sort(z1)[::200]
    cdf = 0.5 * (1 + np.array([math.erf(v / math.sqrt(2)) for v in xs]))
    emp = (np.arange(len(xs)) * 200 + 1) / n
    return dict(u1=u1, u2=u2, z1=z1, z2=z2, mean=z1.mean(), var=z1.var(), corr=np.corrcoef(z1, z2)[0, 1],
                ks=np.max(np.abs(emp - cdf)))


def fig_boxmuller():
    d = exp_boxmuller()
    P('[boxmuller] n=200000: media Z1 =', round(d['mean'], 4), ' var =', round(d['var'], 4), ' corr(Z1,Z2) =', round(d['corr'], 4),
      ' distanza di Kolmogorov dalla N(0,1) =', round(d['ks'], 4))
    s = Svg(960, 360, 'Box-Muller: campionare una gaussiana noto il suo modello (slide 12)')
    a = Ax(s, 45, 60, 240, 240, (0, 1), (0, 1), [0, 0.5, 1], [0, 0.5, 1], '1) u1, u2 ~ Uniform(0,1)', 'u1', 'u2')
    a.dots(d['u1'][:700], d['u2'][:700], 1.6, BLUE)
    b = Ax(s, 360, 60, 240, 240, (-4, 4), (-4, 4), [-4, -2, 0, 2, 4], [-4, -2, 0, 2, 4], '2) (Z1, Z2) = r (cos th, sin th)', 'Z1', 'Z2')
    b.dots(d['z1'][:1500], d['z2'][:1500], 1.6, RED)
    for r in (1, 2):
        s.circle(b.X(0), b.Y(0), r * 240 / 8, 'none', GRAY, 1)
    c = Ax(s, 680, 60, 250, 240, (-4, 4), (0, 0.5), [-4, -2, 0, 2, 4], [0, 0.2, 0.4], '3) istogramma di Z1', 'Z1')
    e, dn = hist_density(d['z1'], -4, 4, 40)
    c.bars(e, dn, LRED, RED)
    xs = np.linspace(-4, 4, 200)
    c.curve(xs, np.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi), '#222', 1.8)
    s.lines(45, 335, [f'r = sqrt(-2 ln u1), th = 2 pi u2.  Su 200 000 campioni: media Z1 = {d["mean"]:.3f}, var = {d["var"]:.3f}, '
                      f'corr(Z1,Z2) = {d["corr"]:.3f}.  Poi mu + sigma Z ~ N(mu, sigma^2).'], 11.5, GRAY)
    s.save('fig_boxmuller.svg')


# ----------------------------------------------------------------------------------------------
# 2. Denoising lineare / PCA (slide 4)
# ----------------------------------------------------------------------------------------------
def exp_pca(seed=0, D=50, d=3, N=2000, sig=0.5):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.normal(size=(D, d)))
    X = (rng.normal(size=(N, d)) * 3.0) @ U.T
    Y = X + sig * rng.normal(size=(N, D))
    mse_noisy = ((Y - X) ** 2).sum(1).mean()
    mse_known = ((Y @ U @ U.T - X) ** 2).sum(1).mean()
    _, _, Vt = np.linalg.svd(Y, full_matrices=False)
    Uh = Vt[:d].T
    mse_est = ((Y @ Uh @ Uh.T - X) ** 2).sum(1).mean()
    return dict(noisy=mse_noisy, known=mse_known, est=mse_est, D=D, d=d, sig=sig)


def fig_pca_denoise():
    r = exp_pca()
    P('[pca] D=50 d=3 sigma=0.5: errore quadratico medio per campione: rumoroso', round(r['noisy'], 3), '(teoria sigma^2 D =', r['sig'] ** 2 * r['D'], ')',
      '| proiezione su U vero', round(r['known'], 3), '(teoria sigma^2 d =', r['sig'] ** 2 * r['d'], ')', '| U stimato (SVD)', round(r['est'], 3))
    rng = np.random.default_rng(1)
    s = Svg(900, 370, 'Denoising come proiezione sul sottospazio dei dati (slide 4)')
    a = Ax(s, 50, 60, 300, 270, (-3, 3), (-2.7, 2.7), [-2, 0, 2], [-2, 0, 2], 'D=2, sottospazio di dimensione d=1')
    th = math.radians(30); u = np.array([math.cos(th), math.sin(th)])
    t = rng.uniform(-2.2, 2.2, 40); X = t[:, None] * u
    Y = X + 0.45 * rng.normal(size=(40, 2))
    a.seg(-3 * u[0], -3 * u[1], 3 * u[0], 3 * u[1], GREEN, 2)
    for k in range(40):
        pr = (Y[k] @ u) * u
        if k < 14:
            a.seg(Y[k, 0], Y[k, 1], pr[0], pr[1], GRAY, 0.8, '3,2')
        a.dots([Y[k, 0]], [Y[k, 1]], 2.6, RED, 0.8)
        a.dots([pr[0]], [pr[1]], 2.4, GREEN, 0.9)
    s.text(60, 345, 'rosso: y = x + rumore;  verde: x^ = U U^T y (punto del sottospazio piu vicino a y)', 10.5, GRAY)
    s.text(400, 62, 'Errore quadratico medio per campione (D=50, d=3, sigma=0.5)', 12.5, bold=True)
    vals = [('rumoroso  ||y - x||^2', r['noisy'], RED), ('U vero:  ||U U^T y - x||^2', r['known'], GREEN), ('U stimato con SVD', r['est'], BLUE)]
    for k, (lab, v, col) in enumerate(vals):
        y0 = 90 + k * 52
        s.text(400, y0 + 14, lab, 11.5)
        s.rect(400, y0 + 22, v / r['noisy'] * 440, 16, col, col, 0, 0, op=0.75)
        s.text(400 + v / r['noisy'] * 440 + 6, y0 + 35, f'{v:.2f}', 11.5)
    s.rect(400, 255, 480, 75, YEL, '#d69e2e')
    s.lines(412, 276, ['Il rumore ha varianza sigma^2 in ognuna delle D direzioni, il segnale vive in d:',
                       f'errore prima = sigma^2 D = {r["sig"]**2*r["D"]:.2f},  dopo = sigma^2 d = {r["sig"]**2*r["d"]:.2f}  (D/d = {r["D"]/r["d"]:.1f} volte meno).',
                       'Denoising = tornare sulla varieta dei dati: e il caso lineare del tema della lezione.'], 11)
    s.save('fig_pca_denoise.svg')


# ----------------------------------------------------------------------------------------------
# 3. Tweedie (slide 16)
# ----------------------------------------------------------------------------------------------
TW_W, TW_M, TW_S, TW_SIG = np.array([0.4, 0.6]), np.array([-2.0, 1.5]), np.array([0.5, 0.8]), 0.7


def exp_tweedie(seed=0, n=1_000_000):
    rng = np.random.default_rng(seed)
    k = rng.choice(2, n, p=TW_W)
    x = TW_M[k] + TW_S[k] * rng.normal(size=n)
    y = x + TW_SIG * rng.normal(size=n)
    v = TW_S ** 2 + TW_SIG ** 2
    sc = mix_score(y, TW_W, TW_M, v)
    # E[x|y] in forma chiusa (posterior + media condizionale gaussiana) e identita di Tweedie
    post = mix_post(y, TW_W, TW_M, v)
    ex = (post * (TW_M + TW_S ** 2 / v * (y[:, None] - TW_M))).sum(1)
    ident = np.max(np.abs(ex - (y + TW_SIG ** 2 * sc)))
    edges = np.linspace(-4, 4, 33); idx = np.digitize(y, edges) - 1
    cen, mc, th, cnt = [], [], [], []
    for b in range(32):
        m = idx == b
        if m.sum() > 3000:
            cen.append(y[m].mean()); mc.append((x[m] - y[m]).mean()); th.append((TW_SIG ** 2 * sc[m]).mean()); cnt.append(m.sum())
    return dict(ident=ident, cen=np.array(cen), mc=np.array(mc), th=np.array(th), dev=np.max(np.abs(np.array(mc) - np.array(th))))


def fig_tweedie():
    r = exp_tweedie()
    P('[tweedie] max |E[x|y] - (y + sigma^2 score)| in forma chiusa =', f'{r["ident"]:.2e}',
      '| Monte Carlo (1e6 campioni, bin con >3000 punti): max |media(x-y) - media(sigma^2 score)| =', round(r['dev'], 4))
    s = Svg(940, 380, 'Formula di Tweedie: lo score e il denoiser ottimo (slide 16)')
    xs = np.linspace(-4, 4, 400)
    v = TW_S ** 2 + TW_SIG ** 2
    a = Ax(s, 50, 60, 400, 260, (-4, 4), (0, 0.5), [-4, -2, 0, 2, 4], [0, 0.25, 0.5], 'densita: dati p(x) e rumorosa p(y)', 'x, y')
    a.curve(xs, mix_pdf(xs, TW_W, TW_M, TW_S ** 2), BLUE, 2.2)
    a.curve(xs, mix_pdf(xs, TW_W, TW_M, v), RED, 2.2)
    s.text(60, 78, 'p(x): dati (blu)', 11, BLUE, bold=True); s.text(60, 94, 'p(y), y = x + N(0, 0.7^2): rumorosa (rosso)', 11, RED, bold=True)
    b = Ax(s, 520, 60, 400, 260, (-4, 4), (-3, 3), [-4, -2, 0, 2, 4], [-3, -1.5, 0, 1.5, 3], 'E[x|y] - y  =  sigma^2 * grad log p(y)', 'y')
    b.seg(-4, 0, 4, 0, '#cbd5e0', 1)
    ex = (mix_post(xs, TW_W, TW_M, v) * (TW_M + TW_S ** 2 / v * (xs[:, None] - TW_M))).sum(1) - xs
    b.curve(xs, ex, '#222', 2.4)
    b.curve(xs, TW_SIG ** 2 * mix_score(xs, TW_W, TW_M, v), ORANGE, 1.8, '6,4')
    b.dots(r['cen'], r['mc'], 3.2, BLUE, 0.9)
    s.lines(530, 345, ['linea nera: E[x|y]-y;  tratteggio arancio: sigma^2 * score;  punti blu: media di (x - y) a y fisso (Monte Carlo).',
                       'Il denoiser sposta y verso dove la densita cresce: la freccia del denoising e (sigma^2 volte) il gradiente di log p.'], 10.5, GRAY)
    s.save('fig_tweedie.svg')


# ----------------------------------------------------------------------------------------------
# 4. Langevin, Langevin annealed (slide 18-35)
# ----------------------------------------------------------------------------------------------
LG_W, LG_M, LG_V = np.array([0.3, 0.7]), np.array([-4.0, 4.0]), np.array([1.0, 1.0])


def exp_langevin(seed=0, n=4000, tau=0.05, K=3000, L=12, T=100, eps=4e-4):
    rng = np.random.default_rng(seed)
    out = {}
    x = rng.normal(size=n)
    for _ in range(K):
        x = x + tau * mix_score(x, LG_W, LG_M, LG_V)
    out['grad'] = x
    x = rng.normal(size=n)
    for _ in range(K):
        x = x + tau * mix_score(x, LG_W, LG_M, LG_V) + math.sqrt(2 * tau) * rng.normal(size=n)
    out['lang'] = x
    sig = np.geomspace(8.0, 0.1, L)
    x = rng.normal(size=n) * 1.0
    for sj in sig:
        t_j = eps * (sj / sig[-1]) ** 2
        for _ in range(T):
            x = x + t_j * mix_score(x, LG_W, LG_M, LG_V + sj ** 2) + math.sqrt(2 * t_j) * rng.normal(size=n)
    out['ann'] = x
    out['sig'] = sig
    return out


def fig_langevin():
    r = exp_langevin()
    s = Svg(980, 420, 'Langevin e Langevin annealed su una mistura bimodale (slide 18-35)')
    xs = np.linspace(-8, 8, 400)
    pdf = mix_pdf(xs, LG_W, LG_M, LG_V)
    titles = [('Target p(x)', None), ('Solo gradiente: x += tau * score', 'grad'), ('Langevin: + sqrt(2 tau) z, da N(0,1)', 'lang'), ('Langevin annealed (L=12 livelli)', 'ann')]
    for k, (ti, key) in enumerate(titles):
        a = Ax(s, 40 + k * 235, 60, 205, 190, (-8, 8), (0, 0.45), [-8, -4, 0, 4, 8], [0, 0.2, 0.4], ti)
        a.curve(xs, pdf, '#222', 1.6)
        if key:
            e, dn = hist_density(r[key], -8, 8, 64)
            a.bars(e, dn, LRED if key != 'ann' else LGREEN, RED if key != 'ann' else GREEN, 0.7)
            right = (r[key] > 0).mean()
            a.s.text(a.x + a.w / 2, a.y + a.h + 34, f'P(x>0) = {right:.2f}   (target 0.70)', 11, '#222', 'middle', True)
            P('[langevin]', key, 'frazione nel modo destro =', round(right, 3), ' std dentro il modo destro =', round(sstd(r[key][r[key] > 0]), 3),
              ' std dentro il sinistro =', round(sstd(r[key][r[key] < 0]), 3))
    s.rect(40, 320, 900, 85, YEL, '#d69e2e')
    s.lines(52, 340, ['Target: 0.3 N(-4,1) + 0.7 N(4,1). I due modi sono lontani: tra di loro la densita e ~e^-8 piu bassa, lo score li "vede" male.',
                      'Solo gradiente: tutte le particelle collassano nei due punti-moda (niente varianza). Langevin da N(0,1): il rumore ripristina la forma,',
                      'ma i pesi 0.3/0.7 dipendono da dove si parte (il campionatore non attraversa la barriera in un tempo ragionevole).',
                      'Annealed: si parte da sigma=8 (modi fusi in un solo blob) e si scende a sigma=0.1; a ogni livello passo tau_j = eps (sigma_j/sigma_L)^2.'], 11)
    s.save('fig_langevin.svg')


# ----------------------------------------------------------------------------------------------
# 5. Varieta e livelli di rumore (slide 29-34)
# ----------------------------------------------------------------------------------------------
def exp_manifold(seed=0, N=400):
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, N)
    pts = np.stack([np.cos(ang), np.sin(ang)], 1)
    cov = {}
    for sg in (0.05, 0.1, 0.3, 0.6, 1.0):
        smp = pts[rng.integers(0, N, 20000)] + sg * rng.normal(size=(20000, 2))
        H, _, _ = np.histogram2d(smp[:, 0], smp[:, 1], bins=20, range=[[-2, 2], [-2, 2]])
        cov[sg] = (H >= 5).mean()
    return pts, cov


def emp_score(g, pts, sg):
    d2 = ((g[:, None, :] - pts[None]) ** 2).sum(-1)
    lw = -d2 / (2 * sg ** 2); lw -= lw.max(1, keepdims=True)
    w = np.exp(lw); w /= w.sum(1, keepdims=True)
    return (w @ pts - g) / sg ** 2


def fig_manifold():
    pts, cov = exp_manifold()
    P('[manifold] frazione di celle 20x20 in [-2,2]^2 con >=5 campioni rumorosi (20000 campioni da un cerchio):', {k: round(v, 3) for k, v in cov.items()})
    s = Svg(980, 420, 'Ipotesi della varieta: il rumore riempie lo spazio e rende lo score definito ovunque (slide 29-34)')
    g1 = np.linspace(-1.9, 1.9, 13)
    G = np.array([[a, b] for b in g1 for a in g1])
    for k, sg in enumerate((0.1, 0.4, 1.0)):
        a = Ax(s, 40 + k * 315, 60, 280, 280, (-2, 2), (-2, 2), [-2, 0, 2], [-2, 0, 2], f'sigma = {sg}')
        a.dots(pts[:, 0], pts[:, 1], 1.6, GRAY, 0.55)
        sc = emp_score(G, pts, sg)
        for p, v in zip(G, sc):
            nv = np.linalg.norm(v)
            if nv < 1e-9:
                continue
            ln = 0.28 * math.tanh(nv * sg)
            a.arr(p[0], p[1], p[0] + ln * v[0] / nv, p[1] + ln * v[1] / nv, BLUE if np.linalg.norm(p) > 1.0 else RED, 1.2, 5)
    s.rect(40, 355, 900, 50, YEL, '#d69e2e')
    s.lines(52, 375, ['Dati = 400 punti su un cerchio (varieta di dim. 1 in R^2). Frecce = score esatto di p_sigma (convoluzione con N(0, sigma^2 I)), ' +
                      'che punta verso la varieta. Celle con >=5 campioni:',
                      '  ' + ',  '.join(f'sigma={k}: {v*100:.0f}%' for k, v in cov.items()) + '.  A sigma piccolo il training "vede" solo un anello sottile: fuori, lo score e mal stimato.'], 10.5)
    s.save('fig_manifold.svg')


# ----------------------------------------------------------------------------------------------
# 6. Processo forward di DDPM (slide 38-39)
# ----------------------------------------------------------------------------------------------
def schedule(T=1000, b0=1e-4, b1=0.02):
    beta = np.linspace(b0, b1, T)
    alpha = 1 - beta
    abar = np.cumprod(alpha)
    return beta, alpha, abar


DD_W, DD_M, DD_S = np.array([0.3, 0.7]), np.array([-2.0, 2.0]), np.array([0.3, 0.3])


def exp_forward(seed=0, n=200_000):
    beta, alpha, abar = schedule()
    rng = np.random.default_rng(seed)
    # x0 ~ N(1.5, 0.5^2): confronto simulazione passo-passo vs forma chiusa a t = 100, 300, 1000
    m0, s0 = 1.5, 0.5
    x = m0 + s0 * rng.normal(size=n)
    res = {}
    for t in range(1, 1001):
        x = math.sqrt(1 - beta[t - 1]) * x + math.sqrt(beta[t - 1]) * rng.normal(size=n)
        if t in (100, 300, 1000):
            mean_c = math.sqrt(abar[t - 1]) * m0
            var_c = abar[t - 1] * s0 ** 2 + 1 - abar[t - 1]
            res[t] = (x.mean(), mean_c, x.var(), var_c)
    snr = {t: abar[t - 1] / (1 - abar[t - 1]) for t in (1, 100, 300, 500, 1000)}
    return dict(beta=beta, abar=abar, sim=res, snr=snr)


def fig_forward():
    r = exp_forward(); beta, abar = r['beta'], r['abar']
    P('[forward] beta lineare 1e-4 -> 0.02, T=1000:  abar_T =', f'{abar[-1]:.3e}', ' sqrt(abar_T) =', f'{math.sqrt(abar[-1]):.4f}')
    P('[forward] SNR = abar/(1-abar):', {t: f'{v:.3g}' for t, v in r['snr'].items()})
    for t, (m, mc, v, vc) in r['sim'].items():
        P(f'[forward] t={t}: simulato media {m:.4f} var {v:.4f}  |  forma chiusa media {mc:.4f} var {vc:.4f}')
    s = Svg(980, 440, 'Processo forward: q(x_t | x_{t-1}) e forma chiusa q(x_t | x_0) (slide 38-39)')
    ts = np.arange(1, 1001)
    a = Ax(s, 45, 60, 260, 190, (0, 1000), (0, 1), [0, 250, 500, 750, 1000], [0, 0.5, 1], 'coefficienti', 't', None, True)
    a.curve(ts, np.sqrt(abar), BLUE, 2.2); a.curve(ts, np.sqrt(1 - abar), RED, 2.2); a.curve(ts, beta / 0.02, GREEN, 1.6, '5,3')
    s.text(a.X(480), a.Y(0.88), 'sqrt(abar_t)  (segnale)', 10.5, BLUE, bold=True)
    s.text(a.X(40), a.Y(0.48), 'sqrt(1-abar_t)  (rumore)', 10.5, RED, bold=True)
    s.text(a.X(480), a.Y(0.10), 'beta_t / 0.02 (tratteggio)', 10.5, GREEN)
    xs = np.linspace(-4, 4, 300)
    for k, t in enumerate((0, 100, 300, 600, 1000)):
        b = Ax(s, 350 + k * 125, 60, 105, 190, (-4, 4), (0, 0.9), [-4, 0, 4], [], f'q(x_{t})' if t else 'q(x_0)', None, None)
        if t == 0:
            pdf = mix_pdf(xs, DD_W, DD_M, DD_S ** 2)
        else:
            ab = abar[t - 1]
            pdf = mix_pdf(xs, DD_W, math.sqrt(ab) * DD_M, ab * DD_S ** 2 + 1 - ab)
        b.curve(xs, pdf, [BLUE, '#4a5568', '#4a5568', '#4a5568', RED][k], 2)
        b.bars(np.linspace(-4, 4, 3), [0, 0], LBLUE, BLUE, 0)
    s.text(350, 275, 'Da dati bimodali (0.3 N(-2,0.3^2) + 0.7 N(2,0.3^2)) a N(0,I): le due gobbe si fondono e la varianza resta ~1 (variance preserving).', 11, GRAY)
    s.rect(45, 300, 890, 120, YEL, '#d69e2e')
    s.lines(57, 322, ['Un passo:  x_t = sqrt(1-beta_t) x_{t-1} + sqrt(beta_t) v_t,  v_t ~ N(0,I).   Con alpha_t = 1-beta_t e abar_t = prod_{s<=t} alpha_s si ottiene in un colpo solo',
                      '    x_t = sqrt(abar_t) x_0 + sqrt(1-abar_t) eps,   eps ~ N(0,I)     (q(x_t|x_0) = N(sqrt(abar_t) x_0, (1-abar_t) I)).',
                      f'Con beta lineare tra 1e-4 e 0.02 e T=1000: abar_T = {abar[-1]:.2e}  =>  q(x_T) ~ N(0,I) a meno di un residuo di segnale ~{math.sqrt(abar[-1]):.3f}.',
                      f'Verifica: simulando 200 000 passi-a-passo con x_0 ~ N(1.5, 0.5^2): a t=300 media {r["sim"][300][0]:.3f} (chiusa {r["sim"][300][1]:.3f}), '
                      f'var {r["sim"][300][2]:.3f} (chiusa {r["sim"][300][3]:.3f}).'], 11)
    s.save('fig_forward.svg')


# ----------------------------------------------------------------------------------------------
# 7. Campionatore DDPM (Algorithm 3) con score esatto della mistura
# ----------------------------------------------------------------------------------------------
def exp_ddpm(seed=0, n=20000, T=1000):
    beta, alpha, abar = schedule(T)
    ab_prev = np.concatenate([[1.0], abar[:-1]])
    btil = (1 - ab_prev) / (1 - abar) * beta          # varianza del posterior q(x_{t-1}|x_t,x_0)
    rng = np.random.default_rng(seed)
    res = {}
    for name in ('correct', 'literal', 'none'):
        x = rng.normal(size=n)
        for t in range(T, 0, -1):
            i = t - 1
            sc = mix_score(x, DD_W, math.sqrt(abar[i]) * DD_M, abar[i] * DD_S ** 2 + 1 - abar[i])
            eps = -math.sqrt(1 - abar[i]) * sc                       # epsilon* esatto
            mean = (x - beta[i] / math.sqrt(1 - abar[i]) * eps) / math.sqrt(alpha[i])
            std = {'correct': math.sqrt(btil[i]), 'literal': btil[i], 'none': 0.0}[name]   # 'literal': varianza usata come std
            x = mean + std * rng.normal(size=n)
        res[name] = x
    return res, btil


def fig_ddpm_sampler():
    res, btil = exp_ddpm()
    s = Svg(980, 400, 'DDPM, Algorithm 3, con il vero epsilon* (mistura bimodale): conta la varianza del passo (slide 40-41)')
    xs = np.linspace(-4, 4, 300)
    pdf = mix_pdf(xs, DD_W, DD_M, DD_S ** 2)
    names = [('correct', 'z con std = sqrt(beta~_t)  (corretto)', GREEN, LGREEN), ('literal', 'z con std = beta~_t  (slide letta alla lettera)', RED, LRED),
             ('none', 'z = 0 (passo deterministico)', ORANGE, LORANGE)]
    for k, (key, ti, col, lcol) in enumerate(names):
        a = Ax(s, 45 + k * 310, 70, 270, 200, (-4, 4), (0, 1.5), [-4, -2, 0, 2, 4], [0, 0.5, 1, 1.5], ti)
        a.curve(xs, pdf, '#222', 1.6)
        e, dn = hist_density(res[key], -4, 4, 80)
        a.bars(e, dn, lcol, col, 0.75)
        x = res[key]
        fr = (x > 0).mean(); sd_r = sstd(x[x > 0]); sd_l = sstd(x[x < 0])
        a.s.text(a.x + a.w / 2, a.y + a.h + 34, f'P(x>0) = {fr:.2f},  std nei modi = {sd_l:.2f} / {sd_r:.2f}  (target 0.70; 0.30)'.replace('nan', '-'), 10.5, '#222', 'middle', True)
        P('[ddpm]', key, 'P(x>0) =', round(fr, 3), ' std modo sx =', round(sd_l, 3), ' std modo dx =', round(sd_r, 3))
    s.rect(45, 310, 890, 70, YEL, '#d69e2e')
    s.lines(57, 331, ['x_{t-1} = (1/sqrt(alpha_t)) (x_t - beta_t/sqrt(1-abar_t) * eps*(x_t,t)) + sqrt(beta~_t) z_t,   beta~_t = (1-abar_{t-1})/(1-abar_t) * beta_t.',
                      'La slide scrive il fattore (1-abar_{t-1})/(1-abar_t) beta_t davanti a z_t: e la VARIANZA, davanti a z_t va la sua radice.',
                      f'Se si usa la varianza come std (beta~_1000 ~ {btil[-1]:.4f}, radice {math.sqrt(btil[-1]):.3f}) il rumore e troppo piccolo: tutti i campioni cadono in un solo modo.'], 11)
    s.save('fig_ddpm_sampler.svg')


# ----------------------------------------------------------------------------------------------
# 8. Classifier-free guidance (slide 42-46)
# ----------------------------------------------------------------------------------------------
def exp_cfg():
    x = np.linspace(-9, 9, 3601); dx = x[1] - x[0]
    pc = np.exp(-0.5 * (x + 2) ** 2) / math.sqrt(2 * math.pi)             # p(x|c) , c = classe A
    pb = np.exp(-0.5 * (x - 2) ** 2) / math.sqrt(2 * math.pi)
    pu = 0.5 * (pc + pb)                                                   # p(x) non condizionata
    res = {}
    for w in (0, 1, 2, 4, 8):
        lg = w * np.log(pc + 1e-300) + (1 - w) * np.log(pu + 1e-300)
        g = np.exp(lg - lg.max()); g /= g.sum() * dx
        mean = (g * x).sum() * dx; std = math.sqrt((g * (x - mean) ** 2).sum() * dx)
        pcx = 0.5 * pc / pu                                               # p(c|x)
        res[w] = dict(g=g, mean=mean, std=std, pcx=(g * pcx).sum() * dx)
    return x, res


def fig_cfg():
    x, res = exp_cfg()
    for w, d in res.items():
        P(f'[cfg] s={w}: media {d["mean"]:.3f}  std {d["std"]:.3f}  E[p(c|x)] sotto la densita guidata = {d["pcx"]:.4f}')
    s = Svg(980, 420, 'Classifier-free guidance: score guidato = s(x) + s_guida * (s(x|c) - s(x)) (slide 42-46)')
    a = Ax(s, 45, 70, 420, 240, (-8, 8), (0, 0.9), [-8, -4, 0, 4, 8], [0, 0.4, 0.8], 'densita campionata al variare della guida', 'x')
    cols = {0: GRAY, 1: BLUE, 2: GREEN, 4: ORANGE, 8: RED}
    for w, d in res.items():
        a.curve(x, d['g'], cols[w], 2)
        s.text(a.x + a.w - 6, a.y + 16 + 15 * list(res).index(w), f'guida {w}', 11, cols[w], 'end', True)
    # diagramma vettoriale 2D (slide 43)
    b = Ax(s, 560, 70, 380, 240, (-3, 3), (-1.5, 2.5), [-2, 0, 2], [-1, 0, 1, 2], 'vettori allo stesso x_t (2D, classi gaussiane unitarie)')
    mA, mB = np.array([-2.0, 0.5]), np.array([2.0, 0.5]); xt = np.array([0.0, 1.6])
    wA = np.exp(-0.5 * ((xt - mA) ** 2).sum()); wB = np.exp(-0.5 * ((xt - mB) ** 2).sum()); pA = wA / (wA + wB)
    s_c = mA - xt; s_u = pA * (mA - xt) + (1 - pA) * (mB - xt); s_cx = s_c - s_u
    sc = 0.5
    b.dots([mA[0], mB[0]], [mA[1], mB[1]], 7, LGRAY, 1)
    b.dots([mA[0]], [mA[1]], 7, LBLUE, 1)
    s.text(b.X(mA[0]), b.Y(mA[1]) + 24, 'classe c', 10.5, BLUE, 'middle'); s.text(b.X(mB[0]), b.Y(mB[1]) + 24, 'altra classe', 10.5, GRAY, 'middle')
    b.dots([xt[0]], [xt[1]], 5, '#000', 1)
    for v, col, lab in ((s_u, RED, 'grad log p(x)'), (s_c, GREEN, 'grad log p(x|c)'), (s_cx, MAG, 'grad log p(c|x)')):
        b.arr(xt[0], xt[1], xt[0] + sc * v[0], xt[1] + sc * v[1], col, 2)
    g4 = s_u + 4 * (s_c - s_u)
    b.arr(xt[0], xt[1], xt[0] + 0.25 * g4[0], xt[1] + 0.25 * g4[1], BLUE, 2.2)
    s.lines(b.x + 8, b.y + b.h - 56, ['rosso: s(x) non condizionato   verde: s(x|c)', 'magenta: s(x|c) - s(x) = grad log p(c|x) (il "classificatore")', 'blu: guidato con s=4 (scala dimezzata)'], 10, '#222')
    P('[cfg] 2D: p(c|x_t) =', round(pA, 3), ' s_u =', np.round(s_u, 3), ' s_c =', np.round(s_c, 3), ' s_c - s_u =', np.round(s_cx, 3))
    s.rect(45, 345, 890, 60, YEL, '#d69e2e')
    s.lines(57, 365, ['Densita campionata con guida w:  p_w(x) ~ p(x|c)^w p(x)^(1-w) ~ p(x|c) p(c|x)^(w-1).  w=0: non condizionata; w=1: condizionata; w>1: piu fedelta a c, meno diversita.',
                      'Esempio: p(x|c)=N(-2,1), altra classe N(2,1). Con w=1,2,4,8 la std passa a ' + ', '.join(f'{res[w]["std"]:.2f}' for w in (1, 2, 4, 8)) +
                      f'; la media di p(c|x) sale da {res[1]["pcx"]:.3f} a {res[8]["pcx"]:.3f}.'], 10.5)
    s.save('fig_cfg.svg')


# ----------------------------------------------------------------------------------------------
# 9. Diffusione latente: costi (slide 47-52)
# ----------------------------------------------------------------------------------------------
def exp_latent():
    pix = 1024 * 1024 * 3
    lat_f8 = 128 * 128 * 4
    toks = {}
    for name, (H, W, C) in {'pixel 1024^2': (1024, 1024, 3), 'latente f=8, 128^2x4': (128, 128, 4), 'latente DiT 32^2x4 (img 256)': (32, 32, 4)}.items():
        for p in (2, 4, 8):
            toks[(name, p)] = (H // p) * (W // p)
    dit = {}
    for nm, (depth, d, heads) in {'S': (12, 384, 6), 'B': (12, 768, 12), 'L': (24, 1024, 16), 'XL': (28, 1152, 16)}.items():
        per_block = 18 * d * d + 15 * d
        dit[nm] = (depth, d, heads, depth * per_block)
    return dict(pix=pix, lat=lat_f8, toks=toks, dit=dit)


def fig_latent():
    r = exp_latent()
    P('[latent] numeri nel tensore: pixel', r['pix'], ' latente f=8', r['lat'], ' rapporto', round(r['pix'] / r['lat'], 1))
    t_pix, t_lat = r['toks'][('pixel 1024^2', 2)], r['toks'][('latente f=8, 128^2x4', 2)]
    P('[latent] token con patch 2: pixel', t_pix, ' latente', t_lat, ' rapporto token', t_pix // t_lat, ' rapporto costo attenzione (T^2)', (t_pix // t_lat) ** 2)
    for p in (2, 4, 8):
        P(f'[latent] DiT su latente 32x32x4 con patch {p}: token =', r['toks'][('latente DiT 32^2x4 (img 256)', p)], ' dim. token p^2*C =', p * p * 4)
    for k, (dpt, d, h, par) in r['dit'].items():
        P(f'[dit] {k}: depth {dpt}, d {d}, heads {h}, parametri nei blocchi (18 d^2 + 15 d per blocco) = {par/1e6:.1f} M')
    s = Svg(980, 430, 'Diffusione latente: stessa immagine, molti meno numeri e molti meno token (slide 47-52)')
    s.text(30, 55, 'Diffusione nei pixel', 12.5, bold=True)
    s.box(30, 70, 90, 60, ['rumore', '1024x1024x3'], LGRAY, size=10)
    s.arrow(120, 100, 190, 100); s.text(155, 92, 'denoise', 10, anchor='middle')
    s.box(190, 70, 110, 60, ['x N passi', 'stesso tensore'], LORANGE, size=10)
    s.arrow(300, 100, 370, 100); s.box(370, 70, 90, 60, ['immagine', '1024x1024x3'], LGREEN, size=10)
    s.text(30, 158, 'Diffusione latente (LDM, DiT)', 12.5, bold=True)
    s.box(30, 172, 80, 60, ['rumore', '128x128x4'], LGRAY, size=10)
    s.box(130, 172, 90, 60, ['x N passi', 'nel latente'], LORANGE, size=10)
    s.arrow(110, 202, 130, 202); s.arrow(220, 202, 250, 202)
    s.box(250, 172, 80, 60, ['decoder D', '(congelato)'], LBLUE, size=10)
    s.arrow(330, 202, 360, 202); s.box(360, 172, 100, 60, ['immagine', '1024x1024x3'], LGREEN, size=10)
    s.text(30, 262, f'Numeri nel tensore: {r["pix"]:,}  contro  {r["lat"]:,}  ->  {r["pix"]/r["lat"]:.0f}x meno', 11.5)
    s.text(30, 281, f'Token (patch 2x2): {t_pix:,}  contro  {t_lat:,};  l\'attenzione costa ~T^2: {(t_pix//t_lat)**2:,}x meno.', 11.5)
    s.text(30, 300, 'Il costo e nel solo modello di diffusione; l\'autoencoder (E, D) viene addestrato prima e poi congelato (due stadi).', 11)
    # barre token per patch (DiT, latente 32x32x4)
    a = Ax(s, 560, 70, 380, 190, (0, 4), (0, 300), [], [0, 100, 200, 300], 'DiT su latente 32x32x4: token vs patch p')
    for k, p in enumerate((2, 4, 8)):
        T = r['toks'][('latente DiT 32^2x4 (img 256)', p)]
        x0 = a.X(0.35 + k * 1.2); x1 = a.X(1.25 + k * 1.2)
        s.rect(x0, a.Y(T), x1 - x0, a.Y(0) - a.Y(T), [LBLUE, LGREEN, LORANGE][k], '#333', 1, 0)
        s.text((x0 + x1) / 2, a.Y(T) - 6, f'T = {T}', 11, anchor='middle', bold=True)
        s.text((x0 + x1) / 2, a.Y(0) + 16, f'p = {p}', 11, anchor='middle')
        s.text((x0 + x1) / 2, a.Y(0) + 30, f'dim {p*p*4}', 10, '#4a5568', 'middle')
    s.rect(30, 330, 920, 85, YEL, '#d69e2e')
    s.lines(42, 350, ['Taglie DiT (conto dei parametri dei soli blocchi: 18 d^2 + 15 d per blocco = QKV+proiezione 4d^2, MLP 8d^2, modulazione adaLN d->6d: 6d^2):',
                      '   ' + '   '.join(f'{k}: {dpt} blocchi, d={d}  ->  {par/1e6:.0f} M' for k, (dpt, d, h, par) in r['dit'].items()),
                      'Patch piu piccola -> piu token -> piu FLOPs e FID migliore (grafici di scaling, slide 54): per questo si indica DiT-XL/2.'], 11)
    s.save('fig_latent.svg')


# ----------------------------------------------------------------------------------------------
# 10. Denoiser ottimo per mistura di sottospazi = attenzione (slide 53)
# ----------------------------------------------------------------------------------------------
def gmm_setup(seed=0, D=8, K=3, p=2):
    rng = np.random.default_rng(seed)
    U = [np.linalg.qr(rng.normal(size=(D, p)))[0] for _ in range(K)]
    return rng, U


def denoiser_slide(xt, t, U):
    sc = np.array([np.sum((u.T @ xt) ** 2) / (2 * t ** 2 * (1 + t ** 2)) for u in U])
    a = np.exp(sc - sc.max()); a /= a.sum()
    return sum(a[k] * U[k] @ (U[k].T @ xt) for k in range(len(U))) / (1 + t ** 2), a


def denoiser_bayes(xt, t, U):
    # posterior esatto: x_t | k ~ N(0, U U^T + t^2 I)
    D = len(xt); lp, means = [], []
    for u in U:
        S = u @ u.T + t ** 2 * np.eye(D)
        lp.append(-0.5 * xt @ np.linalg.solve(S, xt) - 0.5 * np.linalg.slogdet(S)[1])
        means.append(u @ u.T @ np.linalg.solve(S, xt))
    lp = np.array(lp); a = np.exp(lp - lp.max()); a /= a.sum()
    return sum(a[k] * means[k] for k in range(len(U)))


def exp_gmm(seed=0, ntr=400):
    rng, U = gmm_setup(seed)
    D = U[0].shape[0]
    maxdiff = 0.0
    for _ in range(50):
        k = rng.integers(3); x = U[k] @ rng.normal(size=2); t = float(np.exp(rng.uniform(-2, 1.5)))
        xt = x + t * rng.normal(size=D)
        maxdiff = max(maxdiff, np.abs(denoiser_slide(xt, t, U)[0] - denoiser_bayes(xt, t, U)).max())
    ts = np.geomspace(0.05, 5, 25); wtrue, mse_d, mse_n = [], [], []
    for t in ts:
        wt, md, mn = [], [], []
        for _ in range(ntr):
            k = 0; x = U[k] @ rng.normal(size=2); xt = x + t * rng.normal(size=D)
            xh, a = denoiser_slide(xt, t, U)
            wt.append(a[0]); md.append(((xh - x) ** 2).sum()); mn.append(((xt - x) ** 2).sum())
        wtrue.append(np.mean(wt)); mse_d.append(np.mean(md)); mse_n.append(np.mean(mn))
    return dict(maxdiff=maxdiff, ts=ts, w=np.array(wtrue), mse_d=np.array(mse_d), mse_n=np.array(mse_n))


def fig_gmm_denoiser():
    r = exp_gmm()
    P('[gmm] max |denoiser della slide - posterior bayesiano esatto| su 50 punti casuali =', f'{r["maxdiff"]:.2e}')
    for t in (0.1, 0.5, 1.0, 3.0):
        i = int(np.argmin(np.abs(r['ts'] - t)))
        P(f'[gmm] t={r["ts"][i]:.2f}: peso medio sul sottospazio vero = {r["w"][i]:.3f}   MSE denoiser = {r["mse_d"][i]:.3f}   MSE del campione rumoroso = {r["mse_n"][i]:.3f}')
    s = Svg(980, 420, 'Il denoiser ottimo di una mistura di sottospazi ha la forma di un\'attenzione (slide 53)')
    a = Ax(s, 50, 70, 330, 220, (0.05, 5), (0, 1.05), [0.05, 1, 3, 5], [0, 0.33, 0.67, 1], 'peso softmax del sottospazio vero (K=3)', 't (livello di rumore)', None, True)
    a.curve(r['ts'], r['w'], BLUE, 2.4)
    a.seg(0.05, 1 / 3, 5, 1 / 3, GRAY, 1.2, '5,4')
    s.text(a.X(1.2), a.Y(0.36), '1/K: pesi uniformi (nessuna selezione)', 10, GRAY)
    b = Ax(s, 460, 70, 330, 220, (0.05, 1.5), (0, 20), [0.05, 0.5, 1, 1.5], [0, 5, 10, 15, 20], 'errore quadratico (D=8, sottospazi di dim. 2)', 't', None, True)
    b.curve(r['ts'], r['mse_n'], RED, 2.2); b.curve(r['ts'], r['mse_d'], GREEN, 2.4)
    s.text(b.X(0.12), b.Y(17.5), 'campione rumoroso: D t^2', 10.5, RED, bold=True)
    s.text(b.X(0.75), b.Y(3.6), 'denoiser ottimo', 10.5, GREEN, bold=True)
    s.box(815, 90, 140, 52, ['query = x_t', 'U_k^T x_t = "chiavi"'], LBLUE, size=10)
    s.box(815, 160, 140, 40, 'softmax_k(||U_k^T x_t||^2 / ...)', LORANGE, size=9.5)
    s.box(815, 218, 140, 40, 'somma pesata dei U_k U_k^T x_t', LGREEN, size=9.5)
    s.arrow(885, 142, 885, 160); s.arrow(885, 200, 885, 218)
    s.rect(50, 320, 880, 85, YEL, '#d69e2e')
    s.lines(62, 340, ['x_bar*(t, x_t) = 1/(1+t^2) sum_k softmax_k( ||U_k^T x_t||^2 / (2 t^2 (1+t^2)) ) U_k U_k^T x_t.   Verificato numericamente contro il posterior',
                      f'esatto (misture di N(0, U_k U_k^T)), differenza massima {r["maxdiff"]:.1e}. A rumore basso il softmax sceglie il sottospazio vero (peso -> 1);',
                      'ad alto rumore tutti i sottospazi sono ugualmente plausibili (peso -> 1/K) e il denoiser si riduce a una media. E lo schema di un blocco di attenzione.'], 11)
    s.save('fig_gmm_denoiser.svg')


# ----------------------------------------------------------------------------------------------
# 11. DiT: patchify e adaLN-Zero (slide 54-61)
# ----------------------------------------------------------------------------------------------
def layernorm(x, eps=1e-6):
    mu = x.mean(-1, keepdims=True); sd = x.std(-1, keepdims=True)
    return (x - mu) / np.sqrt(sd ** 2 + eps)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def dit_block(x, c, p, mod_scale=1.0):
    d = x.shape[-1]
    mod = c @ p['Wm'] * mod_scale                       # (6d,)
    g1, b1, a1, g2, b2, a2 = np.split(mod, 6)
    h = layernorm(x) * (1 + g1) + b1
    q, k, v = h @ p['Wq'], h @ p['Wk'], h @ p['Wv']
    att = np.exp(q @ k.T / math.sqrt(d)); att /= att.sum(-1, keepdims=True)
    x = x + a1 * ((att @ v) @ p['Wo'])
    h = layernorm(x) * (1 + g2) + b2
    x = x + a2 * (gelu(h @ p['W1']) @ p['W2'])
    return x


def exp_dit(seed=0, T=16, d=32):
    rng = np.random.default_rng(seed)
    p = {n: rng.normal(size=s) / math.sqrt(s[0]) for n, s in dict(Wq=(d, d), Wk=(d, d), Wv=(d, d), Wo=(d, d), W1=(d, 4 * d), W2=(4 * d, d)).items()}
    x = rng.normal(size=(T, d)); c = rng.normal(size=d)
    p['Wm'] = np.zeros((d, 6 * d))                       # adaLN-Zero: la modulazione parte da zero
    y0 = dit_block(x, c, p)
    p['Wm'] = rng.normal(size=(d, 6 * d)) / math.sqrt(d)
    y1 = dit_block(x, c, p)
    ln = layernorm(x)
    return dict(zero_diff=np.abs(y0 - x).max(), rand_diff=np.abs(y1 - x).max(), ln_mean=np.abs(ln.mean(-1)).max(), ln_std=np.abs(ln.std(-1) - 1).max())


def fig_dit():
    r = exp_dit()
    P('[dit] adaLN-Zero (W_mod = 0): max |blocco(x) - x| =', r['zero_diff'], '| W_mod casuale: max |blocco(x) - x| =', round(r['rand_diff'], 3))
    P('[dit] LayerNorm senza parametri: max |media| =', f'{r["ln_mean"]:.1e}', ' max |std - 1| =', f'{r["ln_std"]:.1e}')
    s = Svg(980, 500, 'DiT: patchify e blocco con adaLN-Zero (slide 54-61)')
    s.text(30, 55, 'Patchify (patch 2x2)', 12.5, bold=True)
    cols = [(LRED, RED), (LGREEN, GREEN), (LBLUE, BLUE), (LORANGE, ORANGE)]
    for i in range(8):
        for j in range(8):
            k = (i // 4) * 2 + (j // 4)
            s.rect(30 + j * 20, 70 + i * 20, 20, 20, cols[k][0], cols[k][1], 0.8, 0)
    s.rect(30, 70, 80, 80, 'none', '#000', 2, 0)
    s.lines(30, 255, ['latente 32x32x4 -> 256 token.', 'Un patch p x p x C = vettore di p^2 C', 'numeri (qui 2x2x4 = 16) -> Linear a d', '(es. 1152) + codifica posizionale.', 'Sequenza: T = (32/p)^2 token.'], 10.5)
    # blocco
    X0 = 330
    s.text(X0, 55, 'Blocco DiT (adaLN-Zero)', 12.5, bold=True)
    steps = [('input x', LGRAY), ('LayerNorm (mu=0, sigma=1)', LBLUE), ('x (1+gamma1) + beta1', LORANGE), ('Self-Attention', LGREEN), ('x alpha1', LORANGE), ('+  (residuo)', '#fff'),
             ('LayerNorm', LBLUE), ('x (1+gamma2) + beta2', LORANGE), ('MLP', LGREEN), ('x alpha2', LORANGE), ('+  (residuo)', '#fff')]
    y = 400
    for k, (lab, col) in enumerate(steps):
        s.box(X0, y - k * 30, 200, 24, lab, col, size=10.5)
        if k:
            s.arrow(X0 + 100, y - (k - 1) * 30, X0 + 100, y - k * 30 + 24, '#333', 1.2, head=6)
    s.line(X0 + 215, y + 10, X0 + 215, y - 5 * 30 + 12, GRAY, 1.2, '4,3'); s.arrow(X0 + 215, y - 5 * 30 + 12, X0 + 202, y - 5 * 30 + 12, GRAY, 1.2, head=6)
    s.line(X0 + 215, y - 5 * 30 + 12, X0 + 215, y - 10 * 30 + 12, GRAY, 1.2, '4,3'); s.arrow(X0 + 215, y - 10 * 30 + 12, X0 + 202, y - 10 * 30 + 12, GRAY, 1.2, head=6)
    # condizionamento
    s.box(845, 100, 125, 60, ['c = MLP(', 'emb(t) + emb(y))'], LPURP, size=10)
    s.box(845, 200, 125, 60, ['Linear d -> 6d', '(init a 0)'], LPURP, size=10)
    s.arrow(907, 160, 907, 200, PURP, 1.4)
    s.lines(845, 285, ['6 vettori:', 'gamma1, beta1, alpha1,', 'gamma2, beta2, alpha2'], 10, PURP, bold=True)
    for yy in (y - 2 * 30 + 12, y - 4 * 30 + 12, y - 7 * 30 + 12, y - 9 * 30 + 12):
        s.line(845, 230, 830, 230, PURP, 1); s.line(830, 230, 830, yy, PURP, 1, '3,3'); s.arrow(830, yy, X0 + 202, yy, PURP, 1, '3,3', 5)
    s.rect(30, 335, 270, 135, YEL, '#d69e2e')
    s.lines(40, 355, ['Verifica numerica (T=16, d=32):', f'- LN: |media| <= {r["ln_mean"]:.0e},  |std-1| <= {r["ln_std"]:.0e}',
                      '- alpha=gamma=beta=0 (init):', f'    max |blocco(x) - x| = {r["zero_diff"]:.1f}  -> identita',
                      '- W_mod casuale:', f'    max |blocco(x) - x| = {r["rand_diff"]:.2f}'], 10.5)
    s.lines(570, 410, ['x\' = x + alpha1 * Attn( (1+gamma1) * LN(x) + beta1 )', 'x\'\' = x\' + alpha2 * MLP( (1+gamma2) * LN(x\') + beta2 )'], 10.5)
    s.lines(570, 450, ['alpha = 0 all\'inizio: ogni blocco e l\'identita, la rete parte da "non fare nulla"', 'e si addestra in modo stabile.'], 10.5, GRAY)
    s.save('fig_dit.svg')


# ----------------------------------------------------------------------------------------------
# 12. ODE e metodo di Eulero (slide 63-65)
# ----------------------------------------------------------------------------------------------
def exp_ode(s_d=0.3, ns=(1, 2, 4, 8, 16, 32, 64, 128)):
    # dati N(0, s_d^2), cammino x_t = t z + (1-t) eps  ->  x_t ~ N(0, v(t)),  v = t^2 s_d^2 + (1-t)^2
    v = lambda t: t ** 2 * s_d ** 2 + (1 - t) ** 2
    dv = lambda t: 2 * t * s_d ** 2 - 2 * (1 - t)
    u = lambda x, t: dv(t) / (2 * v(t)) * x                 # campo marginale (esatto): u_t(x) = v'/(2v) x
    x0 = np.array([-2.0, -1.0, 0.5, 1.5])
    errs = []
    for n in ns:
        x = x0.copy(); h = 1.0 / n
        for i in range(n):
            x = x + h * u(x, i * h)
        errs.append(np.abs(x - s_d * x0).max())               # flusso esatto: psi_1(x0) = s_d x0
    tr, h = [x0.copy()], 0.25
    x = x0.copy()
    for i in range(4):
        x = x + h * u(x, i * h); tr.append(x.copy())
    slope = np.polyfit(np.log(ns[2:]), np.log(errs[2:]), 1)[0]
    return dict(ns=np.array(ns), errs=np.array(errs), x0=x0, euler4=np.array(tr), s_d=s_d, v=v, slope=slope)


def fig_ode_euler():
    r = exp_ode()
    P('[ode] gaussiana N(0,0.3^2): errore di Eulero a t=1 per n =', list(r['ns']), ':', [f'{e:.3g}' for e in r['errs']], ' pendenza log-log =', round(r['slope'], 3))
    s = Svg(980, 400, 'ODE e metodo di Eulero: traiettorie, campo di velocita, errore (slide 63-65)')
    ts = np.linspace(0, 1, 201)
    a = Ax(s, 50, 70, 400, 240, (0, 1), (-2.4, 2.4), [0, 0.25, 0.5, 0.75, 1], [-2, -1, 0, 1, 2], 'traiettorie X_t: esatta (linea) ed Eulero n=4 (punti)', 't', None, True)
    cols = [BLUE, GREEN, ORANGE, RED]
    for k in range(4):
        a.curve(ts, np.sqrt(r['v'](ts)) * r['x0'][k], cols[k], 2)
        a.curve([0, 0.25, 0.5, 0.75, 1], r['euler4'][:, k], cols[k], 1, '3,3')
        a.dots([0, 0.25, 0.5, 0.75, 1], r['euler4'][:, k], 4, cols[k], 1)
    b = Ax(s, 540, 70, 380, 240, (1, 128), (1e-3, 1), [], [], 'errore a t=1 vs numero di passi n (log-log)', 'n', None)
    lx = lambda n: b.x + (math.log(n) - 0) / (math.log(128) - 0) * b.w
    ly = lambda e: b.y + b.h - (math.log(e) - math.log(1e-3)) / (math.log(1) - math.log(1e-3)) * b.h
    for n in (1, 2, 4, 8, 16, 32, 64, 128):
        s.line(lx(n), b.y + b.h, lx(n), b.y + b.h + 4, '#4a5568', 1); s.text(lx(n), b.y + b.h + 16, str(n), 10, '#4a5568', 'middle')
    for e in (1e-3, 1e-2, 1e-1, 1):
        s.line(b.x - 4, ly(e), b.x, ly(e), '#4a5568', 1); s.text(b.x - 7, ly(e) + 3.5, f'{e:g}', 10, '#4a5568', 'end')
    s.poly([(lx(n), ly(max(e, 1e-3))) for n, e in zip(r['ns'], r['errs'])], RED, 2.2)
    for n, e in zip(r['ns'], r['errs']):
        s.circle(lx(n), ly(max(e, 1e-3)), 3.5, RED, RED)
    s.poly([(lx(4), ly(r['errs'][2])), (lx(128), ly(r['errs'][2] * 4 / 128))], GRAY, 1.2, dash='5,4')
    s.text(lx(14), ly(0.012), 'pendenza -1 (ordine 1)', 10.5, GRAY)
    s.rect(50, 335, 870, 52, YEL, '#d69e2e')
    s.lines(62, 355, ['Dati N(0,s^2), s=0.3, cammino x_t = t z + (1-t) eps:  X_t ~ N(0, v(t)), v = t^2 s^2 + (1-t)^2,  campo u_t(x) = v\'(t)/(2 v(t)) x,  flusso esatto psi_t(x0) = sqrt(v(t)) x0',
                      f'(esce da N(0,1) e arriva in N(0,s^2) con x_1 = s x0).  Eulero con n passi: errore ~ 1/n (pendenza misurata {r["slope"]:.2f}); con n=1 si arriva a 0 invece di s x0.'], 10.5)
    s.save('fig_ode_euler.svg')


# ----------------------------------------------------------------------------------------------
# 13. Percorsi e campi condizionali vs marginali (slide 71-73)
# ----------------------------------------------------------------------------------------------
FM_W, FM_M, FM_S = np.array([0.3, 0.7]), np.array([-2.0, 2.0]), np.array([0.2, 0.2])


def fm_u(x, t):
    """Campo marginale u_t(x) = E[z - eps | x_t = x] per dati mistura gaussiana 1D; convenzione della slide 73: t=0 rumore, t=1 dati."""
    x = np.asarray(x, float); t_ = np.asarray(t, float)[..., None]
    mu = t_ * FM_M; v = t_ ** 2 * FM_S ** 2 + (1 - t_) ** 2
    post = mix_post(x, FM_W, mu, v)
    comp = FM_M + (t_ * FM_S ** 2 - (1 - t_)) / v * (x[..., None] - mu)
    return (post * comp).sum(-1)


def exp_flow(seed=0, n=20000, steps=200, N=400_000):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n); traj = [x.copy()]
    h = 1.0 / steps
    for i in range(steps):
        x = x + h * fm_u(x, i * h)
    xf = x
    # identita CFM = FM + costante (Lipman et al., Thm 2)
    k = rng.choice(2, N, p=FM_W); z = FM_M[k] + FM_S[k] * rng.normal(size=N)
    eps = rng.normal(size=N); t = rng.random(N)
    xt = t * z + (1 - t) * eps
    tgt = z - eps; ustar = fm_u(xt, t)
    irr = np.mean((tgt - ustar) ** 2)
    res = {}
    for name, uth in (('A: u=0', np.zeros(N)), ('B: u*+0.5x', ustar + 0.5 * xt)):
        res[name] = (np.mean((uth - tgt) ** 2), np.mean((uth - ustar) ** 2))
    xs0 = np.linspace(-2.6, 2.6, 17); tr = [xs0.copy()]; xx = xs0.copy()
    for i in range(100):
        xx = xx + 0.01 * fm_u(xx, i * 0.01); tr.append(xx.copy())
    return dict(xf=xf, irr=irr, res=res, tr=np.array(tr))


def fig_cond_marginal():
    r = exp_flow()
    xf = r['xf']
    P('[flow] Eulero 200 passi da N(0,1): P(x>0) =', round((xf > 0).mean(), 3), ' std modo sx =', round(sstd(xf[xf < 0]), 3), ' std modo dx =', round(sstd(xf[xf > 0]), 3), '(target 0.7, 0.2, 0.2)')
    for k, (cf, fm) in r['res'].items():
        P(f'[flow] modello {k}: loss CFM = {cf:.4f}   loss FM = {fm:.4f}   differenza = {cf - fm:.4f}')
    P('[flow] varianza irriducibile E||(z-eps) - u*(x_t,t)||^2 =', round(r['irr'], 4))
    rng = np.random.default_rng(3)
    s = Svg(980, 430, 'Flow Matching: percorsi condizionali, campo marginale, traiettorie (slide 71-73)')
    a = Ax(s, 45, 70, 290, 250, (0, 1), (-3.2, 3.2), [0, 0.5, 1], [-2, 0, 2], 'cammini condizionali (linee rette)', 't', None, True)
    for i in range(14):
        k = rng.choice(2, p=FM_W); z = FM_M[k] + FM_S[k] * rng.normal(); e = rng.normal()
        a.seg(0, e, 1, z, BLUE if k == 1 else RED, 1.3)
        a.dots([0, 1], [e, z], 2.6, '#222', 1)
    b = Ax(s, 365, 70, 290, 250, (0, 1), (-3.2, 3.2), [0, 0.5, 1], [-2, 0, 2], 'campo marginale u_t(x) e traiettorie ODE', 't', None, True)
    for tt in np.linspace(0.03, 0.97, 16):
        for xx in np.linspace(-3, 3, 13):
            u = float(fm_u(np.array([xx]), tt)[0])
            b.arr(tt, xx, tt + 0.045, xx + 0.045 * u, '#a0aec0', 0.9, 4)
    ts = np.linspace(0, 1, r['tr'].shape[0])
    for j in range(r['tr'].shape[1]):
        b.curve(ts, r['tr'][:, j], GREEN, 1.6)
    c = Ax(s, 685, 70, 260, 250, (-3.5, 3.5), (0, 2.2), [-2, 0, 2], [0, 1, 2], 'x_1 dopo 200 passi di Eulero', 'x_1')
    e, dn = hist_density(xf, -3.5, 3.5, 70)
    c.bars(e, dn, LGREEN, GREEN, 0.8)
    xs = np.linspace(-3.5, 3.5, 400)
    c.curve(xs, mix_pdf(xs, FM_W, FM_M, FM_S ** 2), '#222', 1.6)
    s.rect(45, 345, 900, 70, YEL, '#d69e2e')
    s.lines(57, 365, ['Le linee rette condizionali si incrociano (a sinistra); il campo marginale e la media pesata dei campi condizionali e le sue traiettorie NON si incrociano (unicita dell\'ODE).',
                      f'Eulero da N(0,1) ritrova la mistura 0.3/0.7: P(x>0) = {(xf > 0).mean():.2f}.  Identita CFM = FM + costante: per u=0 e per u*+0.5x la differenza vale ' +
                      ' e '.join(f'{cf - fm:.3f}' for cf, fm in r['res'].values()) + f'  (=E||tgt-u*||^2 = {r["irr"]:.3f}).'], 10.5)
    s.save('fig_cond_marginal.svg')


# ----------------------------------------------------------------------------------------------
# 14. Cammino rettilineo (OT) contro cammino a varianza costante (slide 70, 73)
# ----------------------------------------------------------------------------------------------
def exp_paths():
    t = np.linspace(0, 1, 201)
    eps = np.array([1.0, 0.0]); z = np.array([0.0, 1.0])
    line = (1 - t)[:, None] * eps + t[:, None] * z
    arc = np.cos(np.pi * t / 2)[:, None] * eps + np.sin(np.pi * t / 2)[:, None] * z
    nl, na = np.linalg.norm(line, axis=1), np.linalg.norm(arc, axis=1)
    len_l = np.linalg.norm(np.diff(line, axis=0), axis=1).sum(); len_a = np.linalg.norm(np.diff(arc, axis=0), axis=1).sum()
    return dict(t=t, line=line, arc=arc, nl=nl, na=na, len_l=len_l, len_a=len_a)


def fig_paths():
    r = exp_paths()
    P('[paths] eps ortogonale a z, entrambi di norma 1: ||x_0.5|| retta =', round(r['nl'][100], 4), ' arco =', round(r['na'][100], 4),
      '| lunghezza retta =', round(r['len_l'], 4), ' arco =', round(r['len_a'], 4), '| var. Gaussiana t^2+(1-t)^2 a t=0.5 =', 0.5)
    s = Svg(980, 400, 'Cammino rettilineo (flow matching OT) contro cammino a varianza costante (slide 70, 73)')
    a = Ax(s, 50, 70, 280, 260, (-0.2, 1.3), (-0.2, 1.3), [0, 0.5, 1], [0, 0.5, 1], 'cammini nel piano (eps, z ortogonali)', None, None, True)
    a.curve(r['arc'][:, 0], r['arc'][:, 1], ORANGE, 2.4); a.curve(r['line'][:, 0], r['line'][:, 1], BLUE, 2.4)
    a.dots([1, 0], [0, 1], 6, '#222', 1)
    s.text(a.X(1.0) + 6, a.Y(0.0) + 14, 'eps (rumore)', 11); s.text(a.X(0.0) + 8, a.Y(1.0) - 6, 'z (dato)', 11)
    s.text(a.X(0.95), a.Y(0.95), 'arco (VP)', 11, ORANGE, bold=True); s.text(a.X(0.5), a.Y(0.28), 'retta', 11, BLUE, bold=True)
    b = Ax(s, 400, 70, 260, 260, (0, 1), (0.5, 1.1), [0, 0.5, 1], [0.5, 0.75, 1], 'norma ||x_t|| lungo il cammino', 't', None, True)
    b.curve(r['t'], r['nl'], BLUE, 2.4); b.curve(r['t'], r['na'], ORANGE, 2.4)
    c = Ax(s, 720, 70, 220, 260, (0, 1), (0, 1.4), [0, 0.5, 1], [0, 0.5, 1], 'velocita = ||d x_t / dt||', 't', None, True)
    c.curve([0, 1], [math.sqrt(2)] * 2, BLUE, 2.4); c.curve([0, 1], [math.pi / 2] * 2, ORANGE, 2.4)
    s.rect(50, 345, 890, 42, YEL, '#d69e2e')
    s.lines(62, 363, [f'Retta: x_t = t z + (1-t) eps, velocita costante z-eps (norma {math.sqrt(2):.3f}), lunghezza {r["len_l"]:.3f}, ma ||x_0.5|| = {r["nl"][100]:.3f}: il cammino "passa vicino a 0".',
                      f'Arco: cos(pi t/2) eps + sin(pi t/2) z, norma sempre 1 (varianza costante, come il forward di DDPM), lunghezza {r["len_a"]:.3f}.'], 10.5)
    s.save('fig_paths.svg')


# ----------------------------------------------------------------------------------------------
# 15. MM-DiT: attenzione congiunta (slide 74-77)
# ----------------------------------------------------------------------------------------------
def softmax_rows(a):
    a = a - a.max(-1, keepdims=True); e = np.exp(a); return e / e.sum(-1, keepdims=True)


def exp_mmdit(seed=0, Nx=8, Nc=4, d=16):
    rng = np.random.default_rng(seed)
    mk = lambda: {n: rng.normal(size=(d, d)) / math.sqrt(d) for n in 'qkvo'}
    Wx, Wc = mk(), mk()
    x = rng.normal(size=(Nx, d)); c = rng.normal(size=(Nc, d))

    def joint(x, c):
        Q = np.vstack([c @ Wc['q'], x @ Wx['q']]); K = np.vstack([c @ Wc['k'], x @ Wx['k']]); V = np.vstack([c @ Wc['v'], x @ Wx['v']])
        A = softmax_rows(Q @ K.T / math.sqrt(d)); O = A @ V
        return O[:Nc] @ Wc['o'], O[Nc:] @ Wx['o'], A

    def cross(x, c):
        A = softmax_rows((x @ Wx['q']) @ (c @ Wc['k']).T / math.sqrt(d))
        return c, (A @ (c @ Wc['v'])) @ Wx['o'], A

    x2 = x + 0.5 * rng.normal(size=x.shape)
    oc1, ox1, A = joint(x, c); oc2, _, _ = joint(x2, c)
    cc1, _, Ac = cross(x, c); cc2, _, _ = cross(x2, c)
    quad = dict(cc=A[:Nc, :Nc].sum(1).mean(), cx=A[:Nc, Nc:].sum(1).mean(), xc=A[Nc:, :Nc].sum(1).mean(), xx=A[Nc:, Nc:].sum(1).mean())
    sd3 = ((4096 + 154) / 4096) ** 2
    return dict(A=A, Ac=Ac, quad=quad, dc_joint=np.abs(oc2 - oc1).max(), dc_cross=np.abs(cc2 - cc1).max(), Nx=Nx, Nc=Nc, sd3=sd3)


def fig_mmdit():
    r = exp_mmdit(); Nx, Nc = r['Nx'], r['Nc']
    P('[mmdit] massa di attenzione media per riga: c<-c', round(r['quad']['cc'], 3), ' c<-x', round(r['quad']['cx'], 3), ' x<-c', round(r['quad']['xc'], 3), ' x<-x', round(r['quad']['xx'], 3))
    P('[mmdit] perturbando x: variazione del flusso testo con attenzione congiunta =', round(r['dc_joint'], 4), '| con cross-attention =', r['dc_cross'])
    P('[mmdit] SD3 a 1024^2: token immagine 64x64 = 4096, testo 154: coppie di attenzione (4096+154)^2 / 4096^2 =', round(r['sd3'], 4))
    s = Svg(980, 420, 'Cross-attention contro attenzione congiunta multimodale (slide 76-77)')
    s.text(30, 55, 'Cross-attention', 12.5, bold=True)
    s.box(30, 80, 70, 34, 'x^l', LBLUE); s.box(30, 210, 70, 34, 'c', LGREEN)
    s.box(130, 130, 120, 40, 'Q da x,  K,V da c', LORANGE, size=10.5)
    s.arrow(100, 97, 150, 130, '#333', 1.3); s.arrow(100, 227, 150, 170, '#333', 1.3)
    s.box(130, 80, 120, 34, 'x^{l+1}', LBLUE); s.arrow(190, 130, 190, 114, '#333', 1.3)
    s.text(30, 275, 'Il testo c e fisso: non viene aggiornato e non', 11); s.text(30, 291, 'riceve informazione dall\'immagine.', 11)
    s.text(300, 55, 'Attenzione congiunta (MM-DiT)', 12.5, bold=True)
    s.box(300, 80, 70, 34, 'x^l', LBLUE); s.box(400, 80, 70, 34, 'c^l', LGREEN)
    s.box(300, 135, 170, 40, ['Q,K,V per flusso', '(pesi diversi), concatenati'], LORANGE, size=10)
    s.arrow(335, 114, 335, 135); s.arrow(435, 114, 435, 135)
    s.box(300, 195, 170, 34, 'softmax(Q K^T / sqrt d) V', LPURP, size=10.5); s.arrow(385, 175, 385, 195)
    s.box(300, 248, 70, 34, 'x^{l+1}', LBLUE); s.box(400, 248, 70, 34, 'c^{l+1}', LGREEN); s.arrow(335, 229, 335, 248); s.arrow(435, 229, 435, 248)
    s.text(300, 305, 'Si aggiornano entrambi i flussi.', 11); s.text(300, 321, 'Ognuno ha i propri MLP e le proprie modulazioni.', 11)
    N = Nc + Nx; cell = 19; X0, Y0 = 575, 90
    s.text(X0, 55, f'Matrice di attenzione ({Nc} token testo + {Nx} immagine)', 12.5, bold=True)
    A = r['A']; mx = A.max()
    for i in range(N):
        for j in range(N):
            g = int(255 - 215 * A[i, j] / mx)
            s.rect(X0 + j * cell, Y0 + i * cell, cell, cell, f'rgb({g},{g},255)', '#cbd5e0', 0.4, 0)
    s.rect(X0, Y0, Nc * cell, Nc * cell, 'none', GREEN, 2, 0); s.rect(X0 + Nc * cell, Y0 + Nc * cell, Nx * cell, Nx * cell, 'none', BLUE, 2, 0)
    s.rect(X0 + Nc * cell, Y0, Nx * cell, Nc * cell, 'none', ORANGE, 2, 0); s.rect(X0, Y0 + Nc * cell, Nc * cell, Nx * cell, 'none', ORANGE, 2, 0)
    s.text(X0 + Nc * cell / 2, Y0 - 6, 'c', 11, GREEN, 'middle', True); s.text(X0 + Nc * cell + Nx * cell / 2, Y0 - 6, 'x', 11, BLUE, 'middle', True)
    s.text(X0 - 8, Y0 + Nc * cell / 2 + 4, 'c', 11, GREEN, 'end', True); s.text(X0 - 8, Y0 + Nc * cell + Nx * cell / 2 + 4, 'x', 11, BLUE, 'end', True)
    q = r['quad']
    s.text(X0 + 235, Y0 + 10, 'massa media per riga:', 10.5, bold=True)
    s.lines(X0 + 235, Y0 + 28, [f'c <- c: {q["cc"]:.2f}', f'c <- x: {q["cx"]:.2f}', f'x <- c: {q["xc"]:.2f}', f'x <- x: {q["xx"]:.2f}'], 10.5, '#222')
    s.rect(30, 345, 920, 62, YEL, '#d69e2e')
    s.lines(42, 365, [f'Test numerico: perturbo i token immagine. Flusso testo dopo l\'attenzione: variazione {r["dc_joint"]:.3f} nella congiunta, {r["dc_cross"]:.1f} nella cross-attention.',
                      f'SD3 a 1024x1024: 4096 token immagine + 154 testo -> la matrice ha {r["sd3"]:.3f} volte le coppie del solo-immagine, cioe solo il {100*(r["sd3"]-1):.1f}% in piu.'], 10.5)
    s.save('fig_mmdit.svg')


# ----------------------------------------------------------------------------------------------
# 16. Inversione ed editing (slide 79-85)
# ----------------------------------------------------------------------------------------------
def exp_inversion(seed=0, n=20000):
    rng = np.random.default_rng(seed)
    k = rng.choice(2, n, p=FM_W); z = FM_M[k] + FM_S[k] * rng.normal(size=n)
    inv = {}
    for nst in (2, 5, 10, 20, 50, 200):
        h = 1.0 / nst
        x = z.copy()
        for i in range(nst, 0, -1):                       # indietro: x_{t-h} = x_t - h u_t(x_t)
            x = x - h * fm_u(x, i * h)
        ei = x.copy(); y = ei.copy()
        for i in range(nst):                              # avanti dallo stesso rumore invertito
            y = y + h * fm_u(y, i * h)
        inv[nst] = dict(rmse=math.sqrt(np.mean((y - z) ** 2)), std=ei.std(), mean=ei.mean())
    sde = {}
    for t0 in (0.2, 0.4, 0.6, 0.8, 0.9):
        e = rng.normal(size=n); x = t0 * z + (1 - t0) * e
        h = (1 - t0) / 100
        for i in range(100):
            x = x + h * fm_u(x, t0 + i * h)
        sde[t0] = dict(rmse=math.sqrt(np.mean((x - z) ** 2)), same=np.mean(np.sign(x) == np.sign(z)))
    return inv, sde


def gauss_vel(zz, tau, m, s):
    """Velocita marginale V = E[N - X | Z_tau = z] per X~N(m,s^2), Z_tau=(1-tau)X+tau N (convenzione FlowEdit: tau=1 rumore)."""
    mu = (1 - tau) * m; var = (1 - tau) ** 2 * s ** 2 + tau ** 2
    EX = m + (1 - tau) * s ** 2 / var * (zz - mu); EN = tau / var * (zz - mu)
    return EN - EX


def exp_flowedit(seed=0, n=2000, steps=200, m_src=-2.0, m_tar=2.0, s=1.0):
    rng = np.random.default_rng(seed)
    xs = m_src + s * rng.normal(size=n)
    out = {}
    for tm in (0.2, 0.4, 0.6, 0.8, 1.0):
        ts = np.linspace(tm, 0, steps + 1); Z = xs.copy()
        for i in range(steps):
            t = ts[i]; dt = ts[i + 1] - ts[i]
            N = rng.normal(size=n)
            Zs = (1 - t) * xs + t * N
            Zt = Z + Zs - xs
            Z = Z + dt * (gauss_vel(Zt, t, m_tar, s) - gauss_vel(Zs, t, m_src, s))
        D = Z - xs
        pred = (m_tar - m_src) * (1 - (1 - tm) / math.sqrt(tm ** 2 + (1 - tm) ** 2))
        out[tm] = dict(shift=D.mean(), spread=D.std(), pred=pred)
    return out


def fig_inversion():
    inv, sde = exp_inversion(); fe = exp_flowedit()
    for nst, d in inv.items():
        P(f'[inversione] Eulero n={nst}: RMSE andata-ritorno = {d["rmse"]:.4f}   eps_inv: media {d["mean"]:.3f}  std {d["std"]:.3f} (ideale 0 e 1)')
    for t0, d in sde.items():
        P(f'[sdedit] t0={t0}: RMSE rispetto all\'originale = {d["rmse"]:.3f}   stesso modo = {d["same"]:.3f}')
    for tm, d in fe.items():
        P(f'[flowedit gauss] t_max={tm}: spostamento medio {d["shift"]:.4f} (previsto {d["pred"]:.4f}), dispersione dello spostamento {d["spread"]:.2e}')
    s = Svg(980, 440, 'Inversione e editing con un flow model (slide 79-85)')
    a = Ax(s, 55, 70, 270, 240, (1, 200), (0.05, 3), [], [], 'inversione ingenua con Eulero', 'n passi (log)', None)
    lx = lambda n: a.x + (math.log(n) / math.log(200)) * a.w
    ly = lambda e: a.y + a.h - (math.log(e) - math.log(0.05)) / (math.log(3) - math.log(0.05)) * a.h
    for n in (2, 5, 10, 20, 50, 200):
        s.line(lx(n), a.y + a.h, lx(n), a.y + a.h + 4, '#4a5568', 1); s.text(lx(n), a.y + a.h + 16, str(n), 10, '#4a5568', 'middle')
    for e in (0.1, 1):
        s.line(a.x - 4, ly(e), a.x, ly(e), '#4a5568', 1); s.text(a.x - 7, ly(e) + 3.5, f'{e:g}', 10, '#4a5568', 'end')
    ns = list(inv)
    s.poly([(lx(n), ly(max(inv[n]['rmse'], 0.05))) for n in ns], RED, 2.2)
    for n in ns:
        s.circle(lx(n), ly(max(inv[n]['rmse'], 0.05)), 3.5, RED, RED)
    s.text(a.x + 10, a.y + 18, 'RMSE di z -> eps_inv -> z^', 10.5, RED, bold=True)
    b = Ax(s, 400, 70, 240, 240, (0.1, 0.95), (0, 2.2), [0.2, 0.4, 0.6, 0.8], [0, 1, 2], 'SDEdit: z -> t0 z + (1-t0) eps_new', 't0', None, True)
    t0s = list(sde)
    b.curve(t0s, [sde[t]['rmse'] for t in t0s], RED, 2.2); b.curve(t0s, [sde[t]['same'] for t in t0s], GREEN, 2.2)
    s.text(b.X(0.62), b.Y(0.45), 'RMSE', 10.5, RED, bold=True); s.text(b.X(0.15), b.Y(0.62), 'frazione nello stesso modo (0-1)', 10.5, GREEN, bold=True)
    c = Ax(s, 710, 70, 230, 240, (0, 1.05), (0, 4.4), [0.2, 0.4, 0.6, 0.8, 1], [0, 2, 4], 'FlowEdit (toy gaussiano): spostamento', 't_max', None, True)
    tms = list(fe)
    tt = np.linspace(0.2, 1, 80)
    c.curve(tt, 4 * (1 - (1 - tt) / np.sqrt(tt ** 2 + (1 - tt) ** 2)), GRAY, 1.6, '5,3')
    c.dots(tms, [fe[t]['shift'] for t in tms], 4.5, BLUE, 1)
    s.text(c.X(0.2), c.Y(3.9), 'punti: simulazione; tratteggio: formula', 9.5, GRAY)
    s.rect(55, 345, 885, 80, YEL, '#d69e2e')
    s.lines(67, 365, ['Sinistra: Eulero all\'indietro da z e poi in avanti dallo stesso rumore non restituisce z: l\'errore decresce con n (ordine 1), con pochi passi l\'immagine non e fedele.',
                      'Centro: rumore nuovo (SDEdit) = niente inversione, ma per t0 piccolo si perde l\'identita (il "modo" cambia); per t0 grande si resta vicini a z ma si edita poco.',
                      'Destra: FlowEdit con V_delta = V_tar(Z_tar) - V_src(Z_src) e rumore fresco a ogni passo; nel caso gaussiano a varianza uguale V_delta non dipende dal rumore',
                      'e l\'edit e uno spostamento deterministico Dm [1 - (1-t_max)/sqrt(t_max^2+(1-t_max)^2)]: t_max controlla la forza dell\'edit.'], 10.2)
    s.save('fig_inversion.svg')


if __name__ == '__main__':
    for fn in (fig_boxmuller, fig_pca_denoise, fig_tweedie, fig_langevin, fig_manifold, fig_forward, fig_ddpm_sampler, fig_cfg, fig_latent,
               fig_gmm_denoiser, fig_dit, fig_ode_euler, fig_cond_marginal, fig_paths, fig_mmdit, fig_inversion):
        fn()
