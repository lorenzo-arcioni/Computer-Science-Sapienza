# %% [markdown]
# # Notebook A — Maschere fuori campione del localizzatore sul train
#
# **Perché:** finora E e B sul train erano calcolati con la maschera VERA di T. Al test avremo la maschera PREDETTA (IoU ≈ 0.6). Per sapere quanto costa davvero (soprattutto in B) servono le maschere che il localizzatore produce su esempi che non ha mai visto in addestramento.
#
# **Cosa fa:** ricostruisce la pipeline finale di localizzazione (DINOv3-L, 2 scale, zoom, adapter a basso rango con CV a 5 fold, adapter a 15 epoche, decoder di default), salva per ognuno dei 99 esempi di train la maschera predetta dal fold che NON l'ha visto, e controlla che L e IoU coincidano con quelli già ottenuti (L=0.775, IoU=0.597).
#
# **Uscite:** `oof_masks_train.npz` (una maschera 256×256 per esempio), `loc_oof_train.csv` (distanza, L, IoU per esempio).
# Tempo: ~12 min su una T4. Copia il codice dal notebook di localizzazione; qui non ci sono diagnosi né varianti.

# %%
import os, json, math, copy, time, random, warnings
from pathlib import Path
from collections import OrderedDict
import numpy as np, pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
import torch, torch.nn as nn, torch.nn.functional as TF
warnings.filterwarnings("ignore")

# ============================ CONFIG ============================
DATA_DIR     = os.environ.get("AML_DATA", "/kaggle/input/datasets/lorenzoarcioni/part-2")
DINO_WEIGHTS = os.environ.get("AML_DINO_L", "/kaggle/input/models/lorenzoarcioni/dinov3-l16/pytorch/default/2/dinov3-vit-l16.pth")
OUT_DIR      = os.environ.get("AML_OUT", "/kaggle/working")
SEED = 0
SIZES = (512, 768); TOPK = 3; BETA = 1.0
COVER_THR = .5; MIN_FG = 6; MAX_FG = 1200; BG_GAP = 2
SMOOTH_PX = 2.0; MIN_CC_REL = .15; AREA_RATIO = 1.0; ZOOM_MARGIN = .3
REF = dict(L=0.775, IoU=0.597)                      # valori fuori campione della pipeline finale (rapporto di localizzazione)
N_FOLDS = 5; TRAIN_SZ = 512; ADAPTER_RANK = 64; LR = 1e-3; WD = .05; TAU = .7; E_STAR = 15; ACCUM = 8
# ================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"; assert DEVICE == "cuda"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
LD = 0.1 * math.sqrt(255 ** 2 + 255 ** 2)
SIG = dict(variant=(TOPK, BETA), sizes=SIZES)
def find_split(name):
    c = [p for p in Path(DATA_DIR).rglob(name) if p.is_dir() and any(p.glob("example_*"))]; assert c; return sorted(c, key=lambda p: len(p.parts))[0]
DATA = {}
for ex in sorted(find_split("train").glob("example_*")):
    DATA[f"train/{ex.name}"] = dict(S=Image.open(ex / "S.png").convert("RGB"), T=Image.open(ex / "T.png").convert("RGB"), MS=np.array(Image.open(ex / "MS.png").convert("L")) > 127, MT=np.array(Image.open(ex / "MT.png").convert("L")) > 127)
TRAIN_KEYS = list(DATA); print("train:", len(TRAIN_KEYS))
GT = {k: tuple(np.argwhere(DATA[k]["MT"]).mean(0)[::-1]) for k in TRAIN_KEYS}       # centroide (x, y) di MT

# %% [markdown]
# ## Modello e nucleo di localizzazione (copiati dal notebook di localizzazione)

# %%
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32); IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)
DINO_CFG = dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, patch_size=16, num_register_tokens=4)
K_TRAIN, UP = 4, 2; _HF = {}
def load_dino():
    if "m" in _HF: return _HF["m"]
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    m = DINOv3ViTModel(DINOv3ViTConfig(**DINO_CFG))
    if DINO_WEIGHTS.endswith(".safetensors"):
        from safetensors.torch import load_file; sd = load_file(DINO_WEIGHTS)
    else:
        sd = torch.load(DINO_WEIGHTS, map_location="cpu"); sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
    own = set(m.state_dict().keys())
    variants = [sd, {("model." + k if k.startswith("layer.") else k): v for k, v in sd.items()}, {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}]
    best = min(variants, key=lambda d: len(own - set(d.keys()))); miss, unexp = m.load_state_dict(best, strict=False); print("chiavi mancanti:", miss[:6], "| inattese:", unexp[:6])
    assert not [k for k in miss if "layer" in k or "embeddings" in k], "pesi DINOv3 non caricati!"
    m = m.to(DEVICE).float().eval()
    for p in m.parameters(): p.requires_grad_(False)
    _HF["m"] = m; return m
def locate_parts(m):
    name = next((n for n, mod in m.named_modules() if isinstance(mod, nn.ModuleList) and len(mod) == m.config.num_hidden_layers), None); assert name is not None
    parent = m.get_submodule(name.rsplit(".", 1)[0]) if "." in name else m; layers = m.get_submodule(name)
    norm = getattr(parent, "norm", None) or next(mod for n, mod in m.named_modules() if n.endswith("norm") and isinstance(mod, nn.LayerNorm))
    rope = getattr(parent, "rope_embeddings", None) or next(mod for n, mod in m.named_modules() if "rope" in n.lower()); return layers, norm, rope
class Trunk:
    P = 16
    def __init__(s, K=K_TRAIN):
        s.m = load_dino(); s.layers, s.norm, s.rope_mod = locate_parts(s.m); s.L = len(s.layers); s.K = K; s.R = int(s.m.config.num_register_tokens); s.mem = OrderedDict(); s._pe = {}
    def grid(s, W, H, size): sc = size / max(W, H); return max(1, round(H * sc / s.P)), max(1, round(W * sc / s.P))
    def rope(s, gh, gw):
        if (gh, gw) not in s._pe:
            with torch.no_grad(): pe = s.rope_mod(torch.zeros(1, 3, gh * s.P, gw * s.P, device=DEVICE))
            s._pe[(gh, gw)] = tuple(t.float() for t in pe)
        return s._pe[(gh, gw)]
    @torch.no_grad()
    def tokens(s, img, size, key):
        k = (key, size)
        if k in s.mem: s.mem.move_to_end(k); return s.mem[k]
        W, H = img.size; gh, gw = s.grid(W, H, size); x = (np.asarray(img.resize((gw * s.P, gh * s.P), Image.BICUBIC), np.float32) / 255. - IMNET_MEAN) / IMNET_STD
        x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")): o = s.m(pixel_values=x, output_hidden_states=True)
        out = (o.hidden_states[s.L - s.K][0].float(), gh, gw); s.mem[k] = out
        if len(s.mem) > 48: s.mem.popitem(last=False)
        return out
class Head(nn.Module):
    def __init__(s, trunk, up=UP):
        super().__init__(); C = trunk.m.config.hidden_size; s.layers = copy.deepcopy(trunk.layers[trunk.L - trunk.K:]).float(); s.norm = copy.deepcopy(trunk.norm).float(); s.R, s.up = trunk.R, up
        s.refine = nn.Sequential(nn.Conv2d(C, 128, 1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1, groups=128), nn.GELU(), nn.Conv2d(128, C, 1))
    def forward(s, tok, pe, gh, gw):
        h = tok
        for l in s.layers:
            o = l(h, position_embeddings=pe); h = o[0] if isinstance(o, (tuple, list)) else o
        h = s.norm(h)[:, 1 + s.R:]; B, N, C = h.shape; assert N == gh * gw
        f = TF.normalize(h.transpose(1, 2).reshape(B, C, gh, gw), dim=1)
        if s.up > 1: f = TF.interpolate(f, scale_factor=s.up, mode="bilinear", align_corners=False); f = TF.normalize(f + s.refine(f), dim=1)
        return f
class Engine:
    def __init__(s, head, trunk, max_cache=12): s.head, s.trunk, s.lru, s.max = head.eval(), trunk, OrderedDict(), max_cache
    @torch.no_grad()
    def F(s, img, size, key):
        k = (key, size)
        if k in s.lru: s.lru.move_to_end(k); return s.lru[k]
        t, gh, gw = s.trunk.tokens(img, size, key); f = s.head(t[None], s.trunk.rope(gh, gw), gh, gw)[0]; s.lru[k] = f
        if len(s.lru) > s.max: s.lru.popitem(last=False)
        return f

def to_np(x): return x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, np.float32)
def zs(x): return (x - x.mean()) / (x.std() + 1e-6)
def iou(a, b): u = (a | b).sum(); return float((a & b).sum() / u) if u else np.nan
def mask_to_grid(m, h, w):
    H, W = m.shape; ys = np.linspace(0, H, h + 1).round().astype(int); xs = np.linspace(0, W, w + 1).round().astype(int)
    cs = np.pad(np.cumsum(np.cumsum(m.astype(np.float64), 0), 1), ((1, 0), (1, 0)))
    A = cs[np.ix_(ys[1:], xs[1:])] - cs[np.ix_(ys[:-1], xs[1:])] - cs[np.ix_(ys[1:], xs[:-1])] + cs[np.ix_(ys[:-1], xs[:-1])]
    return (A / np.outer(np.diff(ys), np.diff(xs)).clip(min=1)).astype(np.float32)
def _sub(idx, n): return idx if len(idx) <= n else idx[np.linspace(0, len(idx) - 1, n).astype(int)]
def src_sets(shape, ms):
    C, h, w = shape; ws = mask_to_grid(ms, h, w); wr = ws.ravel(); fg = np.flatnonzero(wr >= COVER_THR)
    if len(fg) < MIN_FG: o = np.argsort(-wr, kind="stable")[:MIN_FG]; fg = o[wr[o] > 0]
    if len(fg) == 0: fg = np.array([(h // 2) * w + w // 2])
    fg = _sub(fg, MAX_FG); near = ndi.binary_dilation(ws > 0, iterations=BG_GAP); bg = np.flatnonzero((~near).ravel())
    return fg, (_sub(bg, MAX_FG) if len(bg) >= 8 else np.array([], int))
def topk_mean(S, k):
    k = min(k, S.shape[0]); return S.max(0) if k == 1 else np.partition(S, S.shape[0] - k, axis=0)[-k:].mean(0)
def heat_multi(Fs, Ft, ms, variants):
    C, ht, wt = Ft.shape; fg, bg = src_sets(Fs.shape, ms); Fsf, Ftf = Fs.reshape(C, -1), Ft.reshape(C, -1)
    Sf = Fsf[:, fg].T @ Ftf; Sb = (Fsf[:, bg].T @ Ftf) if len(bg) else None; cf, cb, out = {}, {}, {}
    for (k, b) in variants:
        if k not in cf: cf[k] = topk_mean(Sf, k)
        h = cf[k]
        if Sb is not None and b > 0:
            if k not in cb: cb[k] = topk_mean(Sb, k)
            h = h - b * cb[k]
        out[(k, b)] = zs(h).reshape(ht, wt).astype(np.float32)
    return out
def resize_heat(h, Ht, Wt):
    ht, wt = h.shape; yy = (np.arange(Ht) + .5) / Ht * ht - .5; xx = (np.arange(Wt) + .5) / Wt * wt - .5
    return ndi.map_coordinates(h, np.meshgrid(yy, xx, indexing="ij"), order=1, mode="nearest").astype(np.float32)
ADAPTER = None
class use_adapter:
    def __init__(s, ad): s.ad = ad
    def __enter__(s): global ADAPTER; s.prev = ADAPTER; ADAPTER = s.ad; return s
    def __exit__(s, *a): global ADAPTER; ADAPTER = s.prev
@torch.no_grad()
def adapt(f):
    if ADAPTER is None: return f
    C, h, w = f.shape; return ADAPTER(f.reshape(C, -1).T).T.reshape(C, h, w)
FEATS = {}
def feats(img, size, key):
    k = (key, size)
    if k in FEATS: f = FEATS[k]; f = f.to(DEVICE).float() if hasattr(f, "to") else np.asarray(f, np.float32)
    else: f = ENG.F(img, size, key)
    return adapt(f)
def dense_heat_multi(Simg, Timg, ms, kS, kT, sizes, variants):
    Wt, Ht = Timg.size; acc = {v: [] for v in variants}
    for sz in sizes:
        Fs, Ft = to_np(feats(Simg, sz, kS)), to_np(feats(Timg, sz, kT))
        for v, h in heat_multi(Fs, Ft, ms, variants).items(): acc[v].append(zs(resize_heat(h, Ht, Wt)))
    return {v: zs(np.mean(a, 0)).astype(np.float32) for v, a in acc.items()}
def _mask(Hs, area_px, ratio=AREA_RATIO, min_cc=MIN_CC_REL):
    n = Hs.size; k = int(np.clip(round(area_px * ratio), 16, int(.9 * n))); thr = np.partition(Hs.ravel(), n - k)[n - k]; m = Hs >= thr; lab, nc = ndi.label(m)
    if nc > 1: sz = np.bincount(lab.ravel())[1:]; m = np.isin(lab, np.flatnonzero(sz >= min_cc * sz.max()) + 1)
    return ndi.binary_fill_holes(m)
def decode_default(H, area_px):
    m = _mask(ndi.gaussian_filter(H, SMOOTH_PX), area_px); ys, xs = np.nonzero(m); return dict(cx=float(xs.mean()), cy=float(ys.mean()), mask=m)
def bbox_of(mask, margin, W, H):
    ys, xs = np.nonzero(mask); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; pad = margin * max(x1 - x0, y1 - y0, .1 * max(W, H))
    return (int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W, math.ceil(x1 + pad))), int(min(H, math.ceil(y1 + pad))))
def dense_zoom_heat(S, T, ms, kS, kT, H1, area_px, variant, sizes):
    Ws, Hs_ = S.size; Wt, Ht = T.size; sb = bbox_of(ms, ZOOM_MARGIN, Ws, Hs_); tb = bbox_of(_mask(ndi.gaussian_filter(H1, SMOOTH_PX), area_px), ZOOM_MARGIN, Wt, Ht)
    fs, ft = (sb[2] - sb[0]) * (sb[3] - sb[1]) / (Ws * Hs_), (tb[2] - tb[0]) * (tb[3] - tb[1]) / (Wt * Ht)
    if max(fs, ft) > .9 or min(sb[2] - sb[0], sb[3] - sb[1], tb[2] - tb[0], tb[3] - tb[1]) < 32: return H1
    H2 = dense_heat_multi(S.crop(sb), T.crop(tb), ms[sb[1]:sb[3], sb[0]:sb[2]], f"{kS}|{sb}", f"{kT}|{tb}", sizes, (variant,))[variant]
    out = np.full((Ht, Wt), H2.min() - 1, np.float32); out[tb[1]:tb[3], tb[0]:tb[2]] = H2; return out
def run_pipeline(keys, adapter_of=None, desc="pipeline"):
    out = {}
    for k in tqdm(keys, desc=desc):
        d = DATA[k]; area = int(d["MS"].sum()); ad = adapter_of(k) if adapter_of else None
        try:
            with use_adapter(ad):
                H1 = dense_heat_multi(d["S"], d["T"], d["MS"], k + "/S", k + "/T", SIG["sizes"], (SIG["variant"],))[SIG["variant"]]
                out[k] = dict(H=dense_zoom_heat(d["S"], d["T"], d["MS"], k + "/S", k + "/T", H1, area, SIG["variant"], SIG["sizes"]))
        except Exception as e: print("errore", k, repr(e)[:200])
    return out

# %% [markdown]
# ## Adapter (stesso schema del notebook di localizzazione) e CV a 5 fold con le stesse partizioni

# %%
class Adapter(nn.Module):
    def __init__(s, C=1024, r=ADAPTER_RANK):
        super().__init__(); s.down = nn.Linear(C, r, bias=False); s.up = nn.Linear(r, C, bias=False); nn.init.zeros_(s.up.weight)
    def forward(s, x): return TF.normalize(x + s.up(s.down(x)), dim=-1)
def build_pairs(keys, sz=TRAIN_SZ):
    out = []
    for k in keys:
        d = DATA[k]
        for a, b, ma, mb in [(k + "/S", k + "/T", d["MS"], d["MT"]), (k + "/T", k + "/S", d["MT"], d["MS"])]:
            sa, sb = FEATS[(a, sz)].shape, FEATS[(b, sz)].shape; fg, bg = src_sets(sa, ma); q = mask_to_grid(mb, sb[1], sb[2]).ravel().astype(np.float32)
            if q.sum() <= 0: continue
            out.append(dict(ex=k, a=a, b=b, fg=torch.as_tensor(fg, device=DEVICE), bg=torch.as_tensor(bg, device=DEVICE), q=torch.as_tensor(q / q.sum(), device=DEVICE)))
    return out
def pair_loss(ad, p, GF):
    k, b = SIG["variant"]; Fa, Fb = GF[p["a"]], GF[p["b"]]; Af = ad(Fa[p["fg"]].float()); Bt = ad(Fb.float())
    h = (Af @ Bt.T).topk(min(k, len(p["fg"])), dim=0).values.mean(0)
    if len(p["bg"]) and b > 0: h = h - b * (ad(Fa[p["bg"]].float()) @ Bt.T).topk(min(k, len(p["bg"])), dim=0).values.mean(0)
    z = (h - h.mean()) / (h.std() + 1e-6); return -(p["q"] * TF.log_softmax(z / TAU, dim=0)).sum()
def train_adapter(pairs, GF, epochs, seed):
    torch.manual_seed(seed); ad = Adapter().to(DEVICE); opt = torch.optim.AdamW(ad.parameters(), lr=LR, weight_decay=WD); rng = np.random.default_rng(seed); hist = []
    for ep in range(1, epochs + 1):
        ad.train(); order = rng.permutation(len(pairs)); tot = 0.0; opt.zero_grad()
        for i, j in enumerate(order):
            loss = pair_loss(ad, pairs[j], GF); (loss / ACCUM).backward(); tot += float(loss.item())
            if (i + 1) % ACCUM == 0 or i == len(order) - 1: opt.step(); opt.zero_grad()
        hist.append(tot / len(order))
    return ad.eval(), hist

t0 = time.time()
TRUNK = Trunk(); HEAD0 = Head(TRUNK).to(DEVICE).eval()
with torch.no_grad(): nn.init.zeros_(HEAD0.refine[-1].weight); nn.init.zeros_(HEAD0.refine[-1].bias)
ENG = Engine(HEAD0, TRUNK, 8)
for k in tqdm(TRAIN_KEYS, desc="feature train"):
    for role in ("S", "T"):
        for sz in SIZES: FEATS[(f"{k}/{role}", sz)] = ENG.F(DATA[k][role], sz, f"{k}/{role}").half().cpu()
print(f"{len(FEATS)} feature map in cache in {time.time() - t0:.0f}s")
GF = {}
for k in TRAIN_KEYS:
    for role in ("S", "T"): f = FEATS[(f"{k}/{role}", TRAIN_SZ)]; GF[f"{k}/{role}"] = f.reshape(f.shape[0], -1).T.contiguous().to(DEVICE)
ALL_PAIRS = build_pairs(TRAIN_KEYS); print(len(ALL_PAIRS), "coppie di addestramento")
fold_of = np.random.default_rng(SEED).permutation(len(TRAIN_KEYS)) % N_FOLDS; fold_map = dict(zip(TRAIN_KEYS, fold_of)); AD = {}
for f in range(N_FOLDS):
    trs = {k for k, fo in zip(TRAIN_KEYS, fold_of) if fo != f}; t1 = time.time()
    AD[f], h = train_adapter([p for p in ALL_PAIRS if p["ex"] in trs], GF, E_STAR, SEED + f)
    print(f"fold {f}: {len(trs)} esempi di addestramento, {E_STAR} epoche, perdita {h[0]:.2f} → {h[-1]:.2f} in {time.time() - t1:.0f}s | tempo totale {time.time() - t0:.0f}s")

# %% [markdown]
# ## Maschere fuori campione: per ogni esempio, la pipeline completa con l'adapter del fold che NON l'ha visto

# %%
HEATS = run_pipeline(TRAIN_KEYS, adapter_of=lambda k: AD[fold_map[k]], desc="pipeline fuori campione")
rows, MASKS = [], {}
for k in TRAIN_KEYS:
    d = DATA[k]; p = decode_default(HEATS[k]["H"], int(d["MS"].sum())); gx, gy = GT[k]; dist = math.hypot(p["cx"] - gx, p["cy"] - gy)
    rows.append(dict(key=k, cx=p["cx"], cy=p["cy"], gt_x=gx, gt_y=gy, dist=dist, L=math.exp(-dist / LD), iou=iou(p["mask"], d["MT"]), area_pred=int(p["mask"].sum()), area_true=int(d["MT"].sum()), fold=int(fold_map[k]))); MASKS[k.split("/")[1]] = p["mask"]
R = pd.DataFrame(rows).set_index("key"); R.to_csv(f"{OUT_DIR}/loc_oof_train.csv"); np.savez_compressed(f"{OUT_DIR}/oof_masks_train.npz", **MASKS)
print(f"\nL fuori campione = {R.L.mean():.3f} (atteso {REF['L']}) | IoU = {R.iou.mean():.3f} (atteso {REF['IoU']}) | mediana {R.dist.median():.1f}px | <=10/25/50px: {(R.dist <= 10).mean():.2f}/{(R.dist <= 25).mean():.2f}/{(R.dist <= 50).mean():.2f}")
ok = abs(R.L.mean() - REF["L"]) <= .015 and abs(R.iou.mean() - REF["IoU"]) <= .02
print("[CHECK] riproduzione della localizzazione finale → " + ("OK" if ok else "ATTENZIONE: non coincide (adapter non deterministico? pesi/config diversi?). I risultati restano validi come maschere fuori campione, ma il confronto con L=0.775 va fatto con cautela"))
print("area predetta / area vera (mediana):", f"{(R.area_pred / R.area_true).median():.2f}", "| IoU per terzili di area vera:", R.groupby(pd.qcut(R.area_true, 3, labels=["piccola", "media", "grande"])).iou.mean().round(3).to_dict())
print(f"\nsalvati in {OUT_DIR}: oof_masks_train.npz, loc_oof_train.csv  → caricali come input del notebook B (variabile AML_OOF)")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8)); ax[0].hist(R.iou, 20); ax[0].set_title("IoU della maschera predetta (fuori campione)"); ax[1].hist(R.dist, 30); ax[1].set_title("errore del centroide (px)"); ax[2].scatter(R.area_true, R.area_pred, s=14); ax[2].plot([0, 30000], [0, 30000], "k:"); ax[2].set_xlabel("area vera MT"); ax[2].set_ylabel("area predetta"); ax[2].set_title("area predetta vs vera"); plt.tight_layout(); plt.savefig(f"{OUT_DIR}/oof_quality.png", dpi=100); plt.show()