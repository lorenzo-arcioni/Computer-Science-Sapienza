# %% [markdown]
# # part_2 — localizzazione: 6 bracci {V, P} × {nessun tuning, adapter, testa completa}
# V = DINOv3-L vanilla (testa originale, refine a zero) · P = TUA testa pretrained su correspondence.
# Bracci: 1 V/nessuno · 2 V/adapter · 3 V/testa completa · 4 P/nessuno · 5 P/adapter · 6 P/testa completa.
# Tutto OOF con gli STESSI fold, perdita di part_2 per tutti i tuning, confronti appaiati IC95, epoca scelta in modo nested.
# Alla fine: salva maschere + centroidi (train OOF per ogni braccio, test per il modello scelto) e genera submission.csv (id,x,y,image).
# NOTA: questo è un notebook di sola LOCALIZZAZIONE. La colonna `image` richiede un'immagine "editata": qui non c'è editing,
#       quindi di default si inserisce T originale (IMAGE_MODE="T"). Vedi cella di submission.

# %% [0] imports e CONFIG
import os, json, math, copy, time, random, warnings, pickle, io, base64
from pathlib import Path
from collections import OrderedDict, Counter
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
from scipy import ndimage as ndi
import torch, torch.nn as nn, torch.nn.functional as TF
warnings.filterwarnings("ignore")

# ============================ CONFIG ============================
DATA_DIR     = os.environ.get("AML_DATA", "/kaggle/input/datasets/lorenzoarcioni/part-2")
DINO_WEIGHTS = os.environ.get("AML_DINO_L", "/kaggle/input/models/lorenzoarcioni/dinov3-l16/pytorch/default/2/dinov3-vit-l16.pth")   # pesi DINOv3-L originali (testa V)
HEAD_P_PATH  = os.environ.get("AML_HEAD_P", "/kaggle/input/CAMBIA-QUI/headL_full_ep6.pt")   # <<<<<< QUI il path ai TUOI pesi (state_dict della Head salvato con HEAD.state_dict())
OUT_DIR      = os.environ.get("AML_OUT", "/kaggle/working")
ARMS         = (1, 2, 3, 4, 5, 6)             # quali bracci eseguire (1 è obbligatorio come riferimento)
RESUME       = True                            # se esiste arms/armN.pkl lo riusa (utile fra sessioni)
TEST_ALL_ARMS = False                          # True = predice il test con TUTTI i bracci (riaddestra ognuno su tutto il train); False = solo il braccio scelto
IMAGE_MODE   = "T"                             # contenuto della colonna `image` della submission: "T" = target originale (nessun editing in questo notebook)
SEED = 0
# ---- baseline (= v2) ----
SIZES = (512, 768); TOPK = 3; BETA = 1.0
COVER_THR = .5; MIN_FG = 6; MAX_FG = 1200; BG_GAP = 2
SMOOTH_PX = 2.0; MIN_CC_REL = .15; AREA_RATIO = 1.0; ZOOM_MARGIN = .3
REF = dict(L=0.752, IoU=0.590)
# ---- protocollo ----
N_FOLDS = 5; CV_SEEDS = (0, 1, 2); N_BOOT = 4000; N_WORST = 6
RUN_PHASE_B = True                              # ricontrolla (k, beta, scale) in nested CV per ciascuna testa
# ---- addestramento (comune) ----
TRAIN_SZ = 512; TAU = .7; SWAP_AUG = True
# ---- adapter (bracci 2, 5) ----
AD_RANK = 64; AD_LR = 1e-3; AD_WD = .05; AD_EPOCHS = 40; AD_ACCUM = 8; AD_SNAP = tuple(range(5, 41, 5))
# ---- testa completa (bracci 3, 6): ultime 4 layer + norm + refine ----
FH_EPOCHS = 10; FH_SNAP = (2, 4, 6, 8, 10); FH_ACCUM = 4; FH_WD = .1; FH_EMA = .9; FH_CLIP = 1.0
FH_LR_BLK = {"V": 2e-5, "P": 5e-6}; FH_LR_REF = {"V": 1e-4, "P": 5e-5}
# ================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
for sub in ("figs", "arms"): os.makedirs(f"{OUT_DIR}/{sub}", exist_ok=True)
LD = 0.1 * math.sqrt(255 ** 2 + 255 ** 2)
ARM = {1: (None, "V"), 2: ("adapter", "V"), 3: ("full", "V"), 4: (None, "P"), 5: ("adapter", "P"), 6: ("full", "P")}
ARM_NAME = {1: "V zero-shot (baseline)", 2: "V + adapter", 3: "V + testa completa", 4: "P zero-shot", 5: "P + adapter", 6: "P + testa completa"}
assert 1 in ARMS, "il braccio 1 è il riferimento: deve esserci"
NEED_P = any(a in ARMS for a in (4, 5, 6)); ACTIVE = ["V"] + (["P"] if NEED_P else [])
if NEED_P: assert os.path.exists(HEAD_P_PATH), f"pesi P non trovati: {HEAD_P_PATH} → imposta HEAD_P_PATH (cella 0) o AML_HEAD_P"
RES, OUT = {}, []
def P(s=""): OUT.append(str(s)); print(s)
def savefig(name): plt.tight_layout(); plt.savefig(f"{OUT_DIR}/figs/{name}.png", dpi=110, bbox_inches="tight"); plt.show()
plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": .25})
print("device:", DEVICE, "| LD =", round(LD, 2), "| bracci:", ARMS, "| teste attive:", ACTIVE)

# %% [1] dati
def find_split(name):
    c = [p for p in Path(DATA_DIR).rglob(name) if p.is_dir() and any(p.glob("example_*"))]
    assert c, f"split '{name}' non trovato sotto {DATA_DIR}"
    return sorted(c, key=lambda p: len(p.parts))[0]
DATA = {}
for split in ("train", "test"):
    for ex in sorted(find_split(split).glob("example_*")):
        d = dict(S=Image.open(ex / "S.png").convert("RGB"), T=Image.open(ex / "T.png").convert("RGB"), MS=np.array(Image.open(ex / "MS.png").convert("L")) > 127, MT=None)
        if (ex / "MT.png").exists(): d["MT"] = np.array(Image.open(ex / "MT.png").convert("L")) > 127
        assert d["S"].size == (256, 256) and d["T"].size == (256, 256), ex
        DATA[f"{split}/{ex.name}"] = d
TRAIN_KEYS = [k for k in DATA if k.startswith("train/")]; TEST_KEYS = [k for k in DATA if k.startswith("test/")]
assert all(DATA[k]["MT"] is not None for k in TRAIN_KEYS)
print(f"train={len(TRAIN_KEYS)} test={len(TEST_KEYS)}")
def cc_info(m):
    lab, n = ndi.label(m); sz = np.bincount(lab.ravel())[1:]; cen = np.array(ndi.center_of_mass(m, lab, range(1, n + 1)))[:, ::-1]; return sz, cen
def mstat(m, p):
    ys, xs = np.nonzero(m); sz, cen = cc_info(m); big = sz >= .1 * sz.max(); cb = cen[big]
    return {f"{p}_area": int(m.sum()), f"{p}_frac": float(m.mean()), f"{p}_cx": float(xs.mean()), f"{p}_cy": float(ys.mean()), f"{p}_ncc_big": int(big.sum()),
            f"{p}_span": float(max(np.hypot(*(a - b)) for a in cb for b in cb)) if len(cb) > 1 else 0.0}
rows = {}
for k, d in DATA.items():
    r = mstat(d["MS"], "MS")
    if d["MT"] is not None: r |= mstat(d["MT"], "MT")
    rows[k] = r
DF = pd.DataFrame.from_dict(rows, orient="index")
def gt_xy(k): return float(DF.loc[k, "MT_cx"]), float(DF.loc[k, "MT_cy"])
def overlay(img, m, color=(255, 0, 0), a=.5):
    x = np.asarray(img).astype(np.float32).copy()
    if m is not None and m.any(): x[m] = (1 - a) * x[m] + a * np.array(color, np.float32)
    return x.astype(np.uint8)

# %% [2] modello: Trunk (congelato, condiviso) + Head (V / P) + cache
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32); IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)
DINO_CFG = dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, patch_size=16, num_register_tokens=4)
K_TRAIN, UP = 4, 2
_HF = {}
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
TRUNK = Trunk()
HEADS = {}
HEADS["V"] = Head(TRUNK).to(DEVICE).eval()                       # vanilla: pesi originali + refine a residuo zero (= solo upsample ×2)
with torch.no_grad(): nn.init.zeros_(HEADS["V"].refine[-1].weight); nn.init.zeros_(HEADS["V"].refine[-1].bias)
if NEED_P:
    _sd = torch.load(HEAD_P_PATH, map_location="cpu"); _sd = _sd["state_dict"] if isinstance(_sd, dict) and "state_dict" in _sd else _sd
    _sd = {(k[7:] if k.startswith("module.") else k): v for k, v in _sd.items()}
    HEADS["P"] = Head(TRUNK).to(DEVICE); HEADS["P"].load_state_dict(_sd, strict=True); HEADS["P"].eval(); print("testa P caricata da", HEAD_P_PATH)
TOK, FEATS = {}, {h: {} for h in ACTIVE}         # TOK[(chiave, scala)] = token al layer L-4 (CPU, fp32): UNA cache condivisa; FEATS[h][(chiave, scala)] = feature fp16 CPU della testa h
@torch.no_grad()
def build_caches():
    for k in tqdm(TRAIN_KEYS, desc="cache token + feature (train)"):
        for role in ("S", "T"):
            key = f"{k}/{role}"
            for sz in SIZES:
                t, gh, gw = TRUNK.tokens(DATA[k][role], sz, key); TOK[(key, sz)] = (t.cpu(), gh, gw)
                for h in ACTIVE: FEATS[h][(key, sz)] = HEADS[h](t[None], TRUNK.rope(gh, gw), gh, gw)[0].half().cpu()
        TRUNK.mem.clear()
t0 = time.time(); build_caches(); print(f"cache pronta in {time.time() - t0:.0f}s | feature: {sum(v.numel() * 2 for h in ACTIVE for v in FEATS[h].values()) / 1e9:.1f} GB | token: {sum(v[0].numel() * 4 for v in TOK.values()) / 1e9:.1f} GB")
if NEED_P:   # [CHECK] P deve essere davvero diversa da V
    k0 = TRAIN_KEYS[0] + "/S"; cs = float((FEATS["V"][(k0, 512)].float() * FEATS["P"][(k0, 512)].float()).sum(0).mean())
    print(f"[CHECK] coseno medio feature V vs P su un'immagine = {cs:.4f} → " + ("OK (le teste differiscono)" if cs < .9995 else "ATTENZIONE: P ≈ V, pesi non caricati/identici?"))

class FP:
    """fornitore di feature (C,h,w) per (immagine, scala): cache fp16 della testa (immagini intere del train) oppure calcolo live (test, ritagli dello zoom, teste in addestramento). adapter opzionale applicato dopo."""
    def __init__(s, head_name=None, head=None, adapter=None, max_live=16):
        s.name, s.ad, s.lru, s.max = head_name, adapter, OrderedDict(), max_live; s.head = head if head is not None else HEADS[head_name]
    @torch.no_grad()
    def get(s, img, size, key):
        k = (key, size)
        if s.name is not None and k in FEATS[s.name]: f = FEATS[s.name][k].to(DEVICE).float()
        elif k in s.lru: s.lru.move_to_end(k); f = s.lru[k]
        else:
            t, gh, gw = TOK[k] if k in TOK else TRUNK.tokens(img, size, key)
            f = s.head(t[None].to(DEVICE).float(), TRUNK.rope(gh, gw), gh, gw)[0]; s.lru[k] = f
            if len(s.lru) > s.max: s.lru.popitem(last=False)
        if s.ad is not None: C, h, w = f.shape; f = s.ad(f.reshape(C, -1).T).T.reshape(C, h, w)
        return f

# %% [3] nucleo: heatmap margin, zoom, decoder, metriche, CV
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
def dense_heat_multi(Simg, Timg, ms, kS, kT, sizes, variants, fp):
    Wt, Ht = Timg.size; acc = {v: [] for v in variants}
    for sz in sizes:
        Fs, Ft = to_np(fp.get(Simg, sz, kS)), to_np(fp.get(Timg, sz, kT))
        for v, h in heat_multi(Fs, Ft, ms, variants).items(): acc[v].append(zs(resize_heat(h, Ht, Wt)))
    return {v: zs(np.mean(a, 0)).astype(np.float32) for v, a in acc.items()}
def _mask(Hs, area_px, ratio=AREA_RATIO, gamma=0.0, min_cc=MIN_CC_REL):
    n = Hs.size; k = int(np.clip(round(area_px * ratio), 16, int(.9 * n))); thr = np.partition(Hs.ravel(), n - k)[n - k]; m = Hs >= thr; lab, nc = ndi.label(m)
    if nc > 1:
        sz = np.bincount(lab.ravel())[1:]; m = np.isin(lab, np.flatnonzero(sz >= min_cc * sz.max()) + 1); lab, nc = ndi.label(m)
        if gamma > 0 and nc > 1: mass = np.asarray(ndi.sum(np.clip(Hs, 0, None), lab, range(1, nc + 1))); m = np.isin(lab, np.flatnonzero(mass >= gamma * mass.max()) + 1)
    return ndi.binary_fill_holes(m)
def decode(H, area_px, cfg, cache=None):
    sg = cfg.get("sigma", SMOOTH_PX); Hs = cache[sg] if cache is not None and sg in cache else ndi.gaussian_filter(H, sg)
    m = _mask(Hs, area_px, cfg.get("ratio", AREA_RATIO), cfg.get("gamma", 0.0)); ys, xs = np.nonzero(m)
    return dict(cx=float(np.clip(xs.mean(), 0, 255)), cy=float(np.clip(ys.mean(), 0, 255)), mask=m)
DEC0 = dict(ratio=AREA_RATIO, sigma=SMOOTH_PX, gamma=0.0)
def cfg_name(c): return "mask(" + ",".join(f"{a}={c[a]}" for a in c) + ")"
def bbox_of(mask, margin, W, H):
    ys, xs = np.nonzero(mask); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; pad = margin * max(x1 - x0, y1 - y0, .1 * max(W, H))
    return (int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W, math.ceil(x1 + pad))), int(min(H, math.ceil(y1 + pad))))
def dense_zoom_heat(S, T, ms, kS, kT, H1, area_px, variant, sizes, fp):
    Ws, Hs_ = S.size; Wt, Ht = T.size; sb = bbox_of(ms, ZOOM_MARGIN, Ws, Hs_); tb = bbox_of(_mask(ndi.gaussian_filter(H1, SMOOTH_PX), area_px), ZOOM_MARGIN, Wt, Ht)
    fs, ft = (sb[2] - sb[0]) * (sb[3] - sb[1]) / (Ws * Hs_), (tb[2] - tb[0]) * (tb[3] - tb[1]) / (Wt * Ht)
    if max(fs, ft) > .9 or min(sb[2] - sb[0], sb[3] - sb[1], tb[2] - tb[0], tb[3] - tb[1]) < 32: return H1
    H2 = dense_heat_multi(S.crop(sb), T.crop(tb), ms[sb[1]:sb[3], sb[0]:sb[2]], f"{kS}|{sb}", f"{kT}|{tb}", sizes, (variant,), fp)[variant]
    out = np.full((Ht, Wt), H2.min() - 1, np.float32); out[tb[1]:tb[3], tb[0]:tb[2]] = H2; return out
def run_pipeline(keys, fp_of, sig, zoom=True, desc="pipeline"):
    """→ {key: dict(H1, H)}; fp_of: key → FP (permette teste/adapter diversi per fold)."""
    out = {}; sizes, variant = sig["sizes"], sig["variant"]
    for k in tqdm(keys, desc=desc, leave=False):
        d = DATA[k]; area = int(d["MS"].sum()); fp = fp_of(k)
        try:
            H1 = dense_heat_multi(d["S"], d["T"], d["MS"], k + "/S", k + "/T", sizes, (variant,), fp)[variant]
            H = dense_zoom_heat(d["S"], d["T"], d["MS"], k + "/S", k + "/T", H1, area, variant, sizes, fp) if zoom else H1; out[k] = dict(H1=H1, H=H)
        except Exception as e: print("errore", k, repr(e)[:200])
    return out
def decode_H(Hd, cfg):
    return {k: decode(H, int(DATA[k]["MS"].sum()), cfg) | dict(H=H) for k, H in Hd.items()}
def eval_preds(PRED, keys=None):
    rows = []
    for k in (keys or TRAIN_KEYS):
        if k not in PRED: continue
        p = PRED[k]; tc = gt_xy(k); dist = math.hypot(p["cx"] - tc[0], p["cy"] - tc[1]); rows.append(dict(key=k, dist=dist, L=math.exp(-dist / LD), iou=iou(p["mask"], DATA[k]["MT"])))
    return pd.DataFrame(rows).set_index("key")
def summ(ev): return dict(n=len(ev), L=ev.L.mean(), med_px=ev.dist.median(), le10=(ev.dist <= 10).mean(), le25=(ev.dist <= 25).mean(), le50=(ev.dist <= 50).mean(), IoU=ev.iou.mean())
def paired_boot(a, b, n=None, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float); d = d[~np.isnan(d)]; rng = np.random.default_rng(seed); m = d[rng.integers(0, len(d), (n or N_BOOT, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def verdict(t): return "MIGLIORA" if t[1] > 0 else "PEGGIORA" if t[2] < 0 else "NON DISTINGUIBILE"
def fmt(t): return f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}] → {verdict(t)}"
def nested_cv(Lmat, seeds=CV_SEEDS, n_folds=N_FOLDS):
    n = Lmat.shape[1]; oof = np.zeros((len(seeds), n)); chosen = Counter()
    for si, sd in enumerate(seeds):
        fold = np.random.default_rng(sd).permutation(n) % n_folds
        for f in range(n_folds):
            tr = fold != f; b = int(Lmat[:, tr].mean(1).argmax()); oof[si, ~tr] = Lmat[b, ~tr]; chosen[b] += 1
    return oof.mean(0), chosen
fold_of = np.random.default_rng(SEED).permutation(len(TRAIN_KEYS)) % N_FOLDS; FOLD = dict(zip(TRAIN_KEYS, fold_of))   # UNICA partizione, riusata da TUTTI i bracci
FOLD_KEYS = {f: [k for k in TRAIN_KEYS if FOLD[k] == f] for f in range(N_FOLDS)}
print("fold:", {f: len(v) for f, v in FOLD_KEYS.items()})

# %% [4] baseline V: riproduzione di v2 + fase B (segnale) per ciascuna testa
SIG = {h: dict(sizes=SIZES, variant=(TOPK, BETA), changed=False) for h in ACTIVE}
t0 = time.time(); fpV = FP(head_name="V")
BASE_V = run_pipeline(TRAIN_KEYS, lambda k: fpV, SIG["V"], True, "baseline V"); EVb = eval_preds(decode_H({k: v["H"] for k, v in BASE_V.items()}, DEC0)); Sb = summ(EVb)
P("=== [A] BASELINE V (riproduzione v2) ==="); P(f"L={Sb['L']:.3f} IoU={Sb['IoU']:.3f} med={Sb['med_px']:.1f}px | tempo {time.time() - t0:.0f}s")
okr = abs(Sb["L"] - REF["L"]) <= .01; P(f"[CHECK] riproduzione v2: L={Sb['L']:.3f} vs {REF['L']:.3f}, IoU={Sb['IoU']:.3f} vs {REF['IoU']:.3f} → " + ("OK" if okr else "ATTENZIONE: non coincide"))
def phase_B(h):
    VARS = [(k, b) for k in (1, 3, 5, 10) for b in (0.5, 1.0)] + [(3, 0.0)]; SS = {"512": (512,), "768": (768,), "512+768": (512, 768)}; fp = FP(head_name=h); HB = {}
    for k in tqdm(TRAIN_KEYS, desc=f"B: segnale testa {h}", leave=False):
        d = DATA[k]; Wt, Ht = d["T"].size; per = {}
        for sz in SIZES:
            Fs, Ft = to_np(fp.get(d["S"], sz, k + "/S")), to_np(fp.get(d["T"], sz, k + "/T"))
            for v, hm in heat_multi(Fs, Ft, d["MS"], VARS).items(): per[(sz, v)] = zs(resize_heat(hm, Ht, Wt))
        HB[k] = {(sn, v): zs(np.mean([per[(sz, v)] for sz in ss], 0)).astype(np.float32) for sn, ss in SS.items() for v in VARS}
    CFG = [(sn, v) for sn in SS for v in VARS]; i0 = CFG.index(("512+768", (TOPK, BETA))); Lm = np.zeros((len(CFG), len(TRAIN_KEYS)))
    for j, k in enumerate(TRAIN_KEYS):
        area = int(DATA[k]["MS"].sum()); tc = gt_xy(k)
        for i, c in enumerate(CFG): p = decode(HB[k][c], area, DEC0); Lm[i, j] = math.exp(-math.hypot(p["cx"] - tc[0], p["cy"] - tc[1]) / LD)
    oof, ch = nested_cv(Lm); best = int(Lm.mean(1).argmax()); d_oof = paired_boot(oof, Lm[i0]); d_in = paired_boot(Lm[best], Lm[i0])
    P(f"[B/{h}] baseline(senza zoom) L={Lm[i0].mean():.3f} | migliore in campione {CFG[best][0]} k={CFG[best][1][0]} b={CFG[best][1][1]} L={Lm[best].mean():.3f} ({fmt(d_in)}, ottimistico: 27 scelte) | nested CV L={oof.mean():.3f}: {fmt(d_oof)}")
    if d_oof[1] > 0 and best != i0: sn, v = CFG[best]; P(f"   → testa {h}: ADOTTATA variante {sn} k={v[0]} beta={v[1]}"); return dict(sizes=SS[sn], variant=v, changed=True)
    P(f"   → testa {h}: si tiene la baseline del segnale"); return SIG[h]
if RUN_PHASE_B:
    P(); P("=== [B] SEGNALE (nested CV, per testa) ===")
    for h in ACTIVE: SIG[h] = phase_B(h)
RES["SIG"] = {h: str(v) for h, v in SIG.items()}

# %% [5] funzioni di addestramento: adapter (bracci 2, 5) e testa completa (bracci 3, 6)
class Adapter(nn.Module):
    """f' = normalize(f + U(Vf)); U a zero → identità all'inizio."""
    def __init__(s, C=1024, r=AD_RANK):
        super().__init__(); s.down = nn.Linear(C, r, bias=False); s.up = nn.Linear(r, C, bias=False); nn.init.zeros_(s.up.weight)
    def forward(s, x): return TF.normalize(x + s.up(s.down(x)), dim=-1)
def build_pairs(keys, h):
    """coppie (sorgente→target) con celle fg/bg e distribuzione-obiettivo q su T; con scambio T→S. Le forme delle feature sono uguali per V e P."""
    out = []
    for k in keys:
        d = DATA[k]; spec = [(k + "/S", k + "/T", d["MS"], d["MT"])] + ([(k + "/T", k + "/S", d["MT"], d["MS"])] if SWAP_AUG else [])
        for a, b, ma, mb in spec:
            sa, sb = FEATS[h][(a, TRAIN_SZ)].shape, FEATS[h][(b, TRAIN_SZ)].shape; fg, bg = src_sets(sa, ma); q = mask_to_grid(mb, sb[1], sb[2]).ravel().astype(np.float32)
            if q.sum() <= 0: continue
            out.append(dict(ex=k, a=a, b=b, fg=torch.as_tensor(fg, device=DEVICE), bg=torch.as_tensor(bg, device=DEVICE), q=torch.as_tensor(q / q.sum(), device=DEVICE)))
    return out
def margin_loss(Af, Ab, Bt, q, variant):
    k, b = variant; h = (Af @ Bt.T).topk(min(k, Af.shape[0]), dim=0).values.mean(0)
    if Ab is not None and Ab.shape[0] and b > 0: h = h - b * (Ab @ Bt.T).topk(min(k, Ab.shape[0]), dim=0).values.mean(0)
    z = (h - h.mean()) / (h.std() + 1e-6); return -(q * TF.log_softmax(z / TAU, dim=0)).sum()
def make_GF(h): return {key: f.reshape(f.shape[0], -1).T.contiguous().to(DEVICE) for (key, sz), f in FEATS[h].items() if sz == TRAIN_SZ}   # (N,C) fp16 su GPU
def pair_loss_ad(ad, p, GF, variant):
    Fa, Fb = GF[p["a"]], GF[p["b"]]; Ab = ad(Fa[p["bg"]].float()) if len(p["bg"]) else None
    return margin_loss(ad(Fa[p["fg"]].float()), Ab, ad(Fb.float()), p["q"], variant)
def head_flat(head, key, sz=TRAIN_SZ):
    t, gh, gw = TOK[(key, sz)]; f = head(t[None].to(DEVICE), TRUNK.rope(gh, gw), gh, gw)[0]; return f.reshape(f.shape[0], -1).T
def pair_loss_full(head, p, variant):
    Fa, Fb = head_flat(head, p["a"]), head_flat(head, p["b"]); return margin_loss(Fa[p["fg"]], Fa[p["bg"]] if len(p["bg"]) else None, Fb, p["q"], variant)
def train_adapter(pairs, GF, epochs, seed, snap_eps, variant):
    torch.manual_seed(seed); ad = Adapter().to(DEVICE); opt = torch.optim.AdamW(ad.parameters(), lr=AD_LR, weight_decay=AD_WD); rng = np.random.default_rng(seed); snaps, hist = {}, []
    for ep in range(1, epochs + 1):
        ad.train(); order = rng.permutation(len(pairs)); tot = 0.0; opt.zero_grad()
        for i, j in enumerate(order):
            l = pair_loss_ad(ad, pairs[j], GF, variant); (l / AD_ACCUM).backward(); tot += float(l.item())
            if (i + 1) % AD_ACCUM == 0 or i == len(order) - 1: opt.step(); opt.zero_grad()
        hist.append(tot / len(order))
        if ep in snap_eps: snaps[ep] = {n: v.detach().clone().cpu() for n, v in ad.state_dict().items()}
    return snaps, hist
def train_head_full(init, pairs, epochs, seed, snap_eps, variant, stop_at=None):
    """Head completa (layer 21-24 + norm + refine) da init; EMA; schedule coseno calcolata su `epochs`, stop a `stop_at`. Snapshot = DELTA fp16 rispetto all'init (fp16 diretto cancellerebbe aggiornamenti piccoli)."""
    torch.manual_seed(seed); head = copy.deepcopy(HEADS[init])
    for p in head.parameters(): p.requires_grad_(True)
    base = {n: v.detach().clone() for n, v in HEADS[init].state_dict().items()}; ema = copy.deepcopy(head).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    ref = [p for n, p in head.named_parameters() if n.startswith("refine")]; blk = [p for n, p in head.named_parameters() if not n.startswith("refine")]
    opt = torch.optim.AdamW([{"params": blk, "lr": FH_LR_BLK[init]}, {"params": ref, "lr": FH_LR_REF[init]}], weight_decay=FH_WD)
    spe = math.ceil(len(pairs) / FH_ACCUM); total, warm = epochs * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * .5 * (1 + math.cos(math.pi * min(s, total) / total)))
    rng = np.random.default_rng(seed); last = min(stop_at or epochs, epochs); snaps, hist = {}, []
    for ep in range(1, last + 1):
        head.train(); order = rng.permutation(len(pairs)); tot = 0.0; opt.zero_grad()
        for i, j in enumerate(order):
            l = pair_loss_full(head, pairs[j], variant); (l / FH_ACCUM).backward(); tot += float(l.item())
            if (i + 1) % FH_ACCUM == 0 or i == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(head.parameters(), FH_CLIP); opt.step(); sched.step(); opt.zero_grad()
                with torch.no_grad():
                    for pe_, p_ in zip(ema.parameters(), head.parameters()): pe_.mul_(FH_EMA).add_(p_.detach(), alpha=1 - FH_EMA)
        hist.append(tot / len(order))
        if ep in snap_eps: snaps[ep] = {n: (v.detach() - base[n]).half().cpu() for n, v in ema.state_dict().items()}
    del opt, head, ema, base; torch.cuda.empty_cache(); return snaps, hist
def restore(kind, init, sd):
    if kind == "adapter": m = Adapter().to(DEVICE); m.load_state_dict(sd)
    else:
        m = copy.deepcopy(HEADS[init]); cur = HEADS[init].state_dict(); m.load_state_dict({n: cur[n].detach().cpu().float() + sd[n].float() for n in sd})
    return m.eval()
def make_fp(init, kind, model):
    if model is None or kind is None: return FP(head_name=init)
    return FP(head_name=init, adapter=model) if kind == "adapter" else FP(head=model)
@torch.no_grad()
def heldout_L(fp, keys, variant, sizes=(TRAIN_SZ,)):
    Ls = []
    for k in keys:
        d = DATA[k]; H = dense_heat_multi(d["S"], d["T"], d["MS"], k + "/S", k + "/T", sizes, (variant,), fp)[variant]; p = decode(H, int(d["MS"].sum()), DEC0); tc = gt_xy(k)
        Ls.append(math.exp(-math.hypot(p["cx"] - tc[0], p["cy"] - tc[1]) / LD))
    return np.array(Ls)
def pick_epoch(curves, exclude=None):
    """epoca (0 = nessun addestramento incluso) che massimizza la L media sui fold ≠ exclude."""
    eps = sorted(next(iter(curves.values())).keys()); m = {e: np.mean(np.concatenate([curves[g][e] for g in curves if g != exclude])) for e in eps}; return max(m, key=m.get), m

# --- sanity sull'addestramento (3 esempi) ---
if any(ARM[a][0] for a in ARMS):
    h0 = ARM[[a for a in ARMS if ARM[a][0]][0]][1]; _pairs3 = [p for p in build_pairs(TRAIN_KEYS[:3], h0)]
    with torch.no_grad(): _ad = Adapter().to(DEVICE).eval(); _fp = FP(head_name=h0, adapter=_ad); _fp0 = FP(head_name=h0); _k = TRAIN_KEYS[0]
    e_id = float((to_np(_fp.get(DATA[_k]["S"], 512, _k + "/S")) - to_np(_fp0.get(DATA[_k]["S"], 512, _k + "/S"))).__abs__().max())
    print(f"[CHECK] adapter a inizializzazione = identità: max|Δfeature|={e_id:.2e} → " + ("OK" if e_id < 1e-3 else "ATTENZIONE"))
    if any(ARM[a][0] == "adapter" for a in ARMS):
        _GF = make_GF(h0); _, hh = train_adapter(_pairs3, _GF, 25, 0, (), SIG[h0]["variant"]); del _GF; print(f"[CHECK] adapter: perdita su 3 esempi {hh[0]:.3f} → {hh[-1]:.3f} → " + ("OK" if hh[-1] < .85 * hh[0] else "ATTENZIONE: cala poco"))
    if any(ARM[a][0] == "full" for a in ARMS):
        _, hh = train_head_full(h0, _pairs3, 6, 0, (), SIG[h0]["variant"]); print(f"[CHECK] testa completa: perdita su 3 esempi {hh[0]:.3f} → {hh[-1]:.3f} → " + ("OK" if hh[-1] < .95 * hh[0] else "ATTENZIONE: cala poco (LR troppo basso per questo test o problema)"))

# %% [6] esecuzione dei bracci (CV a 5 fold identici, scelta nested dell'epoca, pipeline completa OOF)
RESULTS = {}
def run_arm(arm):
    fn = f"{OUT_DIR}/arms/arm{arm}.pkl"
    if RESUME and os.path.exists(fn): print(f"[arm {arm}] caricato da {fn}"); return pickle.load(open(fn, "rb"))
    kind, init = ARM[arm]; sig = SIG[init]; R = dict(arm=arm, kind=kind, init=init, sig=str(sig)); t0 = time.time()
    if kind is None:
        if arm == 1 and not sig["changed"]: R["H"] = {k: v["H"] for k, v in BASE_V.items()}
        else: fp = FP(head_name=init); R["H"] = {k: v["H"] for k, v in run_pipeline(TRAIN_KEYS, lambda k: fp, sig, True, f"arm {arm}").items()}
        R["E_star"], R["curves"], R["E_fold"] = None, None, None
    else:
        pairs_all = build_pairs(TRAIN_KEYS, "V"); snap_eps = AD_SNAP if kind == "adapter" else FH_SNAP; GF = make_GF(init) if kind == "adapter" else None; curves, SN = {}, {}
        for f in range(N_FOLDS):
            trs = {k for k in TRAIN_KEYS if FOLD[k] != f}; te_k = FOLD_KEYS[f]; pr = [p for p in pairs_all if p["ex"] in trs]
            if kind == "adapter": SN[f], hist = train_adapter(pr, GF, AD_EPOCHS, SEED + f, snap_eps, sig["variant"])
            else: SN[f], hist = train_head_full(init, pr, FH_EPOCHS, SEED + f, snap_eps, sig["variant"])
            curves[f] = {0: heldout_L(make_fp(init, kind, None), te_k, sig["variant"])}
            for ep, sd in SN[f].items(): curves[f][ep] = heldout_L(make_fp(init, kind, restore(kind, init, sd)), te_k, sig["variant"])
            print(f"[arm {arm}] fold {f}: perdita {hist[0]:.2f}→{hist[-1]:.2f} | L proxy: " + " ".join(f"{ep}:{curves[f][ep].mean():.3f}" for ep in sorted(curves[f])))
        E_star, mcurve = pick_epoch(curves); E_fold = {f: pick_epoch(curves, exclude=f)[0] for f in range(N_FOLDS)}
        print(f"[arm {arm}] curva media L proxy: " + " | ".join(f"ep{e}:{v:.3f}" for e, v in mcurve.items()) + f" → E*={E_star}; epoche nested per fold: {E_fold}")
        HH = {}
        for f in range(N_FOLDS):
            ef = E_fold[f]; model = None if ef == 0 else restore(kind, init, SN[f][ef]); fp = make_fp(init, kind, model)
            HH.update({k: v["H"] for k, v in run_pipeline(FOLD_KEYS[f], lambda k: fp, sig, True, f"arm {arm} fold {f}").items()}); del model, fp; torch.cuda.empty_cache()
        R.update(H=HH, E_star=int(E_star), E_fold={int(f): int(e) for f, e in E_fold.items()}, curves={int(f): {int(e): v for e, v in c.items()} for f, c in curves.items()}, mean_curve={int(e): float(v) for e, v in mcurve.items()})
        del SN, GF, pairs_all; torch.cuda.empty_cache()
    R["time_s"] = time.time() - t0; pickle.dump(R, open(fn, "wb")); return R
for arm in ARMS:
    P() if False else None; RESULTS[arm] = run_arm(arm); print(f"[arm {arm}] {ARM_NAME[arm]} fatto in {RESULTS[arm]['time_s']:.0f}s")

# %% [7] confronto: tabella, confronti appaiati pre-dichiarati, curve
EV = {a: eval_preds(decode_H(RESULTS[a]["H"], DEC0)) for a in ARMS}; SM = {a: summ(EV[a]) for a in ARMS}
P(); P("=== [C] BRACCI (train, OOF, pipeline completa 2 scale + zoom, decoder default) ===")
tab = pd.DataFrame({f"{a} {ARM_NAME[a]}": dict(L=SM[a]["L"], IoU=SM[a]["IoU"], med_px=SM[a]["med_px"], le10=SM[a]["le10"], le25=SM[a]["le25"], le50=SM[a]["le50"], E_star=RESULTS[a]["E_star"]) for a in ARMS}).T
P(tab.round(3).to_string())
P(f"[CHECK] braccio 1 = baseline v2: L={SM[1]['L']:.3f} vs {REF['L']:.3f} → " + ("OK" if abs(SM[1]["L"] - REF["L"]) <= .01 else "ATTENZIONE"))
if 4 in ARMS: P(f"[CHECK] braccio 4 ≠ braccio 1: max|L4−L1| per esempio = {np.abs(EV[4].L.values - EV[1].L.reindex(EV[4].index).values).max():.3f} (se ≈0 la cache di P potrebbe essere quella di V)")
COMPS = [("C1 effetto pretraining zero-shot", 4, 1), ("C2 sblocco layer su part_2 (da V)", 3, 1), ("C3 pretraining a parità di fine-tuning pesante", 6, 3), ("C4 pretraining a parità di adapter", 5, 2),
         ("C5 adapter su P", 5, 4), ("C6 fine-tuning pesante su P", 6, 4), ("C7 P+testa completa vs V+adapter", 6, 2), ("C8 testa completa vs adapter su V", 3, 2), ("C9 V+adapter vs baseline", 2, 1)]
P(); P("confronti appaiati (A − B; IC95 bootstrap sugli esempi):")
for name, a, b in COMPS:
    if a in ARMS and b in ARMS: P(f"  {name:<48} [{a} − {b}]  dL={fmt(paired_boot(EV[a].L, EV[b].L.reindex(EV[a].index)))} | dIoU={fmt(paired_boot(EV[a].iou, EV[b].iou.reindex(EV[a].index)))}")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5)); xs = np.arange(len(ARMS)); ms_ = [SM[a]["L"] for a in ARMS]; ci = [paired_boot(EV[a].L, np.zeros(len(EV[a])))[1:] for a in ARMS]
ax[0].bar(xs, ms_, color=["tab:gray" if ARM[a][0] is None else "tab:blue" if ARM[a][0] == "adapter" else "tab:orange" for a in ARMS]); ax[0].errorbar(xs, ms_, yerr=[np.array(ms_) - [c[0] for c in ci], [c[1] for c in ci] - np.array(ms_)], fmt="none", c="k", capsize=4)
ax[0].set_xticks(xs); ax[0].set_xticklabels([f"{a}\n{ARM_NAME[a]}" for a in ARMS], fontsize=7); ax[0].set_ylim(min(ms_) - .1, max(ms_) + .06); ax[0].set_title("L OOF per braccio (barre: IC95 della media)")
for a in ARMS:
    if RESULTS[a]["curves"]: mc = RESULTS[a]["mean_curve"]; ax[1].plot(list(mc), list(mc.values()), "o-", label=f"{a} {ARM_NAME[a]}")
ax[1].set_xlabel("epoca (0 = nessun addestramento)"); ax[1].set_ylabel("L proxy OOF (1 scala, no zoom)"); ax[1].legend(fontsize=7); ax[1].set_title("curve per epoca (adapter e testa completa)"); savefig("C_bracci")

# %% [8] scelta del braccio migliore (regola pre-dichiarata) e del decoder (nested CV)
ref_arm = 2 if (2 in ARMS and paired_boot(EV[2].L, EV[1].L.reindex(EV[2].index))[1] > 0) else 1
best_arm = max(ARMS, key=lambda a: SM[a]["L"]); chosen = best_arm if (best_arm == ref_arm or paired_boot(EV[best_arm].L, EV[ref_arm].L.reindex(EV[best_arm].index))[1] > 0) else ref_arm
P(); P("=== [D] SCELTA DEL BRACCIO ===")
P(f"riferimento: braccio {ref_arm} ({ARM_NAME[ref_arm]}) · migliore per L: braccio {best_arm} ({ARM_NAME[best_arm]}, L={SM[best_arm]['L']:.3f})")
P(f"→ braccio scelto: {chosen} ({ARM_NAME[chosen]}). Regola: si adotta il migliore solo se batte il riferimento con IC95 > 0 (altrimenti si resta sul riferimento).")
Hc = RESULTS[chosen]["H"]; DEC_GRID = [dict(ratio=r, sigma=s, gamma=g) for r in (.85, 1., 1.2) for s in (2., 4.) for g in (0., .15)]; I0 = DEC_GRID.index(dict(ratio=1., sigma=2., gamma=0.))
Lm_D, Im_D = np.zeros((len(DEC_GRID), len(TRAIN_KEYS))), np.zeros((len(DEC_GRID), len(TRAIN_KEYS)))
for j, k in enumerate(tqdm(TRAIN_KEYS, desc="decoder", leave=False)):
    H = Hc[k]; area = int(DATA[k]["MS"].sum()); cache = {s: ndi.gaussian_filter(H, s) for s in (2., 4.)}; tc = gt_xy(k)
    for i, c in enumerate(DEC_GRID): p = decode(H, area, c, cache); Lm_D[i, j] = math.exp(-math.hypot(p["cx"] - tc[0], p["cy"] - tc[1]) / LD); Im_D[i, j] = iou(p["mask"], DATA[k]["MT"])
oof_D, ch_D = nested_cv(Lm_D); best_D = int(Lm_D.mean(1).argmax()); d_oof = paired_boot(oof_D, Lm_D[I0]); d_in = paired_boot(Lm_D[best_D], Lm_D[I0])
P(f"decoder: default L={Lm_D[I0].mean():.3f} IoU={Im_D[I0].mean():.3f} | migliore in campione {cfg_name(DEC_GRID[best_D])} L={Lm_D[best_D].mean():.3f} ({fmt(d_in)}, ottimistico: {len(DEC_GRID)} scelte) | nested CV: L={oof_D.mean():.3f} → {fmt(d_oof)}")
FINAL_DEC = DEC_GRID[best_D] if d_oof[1] > 0 else DEC0; P(f"→ decoder finale: {cfg_name(FINAL_DEC)}" + ("" if d_oof[1] > 0 else "  (default: nessun guadagno fuori campione)"))

# %% [9] salvataggio: maschere + centroidi OOF di ogni braccio (train) con il decoder finale
def save_train_arm(a):
    PR = decode_H(RESULTS[a]["H"], FINAL_DEC); ev = eval_preds(PR); ids = [k.split("/")[1] for k in ev.index]
    pd.DataFrame(dict(id=ids, x=[PR[k]["cx"] for k in ev.index], y=[PR[k]["cy"] for k in ev.index], gt_x=[gt_xy(k)[0] for k in ev.index], gt_y=[gt_xy(k)[1] for k in ev.index], dist=ev.dist.values, L=ev.L.values, iou=ev.iou.values)).to_csv(f"{OUT_DIR}/arms/arm{a}_train_oof_centroids.csv", index=False)
    np.savez_compressed(f"{OUT_DIR}/arms/arm{a}_train_oof_masks.npz", **{i: PR[k]["mask"] for i, k in zip(ids, ev.index)}); return PR, ev
PRED_TR, EV_TR = {}, {}
for a in ARMS: PRED_TR[a], EV_TR[a] = save_train_arm(a)
S_F = summ(EV_TR[chosen]); dF = paired_boot(EV_TR[chosen].L, EV_TR[1].L.reindex(EV_TR[chosen].index)); dFi = paired_boot(EV_TR[chosen].iou, EV_TR[1].iou.reindex(EV_TR[chosen].index))
P(); P("=== [E] FINALE (train, OOF; decoder scelto in nested CV) ===")
P(f"braccio {chosen} ({ARM_NAME[chosen]}): L={S_F['L']:.3f} med={S_F['med_px']:.1f}px <=10/25/50 = {S_F['le10']:.2f}/{S_F['le25']:.2f}/{S_F['le50']:.2f} IoU={S_F['IoU']:.3f} | baseline: L={SM[1]['L']:.3f}"); P(f"  vs baseline: dL={fmt(dF)} | dIoU={fmt(dFi)}")
gt_ = np.array([gt_xy(k) for k in TRAIN_KEYS]); pr_ = np.array([[PRED_TR[chosen][k]["cx"], PRED_TR[chosen][k]["cy"]] for k in TRAIN_KEYS]); ms_c = DF.loc[TRAIN_KEYS, ["MS_cx", "MS_cy"]].to_numpy(); err_ = np.hypot(*(pr_ - gt_).T); fl = err_ > 25
P(f"fallimenti (d>25px): {int(fl.sum())}/{len(fl)} | di cui vicini alla posizione di MS (copia): {np.mean(np.hypot(*(pr_ - ms_c).T)[fl] <= 25) if fl.any() else 0:.0%}")
ks_w = EV_TR[chosen].sort_values("dist", ascending=False).index[:N_WORST].tolist(); fig, ax = plt.subplots(len(ks_w), 3, figsize=(10, 3.3 * len(ks_w))); ax = np.atleast_2d(ax)
for r, k in enumerate(ks_w):
    d, p = DATA[k], PRED_TR[chosen][k]; tc = gt_xy(k); ax[r, 0].imshow(overlay(d["S"], d["MS"])); ax[r, 0].set_title(f"S+MS {k}", fontsize=8); ax[r, 1].imshow(overlay(d["T"], d["MT"], (0, 255, 0))); ax[r, 1].plot(*tc, "g+", ms=14, mew=3); ax[r, 1].set_title("T+MT (verità)", fontsize=8)
    ax[r, 2].imshow(d["T"]); ax[r, 2].imshow(np.clip(p["H"], -2, None), cmap="jet", alpha=.4); ax[r, 2].contour(p["mask"].astype(float), [.5], colors="r"); ax[r, 2].contour(d["MT"].astype(float), [.5], colors="lime"); ax[r, 2].plot(p["cx"], p["cy"], "rx", ms=12, mew=3); ax[r, 2].set_title(f"dist={EV_TR[chosen].loc[k, 'dist']:.0f}px L={EV_TR[chosen].loc[k, 'L']:.2f}", fontsize=8)
    for a_ in ax[r]: a_.axis("off")
plt.suptitle(f"Braccio {chosen}: casi peggiori (train OOF)", y=1.0); savefig("E_worst")

# %% [10] modello finale su TUTTO il train (E* epoche) e predizione test (maschere + centroidi)
def fit_final(arm):
    kind, init = ARM[arm]; R = RESULTS[arm]
    if kind is None or R["E_star"] == 0: return make_fp(init, None, None)
    E = R["E_star"]; pairs = build_pairs(TRAIN_KEYS, "V"); var = SIG[init]["variant"]
    if kind == "adapter": GF = make_GF(init); snaps, hh = train_adapter(pairs, GF, E, SEED + 99, (E,), var); del GF
    else: snaps, hh = train_head_full(init, pairs, FH_EPOCHS, SEED + 99, (E,), var, stop_at=E)
    model = restore(kind, init, snaps[E]); torch.save(model.state_dict(), f"{OUT_DIR}/final_arm{arm}_{kind}.pt"); P(f"[arm {arm}] modello finale riaddestrato su tutto il train ({E} epoche, perdita finale {hh[-1]:.3f}); salvato final_arm{arm}_{kind}.pt"); torch.cuda.empty_cache(); return make_fp(init, kind, model)
def predict_test(arm, tag):
    fp = fit_final(arm); HT = run_pipeline(TEST_KEYS, lambda k: fp, SIG[ARM[arm][1]], True, f"test arm {arm}"); PT = decode_H({k: v["H"] for k, v in HT.items()}, FINAL_DEC); ids = [k.split("/")[1] for k in TEST_KEYS if k in PT]
    pd.DataFrame(dict(id=ids, x=[PT[f"test/{i}"]["cx"] for i in ids], y=[PT[f"test/{i}"]["cy"] for i in ids])).to_csv(f"{OUT_DIR}/{tag}_centroids.csv", index=False)
    np.savez_compressed(f"{OUT_DIR}/{tag}_masks.npz", **{i: PT[f"test/{i}"]["mask"] for i in ids}); return PT
PT_BY_ARM = {}
for a in (ARMS if TEST_ALL_ARMS else (chosen,)): PT_BY_ARM[a] = predict_test(a, f"arms/arm{a}_test" if a != chosen else "loc_test")
PT = PT_BY_ARM[chosen]; miss = [k for k in TEST_KEYS if k not in PT]; xs_ = np.array([PT[k]["cx"] for k in PT]); ys_ = np.array([PT[k]["cy"] for k in PT])
P(f"[CHECK] test: {len(PT)}/{len(TEST_KEYS)} predizioni, coordinate in [0,255]: {bool((xs_ >= 0).all() and (xs_ <= 255).all() and (ys_ >= 0).all() and (ys_ <= 255).all())}, mancanti: {miss}")

# %% [11] submission: CSV con colonne id,x,y,image
def encode_png(image): buffer = io.BytesIO(); image.convert("RGB").save(buffer, format="PNG"); return base64.b64encode(buffer.getvalue()).decode("ascii")
def image_for(k):
    if IMAGE_MODE == "T": return DATA[k]["T"]          # NESSUN editing: target originale (questo notebook localizza soltanto)
    raise ValueError(f"IMAGE_MODE non supportato: {IMAGE_MODE}")
rows_sub = [dict(id=k.split("/")[1], x=float(PT[k]["cx"]), y=float(PT[k]["cy"]), image=encode_png(image_for(k))) for k in sorted(TEST_KEYS)]
sub_df = pd.DataFrame(rows_sub, columns=["id", "x", "y", "image"]); sub_df.to_csv(f"{OUT_DIR}/submission.csv", index=False)
chk = pd.read_csv(f"{OUT_DIR}/submission.csv"); _im = Image.open(io.BytesIO(base64.b64decode(chk.image.iloc[0]))); assert list(chk.columns) == ["id", "x", "y", "image"] and len(chk) == 99 and chk.id.is_unique and _im.size == (256, 256) and _im.mode == "RGB"
assert set(chk.id) == {k.split("/")[1] for k in TEST_KEYS} and not any(i.startswith("train") for i in chk.id) and not chk.image.str.startswith("data:").any()
P(f"[CHECK] submission.csv: {len(chk)} righe, colonne {list(chk.columns)}, id unici, PNG 256×256 RGB, nessun prefisso data-URL → OK" + (" | ATTENZIONE: colonna image = T originale (nessun editing)" if IMAGE_MODE == "T" else ""))

# %% [12] riepilogo (da incollare)
P(); P("=== [F] SALVATI ===")
P(f"{OUT_DIR}: submission.csv (id,x,y,image), loc_test_centroids.csv, loc_test_masks.npz, arms/arm*_train_oof_centroids.csv, arms/arm*_train_oof_masks.npz, arms/arm*.pkl" + (f", final_arm{chosen}_*.pt" if ARM[chosen][0] else "") + ", loc_summary.txt, figs/")
FINAL = [f"##### RIEPILOGO_LOC v3 ##### device={DEVICE} sizes={SIZES} arms={ARMS} chosen={chosen}({ARM_NAME[chosen]}) n_train={len(TRAIN_KEYS)} n_test={len(TEST_KEYS)} image_mode={IMAGE_MODE}"] + OUT + ["##### FINE #####"]
print("\n\n" + "\n".join(FINAL)); open(f"{OUT_DIR}/loc_summary.txt", "w").write("\n".join(FINAL))