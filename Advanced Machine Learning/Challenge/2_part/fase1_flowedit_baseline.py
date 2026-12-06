# %% [markdown]
# # Fase 1 — Baseline testuale con FlowEdit (SD3) su 25 esempi di train
#
# **Domanda a cui risponde:** con il solo testo (output del notebook 1) quanto vale E, e quanto si guadagna regolando n_max, CFG e compositing?
#
# Da P0 sappiamo: SD3 gira (21 s/edit, 5.3 GiB), l'identità regge (55.8 dB), il compositing porta B a ≈1 (B grezzo ≈0.4), E_caso ≈ 0.046, e con testi generici E ≈ 0.09. FLUX non si è caricato (manca `bitsandbytes`): qui lo lascio fuori.
#
# **Passi**
# 1. Strategie di testo (stessi 25 esempi, parametri del paper): A (tgt_A composto dal VLM), A0 (segnaposto), B (src=cap_S → tar=cap_Sp applicato a T), W (controllo: edit di un altro esempio).
# 2. Tuning sulla strategia migliore: n_max, CFG obiettivo (una variabile alla volta; non è una ricerca a griglia).
# 3. Compositing (gratis, post-hoc): allargamento, sfumatura e robustezza a una maschera sbagliata (simula L≈0.76 e 0.5).
# 4. Varianza sul seme: quanto vale scegliere il migliore fra 3 semi (oracolo) → dice quanto può dare la Fase 2 (scelta a ciclo chiuso).
#
# Regole di onestà: 25 esempi sono pochi → confronti appaiati con IC95 bootstrap; E e B sono calcolati con la maschera VERA di T (limite superiore: nel test useremo quella predetta).
#
# Incollami il blocco `##### RIEPILOGO_P1 ... ##### FINE` e gli eventuali errori. Tempo stimato: 1.5–2 h su T4 (le immagini sono in cache su disco: se la sessione cade, rilancia e riprende).

# %%
import os, sys, json, math, re, time, copy, gc, warnings, subprocess, traceback, fnmatch, shutil
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
import torch, torch.nn.functional as TF
warnings.filterwarnings("ignore")

# ============================ CONFIG ============================
DATA_DIR = os.environ.get("AML_DATA", "/kaggle/input/datasets/lorenzoarcioni/part-2")
OUT_DIR  = os.environ.get("AML_OUT", "/kaggle/working")
SPEC_CSV = os.environ.get("AML_SPEC", "")                  # und_spec.csv del notebook 1 (OBBLIGATORIO per significato: senza, si ferma)
SD3_DIR  = os.environ.get("AML_SD3", "")
CLIP_ID  = "openai/clip-vit-base-patch32"
HF_SD3   = "stabilityai/stable-diffusion-3-medium-diffusers"
HF_ROOT  = os.environ.get("AML_HF_DIR", "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp/hf_models")
N_EX     = int(os.environ.get("AML_NEX", "25"))            # esempi di train (scelti a quantili di |Δ_S|)
GEN_SIDE = 512
BASE     = dict(T_steps=50, n_max=33, g_src=3.5, g_tar=13.5)   # paper SD3
NMAX_GRID = (28, 40, 45)                                   # oltre a 33
GTAR_GRID = (8.0, 20.0)                                    # oltre a 13.5
DIL_GRID, FEA_GRID = (0, 2, 5, 10), (0.0, 1.0, 3.0)
SHIFTS = (0, 10, 25)                                       # px di spostamento della maschera di compositing (L≈1, 0.76, 0.50)
N_SEED_EX, SEEDS = 8, (0, 1, 2)
E_CASO = 0.046                                             # pavimento del caso misurato in P0
L_LOC = 0.775                                              # L della localizzazione (per la stima del punteggio)
CROP_MARGIN, GRAY, SEED = 0.1, 128, 0
# ================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"; assert DEVICE == "cuda", "serve la GPU"
CACHE = Path(OUT_DIR) / "p1_cache"; CACHE.mkdir(parents=True, exist_ok=True); os.makedirs(f"{OUT_DIR}/figs", exist_ok=True)
OUT, RES = [], {}
def P(s=""): OUT.append(str(s)); print(s)
def savefig(n): plt.tight_layout(); plt.savefig(f"{OUT_DIR}/figs/{n}.png", dpi=110, bbox_inches="tight"); plt.show()
np.random.seed(SEED); torch.manual_seed(SEED)
print("GPU:", torch.cuda.get_device_name(0))

# %% [markdown]
# ## 1. Dati, metrica (identica a P0) e utilità

# %%
def find_split(name):
    c = [p for p in Path(DATA_DIR).rglob(name) if p.is_dir() and any(p.glob("example_*"))]; assert c; return sorted(c, key=lambda p: len(p.parts))[0]
DATA = {}
for ex in sorted(find_split("train").glob("example_*")):
    DATA[f"train/{ex.name}"] = dict(S=Image.open(ex/"S.png").convert("RGB"), Sp=Image.open(ex/"Sp.png").convert("RGB"), T=Image.open(ex/"T.png").convert("RGB"),
        MS=np.array(Image.open(ex/"MS.png").convert("L")) > 127, MT=np.array(Image.open(ex/"MT.png").convert("L")) > 127)
KEYS = list(DATA); print("train:", len(KEYS))

def masked_crop(img, m, margin=CROP_MARGIN, minsz=32, gray=GRAY):
    a = np.asarray(img).copy(); a[~m] = gray
    if not m.any(): return Image.fromarray(a)
    ys, xs = np.nonzero(m); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pw, ph = max(minsz - (x1 - x0), 0) / 2 + margin * (x1 - x0), max(minsz - (y1 - y0), 0) / 2 + margin * (y1 - y0)
    c = Image.fromarray(a).crop((int(max(0, x0 - pw)), int(max(0, y0 - ph)), int(min(img.width, x1 + pw)), int(min(img.height, y1 + ph)))); w, h = c.size; s = max(w, h)
    cv = Image.new("RGB", (s, s), (gray,) * 3); cv.paste(c, ((s - w) // 2, (s - h) // 2)); return cv

from transformers import CLIPModel, CLIPProcessor
CLIP = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE).eval(); CLIPP = CLIPProcessor.from_pretrained(CLIP_ID)
@torch.no_grad()
def clip_img(imgs, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        x = CLIPP(images=imgs[i:i + bs], return_tensors="pt")["pixel_values"].to(DEVICE); f = CLIP.get_image_features(pixel_values=x); f = f if isinstance(f, torch.Tensor) else f.pooler_output
        out.append(TF.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out).numpy()
try: import lpips
except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips"], check=False); import lpips
LP = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval()

# Δ_S e embedding di S/T precalcolati (E richiede solo 2 immagini nuove per edit: T' e T sono già note)
_fS = clip_img([masked_crop(DATA[k]["S"], DATA[k]["MS"]) for k in KEYS]); _fSp = clip_img([masked_crop(DATA[k]["Sp"], DATA[k]["MS"]) for k in KEYS]); _fT = clip_img([masked_crop(DATA[k]["T"], DATA[k]["MT"]) for k in KEYS])
DS = {k: _fSp[i] - _fS[i] for i, k in enumerate(KEYS)}; FT = {k: _fT[i] for i, k in enumerate(KEYS)}; NS = {k: float(np.linalg.norm(DS[k])) for k in KEYS}
def E_fast(k, Tp):
    fTp = clip_img([masked_crop(Tp, DATA[k]["MT"])])[0]; dT = fTp - FT[k]; nT = float(np.linalg.norm(dT)); nS = NS[k]
    if nS <= 1e-6 or nT <= 1e-6: return 0.0, 0.0, 0.0
    c = float(DS[k] @ dT / (nS * nT)); r = nT / nS; return max(0., c) * min(1., r), c, r
def B_score(T, Tp, MT, tol=3):
    near = ndi.binary_dilation(MT, iterations=tol); a = np.asarray(T).astype(np.float32); b = np.asarray(Tp).astype(np.float32); c = np.where(near[..., None], a, b)
    t = lambda x: (torch.from_numpy(x).permute(2, 0, 1)[None] / 127.5 - 1).to(DEVICE)
    with torch.no_grad(): D = float(LP(t(a), t(c)).mean())
    return math.exp(-D / 0.1), D
def composite(T, Tp, mask, dil=2, feather=1.0):
    m = ndi.binary_dilation(mask, iterations=dil) if dil > 0 else mask; w = np.clip(ndi.gaussian_filter(m.astype(np.float32), feather) if feather > 0 else m.astype(np.float32), 0, 1)[..., None]
    a, b = np.asarray(T).astype(np.float32), np.asarray(Tp).astype(np.float32); return Image.fromarray(np.clip(a * (1 - w) + b * w, 0, 255).astype(np.uint8))
def shift_mask(m, dx, dy): return np.roll(np.roll(m, dy, 0), dx, 1) if (dx or dy) else m
def eval_img(k, Tp, dil=2, feather=1.0, mask=None, raw=False):
    """E e B con la maschera VERA (come la metrica); `mask` = maschera usata per il compositing (default: vera)."""
    d = DATA[k]; im = Tp if raw else composite(d["T"], Tp, d["MT"] if mask is None else mask, dil, feather); e, c, r = E_fast(k, im); b, D = B_score(d["T"], im, d["MT"]); return dict(E=e, cos=c, ratio=r, B=b)
def paired_boot(a, b, n=4000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float); m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1); lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), ("MIGLIORA" if lo > 0 else "PEGGIORA" if hi < 0 else "NON DISTINGUIBILE")
def fmt(t): return f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}] → {t[3]}"

# %% [markdown]
# ## 2. Testi (da und_spec.csv) e scelta dei 25 esempi
# Gli esempi sono presi a quantili equispaziati di |Δ_S| (edit piccoli, medi, grandi), così la media non dipende da un tipo di edit solo.

# %%
cands = [SPEC_CSV, f"{OUT_DIR}/und_spec.csv"] + ([str(p) for p in Path("/kaggle/input").rglob("und_spec.csv")] if Path("/kaggle/input").exists() else [])
SPEC = {}
for c_ in cands:
    if c_ and os.path.exists(c_): SPEC = {r["id"]: r for r in pd.read_csv(c_).fillna("").to_dict("records")}; print("und_spec letto da", c_, "| righe", len(SPEC)); break
assert SPEC, "und_spec.csv non trovato: caricalo come input Kaggle (output del notebook 1) o imposta AML_SPEC"
order = sorted(KEYS, key=lambda k: NS[k]); SEL = [order[i] for i in np.linspace(0, len(order) - 1, N_EX).round().astype(int)]
SEL = [k for k in SEL if SPEC.get(k, {}).get("cap_T") and SPEC[k].get("tgt_A")]; print("esempi selezionati:", len(SEL))
def texts(k, strat):
    s = SPEC[k]
    if strat == "A":  return s["cap_T"], s["tgt_A"]
    if strat == "A0": return s["cap_T"], s["tgt_A0"]
    if strat == "B":  return s["cap_S"], s["cap_Sp"]                      # la differenza S→Sp passa direttamente come coppia di testi
    if strat == "W":                                                      # controllo: edit di un altro esempio sulla stessa T
        o = SPEC[SEL[(SEL.index(k) + 7) % len(SEL)]]; return s["cap_T"], f"{s['cap_T']}, with the {s['region']} {o['after']}"
    raise ValueError(strat)
for k in SEL[:3]:
    print(k, f"|Δ_S|={NS[k]:.2f}"); [print(f"   {st:2s}: {texts(k, st)[0][:70]!r} → {texts(k, st)[1][:70]!r}") for st in ("A", "B", "W")]

# %% [markdown]
# ## 3. SD3 (stesso codice di P0)

# %%
def hf_token():
    t = os.environ.get("HF_TOKEN")
    if not t:
        from kaggle_secrets import UserSecretsClient; t = UserSecretsClient().get_secret("HF_TOKEN")
    return t
def find_sd3():
    if SD3_DIR and (Path(SD3_DIR) / "model_index.json").exists(): return SD3_DIR
    if (Path(HF_ROOT) / "sd3" / "model_index.json").exists(): return f"{HF_ROOT}/sd3"
    for p in (Path("/kaggle/input").rglob("model_index.json") if Path("/kaggle/input").exists() else []):
        if any(h in str(p.parent).lower() for h in ("stable-diffusion-3", "sd3")): return str(p.parent)
    return ""
SD3_PATH = find_sd3()
if not SD3_PATH:
    from huggingface_hub import snapshot_download
    t0 = time.time(); SD3_PATH = snapshot_download(HF_SD3, local_dir=f"{HF_ROOT}/sd3", token=hf_token(), ignore_patterns=["*.md", ".gitattributes", "*.jpg", "*.png", "*.jpeg"], max_workers=8); print(f"SD3 scaricato in {(time.time()-t0)/60:.1f} min")
from diffusers import StableDiffusion3Pipeline
PIPE3 = StableDiffusion3Pipeline.from_pretrained(SD3_PATH, torch_dtype=torch.float16); PIPE3.set_progress_bar_config(disable=True)
def _dev(mods, dev):
    for m in mods:
        if m is not None: m.to(dev)
    torch.cuda.empty_cache()
_dev([PIPE3.text_encoder, PIPE3.text_encoder_2, PIPE3.text_encoder_3], "cpu"); _dev([PIPE3.transformer, PIPE3.vae], DEVICE)
print("SD3 pronto | GPU", f"{torch.cuda.memory_allocated()/2**30:.1f} GiB")

def flowedit_core(x0, sigmas, n_max, v_fn, noise_fn, n_avg=1):
    T = len(sigmas) - 1; z = x0 * 1.0
    for i in range(T):
        if T - i > n_max: continue
        t_i, t_n = float(sigmas[i]), float(sigmas[i + 1]); V = 0
        for _ in range(n_avg):
            zs = (1 - t_i) * x0 + t_i * noise_fn(); zt = z + zs - x0; vs, vt = v_fn(i, zs, zt); V = V + (vt - vs) / n_avg
        z = z + (t_n - t_i) * V
    return z
EMB3 = {}
@torch.no_grad()
def sd3_encode(prompts):
    new = [p for p in dict.fromkeys(prompts) if p not in EMB3]
    if not new: return
    _dev([PIPE3.transformer, PIPE3.vae], "cpu"); _dev([PIPE3.text_encoder, PIPE3.text_encoder_2, PIPE3.text_encoder_3], DEVICE)
    for p in new:
        pe, npe, pp, npp = PIPE3.encode_prompt(prompt=p, prompt_2=None, prompt_3=None, device=DEVICE, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt="")
        EMB3[p] = tuple(x.half() for x in (pe, npe, pp, npp))
    _dev([PIPE3.text_encoder, PIPE3.text_encoder_2, PIPE3.text_encoder_3], "cpu"); _dev([PIPE3.transformer, PIPE3.vae], DEVICE)
@torch.no_grad()
def enc_img(img):
    x = PIPE3.image_processor.preprocess(img.resize((GEN_SIDE,) * 2, Image.LANCZOS), height=GEN_SIDE, width=GEN_SIDE).to(DEVICE, torch.float16)
    return (PIPE3.vae.encode(x).latent_dist.mode().float() - PIPE3.vae.config.shift_factor) * PIPE3.vae.config.scaling_factor
@torch.no_grad()
def dec(z):
    z = z / PIPE3.vae.config.scaling_factor + PIPE3.vae.config.shift_factor
    return PIPE3.image_processor.postprocess(PIPE3.vae.decode(z.half(), return_dict=False)[0], output_type="pil")[0].resize((256, 256), Image.LANCZOS)
@torch.no_grad()
def flowedit(x0, src, tar, T_steps=50, n_max=33, g_src=3.5, g_tar=13.5, seed=0):
    sched = copy.deepcopy(PIPE3.scheduler); sched.set_timesteps(T_steps, device=DEVICE); ts, sg = sched.timesteps, sched.sigmas.float().cpu().numpy()
    pe_s, npe_s, pp_s, npp_s = EMB3[src]; pe_t, npe_t, pp_t, npp_t = EMB3[tar]; pe, pp = torch.cat([npe_s, pe_s, npe_t, pe_t]), torch.cat([npp_s, pp_s, npp_t, pp_t]); g = torch.Generator(device=DEVICE).manual_seed(seed)
    def v_fn(i, zs, zt):
        v = PIPE3.transformer(hidden_states=torch.cat([zs, zs, zt, zt]).half(), timestep=ts[i].expand(4), encoder_hidden_states=pe, pooled_projections=pp, return_dict=False)[0].float()
        a, b, c, d = v.chunk(4); return a + g_src * (b - a), c + g_tar * (d - c)
    return flowedit_core(x0, sg, n_max, v_fn, lambda: torch.randn(x0.shape, generator=g, device=DEVICE, dtype=torch.float32))

# --- cache su disco: un PNG per (config, esempio, seme) ---
X0 = {}
def run(k, strat, n_max=33, g_tar=13.5, g_src=3.5, seed=0):
    tag = f"{strat}_n{n_max}_gt{g_tar:g}_gs{g_src:g}_s{seed}"; f = CACHE / tag / f"{k.split('/')[1]}.png"
    if f.exists(): return Image.open(f).convert("RGB"), 0.0
    src, tar = texts(k, strat); sd3_encode([src, tar]); torch.cuda.synchronize(); t0 = time.time()
    if k not in X0: X0[k] = enc_img(DATA[k]["T"])
    im = dec(flowedit(X0[k], src, tar, n_max=n_max, g_tar=g_tar, g_src=g_src, seed=seed)); torch.cuda.synchronize(); f.parent.mkdir(exist_ok=True); im.save(f); return im, time.time() - t0
sd3_encode([t for k in SEL for st in ("A", "A0", "B", "W") for t in texts(k, st)]); print("testi codificati:", len(EMB3))
# [CHECK] identità: stessi testi → uscita ≈ round-trip VAE
k = SEL[len(SEL) // 2]; s_, _ = texts(k, "A"); x0 = enc_img(DATA[k]["T"]); a_ = dec(flowedit(x0, s_, s_, g_src=3.5, g_tar=3.5)); b_ = dec(x0)
ps = 10 * np.log10(255 ** 2 / max(((np.asarray(a_).astype(float) - np.asarray(b_).astype(float)) ** 2).mean(), 1e-10)); P(f"[CHECK] identità SD3: PSNR(uscita, round-trip)={ps:.1f} dB → " + ("OK" if ps >= 35 else "ATTENZIONE"))

# %% [markdown]
# ## 4. Strategie di testo (parametri del paper, compositing con maschera vera, dil=2)
# Si legge così: E_comp = quanto la direzione/ampiezza dell'edit assomiglia alla dimostrazione; "surplus" = E − E_caso (0.046). La stima del punteggio usa 0.3·L + 0.5·E + 0.2·B con L=0.775.

# %%
STRATS = ("A", "A0", "B", "W"); R1 = {}; t_all = []
for st in STRATS:
    rows = []
    for k in SEL:
        im, dt = run(k, st); t_all.append(dt) if dt else None; rows.append(dict(key=k, **eval_img(k, im), **{f"{m}_raw": v for m, v in eval_img(k, im, raw=True).items() if m in ("B",)}))
    R1[st] = pd.DataFrame(rows).set_index("key")
tab = pd.DataFrame({st: dict(E=r.E.mean(), E_surplus=r.E.mean() - E_CASO, cos=r.cos.mean(), cos_pos=(r.cos > 0).mean(), ampiezza_med=r.ratio.median(), B_comp=r.B.mean(), B_raw=r.B_raw.mean(),
                              score_stimato=0.3 * L_LOC + 0.5 * r.E.mean() + 0.2 * r.B.mean()) for st, r in R1.items()}).T
P("=== [1] STRATEGIE DI TESTO (n=%d, n_max=33, CFG 3.5/13.5) ===" % len(SEL)); P(tab.round(3).to_string())
if t_all: P(f"tempo medio per edit: {np.mean(t_all):.1f}s")
BEST = max(("A", "A0", "B"), key=lambda s: R1[s].E.mean()); P(f"strategia migliore (E medio): {BEST}")
for s in ("A", "A0", "B"):
    if s != BEST: P(f"  {BEST} vs {s}: dE={fmt(paired_boot(R1[BEST].E, R1[s].E))}")
P(f"  {BEST} vs W (edit sbagliato): dE={fmt(paired_boot(R1[BEST].E, R1['W'].E))}  ← se non è distinguibile, il testo non porta informazione sull'edit")
RES["strategie"] = tab.round(4).to_dict("index")

# %% [markdown]
# ## 5. Tuning di n_max e CFG obiettivo sulla strategia migliore (una variabile alla volta)

# %%
CONF = [("base", 33, 13.5)] + [(f"n_max={n}", n, 13.5) for n in NMAX_GRID] + [(f"g_tar={g:g}", 33, g) for g in GTAR_GRID]; R2 = {}; t2 = []
for nm, n, g in CONF:
    rows = []
    for k in SEL:
        im, dt = run(k, BEST, n_max=n, g_tar=g); t2.append(dt) if dt else None; rows.append(dict(key=k, **eval_img(k, im)))
    R2[nm] = pd.DataFrame(rows).set_index("key")
tab2 = pd.DataFrame({nm: dict(E=r.E.mean(), cos=r.cos.mean(), ampiezza_med=r.ratio.median(), ampiezza_ge1=(r.ratio >= 1).mean(), B_comp=r.B.mean(), score_stimato=0.3 * L_LOC + 0.5 * r.E.mean() + 0.2 * r.B.mean()) for nm, r in R2.items()}).T
P(); P(f"=== [2] TUNING (strategia {BEST}) ==="); P(tab2.round(3).to_string())
for nm in list(R2)[1:]: P(f"  {nm} vs base: dE={fmt(paired_boot(R2[nm].E, R2['base'].E))}")
bestc = max(R2, key=lambda n: R2[n].E.mean()); P(f"migliore in campione: {bestc} (ottimistico: scelta fra {len(R2)} configurazioni; si adotta solo se l'IC esclude lo zero)")
ADOPT = bestc if (bestc != "base" and paired_boot(R2[bestc].E, R2["base"].E)[1] > 0) else "base"; P(f"→ configurazione adottata: {ADOPT}")
CFG_N, CFG_G = next((n, g) for nm, n, g in CONF if nm == ADOPT); RES["tuning"] = tab2.round(4).to_dict("index")
# E vs ampiezza: la causa è la direzione o la forza?
rb = R2[ADOPT]; P(f"diagnosi E (config adottata): coseno medio={rb.cos.mean():.2f}; ampiezza mediana={rb.ratio.median():.2f}; E se l'ampiezza fosse sempre ≥1 (solo direzione) = {np.maximum(0, rb.cos).mean():.3f} vs E reale {rb.E.mean():.3f}")
P(f"correlazione di Spearman E ~ |Δ_S|: {pd.Series(rb.E.values).corr(pd.Series([NS[k] for k in rb.index]), method='spearman'):.2f}")

# %% [markdown]
# ## 6. Compositing (post-hoc, nessun nuovo edit)
# Tre domande: (a) quanto allargare la maschera e quanto sfumare il bordo; (b) quanto costa usare una maschera spostata come farà il localizzatore (10 px ≈ L 0.76, 25 px ≈ L 0.50). Spostare la maschera di compositing taglia via parte dell'edit (E cala) e lascia segni fuori (B cala).

# %%
imgs = {k: run(k, BEST, n_max=CFG_N, g_tar=CFG_G)[0] for k in SEL}; rows = []
for dil in DIL_GRID:
    for fe in FEA_GRID:
        r = pd.DataFrame([eval_img(k, imgs[k], dil, fe) for k in SEL]); rows.append(dict(dil=dil, feather=fe, E=r.E.mean(), B=r.B.mean(), score=0.5 * r.E.mean() + 0.2 * r.B.mean()))
T6 = pd.DataFrame(rows); P(); P("=== [3a] COMPOSITING: allargamento × sfumatura (maschera vera) ==="); P(T6.round(3).to_string(index=False))
bc = T6.loc[T6.score.idxmax()]; DIL, FEA = int(bc.dil), float(bc.feather); P(f"migliore: dil={DIL}, feather={FEA} (differenze piccole fra le righe = scelta poco critica)")
rows = []
for sh in SHIFTS:
    for dil in (DIL, 8, 15):
        r = pd.DataFrame([eval_img(k, imgs[k], dil, FEA, mask=shift_mask(DATA[k]["MT"], sh, 0)) for k in SEL]); rows.append(dict(spostamento_px=sh, dil=dil, E=r.E.mean(), B=r.B.mean(), score=0.5 * r.E.mean() + 0.2 * r.B.mean()))
T6b = pd.DataFrame(rows); P(); P("=== [3b] ROBUSTEZZA A UNA MASCHERA SBAGLIATA (spostata in x) ==="); P(T6b.round(3).to_string(index=False)); RES["compositing"] = dict(best=(DIL, FEA), shift=T6b.round(4).to_dict("list"))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for dil in T6b.dil.unique(): q = T6b[T6b.dil == dil]; ax[0].plot(q.spostamento_px, q.E, "o-", label=f"dil={dil}"); ax[1].plot(q.spostamento_px, q.B, "o-", label=f"dil={dil}")
ax[0].set_title("E vs spostamento maschera"); ax[1].set_title("B vs spostamento maschera"); ax[0].set_xlabel("px"); ax[1].set_xlabel("px"); ax[0].legend(); savefig("P1_mask_shift")

# %% [markdown]
# ## 7. Varianza sul seme e oracolo "migliore di 3" (quanto può dare la Fase 2)
# L'oracolo sceglie il seme con E più alto guardando la dimostrazione e la maschera vera: nella Fase 2 lo faremo senza maschera vera (con quella predetta), quindi il guadagno reale sarà inferiore.

# %%
sub = SEL[::max(1, len(SEL) // N_SEED_EX)][:N_SEED_EX]; Es = {}
for sd in SEEDS: Es[sd] = np.array([eval_img(k, run(k, BEST, n_max=CFG_N, g_tar=CFG_G, seed=sd)[0], DIL, FEA)["E"] for k in sub])
M = np.stack(list(Es.values())); P(); P(f"=== [4] SEME (n={len(sub)} esempi, {len(SEEDS)} semi) ===")
P(f"E medio per seme: " + ", ".join(f"s{s}={Es[s].mean():.3f}" for s in SEEDS) + f" | media={M.mean():.3f} | oracolo migliore-di-{len(SEEDS)}={M.max(0).mean():.3f} | deviazione std fra semi (per esempio, media)={M.std(0).mean():.3f}")
RES["seme"] = dict(media=float(M.mean()), oracolo=float(M.max(0).mean()), std=float(M.std(0).mean()))

# %% [markdown]
# ## 8. Galleria dei casi migliori e peggiori (config adottata)

# %%
rb = pd.DataFrame([eval_img(k, imgs[k], DIL, FEA) for k in SEL], index=SEL); pk = rb.E.sort_values().index.tolist(); show = pk[:3] + pk[-3:]
fig, ax = plt.subplots(len(show), 5, figsize=(14, 2.8 * len(show)))
for r_, k in enumerate(show):
    d = DATA[k]; Tc = composite(d["T"], imgs[k], d["MT"], DIL, FEA)
    for c_, (im, tt) in enumerate([(masked_crop(d["S"], d["MS"]), "ritaglio S"), (masked_crop(d["Sp"], d["MS"]), "ritaglio Sp"), (d["T"], "T"), (Tc, f"T' E={rb.loc[k,'E']:.2f} cos={rb.loc[k,'cos']:.2f} amp={rb.loc[k,'ratio']:.2f}"), (masked_crop(Tc, d["MT"]), "vista CLIP di T'")]):
        ax[r_, c_].imshow(im); ax[r_, c_].axis("off"); ax[r_, c_].set_title(tt, fontsize=7)
    ax[r_, 0].set_title(f"{k.split('/')[1]}  |Δ_S|={NS[k]:.2f}\n{texts(k, BEST)[1][:55]}", fontsize=7, loc="left")
savefig("P1_gallery")
P(); P("peggiori per E: " + ", ".join(f"{k.split('/')[1]}({rb.loc[k,'E']:.2f}, cos {rb.loc[k,'cos']:.2f})" for k in pk[:5])); P("migliori per E: " + ", ".join(f"{k.split('/')[1]}({rb.loc[k,'E']:.2f})" for k in pk[-5:]))

# %% [markdown]
# ## 9. Riepilogo da incollare

# %%
P(); P("##### RIEPILOGO_P1 v1 #####")
P(f"n_esempi={len(SEL)} | SD3 T=50 | strategia migliore={BEST} | config adottata={ADOPT} (n_max={CFG_N}, g_tar={CFG_G}) | compositing dil={DIL} feather={FEA} | E_caso={E_CASO}")
P("strategie:"); P(tab.round(3).to_string()); P("tuning:"); P(tab2.round(3).to_string())
P("compositing con maschera spostata:"); P(T6b.round(3).to_string(index=False))
P(f"seme: media={RES['seme']['media']:.3f} oracolo={RES['seme']['oracolo']:.3f} std={RES['seme']['std']:.3f}")
P(f"E config adottata: {rb.E.mean():.3f} | coseno medio {rb.cos.mean():.2f} | ampiezza mediana {rb.ratio.median():.2f} | B {rb.B.mean():.3f} | score stimato (L={L_LOC}) = {0.3*L_LOC+0.5*rb.E.mean()+0.2*rb.B.mean():.3f}")
P("##### FINE #####")
json.dump(RES, open(f"{OUT_DIR}/p1_results.json", "w"), indent=1, default=str); open(f"{OUT_DIR}/p1_summary.txt", "w").write("\n".join(OUT))
