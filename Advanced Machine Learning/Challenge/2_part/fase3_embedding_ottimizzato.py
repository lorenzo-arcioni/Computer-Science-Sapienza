# %% [markdown]
# # Fase 3 (pilota) — Un "vettore di edit" ottimizzato sulla dimostrazione e trasferito su T
#
# ## Il problema che risolve
# Finora l'edit passava dalle parole. Ma anche sulla scena dimostrata (S) la strategia B ottiene solo E_S ≈ 0.38 (su T: 0.15): le parole non catturano l'edit. Qui l'edit non è più testo: è un **vettore** nello spazio degli embedding di testo di SD3, scelto per fare esattamente ciò che fa la dimostrazione, misurato con la stessa lente della metrica (CLIP B/32 sul ritaglio mascherato).
#
# ## Come funziona, in 5 passi (per ogni esempio)
# 1. **Punto di partenza (δ0).** La differenza fra gli embedding di `cap_Sp` e `cap_S`, ridotta a tre vettori medi (T5, CLIP token, pooled): è "l'aritmetica degli embedding", senza ottimizzare niente.
# 2. **Obiettivo.** Su S: l'edit `S → S'` deve cambiare il ritaglio mascherato come cambia `S → Sp` (stessa direzione Δ_S in CLIP B/32, stessa ampiezza): è esattamente E.
# 3. **Stima differenziabile dell'edit (surrogato).** Far scorrere tutto FlowEdit con gradiente è impossibile su una T4. Si usa invece il fatto che FlowEdit sposta il latente di circa `−σ·(V_tar − V_src)`: si calcola la differenza di velocità a 3 livelli di rumore, si ottiene un latente "editato" stimato, lo si decodifica **solo nella finestra della maschera**, lo si porta in CLIP B/32 e si ottiene Δ_hat. Il gradiente arriva al vettore δ passando per il transformer di SD3 (due passate per ciclo: una senza gradiente, una con).
# 4. **Ottimizzazione.** 40 passi di Adam sul vettore δ (8192 numeri: uno shift sui token T5, uno sui token CLIP, uno sul pooled), con una piccola penalità che lo tiene vicino a δ0.
# 5. **Trasferimento.** Il δ trovato su S si applica a T come `tar = emb(cap_T) + δ`, `src = emb(cap_T)`, con il FlowEdit vero (n_max=33).
#
# ## Cosa si confronta (stessi 25 esempi di Fase 1 e 2)
# `B` (testo, il riferimento: E_T ≈ 0.154) · `ARI` (δ0 senza ottimizzare, λ=1 e 2) · `OPT` (δ ottimizzato, λ=1 e 2). Su S (in-sample) anche ARI e OPT con il FlowEdit vero: dice se il surrogato funziona.
#
# ## Tre domande a cui il notebook risponde
# - **Il surrogato funziona?** OPT su S (FlowEdit vero) deve battere ARI su S, e il valore del surrogato deve correlare con quello vero.
# - **Il vettore trasferisce?** E_T(OPT) contro E_T(B), appaiato con IC95.
# - **Quanto vale l'ottimizzazione in sé?** OPT contro ARI su T.
#
# ## Memoria e GPU
# Come in Fase 2: il notebook non carica mai il transformer; i testi sono codificati da soli codificatori di testo sull'ultima GPU; un worker per GPU carica transformer + VAE + CLIP B/32 (≈ 6 GiB, ≈ 9–10 GiB di picco in ottimizzazione); se la passata con gradiente va in out-of-memory il worker riprova con il gradient checkpointing. CLIP/LPIPS del notebook si liberano prima di lanciare i worker.
#
# **Tempo:** ~5 min per esempio per worker ⇒ ~65 min con 2 GPU per 25 esempi (+ ~5 min di codifica testi, + ~5 min di analisi). Prova rapida: `AML_NEX=6 AML_NIT=15`.
# **Onestà:** il codice di ottimizzazione non è mai stato eseguito prima. Le righe `[CHECK]` dicono subito se il gradiente funziona. Incollami il blocco `##### RIEPILOGO_P3 ... ##### FINE` e gli errori.

# %%
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys, json, math, time, gc, warnings, subprocess
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from tqdm.auto import tqdm
import torch, torch.nn.functional as TF
warnings.filterwarnings("ignore")

# ============================ CONFIG ============================
DATA_DIR = os.environ.get("AML_DATA", "/kaggle/input/datasets/lorenzoarcioni/part-2")
OUT_DIR  = os.environ.get("AML_OUT", "/kaggle/working")
SPEC_CSV = os.environ.get("AML_SPEC", "/kaggle/input/models/giovannavolpi/pred-mask/pytorch/default/3/und_spec.csv")
OOF_DIR  = os.environ.get("AML_OOF", "/kaggle/input/models/giovannavolpi/pred-mask/pytorch/default/3")      # oof_masks_train.npz + loc_oof_train.csv (opzionale)
SD3_DIR  = os.environ.get("AML_SD3", "")
CLIP_ID  = "openai/clip-vit-base-patch32"
HF_SD3   = "stabilityai/stable-diffusion-3-medium-diffusers"
HF_ROOT  = os.environ.get("AML_HF_DIR", "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp/hf_models")
N_EX     = int(os.environ.get("AML_NEX", "25"))              # esempi (quantili di |Δ_S|, come in Fase 1 e 2)
GEN_SIDE = 512
HP = dict(n_max=33, g_src=3.5, g_tar=13.5, seed=0,           # FlowEdit (paper)
          nit=int(os.environ.get("AML_NIT", "40")), K=3,     # passi di Adam; livelli di rumore usati dal surrogato
          lr_rel=0.005, reg=1.0, amp_w=1.0, loss_scale=128.0, side=GEN_SIDE)
COMP_DIL, COMP_FEA = 2, 1.0                                  # compositing con maschera vera (confronto con le fasi precedenti)
OOF_DIL, OOF_FEA = 0, 1.0                                    # compositing con maschera predetta (config scelta nel notebook B)
E_CASO, REF_B_E = 0.046, 0.154
CROP_MARGIN, GRAY, SEED, N_BOOT = 0.1, 128, 0, 4000
METHODS = ["B_T", "ARI1_T", "ARI2_T", "ARI1_S", "OPT1_T", "OPT2_T", "OPT1_S"]
# ================================================================
assert torch.cuda.is_available(), "serve la GPU"
DEVICE = "cuda:0"; NG = max(torch.cuda.device_count(), 1)
CACHE = Path(OUT_DIR) / "p3_cache"; CACHE.mkdir(parents=True, exist_ok=True); os.makedirs(f"{OUT_DIR}/figs", exist_ok=True)
OUT = []
def P(s=""): OUT.append(str(s)); print(s)
def savefig(n): plt.tight_layout(); plt.savefig(f"{OUT_DIR}/figs/{n}.png", dpi=110, bbox_inches="tight"); plt.show()
np.random.seed(SEED); torch.manual_seed(SEED); T0 = time.time()
def elapsed(): return f"[{(time.time() - T0) / 60:.0f} min]"
def gpu_free(): return " | ".join(f"GPU{g}: {torch.cuda.mem_get_info(g)[0] / 2**30:.1f}/{torch.cuda.mem_get_info(g)[1] / 2**30:.1f} GiB liberi" for g in range(NG))
def free_gpu():
    gc.collect()
    for g in range(NG):
        with torch.cuda.device(g): torch.cuda.empty_cache()
def find_split(name):
    c = [p for p in Path(DATA_DIR).rglob(name) if p.is_dir() and any(p.glob("example_*"))]; assert c; return sorted(c, key=lambda p: len(p.parts))[0]
print(f"GPU: {NG} × {torch.cuda.get_device_name(0)} | {gpu_free()}")

# %% [markdown]
# ## 1. Dati, metrica e scelta degli esempi (stessi 25 di Fase 1 e 2)

# %%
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
CLIP = CLIPP = LP = None
def load_clip():
    global CLIP, CLIPP
    if CLIP is None: CLIP = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE).eval(); CLIPP = CLIPProcessor.from_pretrained(CLIP_ID)
def load_lpips():
    global LP
    if LP is None:
        try: import lpips
        except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips"], check=False); import lpips
        LP = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval()
def release_metric_models():
    global CLIP, CLIPP, LP
    CLIP = CLIPP = LP = None; free_gpu()
@torch.no_grad()
def clip_img(imgs, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        x = CLIPP(images=imgs[i:i + bs], return_tensors="pt")["pixel_values"].to(DEVICE); f = CLIP.get_image_features(pixel_values=x); f = f if isinstance(f, torch.Tensor) else f.pooler_output
        out.append(TF.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out).numpy()
load_clip()
fS = clip_img([masked_crop(DATA[k]["S"], DATA[k]["MS"]) for k in KEYS]); fSp = clip_img([masked_crop(DATA[k]["Sp"], DATA[k]["MS"]) for k in KEYS]); fT = clip_img([masked_crop(DATA[k]["T"], DATA[k]["MT"]) for k in KEYS])
KI = {k: i for i, k in enumerate(KEYS)}; DSALL = fSp - fS; NSALL = np.linalg.norm(DSALL, axis=1)
cands_ = [SPEC_CSV, f"{OUT_DIR}/und_spec.csv"] + ([str(p) for p in Path("/kaggle/input").rglob("und_spec.csv")] if Path("/kaggle/input").exists() else [])
SPEC = {}
for c_ in cands_:
    if c_ and os.path.exists(c_): SPEC = {r["id"]: r for r in pd.read_csv(c_).fillna("").to_dict("records")}; print("und_spec letto da", c_, "| righe", len(SPEC)); break
assert SPEC, "und_spec.csv non trovato (imposta AML_SPEC)"
OK = [k for k in KEYS if SPEC.get(k, {}).get("cap_S") and SPEC[k].get("cap_Sp")]
order = sorted(OK, key=lambda k: NSALL[KI[k]]); SEL = [order[i] for i in np.linspace(0, len(order) - 1, N_EX).round().astype(int)]; SEL = [k for k in SEL if SPEC[k].get("cap_T") and SPEC[k].get("tgt_A")]
print("esempi:", len(SEL)); [print(f"  {k} |Δ_S|={NSALL[KI[k]]:.2f}  cap_S={SPEC[k]['cap_S'][:50]!r} → cap_Sp={SPEC[k]['cap_Sp'][:50]!r}") for k in SEL[:2]]
release_metric_models(); print("modelli di metrica liberati |", gpu_free())

# %% [markdown]
# ## 2. Generazione su 2 GPU: codifica dei testi, poi un worker per GPU
# Per ogni esempio il worker: (a) FlowEdit con le baseline (B su T; ARI su T e su S), (b) ottimizza δ su S, (c) applica δ a T e a S con FlowEdit vero.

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
def out_file(m, k): return CACHE / m / f"{k.split('/')[1]}.png"
def delta_file(k): return CACHE / "delta" / f"{k.split('/')[1]}.pt"
def example_done(k): return all(out_file(m, k).exists() for m in METHODS) and delta_file(k).exists()
TODO = [k for k in SEL if not example_done(k)]
print(f"esempi da elaborare: {len(TODO)}/{len(SEL)} | stima ≈ {len(TODO) * 5 / NG:.0f} min con {NG} GPU")
SD3_PATH = find_sd3()
if TODO and not SD3_PATH:
    from huggingface_hub import snapshot_download
    t0 = time.time(); SD3_PATH = snapshot_download(HF_SD3, local_dir=f"{HF_ROOT}/sd3", token=hf_token(), ignore_patterns=["*.md", ".gitattributes", "*.jpg", "*.png", "*.jpeg"], max_workers=8); print(f"SD3 scaricato in {(time.time()-t0)/60:.1f} min")
print("SD3:", SD3_PATH)
EMB_FILE = f"{HF_ROOT}/emb3_p3.pt"; os.makedirs(HF_ROOT, exist_ok=True)
def encode_all(prompts):
    """solo codificatori di testo (T5 + CLIP-L + CLIP-G) sull'ultima GPU; embedding fp16 su CPU; prompt negativo salvato una volta."""
    from diffusers import StableDiffusion3Pipeline
    dev = f"cuda:{NG - 1}"
    try: pipe = StableDiffusion3Pipeline.from_pretrained(SD3_PATH, torch_dtype=torch.float16, transformer=None, vae=None)
    except Exception as e:
        print("caricamento senza transformer/VAE non riuscito (", repr(e)[:100], ") → carico tutto su CPU e sposto sulla GPU solo i codificatori"); pipe = StableDiffusion3Pipeline.from_pretrained(SD3_PATH, torch_dtype=torch.float16)
    for m in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3): m.to(dev)
    out, unc = {}, None
    with torch.no_grad():
        for p in tqdm(prompts, desc=f"codifica testi su {dev}"):
            pe, npe, pp, npp = pipe.encode_prompt(prompt=p, prompt_2=None, prompt_3=None, device=dev, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt="")
            out[p] = (pe.half().cpu(), pp.half().cpu())
            if unc is None: unc = (npe.half().cpu(), npp.half().cpu())
    del pipe; free_gpu(); return out, unc
if TODO:
    prompts = list(dict.fromkeys(t for k in TODO for t in (SPEC[k]["cap_S"], SPEC[k]["cap_Sp"], SPEC[k]["cap_T"])))
    old = torch.load(EMB_FILE, map_location="cpu") if os.path.exists(EMB_FILE) else dict(prompts={}, uncond=None); need = [p for p in prompts if p not in old["prompts"]]; t0 = time.time()
    if need: new, unc = encode_all(need); old["prompts"].update(new); old["uncond"] = old["uncond"] or unc; torch.save(old, EMB_FILE)
    sh = next(iter(old["prompts"].values()))[0].shape
    print(f"testi: {len(prompts)} richiesti, {len(need)} codificati in {time.time() - t0:.0f}s | forma embedding {tuple(sh)} (atteso (1, 333, 4096)) | {gpu_free()}"); assert sh[1] == 333, "forma inattesa: il worker assume 77 token CLIP + 256 token T5"; del old; gc.collect()

# %%
# ---------------- script del worker ----------------
WORKER = r"""
import os, sys, json, copy, time, math, traceback
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from pathlib import Path
cfg = json.load(open(sys.argv[1])); shard, nsh = int(sys.argv[2]), int(sys.argv[3]); HP = cfg["hp"]; dev = "cuda"
from diffusers import StableDiffusion3Pipeline
pipe = StableDiffusion3Pipeline.from_pretrained(cfg["sd3"], torch_dtype=torch.float16, text_encoder=None, text_encoder_2=None, text_encoder_3=None, tokenizer=None, tokenizer_2=None, tokenizer_3=None)
pipe.set_progress_bar_config(disable=True); pipe.transformer.to(dev).eval(); pipe.vae.to(dev).eval()
for p in list(pipe.transformer.parameters()) + list(pipe.vae.parameters()): p.requires_grad_(False)
from transformers import CLIPModel
clip = CLIPModel.from_pretrained(cfg["clip"]).to(dev).float().eval()
for p in clip.parameters(): p.requires_grad_(False)
CM = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1); CS = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
EE = torch.load(cfg["emb"], map_location="cpu"); EMB, UNC = EE["prompts"], EE["uncond"]; NPE, NPP = UNC[0].to(dev), UNC[1].to(dev)
SCALE, SHIFT = pipe.vae.config.scaling_factor, pipe.vae.config.shift_factor
_s = copy.deepcopy(pipe.scheduler); _s.set_timesteps(50, device=dev); TS, SG = _s.timesteps, _s.sigmas.float().cpu().numpy()
print(f"worker {shard}: pronto, GPU in uso {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

def E_(t): pe, pp = EMB[t]; return pe.to(dev), pp.to(dev)
def make_tar(base, d, lam=1.0):
    pe, pp = base[0].float(), base[1].float()
    clip_ = torch.cat([pe[:, :77, :2048] + lam * d["w"], pe[:, :77, 2048:]], -1); t5 = pe[:, 77:] + lam * d["u"]
    return torch.cat([clip_, t5], 1).half(), (pp + lam * d["v"]).half()
def flowedit_core(x0, sigmas, n_max, v_fn, noise_fn):
    T = len(sigmas) - 1; z = x0 * 1.0
    for i in range(T):
        if T - i > n_max: continue
        t_i, t_n = float(sigmas[i]), float(sigmas[i + 1]); zs = (1 - t_i) * x0 + t_i * noise_fn(); zt = z + zs - x0; vs, vt = v_fn(i, zs, zt); z = z + (t_n - t_i) * (vt - vs)
    return z
@torch.no_grad()
def enc_img(img):
    x = pipe.image_processor.preprocess(img.resize((HP["side"],) * 2, Image.LANCZOS), height=HP["side"], width=HP["side"]).to(dev, torch.float16)
    return (pipe.vae.encode(x).latent_dist.mode().float() - SHIFT) * SCALE
@torch.no_grad()
def dec(z):
    z = z / SCALE + SHIFT
    return pipe.image_processor.postprocess(pipe.vae.decode(z.half(), return_dict=False)[0], output_type="pil")[0].resize((256, 256), Image.LANCZOS)
@torch.no_grad()
def flowedit(x0, src, tar):
    pe_s, pp_s = src; pe_t, pp_t = tar; pe, pp = torch.cat([NPE, pe_s, NPE, pe_t]), torch.cat([NPP, pp_s, NPP, pp_t]); g = torch.Generator(device=dev).manual_seed(HP["seed"])
    def v_fn(i, zs, zt):
        v = pipe.transformer(hidden_states=torch.cat([zs, zs, zt, zt]).half(), timestep=TS[i].expand(4), encoder_hidden_states=pe, pooled_projections=pp, return_dict=False)[0].float()
        a, b, c, d = v.chunk(4); return a + HP["g_src"] * (b - a), c + HP["g_tar"] * (d - c)
    return flowedit_core(x0, SG, HP["n_max"], v_fn, lambda: torch.randn(x0.shape, generator=g, device=dev, dtype=torch.float32))

# ---- geometria del ritaglio della metrica, riportata nello spazio latente (finestra) ----
class Geom:
    def __init__(s, ms):
        sc, L = HP["side"] // 256, HP["side"] // 8; ys, xs = np.nonzero(ms); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; w0, h0 = x1 - x0, y1 - y0
        pw, ph = max(32 - w0, 0) / 2 + 0.1 * w0, max(32 - h0, 0) / 2 + 0.1 * h0
        cx0, cy0, cx1, cy1 = int(max(0, x0 - pw)), int(max(0, y0 - ph)), int(min(256, x1 + pw)), int(min(256, y1 + ph))
        s.lx0, s.ly0 = max(0, (sc * cx0) // 8 - 2), max(0, (sc * cy0) // 8 - 2); s.lx1, s.ly1 = min(L, math.ceil(sc * cx1 / 8) + 2), min(L, math.ceil(sc * cy1 / 8) + 2)
        s.ox0, s.oy0, s.ox1, s.oy1 = sc * cx0 - 8 * s.lx0, sc * cy0 - 8 * s.ly0, sc * cx1 - 8 * s.lx0, sc * cy1 - 8 * s.ly0
        m = np.repeat(np.repeat(ms, sc, 0), sc, 1)[sc * cy0:sc * cy1, sc * cx0:sc * cx1]; s.m = torch.from_numpy(m.astype(np.float32))[None, None].to(dev)
def clip_feat_of(z, G):
    zw = z[:, :, G.ly0:G.ly1, G.lx0:G.lx1]; img = pipe.vae.decode((zw / SCALE + SHIFT).half(), return_dict=False)[0].float()
    p = img[:, :, G.oy0:G.oy1, G.ox0:G.ox1] * G.m; h, w = p.shape[-2:]; s = max(h, w); l, t = (s - w) // 2, (s - h) // 2
    p = F.pad(p, (l, s - w - l, t, s - h - t), value=0.0); p = F.interpolate((p + 1) / 2, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    f = clip.get_image_features(pixel_values=(p - CM) / CS); f = f if torch.is_tensor(f) else f.pooler_output
    return F.normalize(f.float(), dim=-1)[0]

def optimize(x0, ms, base, d0, ds):
    G = Geom(ms); ds = torch.tensor(ds, device=dev, dtype=torch.float32); nds = ds.norm(); pe_s, pp_s = base
    th = {k: v.clone().float().requires_grad_(True) for k, v in d0.items()}; th0 = {k: v.clone().float() for k, v in d0.items()}
    stds = {"u": float(pe_s[:, 77:].float().std()), "w": float(pe_s[:, :77, :2048].float().std()), "v": float(pp_s.float().std())}
    opt = torch.optim.Adam([{"params": [th[k]], "lr": HP["lr_rel"] * stds[k]} for k in th])
    used = [i for i in range(len(TS)) if len(TS) - i <= HP["n_max"]]; picks = [used[0], used[len(used) // 3], used[2 * len(used) // 3]][:HP["K"]]
    gen = torch.Generator(device=dev).manual_seed(HP["seed"]); Z, VU, VS = [], [], []
    with torch.no_grad():
        for i in picks:
            sg = float(SG[i]); zs = (1 - sg) * x0 + sg * torch.randn(x0.shape, generator=gen, device=dev)
            v = pipe.transformer(hidden_states=torch.cat([zs, zs]).half(), timestep=TS[i].expand(2), encoder_hidden_states=torch.cat([NPE, pe_s]), pooled_projections=torch.cat([NPP, pp_s]), return_dict=False)[0].float()
            vu, vsc = v.chunk(2); Z.append(zs); VU.append(vu); VS.append(vsc)
        f_ref = clip_feat_of(x0, G)
    sg0 = float(SG[picks[0]]); gt, gs = HP["g_tar"], HP["g_src"]; hist = []; best = (-1.0, {k: v.detach().clone() for k, v in th.items()}, 0); bad = 0
    for it in range(HP["nit"] + 1):
        with torch.no_grad():
            pe_t, pp_t = make_tar(base, th); VD = 0
            for zs, vu, vsc, i in zip(Z, VU, VS, picks):
                vtc = pipe.transformer(hidden_states=zs.half(), timestep=TS[i].expand(1), encoder_hidden_states=pe_t, pooled_projections=pp_t, return_dict=False)[0].float()
                VD = VD + (gt * vtc - gs * vsc - (gt - gs) * vu) / len(picks)
        xe = (x0 - sg0 * VD).detach().requires_grad_(True); f_e = clip_feat_of(xe, G); dh = f_e - f_ref; cos = (dh * ds).sum() / (dh.norm() * nds + 1e-8); r = dh.norm() / nds
        loss = (1 - cos) + HP["amp_w"] * F.relu(1 - r) ** 2; ehat = float(max(0.0, cos.item()) * min(1.0, r.item()))
        dn = {k: float(((th[k] - th0[k]) / stds[k]).pow(2).mean().sqrt()) for k in th}; hist.append(dict(it=it, loss=float(loss), cos=float(cos), r=float(r), ehat=ehat, dev=float(np.mean(list(dn.values())))))
        if ehat > best[0] and math.isfinite(ehat): best = (ehat, {k: v.detach().clone() for k, v in th.items()}, it)
        if it == HP["nit"]: break
        (loss * HP["loss_scale"]).backward(); gx = xe.grad.detach()
        for k in th: th[k].grad = torch.zeros_like(th[k])
        for zs, i in zip(Z, picks):                                           # una passata alla volta: un solo grafo in memoria
            pe_t, pp_t = make_tar(base, th)
            vtc = pipe.transformer(hidden_states=zs.half(), timestep=TS[i].expand(1), encoder_hidden_states=pe_t, pooled_projections=pp_t, return_dict=False)[0].float()
            vtc.backward(gradient=(-sg0 * gt / len(picks)) * gx); del vtc, pe_t, pp_t
        if not all(bool(torch.isfinite(th[k].grad).all()) for k in th):
            bad += 1; print(f"  gradiente non finito all'iterazione {it} ({bad})", flush=True)
            if bad > 5: break
            continue
        for k in th: th[k].grad /= HP["loss_scale"]
        (HP["reg"] * sum(((th[k] - th0[k]) / stds[k]).pow(2).mean() for k in th)).backward(); opt.step()
    return best[1], hist, best[2], bad
def optimize_safe(*a):
    try: return optimize(*a)
    except torch.cuda.OutOfMemoryError:
        print("  OOM nell'ottimizzazione: riprovo con gradient checkpointing", flush=True); torch.cuda.empty_cache(); pipe.transformer.enable_gradient_checkpointing(); pipe.transformer.train()
        try: return optimize(*a)
        finally: pipe.transformer.eval(); pipe.transformer.disable_gradient_checkpointing(); torch.cuda.empty_cache()

def save(m, ex, im): p = Path(cfg["cache"]) / m / f"{ex}.png"; p.parent.mkdir(parents=True, exist_ok=True); im.save(p)
def have(m, ex): return (Path(cfg["cache"]) / m / f"{ex}.png").exists()
jobs = cfg["jobs"][shard::nsh]; t_all = time.time()
for ji, j in enumerate(jobs):
    ex = j["k"].split("/")[1]; t0 = time.time()
    try:
        exd = Path(cfg["train_dir"]) / ex; S = Image.open(exd / "S.png").convert("RGB"); T = Image.open(exd / "T.png").convert("RGB"); ms = np.array(Image.open(exd / "MS.png").convert("L")) > 127
        eS, eSp, eT = E_(j["cS"]), E_(j["cSp"]), E_(j["cT"])
        d0 = {"u": (eSp[0][:, 77:].float() - eS[0][:, 77:].float()).mean((0, 1)), "w": (eSp[0][:, :77, :2048].float() - eS[0][:, :77, :2048].float()).mean((0, 1)), "v": (eSp[1].float() - eS[1].float())[0]}
        x0S, x0T = enc_img(S), enc_img(T)
        if not have("B_T", ex): save("B_T", ex, dec(flowedit(x0T, eS, eSp)))
        if not have("ARI1_T", ex): save("ARI1_T", ex, dec(flowedit(x0T, eT, make_tar(eT, d0, 1.0))))
        if not have("ARI2_T", ex): save("ARI2_T", ex, dec(flowedit(x0T, eT, make_tar(eT, d0, 2.0))))
        if not have("ARI1_S", ex): save("ARI1_S", ex, dec(flowedit(x0S, eS, make_tar(eS, d0, 1.0))))
        dp = Path(cfg["cache"]) / "delta" / f"{ex}.pt"
        if dp.exists(): th = {k: v.to(dev) for k, v in torch.load(dp, map_location="cpu")["theta"].items()}
        else:
            th, hist, bi, bad = optimize_safe(x0S, ms, eS, d0, j["ds"]); dp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(theta={k: v.cpu() for k, v in th.items()}, d0={k: v.cpu() for k, v in d0.items()}, hist=hist, best_it=bi, bad=bad), dp)
            print(f"worker {shard}: {ex} ottimizzato: ehat {hist[0]['ehat']:.3f} → migliore {hist[bi]['ehat']:.3f} (it {bi}) | finale {hist[-1]['ehat']:.3f} | dev {hist[bi]['dev']:.2f}σ | non finiti {bad}", flush=True)
        if not have("OPT1_T", ex): save("OPT1_T", ex, dec(flowedit(x0T, eT, make_tar(eT, th, 1.0))))
        if not have("OPT2_T", ex): save("OPT2_T", ex, dec(flowedit(x0T, eT, make_tar(eT, th, 2.0))))
        if not have("OPT1_S", ex): save("OPT1_S", ex, dec(flowedit(x0S, eS, make_tar(eS, th, 1.0))))
    except Exception as e:
        print(f"worker {shard}: FALLITO {ex}: {repr(e)[:300]}", flush=True); traceback.print_exc(); torch.cuda.empty_cache()
    print(f"worker {shard}: {ji + 1}/{len(jobs)} esempi in {(time.time() - t_all) / 60:.1f} min (ultimo {time.time() - t0:.0f}s) | picco memoria {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
print(f"worker {shard} finito in {(time.time() - t_all) / 60:.1f} min", flush=True)
"""
if TODO:
    JOBS = [dict(k=k, cS=SPEC[k]["cap_S"], cSp=SPEC[k]["cap_Sp"], cT=SPEC[k]["cap_T"], ds=[float(x) for x in DSALL[KI[k]]]) for k in TODO]
    open(f"{OUT_DIR}/p3_worker.py", "w").write(WORKER)
    json.dump(dict(sd3=SD3_PATH, emb=EMB_FILE, cache=str(CACHE), train_dir=str(find_split("train")), clip=CLIP_ID, hp=HP, jobs=JOBS), open(f"{OUT_DIR}/p3_jobs.json", "w")); free_gpu(); procs = []
    for g in range(NG):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)); lg = open(f"{OUT_DIR}/p3_worker{g}.log", "w")
        procs.append(subprocess.Popen([sys.executable, f"{OUT_DIR}/p3_worker.py", f"{OUT_DIR}/p3_jobs.json", str(g), str(NG)], env=env, stdout=lg, stderr=subprocess.STDOUT)); time.sleep(30)
    n_exp = len(TODO) * (len(METHODS) + 1); count = lambda: sum(out_file(m, k).exists() for k in TODO for m in METHODS) + sum(delta_file(k).exists() for k in TODO)
    bar = tqdm(total=n_exp, desc="file prodotti"); prev = 0; last = 0; t0 = time.time()
    while any(p.poll() is None for p in procs):
        c = count(); bar.update(c - prev); prev = c
        if time.time() - last > 300:
            print(f"{elapsed()} {c}/{n_exp} file | esempi completi: {sum(example_done(k) for k in TODO)}/{len(TODO)} | {gpu_free()}"); last = time.time()
            for g in range(NG): ln = [l for l in open(f"{OUT_DIR}/p3_worker{g}.log").read().splitlines() if "ottimizzato" in l]; print("   " + (ln[-1] if ln else f"worker {g}: ancora nessun esempio ottimizzato"))
        time.sleep(15)
    c = count(); bar.update(c - prev); bar.close(); print(f"fatto in {(time.time() - t0) / 60:.1f} min | codici di uscita: {[p.returncode for p in procs]}")
    miss = [k for k in TODO if not example_done(k)]
    if miss or any(p.returncode for p in procs):
        for g in range(NG): print(f"--- ultime righe del log worker {g} ---"); print("".join(open(f"{OUT_DIR}/p3_worker{g}.log").readlines()[-20:]))
        print(f"ATTENZIONE: {len(miss)} esempi incompleti (verranno esclusi dall'analisi se non li rigeneri rilanciando questa cella)")
VALID = [k for k in SEL if example_done(k)]; print(f"esempi completi: {len(VALID)}/{len(SEL)} |", gpu_free())

# %% [markdown]
# ## 3. Diagnostica dell'ottimizzazione: il gradiente lavora?
# `ehat` = E calcolata sul surrogato (latente editato stimato, decodificato nella finestra della maschera, visto da CLIP B/32). Se l'ottimizzazione funziona deve salire da iterazione 0 (δ0) al migliore.

# %%
H = {k: torch.load(delta_file(k), map_location="cpu") for k in VALID}
e0 = np.array([H[k]["hist"][0]["ehat"] for k in VALID]); eb = np.array([H[k]["hist"][H[k]["best_it"]]["ehat"] for k in VALID]); ef = np.array([H[k]["hist"][-1]["ehat"] for k in VALID])
dev_b = np.array([H[k]["hist"][H[k]["best_it"]]["dev"] for k in VALID]); bad = np.array([H[k]["bad"] for k in VALID]); bit = np.array([H[k]["best_it"] for k in VALID])
P("=== [1] OTTIMIZZAZIONE (sul surrogato, in-sample su S) ===")
P(f"ehat a δ0 (aritmetica): {e0.mean():.3f} | migliore trovato: {eb.mean():.3f} | all'ultima iterazione: {ef.mean():.3f} | esempi migliorati (>+0.02): {(eb - e0 > 0.02).mean():.0%} | iterazione del migliore: mediana {np.median(bit):.0f}/{HP['nit']}")
P(f"distanza del δ trovato da δ0 (in deviazioni standard degli embedding, mediana): {np.median(dev_b):.2f}σ | gradienti non finiti: {int(bad.sum())} in {len(VALID)} esempi")
P("[CHECK] il surrogato si lascia ottimizzare → " + ("OK" if eb.mean() - e0.mean() > 0.05 else "ATTENZIONE: guadagno piccolo; il gradiente potrebbe non funzionare (lr, scala, fp16?). Guarda le curve qui sotto"))
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for k in VALID: ax[0].plot([h["ehat"] for h in H[k]["hist"]], color="steelblue", alpha=.25)
ax[0].plot(np.mean([[h["ehat"] for h in H[k]["hist"]] for k in VALID], 0), "k", lw=2, label="media"); ax[0].set_xlabel("iterazione"); ax[0].set_ylabel("ehat (surrogato)"); ax[0].set_title("E del surrogato durante l'ottimizzazione"); ax[0].legend()
ax[1].plot(np.mean([[h["cos"] for h in H[k]["hist"]] for k in VALID], 0), label="coseno"); ax[1].plot(np.mean([[h["r"] for h in H[k]["hist"]] for k in VALID], 0), label="ampiezza"); ax[1].plot(np.mean([[h["dev"] for h in H[k]["hist"]] for k in VALID], 0), label="distanza da δ0 (σ)"); ax[1].legend(); ax[1].set_title("direzione, ampiezza, deriva")
ax[2].scatter(e0, eb, s=18); ax[2].plot([0, 1], [0, 1], "k:"); ax[2].set_xlabel("ehat a δ0"); ax[2].set_ylabel("ehat migliore"); ax[2].set_title("un punto = un esempio"); savefig("P3_ottimizzazione")

# %% [markdown]
# ## 4. Valutazione con la metrica vera (E con FlowEdit completo; B con compositing)
# Maschera vera (confronto con Fase 1–2) e, se disponibile, maschera predetta fuori campione (`dil=0`, `feather=1`: la config scelta in B).

# %%
load_clip(); load_lpips()
FSv = {k: fS[KI[k]] for k in VALID}; FTv = {k: fT[KI[k]] for k in VALID}
MASKS = {"T": {"vera": {k: DATA[k]["MT"] for k in VALID}}, "S": {"vera": {k: DATA[k]["MS"] for k in VALID}}}
try:
    zp = np.load(next(Path(OOF_DIR).rglob("oof_masks_train.npz")) if Path(OOF_DIR).is_dir() else OOF_DIR); locdf = pd.read_csv(next(Path(OOF_DIR).rglob("loc_oof_train.csv"))).set_index("key")
    MASKS["T"]["oof"] = {k: zp[k.split("/")[1]].astype(bool) for k in VALID}; L_i = locdf.loc[VALID, "L"].values; print(f"maschere predette caricate (L medio {L_i.mean():.3f})")
except Exception as e: L_i = None; print("maschere predette non trovate: salto la valutazione 'realistica' (", repr(e)[:80], ")")
def composite(T, Tp, mask, dil=2, feather=1.0):
    m = ndi.binary_dilation(mask, iterations=dil) if dil > 0 else mask; w = np.clip(ndi.gaussian_filter(m.astype(np.float32), feather) if feather > 0 else m.astype(np.float32), 0, 1)[..., None]
    return Image.fromarray(np.clip(np.asarray(T).astype(np.float32) * (1 - w) + np.asarray(Tp).astype(np.float32) * w, 0, 255).astype(np.uint8))
@torch.no_grad()
def eval_m(m, dom, kind="vera", dil=COMP_DIL, fea=COMP_FEA, need_B=True):
    keys = VALID; ims = [composite(DATA[k][dom], Image.open(out_file(m, k)).convert("RGB"), MASKS[dom][kind][k], dil, fea) for k in keys]; msk = "MT" if dom == "T" else "MS"; ref = np.stack([(FTv if dom == "T" else FSv)[k] for k in keys])
    f = clip_img([masked_crop(im, DATA[k][msk]) for im, k in zip(ims, keys)]); dT = f - ref; nT = np.linalg.norm(dT, axis=1); dS = np.stack([DSALL[KI[k]] for k in keys]); nS = np.linalg.norm(dS, axis=1)
    cos = (dS * dT).sum(1) / np.maximum(nS * nT, 1e-12); r = nT / nS; E = np.where(nT <= 1e-6, 0.0, np.maximum(0, cos) * np.minimum(1, r)); Bv = np.ones(len(keys))
    if need_B:
        for i in range(0, len(keys), 25):
            a = torch.stack([torch.from_numpy(np.asarray(DATA[k]["T"]).astype(np.float32)).permute(2, 0, 1) for k in keys[i:i + 25]]) / 127.5 - 1
            c = torch.stack([torch.from_numpy(np.where(ndi.binary_dilation(DATA[k]["MT"], iterations=3)[..., None], np.asarray(DATA[k]["T"]).astype(np.float32), np.asarray(im).astype(np.float32))).permute(2, 0, 1) for k, im in zip(keys[i:i + 25], ims[i:i + 25])]) / 127.5 - 1
            Bv[i:i + 25] = np.exp(-LP(a.to(DEVICE), c.to(DEVICE)).flatten().cpu().numpy() / 0.1)
    return dict(E=E, B=Bv, cos=cos, ratio=r)
def paired_boot(a, b, n=N_BOOT, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float); m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1); lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), ("MIGLIORA" if lo > 0 else "PEGGIORA" if hi < 0 else "NON DISTINGUIBILE")
def fmt(t): return f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}] → {t[3]}"
R = {m: eval_m(m, "T") for m in ("B_T", "ARI1_T", "ARI2_T", "OPT1_T", "OPT2_T")}; RS = {m: eval_m(m, "S", need_B=False) for m in ("ARI1_S", "OPT1_S")}
if len(SEL) == 25 and len(VALID) == 25: P(f"[CHECK] E_T di B = {R['B_T']['E'].mean():.3f} vs {REF_B_E} delle fasi precedenti → " + ("OK" if abs(R["B_T"]["E"].mean() - REF_B_E) < 0.01 else "ATTENZIONE: non coincide"))
TAB = pd.DataFrame({m: dict(E=r["E"].mean(), cos=r["cos"].mean(), ampiezza_med=np.median(r["ratio"]), B=r["B"].mean(), E_surplus=r["E"].mean() - E_CASO) for m, r in R.items()}).T
P(); P(f"=== [2] E SU T (n={len(VALID)}; compositing con maschera vera, dil={COMP_DIL}) ==="); P(TAB.round(3).to_string())
P("sulla scena dimostrata (S, in-sample per OPT): " + " | ".join(f"{m}: E_S={r['E'].mean():.3f} (cos {r['cos'].mean():.2f}, amp {np.median(r['ratio']):.2f})" for m, r in RS.items()))
CMP = [("OPT1_T", "B_T"), ("OPT2_T", "B_T"), ("OPT1_T", "ARI1_T"), ("OPT2_T", "ARI2_T"), ("ARI1_T", "B_T"), ("ARI2_T", "B_T")]
P(); [P(f"  {a} − {b}: dE={fmt(paired_boot(R[a]['E'], R[b]['E']))}") for a, b in CMP]
dS_ = paired_boot(RS["OPT1_S"]["E"], RS["ARI1_S"]["E"]); P(f"  su S (FlowEdit vero): OPT − ARI: dE_S={fmt(dS_)}  ← il surrogato produce un edit migliore nell'operatore vero?")
rho_s = spearmanr(eb, RS["OPT1_S"]["E"])[0]; rho_t = spearmanr(RS["OPT1_S"]["E"], R["OPT1_T"]["E"])[0]
P(f"  correlazioni (Spearman): surrogato ehat ~ E_S vera (OPT): {rho_s:+.2f} | E_S ~ E_T (OPT): {rho_t:+.2f} | E_T/E_S medio (OPT): {R['OPT1_T']['E'].mean() / max(RS['OPT1_S']['E'].mean(), 1e-9):.2f} (B: nelle fasi precedenti 0.154/0.377 = 0.41)")
if L_i is not None:
    RO = {m: eval_m(m, "T", "oof", OOF_DIL, OOF_FEA) for m in R}; sc = {m: (0.3 * L_i + 0.5 * r["E"] + 0.2 * r["B"]) for m, r in RO.items()}
    P(); P(f"=== [3] PUNTEGGIO STIMATO CON LE MASCHERE PREDETTE (dil={OOF_DIL}, feather={OOF_FEA:g}; L reale) ==="); P(pd.DataFrame({m: dict(E=RO[m]["E"].mean(), B=RO[m]["B"].mean(), punteggio=sc[m].mean()) for m in RO}).T.round(3).to_string())
    P(f"  OPT1 − B: dpunteggio={fmt(paired_boot(sc['OPT1_T'], sc['B_T']))} | OPT2 − B: {fmt(paired_boot(sc['OPT2_T'], sc['B_T']))}")
RES = dict(E_T={m: float(r["E"].mean()) for m, r in R.items()}, E_S={m: float(r["E"].mean()) for m, r in RS.items()})

# %% [markdown]
# ## 5. Grafici e galleria

# %%
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2)); ms_ = list(R); col = ["#888", "#6baed6", "#3182bd", "#fd8d3c", "#e6550d"]
means = [R[m]["E"].mean() for m in ms_]; ci = [np.percentile(R[m]["E"][np.random.default_rng(0).integers(0, len(VALID), (2000, len(VALID)))].mean(1), [2.5, 97.5]) for m in ms_]
ax[0].bar(ms_, means, color=col, yerr=[[a - c[0] for a, c in zip(means, ci)], [c[1] - a for a, c in zip(means, ci)]], capsize=4); ax[0].axhline(E_CASO, color="r", ls=":", label="caso"); ax[0].set_title("E su T (IC95 bootstrap, non appaiato)"); ax[0].legend(fontsize=8); ax[0].tick_params(axis="x", labelsize=8)
ax[1].scatter(RS["OPT1_S"]["E"], R["OPT1_T"]["E"], s=22, label="OPT"); ax[1].scatter(RS["ARI1_S"]["E"], R["ARI1_T"]["E"], s=22, label="ARI", alpha=.6); ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set_xlabel("E su S (vero FlowEdit)"); ax[1].set_ylabel("E su T"); ax[1].set_title("il vettore trasferisce da S a T?"); ax[1].legend()
dd = R["OPT1_T"]["E"] - R["B_T"]["E"]; ax[2].hist(dd, bins=15); ax[2].axvline(0, color="k"); ax[2].axvline(dd.mean(), color="r", ls="--"); ax[2].set_title("E_T(OPT) − E_T(B), per esempio"); savefig("P3_risultati")
srt = np.argsort(dd); show = list(srt[:2]) + list(srt[-2:]); fig, ax = plt.subplots(len(show), 6, figsize=(17, 2.8 * len(show)))
for r_, i in enumerate(show):
    k = VALID[i]; d = DATA[k]; imS = composite(d["S"], Image.open(out_file("OPT1_S", k)).convert("RGB"), d["MS"], 2, 1.0); imB = composite(d["T"], Image.open(out_file("B_T", k)).convert("RGB"), d["MT"], 2, 1.0); imO = composite(d["T"], Image.open(out_file("OPT1_T", k)).convert("RGB"), d["MT"], 2, 1.0)
    pan = [(masked_crop(d["S"], d["MS"]), "ritaglio S"), (masked_crop(d["Sp"], d["MS"]), "ritaglio Sp (obiettivo)"), (masked_crop(imS, d["MS"]), f"S' con OPT (FlowEdit vero)\nE_S={RS['OPT1_S']['E'][i]:.2f}"), (d["T"], "T"), (masked_crop(imB, d["MT"]), f"T' con B\nE_T={R['B_T']['E'][i]:.2f}"), (masked_crop(imO, d["MT"]), f"T' con OPT\nE_T={R['OPT1_T']['E'][i]:.2f}")]
    for c, (im, tt) in enumerate(pan): ax[r_, c].imshow(im); ax[r_, c].axis("off"); ax[r_, c].set_title(tt, fontsize=7)
    ax[r_, 0].set_title(f"{k.split('/')[1]} Δ={dd[i]:+.2f}", fontsize=7, loc="left")
plt.suptitle("righe 1-2: OPT peggiora rispetto a B; righe 3-4: OPT migliora", y=1.0); savefig("P3_galleria")

# %% [markdown]
# ## 6. Riepilogo da incollare
# Lettura degli esiti:
# - **OPT − B MIGLIORA** (IC > 0): il vettore ottimizzato batte il testo → è la nuova strategia; si estende a 99 esempi e al test (le fasi successive riguardano λ, n_max e più esempi).
# - **OPT − ARI MIGLIORA ma OPT − B no**: l'ottimizzazione aiuta, ma il punto di partenza (aritmetica degli embedding) è peggiore del testo: si prova a partire da `cap_Sp` intero.
# - **OPT su S ≫ ARI su S ma E_T non sale**: il vettore si sovra-adatta alla scena dimostrata; serve regolarizzare di più (reg, meno passi) o ottimizzare su più viste.
# - **Surrogato non correla con E_S vera**: l'approssimazione "−σ·(V_tar−V_src)" è troppo grezza: si passa a gradienti su più passi di FlowEdit o a una ricerca senza gradiente.

# %%
P(); P("##### RIEPILOGO_P3 v1 #####")
P(f"n={len(VALID)}/{len(SEL)} | HP: nit={HP['nit']} K={HP['K']} lr_rel={HP['lr_rel']} reg={HP['reg']} amp_w={HP['amp_w']} n_max={HP['n_max']} | GPU={NG} | tempo={elapsed()}")
P(f"surrogato: ehat δ0={e0.mean():.3f} → migliore={eb.mean():.3f} (finale {ef.mean():.3f}) | migliorati {(eb - e0 > 0.02).mean():.0%} | deriva mediana {np.median(dev_b):.2f}σ | gradienti non finiti {int(bad.sum())}")
P("E su T: " + " | ".join(f"{m}: {R[m]['E'].mean():.3f} (cos {R[m]['cos'].mean():.2f}, amp {np.median(R[m]['ratio']):.2f}, B {R[m]['B'].mean():.3f})" for m in R))
P("E su S: " + " | ".join(f"{m}: {r['E'].mean():.3f}" for m, r in RS.items()) + f" | OPT−ARI su S: {fmt(dS_)}")
P("confronti appaiati su T: " + " ; ".join(f"{a}−{b}: {fmt(paired_boot(R[a]['E'], R[b]['E']))}" for a, b in CMP))
P(f"correlazioni: surrogato~E_S vera {rho_s:+.2f} | E_S~E_T (OPT) {rho_t:+.2f}")
if L_i is not None: P("punteggio stimato con maschere predette: " + " | ".join(f"{m}: {sc[m].mean():.3f}" for m in sc) + f" | OPT1−B {fmt(paired_boot(sc['OPT1_T'], sc['B_T']))}")
P("##### FINE #####")
json.dump(RES, open(f"{OUT_DIR}/p3_results.json", "w"), indent=1); open(f"{OUT_DIR}/p3_summary.txt", "w").write("\n".join(OUT))
