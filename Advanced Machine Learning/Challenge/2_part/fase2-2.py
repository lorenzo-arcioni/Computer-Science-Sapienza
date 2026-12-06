# %% [markdown]
# # Notebook B — n_max × compositing con le maschere REALI del localizzatore (rigenera da solo le immagini grezze su 2 GPU)
#
# **Domanda:** con le maschere che il localizzatore produce davvero (fuori campione, IoU≈0.6), conviene `n_max=45` o `33`? E quale compositing (allargamento `dil`, sfumatura `feather`)?
# Nella Fase 2 avevamo visto: con maschera vera E sale (+0.042) e B resta ≈1; con maschera spostata di 10 px E sale ancora ma B cala (0.90→0.69) e il punteggio stimato scende (0.473→0.457). Qui lo verifichiamo con maschere vere del localizzatore.
#
# **Ingressi:**
# - `oof_masks_train.npz` e `loc_oof_train.csv` del notebook A (percorso: `AML_OOF`).
# - `und_spec.csv` del notebook 1 (didascalie cap_S e cap_Sp per la strategia B; percorso: `AML_SPEC`).
# - Opzionale: una `p2_cache` già esistente (`AML_P2_CACHE`): le immagini presenti vengono riusate, le altre generate.
#
# **Generazione (sezione 1b):** le 198 immagini grezze (strategia B su T, n_max 33 e 45, tutti i 99 esempi, seme 0, parametri del paper) sono generate da due processi, uno per GPU, con lo stesso schema a basso consumo di memoria della Fase 2:
# il notebook non carica mai il transformer di SD3; i testi sono codificati da soli codificatori di testo sull'ultima GPU; ogni worker carica solo transformer + VAE (~5.3 GiB di picco). CLIP e LPIPS si caricano DOPO la generazione.
# Tempo: ~45 min di generazione (due GPU) + ~10 min di analisi.

# **Cosa fa:**
# 1. Controlli di coerenza: ritrova i numeri della Fase 2 (maschera vera e maschera spostata).
# 2. Griglia n_max (33, 45) × dil × feather con la maschera predetta fuori campione.
# 3. Scelta della configurazione con **nested CV** (la scelta è valutata su esempi non usati per sceglierla) e confronto appaiato 45 vs 33 con IC95.
# 4. Dove si perde B: per qualità della maschera (IoU) e per caratteristiche della maschera che al test conosciamo.
# 5. Punteggio finale stimato con la L reale di ogni esempio: 0.3·L + 0.5·E + 0.2·B.
#
# Incollami il blocco `##### RIEPILOGO_P2B ... ##### FINE`.

# %%
import os, sys, json, math, time, warnings, subprocess
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from tqdm.auto import tqdm
import torch, torch.nn.functional as TF
warnings.filterwarnings("ignore")

# ============================ CONFIG ============================
DATA_DIR  = os.environ.get("AML_DATA", "/kaggle/input/datasets/lorenzoarcioni/part-2")
OUT_DIR   = os.environ.get("AML_OUT", "/kaggle/working")
P2_CACHE  = os.environ.get("AML_P2_CACHE", "")
SPEC_CSV  = os.environ.get("AML_SPEC", "/kaggle/input/models/giovannavolpi/pred-mask/pytorch/default/2/und_spec.csv")
SD3_DIR   = os.environ.get("AML_SD3", "")
HF_SD3    = "stabilityai/stable-diffusion-3-medium-diffusers"
HF_ROOT   = os.environ.get("AML_HF_DIR", "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp/hf_models")
GEN_SIDE  = 512
N_LIMIT   = int(os.environ.get("AML_NFULL", "99"))          # prova rapida: AML_NFULL=20
OOF_DIR   = os.environ.get("AML_OOF", "")
CLIP_ID   = "openai/clip-vit-base-patch32"
NMAX      = (33, 45)
DILS, FEAS = (0, 2, 4, 6, 8, 12), (0.0, 1.0, 3.0)
SHIFT_PX  = 10
N_FOLDS, CV_SEEDS, N_BOOT = 5, (0, 1, 2), 4000
CROP_MARGIN, GRAY, SEED = 0.1, 128, 0
# Fase 2 (riferimento per i controlli di coerenza)
REF = {"vera": dict(E33=0.130, E45=0.172), "sh10": dict(E33=0.122, E45=0.172, B33=0.899, B45=0.691)}
# ================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(f"{OUT_DIR}/figs", exist_ok=True); OUT = []
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
def P(s=""): OUT.append(str(s)); print(s)
def savefig(n): plt.tight_layout(); plt.savefig(f"{OUT_DIR}/figs/{n}.png", dpi=110, bbox_inches="tight"); plt.show()
np.random.seed(SEED); torch.manual_seed(SEED); T0 = time.time()
def elapsed(): return f"[{(time.time() - T0) / 60:.0f} min]"
LD = 0.1 * math.sqrt(255 ** 2 + 255 ** 2)

def find_dir(name, hint=""):
    roots = [Path(p) for p in (hint, f"{OUT_DIR}/p2_cache", "/kaggle/input", "/kaggle/working") if p and Path(p).exists()]
    for r in roots:
        if (r / name).is_dir() and any((r / name).glob("*.png")): return r / name
        for p in r.rglob(name):
            if p.is_dir() and any(p.glob("*.png")): return p
    raise FileNotFoundError(f"cartella {name} non trovata (imposta AML_P2_CACHE)")
def find_file(name, hint=""):
    for r in [Path(p) for p in (hint, "/kaggle/input", OUT_DIR) if p and Path(p).exists()]:
        c = [r] if r.is_file() and r.name == name else list(r.rglob(name))
        if c: return c[0]
    raise FileNotFoundError(f"file {name} non trovato (imposta AML_OOF)")
def find_split(name):
    c = [p for p in Path(DATA_DIR).rglob(name) if p.is_dir() and any(p.glob("example_*"))]; assert c; return sorted(c, key=lambda p: len(p.parts))[0]

# %% [markdown]
# ## 1. Dati, maschere predette, immagini grezze in cache

# %%
DATA = {}
for ex in sorted(find_split("train").glob("example_*")):
    DATA[f"train/{ex.name}"] = dict(S=Image.open(ex/"S.png").convert("RGB"), Sp=Image.open(ex/"Sp.png").convert("RGB"), T=Image.open(ex/"T.png").convert("RGB"),
        MS=np.array(Image.open(ex/"MS.png").convert("L")) > 127, MT=np.array(Image.open(ex/"MT.png").convert("L")) > 127)
KEYS = list(DATA); N = len(KEYS); print("train:", N)
ZP = np.load(find_file("oof_masks_train.npz", OOF_DIR)); LOC = pd.read_csv(find_file("loc_oof_train.csv", OOF_DIR)).set_index("key").loc[KEYS]
MASK = {"vera": {k: DATA[k]["MT"] for k in KEYS}, "oof": {k: ZP[k.split("/")[1]].astype(bool) for k in KEYS}, "sh10": {k: np.roll(DATA[k]["MT"], SHIFT_PX, 1) for k in KEYS}}
KEYS = KEYS[:N_LIMIT]; N = len(KEYS); LOC = LOC.loc[KEYS]
# %% [markdown]
# ## 1b. Generazione delle immagini grezze su 2 GPU (senza out-of-memory)
# Stesse immagini della Fase 2 (strategia B, seme 0, CFG 3.5/13.5): se esistono già in una cache, vengono riusate.

# %%
import gc
NG = max(torch.cuda.device_count(), 1); CACHE = Path(OUT_DIR) / "p2_cache"; CACHE.mkdir(parents=True, exist_ok=True)
def gpu_free(): return " | ".join(f"GPU{g}: {torch.cuda.mem_get_info(g)[0] / 2**30:.1f}/{torch.cuda.mem_get_info(g)[1] / 2**30:.1f} GiB liberi" for g in range(NG))
def free_gpu():
    gc.collect()
    for g in range(NG):
        with torch.cuda.device(g): torch.cuda.empty_cache()
cands_ = [SPEC_CSV, f"{OUT_DIR}/und_spec.csv"] + ([str(p) for p in Path("/kaggle/input").rglob("und_spec.csv")] if Path("/kaggle/input").exists() else [])
SPEC = {}
for c_ in cands_:
    if c_ and os.path.exists(c_): SPEC = {r["id"]: r for r in pd.read_csv(c_).fillna("").to_dict("records")}; print("und_spec letto da", c_, "| righe", len(SPEC)); break
assert SPEC, "und_spec.csv non trovato (imposta AML_SPEC)"
assert all(SPEC.get(k, {}).get("cap_S") and SPEC[k].get("cap_Sp") for k in KEYS), "mancano cap_S/cap_Sp per alcuni esempi"
OLDD = {}
for n in NMAX:                                                    # eventuali cache già esistenti (Fase 2)
    for r in [Path(p) for p in (P2_CACHE, "/kaggle/input") if p and Path(p).exists()]:
        c = [p for p in r.rglob(f"B_T_n{n}_s0") if p.is_dir() and any(p.glob("*.png"))]
        if c: OLDD[n] = c[0]; break
def job_file(j): return CACHE / f"B_T_n{j['n']}_s0" / f"{j['k'].split('/')[1]}.png"
def job_old(j): return (OLDD[j["n"]] / f"{j['k'].split('/')[1]}.png") if j["n"] in OLDD else None
TODO = []
for n in NMAX:
    for k in KEYS:
        j = dict(k=k, st="B", dom="T", n=n, seed=0); o = job_old(j)
        if job_file(j).exists() or (o is not None and o.exists()): continue
        j["src"], j["tar"] = SPEC[k]["cap_S"], SPEC[k]["cap_Sp"]; TODO.append(j)
print(f"immagini totali: {len(NMAX) * len(KEYS)} | già disponibili: {len(NMAX) * len(KEYS) - len(TODO)} (cache riusate: {({n: str(p) for n, p in OLDD.items()} or 'nessuna')}) | da generare: {len(TODO)} | stima ≈ {len(TODO) * 24 / 60 / NG:.0f} min con {NG} GPU")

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
EMB_FILE = f"{HF_ROOT}/emb3_nbB.pt"; os.makedirs(HF_ROOT, exist_ok=True)
def encode_all(prompts, SD3_PATH):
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

WORKER = r"""
import os, sys, json, copy, time, traceback
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np, torch
from PIL import Image
from pathlib import Path
cfg = json.load(open(sys.argv[1])); shard, nsh = int(sys.argv[2]), int(sys.argv[3])
from diffusers import StableDiffusion3Pipeline
pipe = StableDiffusion3Pipeline.from_pretrained(cfg["sd3"], torch_dtype=torch.float16, text_encoder=None, text_encoder_2=None, text_encoder_3=None, tokenizer=None, tokenizer_2=None, tokenizer_3=None)
pipe.set_progress_bar_config(disable=True); pipe.transformer.to("cuda"); pipe.vae.to("cuda")
E = torch.load(cfg["emb"], map_location="cpu"); EMB, UNC = E["prompts"], E["uncond"]; NPE, NPP = UNC[0].to("cuda"), UNC[1].to("cuda")
print(f"worker {shard}: modello pronto, GPU in uso {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
def flowedit_core(x0, sigmas, n_max, v_fn, noise_fn):
    T = len(sigmas) - 1; z = x0 * 1.0
    for i in range(T):
        if T - i > n_max: continue
        t_i, t_n = float(sigmas[i]), float(sigmas[i + 1]); zs = (1 - t_i) * x0 + t_i * noise_fn(); zt = z + zs - x0; vs, vt = v_fn(i, zs, zt); z = z + (t_n - t_i) * (vt - vs)
    return z
@torch.no_grad()
def enc_img(img, side):
    x = pipe.image_processor.preprocess(img.resize((side, side), Image.LANCZOS), height=side, width=side).to("cuda", torch.float16)
    return (pipe.vae.encode(x).latent_dist.mode().float() - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
@torch.no_grad()
def dec(z):
    z = z / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    return pipe.image_processor.postprocess(pipe.vae.decode(z.half(), return_dict=False)[0], output_type="pil")[0].resize((256, 256), Image.LANCZOS)
@torch.no_grad()
def flowedit(x0, src, tar, n_max, seed, T_steps=50, g_src=3.5, g_tar=13.5):
    sched = copy.deepcopy(pipe.scheduler); sched.set_timesteps(T_steps, device="cuda"); ts, sg = sched.timesteps, sched.sigmas.float().cpu().numpy()
    pe_s, pp_s = (x.to("cuda") for x in EMB[src]); pe_t, pp_t = (x.to("cuda") for x in EMB[tar])
    pe, pp = torch.cat([NPE, pe_s, NPE, pe_t]), torch.cat([NPP, pp_s, NPP, pp_t]); g = torch.Generator(device="cuda").manual_seed(seed)
    def v_fn(i, zs, zt):
        v = pipe.transformer(hidden_states=torch.cat([zs, zs, zt, zt]).half(), timestep=ts[i].expand(4), encoder_hidden_states=pe, pooled_projections=pp, return_dict=False)[0].float()
        a, b, c, d = v.chunk(4); return a + g_src * (b - a), c + g_tar * (d - c)
    return flowedit_core(x0, sg, n_max, v_fn, lambda: torch.randn(x0.shape, generator=g, device="cuda", dtype=torch.float32))
jobs = cfg["jobs"][shard::nsh]; X0 = {}; t0 = time.time(); fails = 0
for i, j in enumerate(jobs):
    out = Path(cfg["cache"]) / f"B_T_n{j['n']}_s{j['seed']}" / f"{j['k'].split('/')[1]}.png"
    if out.exists(): continue
    try:
        key = j["k"]
        if key not in X0: X0[key] = enc_img(Image.open(Path(cfg["train_dir"]) / key.split("/")[1] / "T.png").convert("RGB"), cfg["side"])
        im = dec(flowedit(X0[key], j["src"], j["tar"], j["n"], j["seed"])); out.parent.mkdir(exist_ok=True, parents=True); im.save(out)
    except Exception as e:
        fails += 1; print(f"worker {shard}: FALLITO {j['k']} n={j['n']}: {repr(e)[:200]}", flush=True); traceback.print_exc(); torch.cuda.empty_cache()
    if len(X0) > 60: X0.clear()
    if (i + 1) % 10 == 0: print(f"worker {shard}: {i + 1}/{len(jobs)} in {(time.time() - t0) / 60:.1f} min | picco memoria {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
print(f"worker {shard} finito: {len(jobs)} lavori, {fails} falliti, {(time.time() - t0) / 60:.1f} min", flush=True)
"""
if TODO:
    SD3_PATH = find_sd3()
    if not SD3_PATH:
        from huggingface_hub import snapshot_download
        t0 = time.time(); SD3_PATH = snapshot_download(HF_SD3, local_dir=f"{HF_ROOT}/sd3", token=hf_token(), ignore_patterns=["*.md", ".gitattributes", "*.jpg", "*.png", "*.jpeg"], max_workers=8); print(f"SD3 scaricato in {(time.time()-t0)/60:.1f} min")
    print("SD3:", SD3_PATH, "|", gpu_free())
    prompts = list(dict.fromkeys(t for j in TODO for t in (j["src"], j["tar"]))); t0 = time.time(); EMB, UNC = encode_all(prompts, SD3_PATH); torch.save(dict(prompts=EMB, uncond=UNC), EMB_FILE)
    print(f"{len(EMB)} testi codificati in {time.time() - t0:.0f}s | {EMB_FILE} ({os.path.getsize(EMB_FILE) / 2**30:.2f} GiB) | {gpu_free()}"); del EMB; gc.collect()
    open(f"{OUT_DIR}/nbB_worker.py", "w").write(WORKER)
    json.dump(dict(sd3=SD3_PATH, emb=EMB_FILE, cache=str(CACHE), train_dir=str(find_split("train")), side=GEN_SIDE, jobs=TODO), open(f"{OUT_DIR}/nbB_jobs.json", "w"))
    free_gpu(); procs = []
    for g in range(NG):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)); lg = open(f"{OUT_DIR}/nbB_worker{g}.log", "w")
        procs.append(subprocess.Popen([sys.executable, f"{OUT_DIR}/nbB_worker.py", f"{OUT_DIR}/nbB_jobs.json", str(g), str(NG)], env=env, stdout=lg, stderr=subprocess.STDOUT)); time.sleep(25)
    bar = tqdm(total=len(TODO), desc="generazione (tutte le GPU)"); prev = 0; t0 = time.time(); last_msg = 0
    while any(p.poll() is None for p in procs):
        done = sum(job_file(j).exists() for j in TODO); bar.update(done - prev); prev = done
        if time.time() - last_msg > 300: print(f"{elapsed()} generati {done}/{len(TODO)} | {gpu_free()}"); last_msg = time.time()
        time.sleep(15)
    done = sum(job_file(j).exists() for j in TODO); bar.update(done - prev); bar.close()
    print(f"generati {done}/{len(TODO)} in {(time.time() - t0) / 60:.1f} min | codici di uscita: {[p.returncode for p in procs]}")
    missing = [j for j in TODO if not job_file(j).exists()]
    if missing or any(p.returncode for p in procs):
        for g in range(NG): print(f"--- ultime righe del log worker {g} ---"); print("".join(open(f"{OUT_DIR}/nbB_worker{g}.log").readlines()[-15:]))
        raise RuntimeError(f"mancano {len(missing)} immagini: rilancia questa cella (riprende solo le mancanti) e incollami i log")
    free_gpu(); print("OK: tutte le immagini generate |", gpu_free())
else: print("niente da generare")

# %%
RAW = {}
for n in NMAX:
    for k in KEYS:
        j = dict(k=k, n=n); f = job_file(j); o = job_old(j); RAW[(n, k)] = Image.open(f if f.exists() else o).convert("RGB")
    print(f"n_max={n}: {sum((n, k) in RAW for k in KEYS)} immagini caricate")
L_i = LOC.L.values; IOU = LOC.iou.values
print(f"maschere predette: L medio={L_i.mean():.3f}, IoU medio={IOU.mean():.3f} | area predetta/vera (mediana)={(LOC.area_pred / LOC.area_true).median():.2f}")

# %% [markdown]
# ## 2. Metrica (stessa della Fase 2) in versione a batch

# %%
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
fS = clip_img([masked_crop(DATA[k]["S"], DATA[k]["MS"]) for k in KEYS]); fSp = clip_img([masked_crop(DATA[k]["Sp"], DATA[k]["MS"]) for k in KEYS]); FT = clip_img([masked_crop(DATA[k]["T"], DATA[k]["MT"]) for k in KEYS])
DSV = fSp - fS; NSV = np.linalg.norm(DSV, axis=1)
NEAR = {k: ndi.binary_dilation(DATA[k]["MT"], iterations=3) for k in KEYS}; TF32 = {k: np.asarray(DATA[k]["T"]).astype(np.float32) for k in KEYS}
def composite(T, Tp, mask, dil=2, feather=1.0):
    m = ndi.binary_dilation(mask, iterations=dil) if dil > 0 else mask; w = np.clip(ndi.gaussian_filter(m.astype(np.float32), feather) if feather > 0 else m.astype(np.float32), 0, 1)[..., None]
    return Image.fromarray(np.clip(np.asarray(T).astype(np.float32) * (1 - w) + np.asarray(Tp).astype(np.float32) * w, 0, 255).astype(np.uint8))
@torch.no_grad()
def eval_cfg(n, kind, dil, fea):
    """E e B per tutti gli esempi (batch). E: ritaglio con la MT VERA, come la metrica; B: LPIPS fuori dalla MT vera (tolleranza 3 px)."""
    ims = [composite(DATA[k]["T"], RAW[(n, k)], MASK[kind][k], dil, fea) for k in KEYS]
    f = clip_img([masked_crop(im, DATA[k]["MT"]) for im, k in zip(ims, KEYS)]); dT = f - FT; nT = np.linalg.norm(dT, axis=1)
    cos = (DSV * dT).sum(1) / np.maximum(NSV * nT, 1e-12); r = nT / NSV; E = np.where((NSV <= 1e-6) | (nT <= 1e-6), 0.0, np.maximum(0, cos) * np.minimum(1, r))
    Bv = np.zeros(N)
    for i in range(0, N, 33):
        a = torch.stack([torch.from_numpy(TF32[k]).permute(2, 0, 1) for k in KEYS[i:i + 33]]) / 127.5 - 1
        c = torch.stack([torch.from_numpy(np.where(NEAR[k][..., None], TF32[k], np.asarray(im).astype(np.float32))).permute(2, 0, 1) for k, im in zip(KEYS[i:i + 33], ims[i:i + 33])]) / 127.5 - 1
        Bv[i:i + 33] = np.exp(-LP(a.to(DEVICE), c.to(DEVICE)).flatten().cpu().numpy() / 0.1)
    return dict(E=E, B=Bv, cos=cos, ratio=r)
def paired_boot(a, b, n=N_BOOT, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float); m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1); lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), ("MIGLIORA" if lo > 0 else "PEGGIORA" if hi < 0 else "NON DISTINGUIBILE")
def fmt(t): return f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}] → {t[3]}"
def nested_cv(Smat, seeds=CV_SEEDS, n_folds=N_FOLDS):
    n = Smat.shape[1]; oof = np.zeros((len(seeds), n)); chosen = Counter()
    for si, sd in enumerate(seeds):
        fold = np.random.default_rng(sd).permutation(n) % n_folds
        for f in range(n_folds):
            tr = fold != f; b = int(Smat[:, tr].mean(1).argmax()); oof[si, ~tr] = Smat[b, ~tr]; chosen[b] += 1
    return oof.mean(0), chosen

# %% [markdown]
# ## 3. Controlli di coerenza con la Fase 2
# Con la maschera vera (dil=2, feather=1) e con la maschera spostata di 10 px (dil=5, feather=1) devono tornare i numeri della Fase 2.

# %%
CHK = {}
for n in NMAX: CHK[("vera", n)] = eval_cfg(n, "vera", 2, 1.0); CHK[("sh10", n)] = eval_cfg(n, "sh10", 5, 1.0)
P("=== [CHECK] riproduzione Fase 2 ===")
okc = True
for kind in ("vera", "sh10"):
    for n in NMAX:
        e, b = CHK[(kind, n)]["E"].mean(), CHK[(kind, n)]["B"].mean(); ref = REF[kind].get(f"E{n}"); ok_ = abs(e - ref) < 0.006; okc &= ok_
        P(f"  {kind} n_max={n}: E={e:.3f} (Fase 2: {ref}) B={b:.3f}" + (f" (Fase 2: {REF[kind].get(f'B{n}')})" if f"B{n}" in REF[kind] else "") + (" OK" if ok_ else " ATTENZIONE"))
P("  → " + ("coerente con la Fase 2" if okc else "NON coerente: controlla che le immagini in cache siano quelle giuste"))

# %% [markdown]
# ## 4. Effetto della maschera sul punteggio (stesso compositing di default)
# Stessa immagine grezza di SD3, tre maschere per il compositing: la vera (limite superiore), quella predetta dal localizzatore fuori campione, la vera spostata di 10 px.

# %%
rows = []
for n in NMAX:
    for kind, (dil, fea) in (("vera", (2, 1.0)), ("oof", (2, 1.0)), ("oof", (6, 1.0)), ("sh10", (5, 1.0))):
        r = eval_cfg(n, kind, dil, fea); rows.append(dict(n_max=n, maschera=kind, dil=dil, E=r["E"].mean(), B=r["B"].mean(), punteggio=(0.3 * L_i + 0.5 * r["E"] + 0.2 * r["B"]).mean()))
T4 = pd.DataFrame(rows); P(); P("=== [1] EFFETTO DELLA MASCHERA (n=99; punteggio = 0.3·L + 0.5·E + 0.2·B con L reale per esempio) ==="); P(T4.round(3).to_string(index=False))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8)); lab = [f"{r.maschera}\ndil={r.dil}" for r in T4[T4.n_max == 33].itertuples()]
for j, (c, t) in enumerate((("E", "E"), ("B", "B"), ("punteggio", "punteggio stimato"))):
    w = .38; ax[j].bar(np.arange(4) - w / 2, T4[T4.n_max == 33][c], w, label="n_max=33"); ax[j].bar(np.arange(4) + w / 2, T4[T4.n_max == 45][c], w, label="n_max=45"); ax[j].set_xticks(range(4)); ax[j].set_xticklabels(lab, fontsize=8); ax[j].set_title(t); ax[j].legend(fontsize=8)
savefig("P2B_maschere")

# %% [markdown]
# ## 5. Griglia n_max × dil × feather con la maschera predetta
# Punteggio per esempio `0.5·E + 0.2·B` (L non dipende dal compositing). Sono 36 configurazioni: la migliore in campione è ottimistica, quindi la scelta si valuta con nested CV.

# %%
CF = [(n, d, f) for n in NMAX for d in DILS for f in FEAS]; EE, BB = np.zeros((len(CF), N)), np.zeros((len(CF), N))
for i, (n, d, f) in enumerate(tqdm(CF, desc="griglia")):
    r = eval_cfg(n, "oof", d, f); EE[i], BB[i] = r["E"], r["B"]
SC = 0.5 * EE + 0.2 * BB
TAB = pd.DataFrame([dict(n_max=n, dil=d, feather=f, E=EE[i].mean(), B=BB[i].mean(), score_EB=SC[i].mean()) for i, (n, d, f) in enumerate(CF)]); TAB["punteggio"] = TAB.score_EB + 0.3 * L_i.mean()
P(); P(f"{elapsed()} === [2] GRIGLIA (maschera predetta, in campione) ==="); P("migliori 8:"); P(TAB.sort_values("punteggio", ascending=False).head(8).round(3).to_string(index=False))
for n in NMAX: b = TAB[TAB.n_max == n].sort_values("punteggio", ascending=False).iloc[0]; P(f"migliore con n_max={n}: dil={int(b.dil)}, feather={b.feather:g} → E={b.E:.3f} B={b.B:.3f} punteggio={b.punteggio:.3f}")
fig, ax = plt.subplots(1, 4, figsize=(19, 3.8))
for j, n in enumerate(NMAX):
    M = TAB[TAB.n_max == n].pivot(index="dil", columns="feather", values="punteggio"); im = ax[j].imshow(M.values, cmap="viridis", aspect="auto"); ax[j].set_xticks(range(len(M.columns))); ax[j].set_xticklabels(M.columns); ax[j].set_yticks(range(len(M.index))); ax[j].set_yticklabels(M.index); ax[j].set_xlabel("feather"); ax[j].set_ylabel("dil"); ax[j].set_title(f"punteggio, n_max={n}"); plt.colorbar(im, ax=ax[j])
    for a in range(M.shape[0]):
        for b_ in range(M.shape[1]): ax[j].text(b_, a, f"{M.values[a, b_]:.3f}", ha="center", va="center", color="w", fontsize=7)
for n in NMAX: q = TAB[(TAB.n_max == n) & (TAB.feather == 1.0)]; ax[2].plot(q.dil, q.E, "o-", label=f"n_max={n}"); ax[3].plot(q.dil, q.B, "o-", label=f"n_max={n}")
ax[2].set_title("E vs dil (feather=1)"); ax[3].set_title("B vs dil (feather=1)"); ax[2].set_xlabel("dil"); ax[3].set_xlabel("dil"); ax[2].legend(fontsize=8); savefig("P2B_griglia")

# %% [markdown]
# ## 6. Scelta onesta: nested CV e confronto appaiato 45 vs 33
# - **Dentro ciascun n_max**: la migliore coppia (dil, feather) è scelta sugli altri fold e valutata sul fold tenuto fuori.
# - Poi si confronta il risultato fuori campione di 45 con quello di 33 (appaiato, IC95).
# - Controllo anche una scelta congiunta fra tutte le 36 configurazioni.

# %%
idx = {n: [i for i, c in enumerate(CF) if c[0] == n] for n in NMAX}; OOF = {}; CH = {}
for n in NMAX: OOF[n], CH[n] = nested_cv(SC[idx[n]])
OOFJ, CHJ = nested_cv(SC)
P(); P("=== [3] NESTED CV ===")
for n in NMAX: P(f"n_max={n}: punteggio E/B fuori campione = {OOF[n].mean() + 0.3 * L_i.mean():.3f} | scelte: " + ", ".join(f"dil={CF[idx[n][i]][1]} fea={CF[idx[n][i]][2]:g}×{c}" for i, c in CH[n].most_common(3)))
d45 = paired_boot(OOF[45], OOF[33]); P(f"45 vs 33 (fuori campione, maschera predetta): {fmt(d45)}")
P(f"scelta congiunta fra le 36 configurazioni: {OOFJ.mean() + 0.3 * L_i.mean():.3f} | scelte: " + ", ".join(f"n={CF[i][0]} dil={CF[i][1]} fea={CF[i][2]:g}×{c}" for i, c in CHJ.most_common(3)))
# confronto a parità di compositing, per leggere l'effetto puro di n_max
bi = max(idx[33], key=lambda i: SC[i].mean()); j45 = idx[45][[CF[i][1:] for i in idx[45]].index(CF[bi][1:])]
P(f"a parità di compositing (dil={CF[bi][1]}, feather={CF[bi][2]:g}): punteggio E/B 33→45: {SC[bi].mean():.3f}→{SC[j45].mean():.3f} | dE={fmt(paired_boot(EE[j45], EE[bi]))} | dB={fmt(paired_boot(BB[j45], BB[bi]))}")
BEST = {n: max(idx[n], key=lambda i: SC[i].mean()) for n in NMAX}; WINNER = 45 if (d45[1] > 0) else (33 if d45[2] < 0 else None)
P("→ DECISIONE: " + (f"n_max={WINNER} con dil={CF[BEST[WINNER]][1]}, feather={CF[BEST[WINNER]][2]:g}" if WINNER else f"differenza non distinguibile dallo zero: si tiene n_max=33 (più veloce) con dil={CF[BEST[33]][1]}, feather={CF[BEST[33]][2]:g}"))
FIN = BEST[WINNER or 33]

# %% [markdown]
# ## 7. Dove si perde B? Per qualità della maschera e per caratteristiche note al test
# Al test l'IoU non è noto, ma area, contatto col bordo e numero di componenti della maschera predetta sì.

# %%
q = pd.qcut(IOU, 3, labels=["IoU basso", "IoU medio", "IoU alto"]); rows = []
for n in NMAX:
    i = BEST[n]
    for t in q.categories: s = (q == t); rows.append(dict(n_max=n, gruppo=t, n=int(s.sum()), IoU=IOU[s].mean(), E=EE[i][s].mean(), B=BB[i][s].mean(), punteggio=(0.3 * L_i[s] + SC[i][s]).mean()))
T7 = pd.DataFrame(rows); P(); P("=== [4] PER QUALITÀ DELLA MASCHERA (config migliore per ciascun n_max) ==="); P(T7.round(3).to_string(index=False))
feat = pd.DataFrame({"area_pred_frac": [MASK["oof"][k].mean() for k in KEYS], "tocca_bordo": [float(MASK["oof"][k][0].any() or MASK["oof"][k][-1].any() or MASK["oof"][k][:, 0].any() or MASK["oof"][k][:, -1].any()) for k in KEYS], "n_comp": [ndi.label(MASK["oof"][k])[1] for k in KEYS]}, index=KEYS)
dsc = SC[BEST[45]] - SC[BEST[33]]; P("\ncorrelazione (Spearman) fra il guadagno di 45 su 33 (per esempio) e caratteristiche della maschera predetta (note al test):")
for c in feat: P(f"  {c}: ρ={spearmanr(feat[c], dsc)[0]:+.2f}")
P(f"  IoU (non noto al test): ρ={spearmanr(IOU, dsc)[0]:+.2f}   |  quota di esempi in cui 45 è meglio di 33: {(dsc > 0).mean():.0%}")
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
for n in NMAX: ax[0].scatter(IOU, BB[BEST[n]], s=16, alpha=.7, label=f"n_max={n}")
ax[0].set_xlabel("IoU della maschera predetta"); ax[0].set_ylabel("B"); ax[0].set_title("B vs qualità della maschera"); ax[0].legend(fontsize=8)
ax[1].scatter(IOU, dsc, s=16); ax[1].axhline(0, color="k"); ax[1].set_xlabel("IoU"); ax[1].set_ylabel("guadagno di 45 (0.5E+0.2B)"); ax[1].set_title("quando 45 conviene?")
ax[2].hist(dsc, bins=25); ax[2].axvline(0, color="k"); ax[2].axvline(dsc.mean(), color="r", ls="--"); ax[2].set_title("guadagno di 45 su 33, per esempio"); savefig("P2B_B_vs_iou")
worst = np.argsort(BB[FIN])[:4]; fig, ax = plt.subplots(4, 4, figsize=(13, 12))
for r_, i in enumerate(worst):
    k = KEYS[i]; d = DATA[k]; im = composite(d["T"], RAW[(CF[FIN][0], k)], MASK["oof"][k], CF[FIN][1], CF[FIN][2]); diff = np.abs(np.asarray(im).astype(float) - np.asarray(d["T"]).astype(float)).max(-1)
    ov = np.asarray(d["T"]).copy(); ov[ndi.binary_dilation(d["MT"], iterations=1) & ~ndi.binary_erosion(d["MT"])] = (0, 255, 0); ov[ndi.binary_dilation(MASK["oof"][k], iterations=1) & ~ndi.binary_erosion(MASK["oof"][k])] = (255, 0, 0)
    for c, (x, t, cm) in enumerate([(ov, "T: MT vera (verde), predetta (rosso)", None), (RAW[(CF[FIN][0], k)], "uscita grezza SD3", None), (im, f"con compositing  B={BB[FIN][i]:.2f} E={EE[FIN][i]:.2f}", None), (diff, "|T' − T| dopo il compositing", "magma")]):
        ax[r_, c].imshow(x, cmap=cm); ax[r_, c].axis("off"); ax[r_, c].set_title(t, fontsize=8)
    ax[r_, 0].set_title(f"{k.split('/')[1]} IoU={IOU[i]:.2f}  dist={LOC.dist.values[i]:.0f}px\nT: MT vera (verde), predetta (rosso)", fontsize=8, loc="left")
plt.suptitle(f"i 4 esempi con B peggiore (config finale: n_max={CF[FIN][0]}, dil={CF[FIN][1]}, feather={CF[FIN][2]:g})", y=1.0); savefig("P2B_peggiori_B")

# %% [markdown]
# ## 8. Punteggio stimato con la config finale e riepilogo

# %%
fin_oof = OOF[CF[FIN][0]]; S_fin = 0.3 * L_i + SC[FIN]; S_vera = 0.3 * L_i + 0.5 * CHK[("vera", CF[FIN][0])]["E"] + 0.2 * CHK[("vera", CF[FIN][0])]["B"]
P(); P("=== [5] PUNTEGGIO STIMATO (L reale di ogni esempio, E e B con la maschera predetta fuori campione) ===")
P(f"config finale: n_max={CF[FIN][0]}, dil={CF[FIN][1]}, feather={CF[FIN][2]:g} | L={L_i.mean():.3f}  E={EE[FIN].mean():.3f}  B={BB[FIN].mean():.3f}")
P(f"punteggio in campione = {S_fin.mean():.3f} | fuori campione (nested CV) = {fin_oof.mean() + 0.3 * L_i.mean():.3f} | con maschera vera = {S_vera.mean():.3f}")
P(f"costo della maschera predetta = {S_vera.mean() - S_fin.mean():.3f} (di cui B: {0.2 * (CHK[('vera', CF[FIN][0])]['B'].mean() - BB[FIN].mean()):.3f}, E: {0.5 * (CHK[('vera', CF[FIN][0])]['E'].mean() - EE[FIN].mean()):.3f}, L già incluso)")
P(f"  riferimento: la stima di Fase 1 a maschera vera era 0.51; la quota massima ancora disponibile è in E: {0.5 * EE[FIN].mean():.3f} su 0.500")
P(); P("##### RIEPILOGO_P2B v1 #####")
P(f"n={N} | maschere predette: L={L_i.mean():.3f} IoU={IOU.mean():.3f} | check Fase 2: {'OK' if okc else 'NON coerente'}")
P("effetto maschera (n_max, maschera, dil: E | B | punteggio): " + " ; ".join(f"{r.n_max},{r.maschera},{r.dil}: {r.E:.3f} | {r.B:.3f} | {r.punteggio:.3f}" for r in T4.itertuples()))
for n in NMAX: b = TAB[TAB.n_max == n].sort_values("punteggio", ascending=False).iloc[0]; P(f"migliore n_max={n}: dil={int(b.dil)} fea={b.feather:g} E={b.E:.3f} B={b.B:.3f} punteggio={b.punteggio:.3f} | nested CV={OOF[n].mean() + 0.3 * L_i.mean():.3f}")
P(f"45 vs 33 fuori campione: {fmt(d45)} | a parità di compositing: dE={fmt(paired_boot(EE[j45], EE[bi]))} dB={fmt(paired_boot(BB[j45], BB[bi]))}")
P(f"per IoU: " + " | ".join(f"{r.n_max},{r.gruppo}: B={r.B:.3f}" for r in T7.itertuples()))
P(f"decisione: n_max={CF[FIN][0]} dil={CF[FIN][1]} feather={CF[FIN][2]:g} | punteggio stimato: fuori campione {fin_oof.mean() + 0.3 * L_i.mean():.3f}, maschera vera {S_vera.mean():.3f}")
P("##### FINE #####")
TAB.to_csv(f"{OUT_DIR}/p2b_griglia.csv", index=False); open(f"{OUT_DIR}/p2b_summary.txt", "w").write("\n".join(OUT))