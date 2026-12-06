# %% [markdown]
# # Fase 2 (versione 2 GPU) — Scelta del testo "a ciclo chiuso" con la dimostrazione + n_max su 99 esempi
#
# ## Idea
# Al test non conosciamo il risultato giusto su T, ma conosciamo la dimostrazione (S, Sp, MS). Proviamo ogni candidato di testo su S (dove sappiamo cosa dovrebbe uscire: Sp) e lo punteggiamo con la stessa E della metrica. Se il punteggio su S prevede quello su T, possiamo scegliere il testo senza vedere T.
#
# ## Cosa fa
# 1. Quattro candidati di testo per esempio: **A, A0, B, R**.
# 2. Ogni candidato è applicato a **T** (E_T, "vero") e a **S** (E_S, "proxy").
# 3. Test del proxy (correlazioni) e **selezione onesta**: scelta del candidato con E_S più alto, confrontata con "sempre B", "a caso" e oracolo.
# 4. **n_max 45 vs 33** su 99 esempi con la strategia B (maschera vera e maschera spostata di 10 px).
#
# ## Come usa 2 GPU senza andare in out-of-memory
# - Il processo del notebook tiene sulla GPU 0 solo CLIP e LPIPS (~1 GiB). **Non carica mai il transformer di SD3.**
# - I testi sono codificati una volta sola da soli codificatori di testo (T5 + 2 CLIP) sull'ULTIMA GPU, poi gli embedding stanno su CPU/disco e i codificatori vengono liberati.
# - Un **worker per GPU** (processo separato) carica solo transformer + VAE (~5.3 GiB di picco) e genera la sua metà degli edit. Gli edit falliti vengono registrati senza bloccare gli altri.
# - Le metriche si calcolano DOPO la generazione, quando i worker sono terminati.
# - Tutto passa dalla cache su disco (`p2_cache`): se la sessione cade si riprende; se hai la cache della Fase 1/2 precedente, riusa le immagini già generate (stessi semi e parametri).
#
# Incollami il blocco `##### RIEPILOGO_P2 ... ##### FINE` e gli eventuali errori.
# Prova rapida: `AML_NEX=8 AML_NFULL=20`.

# %%
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")        # meno frammentazione della memoria GPU
import sys, json, math, time, copy, gc, warnings, subprocess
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
SPEC_CSV = os.environ.get("AML_SPEC", "/kaggle/input/models/giovannavolpi/pred-mask/pytorch/default/2/und_spec.csv")
OLD_CACHE = os.environ.get("AML_P1_CACHE", "")             # opzionale: cartella p1_cache della Fase 1 (riusa le immagini già generate)
SD3_DIR  = os.environ.get("AML_SD3", "")
CLIP_ID  = "openai/clip-vit-base-patch32"
HF_SD3   = "stabilityai/stable-diffusion-3-medium-diffusers"
HF_ROOT  = os.environ.get("AML_HF_DIR", "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp/hf_models")
N_EX     = int(os.environ.get("AML_NEX", "25"))            # esempi per il test del proxy (quantili di |Δ_S|, come in Fase 1)
N_FULL   = int(os.environ.get("AML_NFULL", "99"))          # esempi per n_max 45 vs 33
CANDS    = ("A", "A0", "B", "R")
GEN_SIDE = 512
NMAX_HI  = 45
COMP_DIL, COMP_FEA = 2, 1.0                                # compositing (Fase 1: scelta poco critica con maschera vera)
SHIFT_PX, SHIFT_DIL = 10, 5                                # simula una maschera predetta (L≈0.76)
E_CASO, L_LOC = 0.046, 0.775
REF_B_E = 0.154                                            # E_T di B in Fase 1/2 (25 esempi): serve solo al controllo di coerenza
CROP_MARGIN, GRAY, SEED = 0.1, 128, 0
# ================================================================
assert torch.cuda.is_available(), "serve la GPU"
DEVICE = "cuda:0"; NG = max(torch.cuda.device_count(), 1)
CACHE = Path(OUT_DIR) / "p2_cache"; CACHE.mkdir(parents=True, exist_ok=True); os.makedirs(f"{OUT_DIR}/figs", exist_ok=True)
OUT, RES = [], {}
def P(s=""): OUT.append(str(s)); print(s)
def savefig(n): plt.tight_layout(); plt.savefig(f"{OUT_DIR}/figs/{n}.png", dpi=110, bbox_inches="tight"); plt.show()
np.random.seed(SEED); torch.manual_seed(SEED); T_START = time.time()
def elapsed(): return f"[{(time.time() - T_START) / 60:.0f} min]"
def gpu_free(): return " | ".join(f"GPU{g}: {torch.cuda.mem_get_info(g)[0] / 2**30:.1f}/{torch.cuda.mem_get_info(g)[1] / 2**30:.1f} GiB liberi" for g in range(NG))
def free_gpu():
    gc.collect()
    for g in range(NG):
        with torch.cuda.device(g): torch.cuda.empty_cache()
print(f"GPU: {NG} × {torch.cuda.get_device_name(0)} | {gpu_free()}")

# %% [markdown]
# ## 1. Dati e metrica (identici alle fasi precedenti; E calcolata anche sul lato S)

# %%
def find_split(name):
    c = [p for p in Path(DATA_DIR).rglob(name) if p.is_dir() and any(p.glob("example_*"))]; assert c, f"split {name} non trovato"; return sorted(c, key=lambda p: len(p.parts))[0]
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
_fS = clip_img([masked_crop(DATA[k]["S"], DATA[k]["MS"]) for k in KEYS]); _fSp = clip_img([masked_crop(DATA[k]["Sp"], DATA[k]["MS"]) for k in KEYS]); _fT = clip_img([masked_crop(DATA[k]["T"], DATA[k]["MT"]) for k in KEYS])
DS = {k: _fSp[i] - _fS[i] for i, k in enumerate(KEYS)}; FS = {k: _fS[i] for i, k in enumerate(KEYS)}; FT = {k: _fT[i] for i, k in enumerate(KEYS)}; NS = {k: float(np.linalg.norm(DS[k])) for k in KEYS}
def _E(dS, nS, dT):
    nT = float(np.linalg.norm(dT))
    if nS <= 1e-6 or nT <= 1e-6: return 0.0, 0.0, 0.0
    c = float(dS @ dT / (nS * nT)); r = nT / nS; return max(0., c) * min(1., r), c, r
def E_on(k, img, dom):
    """dom='T': E vera (ritaglio con MT, riferimento = T). dom='S': E-proxy (ritaglio con MS, riferimento = S): confronta il cambiamento ottenuto su S con quello di Sp."""
    m, ref = (DATA[k]["MT"], FT[k]) if dom == "T" else (DATA[k]["MS"], FS[k])
    return _E(DS[k], NS[k], clip_img([masked_crop(img, m)])[0] - ref)
def B_score(T, Tp, MT, tol=3):
    near = ndi.binary_dilation(MT, iterations=tol); a = np.asarray(T).astype(np.float32); b = np.asarray(Tp).astype(np.float32); c = np.where(near[..., None], a, b)
    t = lambda x: (torch.from_numpy(x).permute(2, 0, 1)[None] / 127.5 - 1).to(DEVICE)
    with torch.no_grad(): D = float(LP(t(a), t(c)).mean())
    return math.exp(-D / 0.1)
def composite(T, Tp, mask, dil=2, feather=1.0):
    m = ndi.binary_dilation(mask, iterations=dil) if dil > 0 else mask; w = np.clip(ndi.gaussian_filter(m.astype(np.float32), feather) if feather > 0 else m.astype(np.float32), 0, 1)[..., None]
    return Image.fromarray(np.clip(np.asarray(T).astype(np.float32) * (1 - w) + np.asarray(Tp).astype(np.float32) * w, 0, 255).astype(np.uint8))
def shift_mask(m, dx, dy): return np.roll(np.roll(m, dy, 0), dx, 1) if (dx or dy) else m
def eval_T(k, raw, dil=COMP_DIL, fea=COMP_FEA, mask=None):
    d = DATA[k]; im = composite(d["T"], raw, d["MT"] if mask is None else mask, dil, fea); e, c, r = E_on(k, im, "T"); return dict(E=e, cos=c, ratio=r, B=B_score(d["T"], im, d["MT"]))
def eval_S(k, raw):
    d = DATA[k]; e, c, r = E_on(k, composite(d["S"], raw, d["MS"], COMP_DIL, COMP_FEA), "S"); return dict(E=e, cos=c, ratio=r)
def paired_boot(a, b, n=4000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float); m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1); lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), ("MIGLIORA" if lo > 0 else "PEGGIORA" if hi < 0 else "NON DISTINGUIBILE")
def fmt(t): return f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}] → {t[3]}"
print("metrica pronta |", gpu_free())

# %% [markdown]
# ## 2. Testi e scelta degli esempi
# Schema sempre `(testo sorgente, testo obiettivo)`:
# - **A**: `cap_T → tgt_A` (didascalia di T + edit composto dal VLM)
# - **A0**: `cap_T → cap_T + ", with the {regione} {dopo}"`
# - **B**: `cap_S → cap_Sp` (le due didascalie della dimostrazione)
# - **R**: `"a {prima} {oggetto}" → "a {dopo} {oggetto}"` (solo l'edit, senza scena). Nota: in alcuni esempi i campi `object/before/after` del notebook 1 contengono frasi intere (parsing del VLM): R ne risente.

# %%
cands_ = [SPEC_CSV, f"{OUT_DIR}/und_spec.csv"] + ([str(p) for p in Path("/kaggle/input").rglob("und_spec.csv")] if Path("/kaggle/input").exists() else [])
SPEC = {}
for c_ in cands_:
    if c_ and os.path.exists(c_): SPEC = {r["id"]: r for r in pd.read_csv(c_).fillna("").to_dict("records")}; print("und_spec letto da", c_, "| righe", len(SPEC)); break
assert SPEC, "und_spec.csv non trovato"
def texts(k, st):
    s = SPEC[k]
    if st == "A":  return s["cap_T"], s["tgt_A"]
    if st == "A0": return s["cap_T"], s["tgt_A0"]
    if st == "B":  return s["cap_S"], s["cap_Sp"]
    if st == "R":
        if s["object"] and s["before"] and s["after"]: return f"a {s['before']} {s['object']}", f"a {s['after']} {s['object']}"
        return s["cap_S"], s["cap_Sp"]
    raise ValueError(st)
OK = [k for k in KEYS if SPEC.get(k, {}).get("cap_S") and SPEC[k].get("cap_Sp")]
order = sorted(OK, key=lambda k: NS[k]); SEL = [order[i] for i in np.linspace(0, len(order) - 1, N_EX).round().astype(int)]; SEL = [k for k in SEL if SPEC[k].get("cap_T") and SPEC[k].get("tgt_A")]
FULL = OK[:N_FULL]
print("esempi del test proxy:", len(SEL), "| esempi per n_max:", len(FULL))
for k in SEL[:2]: print(k, f"|Δ_S|={NS[k]:.2f}"); [print(f"   {st:2s}: {texts(k, st)[0][:55]!r} → {texts(k, st)[1][:55]!r}") for st in CANDS]
print(f"candidato R con campi veri: {sum(1 for k in SEL if SPEC[k]['object'] and SPEC[k]['before'] and SPEC[k]['after'])}/{len(SEL)}; R con campi lunghi (>6 parole): {sum(1 for k in SEL if len((SPEC[k]['object'] + ' ' + SPEC[k]['before'] + ' ' + SPEC[k]['after']).split()) > 12)}/{len(SEL)}")

# %% [markdown]
# ## 3. Generazione degli edit su più GPU (senza out-of-memory)
# **3a** codifica i testi (solo codificatori di testo, sull'ultima GPU) · **3b** scrive il worker · **3c** lancia un worker per GPU · **3d** `run()` legge dalla cache.

# %%
# ---------------- 3a: percorso di SD3, elenco degli edit mancanti, codifica dei testi ----------------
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
print("SD3:", SD3_PATH)
JOBS = [dict(k=k, st=st, dom=dom, n=33, seed=0) for st in CANDS for k in SEL for dom in ("T", "S")] + [dict(k=k, st="B", dom="T", n=n, seed=0) for k in FULL for n in (33, NMAX_HI)]
def job_file(j): return CACHE / f"{j['st']}_{j['dom']}_n{j['n']}_s{j['seed']}" / f"{j['k'].split('/')[1]}.png"
def job_old(j):
    if OLD_CACHE and j["dom"] == "T" and j["seed"] == 0: return Path(OLD_CACHE) / f"{j['st']}_n{j['n']}_gt13.5_gs3.5_s0" / f"{j['k'].split('/')[1]}.png"
    return None
seen, TODO = set(), []
for j in JOBS:
    key = (j["k"], j["st"], j["dom"], j["n"], j["seed"])
    if key in seen: continue
    seen.add(key); o = job_old(j)
    if job_file(j).exists() or (o is not None and o.exists()): continue
    j["src"], j["tar"] = texts(j["k"], j["st"]); TODO.append(j)
print(f"edit totali: {len(seen)} | già in cache: {len(seen) - len(TODO)} | da generare: {len(TODO)} | stima ≈ {len(TODO) * 22 / 60 / NG:.0f} min con {NG} GPU")

EMB_FILE = f"{HF_ROOT}/emb3_p2.pt"; os.makedirs(HF_ROOT, exist_ok=True)
def encode_all(prompts):
    """codifica con SOLO i codificatori di testo (T5 + CLIP-L + CLIP-G) sull'ultima GPU; ritorna embedding fp16 su CPU. Il prompt negativo ('') è uguale per tutti: salvato una volta."""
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
    prompts = list(dict.fromkeys(t for j in TODO for t in (j["src"], j["tar"]))); old = torch.load(EMB_FILE, map_location="cpu") if os.path.exists(EMB_FILE) else dict(prompts={}, uncond=None)
    need = [p for p in prompts if p not in old["prompts"]]; t0 = time.time()
    if need: new, unc = encode_all(need); old["prompts"].update(new); old["uncond"] = old["uncond"] or unc; torch.save(old, EMB_FILE)
    print(f"testi: {len(prompts)} richiesti, {len(need)} codificati ora in {time.time() - t0:.0f}s | file {EMB_FILE} ({os.path.getsize(EMB_FILE) / 2**30:.2f} GiB) | {gpu_free()}")
    del old; gc.collect()
else: print("niente da generare: tutto è già in cache")

# %%
# ---------------- 3b: script del worker (una copia per GPU; carica solo transformer + VAE) ----------------
WORKER = r'''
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
    out = Path(cfg["cache"]) / f"{j['st']}_{j['dom']}_n{j['n']}_s{j['seed']}" / f"{j['k'].split('/')[1]}.png"
    if out.exists(): continue
    try:
        key = (j["k"], j["dom"])
        if key not in X0: X0[key] = enc_img(Image.open(Path(cfg["train_dir"]) / j["k"].split("/")[1] / (j["dom"] + ".png")).convert("RGB"), cfg["side"])
        im = dec(flowedit(X0[key], j["src"], j["tar"], j["n"], j["seed"])); out.parent.mkdir(exist_ok=True, parents=True); im.save(out)
    except Exception as e:
        fails += 1; print(f"worker {shard}: FALLITO {j['k']} {j['st']} {j['dom']} n={j['n']}: {repr(e)[:200]}", flush=True); traceback.print_exc(); torch.cuda.empty_cache()
    if len(X0) > 60: X0.clear()
    if (i + 1) % 10 == 0: print(f"worker {shard}: {i + 1}/{len(jobs)} in {(time.time() - t0) / 60:.1f} min | picco memoria {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
print(f"worker {shard} finito: {len(jobs)} lavori, {fails} falliti, {(time.time() - t0) / 60:.1f} min", flush=True)
'''
open(f"{OUT_DIR}/p2_worker.py", "w").write(WORKER)
json.dump(dict(sd3=SD3_PATH, emb=EMB_FILE, cache=str(CACHE), train_dir=str(find_split("train")), side=GEN_SIDE, jobs=TODO), open(f"{OUT_DIR}/p2_jobs.json", "w"))
print("worker scritto | lavori:", len(TODO))

# %%
# ---------------- 3c: lancio un worker per GPU, con barra di avanzamento sulle immagini effettivamente create ----------------
if TODO:
    free_gpu(); procs = []
    for g in range(NG):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)); lg = open(f"{OUT_DIR}/p2_worker{g}.log", "w")
        procs.append(subprocess.Popen([sys.executable, f"{OUT_DIR}/p2_worker.py", f"{OUT_DIR}/p2_jobs.json", str(g), str(NG)], env=env, stdout=lg, stderr=subprocess.STDOUT)); time.sleep(25)   # avvio sfalsato (RAM)
    bar = tqdm(total=len(TODO), desc="generazione (tutte le GPU)"); prev = 0; t0 = time.time(); last_msg = 0
    while any(p.poll() is None for p in procs):
        done = sum(job_file(j).exists() for j in TODO); bar.update(done - prev); prev = done
        if time.time() - last_msg > 300: print(f"{elapsed()} generati {done}/{len(TODO)} | {gpu_free()}"); last_msg = time.time()
        time.sleep(15)
    done = sum(job_file(j).exists() for j in TODO); bar.update(done - prev); bar.close()
    print(f"generati {done}/{len(TODO)} in {(time.time() - t0) / 60:.1f} min | codici di uscita: {[p.returncode for p in procs]}")
    missing = [j for j in TODO if not job_file(j).exists()]
    if missing or any(p.returncode for p in procs):
        for g in range(NG): print(f"--- ultime righe del log worker {g} ---"); print("".join(open(f"{OUT_DIR}/p2_worker{g}.log").readlines()[-15:]))
        raise RuntimeError(f"mancano {len(missing)} edit: rilancia 3a→3c (riprende solo i mancanti) e incollami le righe di log qui sopra")
print("OK: tutte le immagini sono in cache |", gpu_free())

# %%
# ---------------- 3d: run() legge SOLO dalla cache ----------------
def run(k, st, dom="T", n_max=33, seed=0):
    f = CACHE / f"{st}_{dom}_n{n_max}_s{seed}" / f"{k.split('/')[1]}.png"
    if f.exists(): return Image.open(f).convert("RGB")
    o = job_old(dict(k=k, st=st, dom=dom, n=n_max, seed=seed))
    if o is not None and o.exists(): return Image.open(o).convert("RGB")
    raise FileNotFoundError(f"immagine mancante in cache: {f} (rilancia 3a→3c)")
N_GEN = [len(TODO)]; print("run() legge dalla cache")

# %% [markdown]
# ## 4. Test del proxy: ogni candidato è applicato a T (E_T, "vero") e a S (E_S, "proxy")
# Se per un candidato E_S è alto, quel testo applicato alla scena dimostrata riproduce il cambiamento di Sp. La domanda è se questo prevede E_T.

# %%
ROWS = []
for st in CANDS:
    for k in tqdm(SEL, desc=f"candidato {st}"):
        eT = eval_T(k, run(k, st, "T")); eS = eval_S(k, run(k, st, "S"))
        ROWS.append(dict(key=k, cand=st, E_T=eT["E"], cos_T=eT["cos"], amp_T=eT["ratio"], B=eT["B"], E_S=eS["E"], cos_S=eS["cos"], amp_S=eS["ratio"]))
    r = pd.DataFrame([x for x in ROWS if x["cand"] == st])
    print(f"{elapsed()} {st}: E_T medio={r.E_T.mean():.3f} | E_S medio={r.E_S.mean():.3f} | B (compositing)={r.B.mean():.3f} | Spearman E_S~E_T = {spearmanr(r.E_S, r.E_T)[0]:+.2f}")
DF = pd.DataFrame(ROWS); WT = DF.pivot(index="key", columns="cand", values="E_T").loc[SEL]; WS = DF.pivot(index="key", columns="cand", values="E_S").loc[SEL]; DF.to_csv(f"{OUT_DIR}/p2_proxy_rows.csv", index=False)
if N_EX == 25:
    ok_chk = abs(WT["B"].mean() - REF_B_E) < 0.01
    P(f"[CHECK] E_T di B = {WT['B'].mean():.3f} vs {REF_B_E:.3f} della sessione precedente → " + ("OK (la generazione multi-GPU riproduce i risultati)" if ok_chk else "ATTENZIONE: differisce; controlla pesi, semi o testi"))

# %% [markdown]
# ### 4a. Il proxy prevede E_T? (tre modi di guardarlo)
# - **Pooled**: tutte le coppie (esempio, candidato). Può essere gonfiata se E_S e E_T dipendono entrambi dall'esempio.
# - **Fra esempi, per candidato**: per un candidato fisso, esempi con E_S alto hanno E_T alto?
# - **Dentro l'esempio**: a parità di esempio, il candidato con E_S più alto ha anche E_T più alto? È ciò che serve per *scegliere*.

# %%
pooled = spearmanr(DF.E_S, DF.E_T)[0]; within = []
for k in SEL:
    a, b = WS.loc[k].values, WT.loc[k].values
    if np.std(a) > 1e-9 and np.std(b) > 1e-9: within.append(spearmanr(a, b)[0])
rng = np.random.default_rng(0); bp = [spearmanr(DF.iloc[i].E_S, DF.iloc[i].E_T)[0] for i in (rng.integers(0, len(DF), len(DF)) for _ in range(500))]
P(); P("=== [1] IL PROXY E_S PREVEDE E_T? ===")
P(f"pooled (n={len(DF)} coppie): Spearman={pooled:+.2f}  IC95 bootstrap [{np.percentile(bp, 2.5):+.2f},{np.percentile(bp, 97.5):+.2f}]")
P("fra esempi, per candidato: " + " | ".join(f"{st}: {spearmanr(WS[st], WT[st])[0]:+.2f}" for st in CANDS))
P(f"dentro l'esempio (media su {len(within)} esempi con variazione): Spearman medio={np.mean(within):+.2f} | quota di esempi con correlazione>0: {np.mean(np.array(within) > 0):.0%}")
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3)); col = dict(zip(CANDS, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
for st in CANDS: q = DF[DF.cand == st]; ax[0].scatter(q.E_S, q.E_T, s=22, c=col[st], label=st, alpha=.75)
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("E_S (proxy: edit su S)"); ax[0].set_ylabel("E_T (vero: edit su T)"); ax[0].set_title(f"proxy vs vero (pooled ρ={pooled:+.2f})"); ax[0].legend(fontsize=8)
ax[1].bar(CANDS, [WT[c].mean() for c in CANDS], color=[col[c] for c in CANDS], alpha=.8, label="E_T"); ax[1].plot(CANDS, [WS[c].mean() for c in CANDS], "ko--", label="E_S"); ax[1].axhline(E_CASO, color="gray", ls=":", label="caso"); ax[1].set_title("medie per candidato"); ax[1].legend(fontsize=8)
ax[2].hist(within, bins=12, color="steelblue"); ax[2].axvline(0, color="k"); ax[2].axvline(np.mean(within), color="r", ls="--"); ax[2].set_title("correlazione E_S~E_T dentro ogni esempio"); savefig("P2_proxy")

# %% [markdown]
# ### 4b. Selezione onesta: scegliere il candidato guardando solo E_S
# La regola usa informazione disponibile al test (S, Sp, MS e i testi). Confronti: **sempre B** (scelta guardando E_T, quindi leggermente ottimistica), **scelta a caso** (isola il valore del proxy) e **oracolo** (guarda E_T: limite superiore non realizzabile).

# %%
sel_c = WS.idxmax(axis=1); E_sel = np.array([WT.loc[k, sel_c[k]] for k in SEL]); E_or = WT.max(axis=1).values; E_rand = WT.mean(axis=1).values
P(); P("=== [2] SELEZIONE A CICLO CHIUSO (E_T ottenuto) ===")
P(f"scelta con E_S: {E_sel.mean():.3f} | sempre B: {WT['B'].mean():.3f} | media dei candidati (a caso): {E_rand.mean():.3f} | oracolo: {E_or.mean():.3f}"); P(f"candidati scelti: {sel_c.value_counts().to_dict()}")
g1 = paired_boot(E_sel, WT["B"].values); g2 = paired_boot(E_sel, E_rand); P(f"scelta-E_S vs sempre-B: {fmt(g1)}"); P(f"scelta-E_S vs scelta a caso: {fmt(g2)}  ← valore del proxy")
for st in ("A", "A0", "R"): P(f"  B vs {st}: {fmt(paired_boot(WT['B'].values, WT[st].values))}")
RES["proxy"] = dict(pooled=float(pooled), within=float(np.mean(within)), sel=float(E_sel.mean()), B=float(WT["B"].mean()), rand=float(E_rand.mean()), oracle=float(E_or.mean()), vs_B=g1, vs_rand=g2)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].bar(["a caso", "sempre B", "scelta E_S", "oracolo"], [E_rand.mean(), WT["B"].mean(), E_sel.mean(), E_or.mean()], color=["#bbb", "tab:green", "tab:purple", "#444"]); ax[0].axhline(E_CASO, color="r", ls=":"); ax[0].set_ylabel("E_T medio"); ax[0].set_title("quanto vale scegliere col proxy")
ax[1].hist(E_sel - WT["B"].values, bins=15, color="tab:purple", alpha=.8); ax[1].axvline(0, color="k"); ax[1].set_title("E_T(scelta E_S) − E_T(B), per esempio"); savefig("P2_selezione")
dlt = pd.Series(E_sel - WT["B"].values, index=SEL).sort_values(); show = list(dlt.index[:2]) + list(dlt.index[-2:])
fig, ax = plt.subplots(len(show), 6, figsize=(16, 2.8 * len(show)))
for r_, k in enumerate(show):
    d = DATA[k]; c_ = sel_c[k]; Tc = composite(d["T"], run(k, c_, "T"), d["MT"], COMP_DIL, COMP_FEA); Sc = composite(d["S"], run(k, c_, "S"), d["MS"], COMP_DIL, COMP_FEA); Tb = composite(d["T"], run(k, "B", "T"), d["MT"], COMP_DIL, COMP_FEA)
    pan = [(masked_crop(d["S"], d["MS"]), "ritaglio S"), (masked_crop(d["Sp"], d["MS"]), "ritaglio Sp (obiettivo)"), (masked_crop(Sc, d["MS"]), f"S' con {c_}\nE_S={WS.loc[k, c_]:.2f}"), (d["T"], "T"), (Tc, f"T' con {c_}\nE_T={WT.loc[k, c_]:.2f}"), (masked_crop(Tb, d["MT"]), f"vista CLIP T' con B\nE_T={WT.loc[k, 'B']:.2f}")]
    for c, (im, tt) in enumerate(pan): ax[r_, c].imshow(im); ax[r_, c].axis("off"); ax[r_, c].set_title(tt, fontsize=7)
    ax[r_, 0].set_title(f"{k.split('/')[1]} Δ={dlt[k]:+.2f}", fontsize=7, loc="left")
plt.suptitle("righe 1-2: la selezione peggiora rispetto a B; righe 3-4: migliora", y=1.0); savefig("P2_galleria_selezione")

# %% [markdown]
# ## 5. n_max 45 vs 33 su tutti i 99 esempi (strategia B)
# Un solo confronto pianificato, appaiato. Valutazione con maschera vera e con maschera spostata di 10 px (compositing `dil=5`).

# %%
rows = []
for i, k in enumerate(tqdm(FULL, desc="n_max 33 vs 45")):
    r = dict(key=k, nS=NS[k])
    for n in (33, NMAX_HI):
        raw = run(k, "B", "T", n_max=n); a = eval_T(k, raw); b = eval_T(k, raw, SHIFT_DIL, COMP_FEA, mask=shift_mask(DATA[k]["MT"], SHIFT_PX, 0))
        r.update({f"E_{n}": a["E"], f"cos_{n}": a["cos"], f"amp_{n}": a["ratio"], f"B_{n}": a["B"], f"Esh_{n}": b["E"], f"Bsh_{n}": b["B"]})
    rows.append(r)
    if (i + 1) % 20 == 0: q = pd.DataFrame(rows); print(f"{elapsed()} {i+1}/{len(FULL)}: E(33)={q.E_33.mean():.3f}  E(45)={q.E_45.mean():.3f}  dE={q.E_45.mean()-q.E_33.mean():+.3f}")
NM = pd.DataFrame(rows).set_index("key"); NM.to_csv(f"{OUT_DIR}/p2_nmax_rows.csv")
d_E = paired_boot(NM.E_45, NM.E_33); d_sh = paired_boot(NM.Esh_45, NM.Esh_33); sc = lambda E, Bv: 0.3 * L_LOC + 0.5 * E.mean() + 0.2 * Bv.mean()
P(); P(f"=== [3] n_max 45 vs 33, strategia B, n={len(NM)} ===")
P(f"E: 33 → {NM.E_33.mean():.3f} | 45 → {NM.E_45.mean():.3f} | dE = {fmt(d_E)}")
P(f"coseno medio: {NM.cos_33.mean():.3f} → {NM.cos_45.mean():.3f} | ampiezza mediana: {NM.amp_33.median():.2f} → {NM.amp_45.median():.2f} | B (comp.): {NM.B_33.mean():.3f} → {NM.B_45.mean():.3f}")
P(f"maschera spostata {SHIFT_PX}px (dil={SHIFT_DIL}): E {NM.Esh_33.mean():.3f} → {NM.Esh_45.mean():.3f} (dE={fmt(d_sh)}) | B {NM.Bsh_33.mean():.3f} → {NM.Bsh_45.mean():.3f}")
P(f"punteggio stimato (L={L_LOC}): n_max=33 → {sc(NM.E_33, NM.B_33):.3f}, n_max=45 → {sc(NM.E_45, NM.B_45):.3f} | con maschera spostata: {sc(NM.Esh_33, NM.Bsh_33):.3f} → {sc(NM.Esh_45, NM.Bsh_45):.3f}")
tert = pd.qcut(NM.nS, 3, labels=["edit piccolo", "edit medio", "edit grande"]); P("per ampiezza dell'edit |Δ_S|: " + " | ".join(f"{t}: dE={(NM.E_45 - NM.E_33)[tert == t].mean():+.3f}" for t in tert.cat.categories))
RES["nmax"] = dict(E33=float(NM.E_33.mean()), E45=float(NM.E_45.mean()), dE=d_E, dE_shift=d_sh)
dd = NM.E_45 - NM.E_33; fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
ax[0].hist(dd, bins=25, color="tab:blue", alpha=.8); ax[0].axvline(0, color="k"); ax[0].axvline(dd.mean(), color="r", ls="--", label=f"media {dd.mean():+.3f}"); ax[0].legend(); ax[0].set_title("E(45) − E(33), per esempio")
ax[1].scatter(NM.E_33, NM.E_45, s=16); ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set_xlabel("E con n_max=33"); ax[1].set_ylabel("E con n_max=45"); ax[1].set_title("un punto = un esempio (sopra la diagonale = 45 meglio)")
ax[2].scatter(NM.nS, dd, s=16); ax[2].axhline(0, color="k"); ax[2].set_xlabel("|Δ_S| (ampiezza dell'edit dimostrato)"); ax[2].set_ylabel("guadagno di 45"); ax[2].set_title("il guadagno dipende dall'ampiezza dell'edit?"); savefig("P2_nmax")
ex = list(dd.sort_values().index[:2]) + list(dd.sort_values().index[-2:]); fig, ax = plt.subplots(len(ex), 4, figsize=(11, 2.8 * len(ex)))
for r_, k in enumerate(ex):
    d = DATA[k]; ims = [(d["T"], "T"), (composite(d["T"], run(k, "B", "T", n_max=33), d["MT"], COMP_DIL, COMP_FEA), f"n_max=33 E={NM.loc[k,'E_33']:.2f}"), (composite(d["T"], run(k, "B", "T", n_max=45), d["MT"], COMP_DIL, COMP_FEA), f"n_max=45 E={NM.loc[k,'E_45']:.2f}"), (masked_crop(d["Sp"], d["MS"]), "ritaglio Sp (obiettivo)")]
    for c, (im, tt) in enumerate(ims): ax[r_, c].imshow(im); ax[r_, c].axis("off"); ax[r_, c].set_title(tt, fontsize=8)
    ax[r_, 0].set_title(f"{k.split('/')[1]}  guadagno {dd[k]:+.2f}", fontsize=8, loc="left")
plt.suptitle("righe 1-2: 45 peggiora; righe 3-4: 45 migliora", y=1.0); savefig("P2_nmax_galleria")

# %% [markdown]
# ## 6. Riepilogo da incollare
# - proxy **dentro l'esempio** > ~0.2 *e* "scelta-E_S vs caso" MIGLIORA → il ciclo chiuso funziona.
# - proxy ≈ 0 o selezione non distinguibile da "sempre B" → i candidati non si scelgono bene guardando S: Fase 3.
# - n_max=45 MIGLIORA (IC > 0) → default 45; se NON DISTINGUIBILE restiamo a 33 (più veloce).

# %%
P(); P("##### RIEPILOGO_P2 v2 #####")
P(f"n_proxy={len(SEL)} candidati={CANDS} | n_nmax={len(NM)} | edit generati in questa sessione={N_GEN[0]} | GPU={NG} | tempo={elapsed()}")
P("medie per candidato (E_T vero | E_S proxy): " + " | ".join(f"{c}: {WT[c].mean():.3f} | {WS[c].mean():.3f}" for c in CANDS))
P(f"proxy: pooled={pooled:+.2f} | dentro l'esempio={np.mean(within):+.2f} | fra esempi per candidato: " + ", ".join(f"{c} {spearmanr(WS[c], WT[c])[0]:+.2f}" for c in CANDS))
P(f"selezione: E_S={E_sel.mean():.3f} | sempre B={WT['B'].mean():.3f} | a caso={E_rand.mean():.3f} | oracolo={E_or.mean():.3f} | scelti: {sel_c.value_counts().to_dict()}"); P(f"  vs B: {fmt(g1)} | vs caso: {fmt(g2)}")
P(f"n_max 45 vs 33 (n={len(NM)}): E {NM.E_33.mean():.3f}→{NM.E_45.mean():.3f} dE={fmt(d_E)} | maschera spostata: dE={fmt(d_sh)} | B {NM.B_33.mean():.3f}→{NM.B_45.mean():.3f}")
P(f"punteggio stimato: n_max33={sc(NM.E_33, NM.B_33):.3f} n_max45={sc(NM.E_45, NM.B_45):.3f} (maschera vera) | {sc(NM.Esh_33, NM.Bsh_33):.3f} → {sc(NM.Esh_45, NM.Bsh_45):.3f} (maschera spostata)")
P("##### FINE #####")
json.dump(RES, open(f"{OUT_DIR}/p2_results.json", "w"), indent=1, default=str); open(f"{OUT_DIR}/p2_summary.txt", "w").write("\n".join(OUT))