# %% [markdown]
# # Notebook finale — Produzione delle 99 immagini T′ del test (pipeline scelta nelle fasi 0–3)
#
# ## Pipeline
# 1. **Localizzazione:** maschera predetta di T (dal notebook di localizzazione: `pred_masks_test.npz`, centroidi in `loc_test.csv`).
# 2. **Edit:** FlowEdit su SD3 con la strategia **B**: testo sorgente = didascalia di S, testo obiettivo = didascalia di Sp, applicati a T. Parametri del paper: 50 passi, `n_max=33`, CFG 3.5/13.5, seme 0, immagine portata a 512 px e riportata a 256 (Fase 2: `n_max=45` non migliora il punteggio con maschere reali).
# 3. **Compositing:** l'uscita di SD3 è incollata solo dentro la maschera predetta (`dil=0`, `feather=1`: la configurazione scelta con nested CV nel notebook B); fuori dalla maschera resta T originale (così B≈0.92 invece di ≈0.3).
# 4. **Consegna:** immagini T′ 256×256 e coordinate (x, y).
#
# ## Cosa il notebook verifica (il test non ha MT: la metrica vera non si può calcolare)
# - le maschere predette ci sono tutte, non sono vuote, e i loro centroidi coincidono con `loc_test.csv`;
# - fuori dalla maschera allargata, T′ è identica a T (pixel per pixel);
# - **validazione end-to-end su esempi di train** con le maschere fuori campione (le stesse operazioni, su 20 esempi): E, B e punteggio stimato devono essere in linea con quanto misurato (≈0.47 sul train);
# - galleria visiva di esempi del test.
#
# ## Formato di consegna (ufficiale)
# - **`submission.csv`** con le colonne `id,x,y,image`: `x` e `y` sono il centroide della maschera predetta (in [0,255], origine in alto a sinistra), `image` è il PNG RGB 256×256 di T′ in base64, senza prefisso data-URL. Tutti gli ID del test, ciascuno una volta.
# - File intermedi: `predictions/<id>/image.png` e `predictions/<id>/point.json` (`{"x": ..., "y": ...}`).
# - Prima di chiudere il notebook rilegge `submission.csv`, decodifica ogni immagine e controlla: dimensione, modo RGB, coordinate finite in [0,255], ID unici e uguali a quelli del test (e, se nel dataset c'è un file di esempio della submission, anche il formato degli ID).
#
# Generazione su 2 GPU con lo schema a basso consumo di memoria della Fase 2 (il notebook non carica mai il transformer; i testi sono codificati da soli codificatori di testo; un worker per GPU con transformer + VAE).
# **Tempo:** ~25 min (≈ 120 edit su 2 GPU) + ~5 min di codifica testi + ~3 min di controlli. Incollami il blocco `##### RIEPILOGO_FINALE ... ##### FINE`.

# %%
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys, json, math, time, gc, shutil, warnings, subprocess, zipfile
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from tqdm.auto import tqdm
import torch, torch.nn.functional as TF
warnings.filterwarnings("ignore")

# ============================ CONFIG ============================
DATA_DIR = os.environ.get("AML_DATA", "/kaggle/input/datasets/lorenzoarcioni/part-2")
OUT_DIR  = os.environ.get("AML_OUT", "/kaggle/working")
SPEC_CSV = os.environ.get("AML_SPEC", "/kaggle/input/models/giovannavolpi/pred-mask/pytorch/default/3/und_spec.csv")   # und_spec.csv (righe 'test/...' e 'train/...')
LOC_DIR  = os.environ.get("AML_LOC", "")                    # cartella con pred_masks_test.npz e loc_test.csv (se vuoto: cerca in /kaggle/input e /kaggle/working)
OOF_DIR  = os.environ.get("AML_OOF", "/kaggle/input/models/giovannavolpi/pred-mask/pytorch/default/3")                  # oof_masks_train.npz + loc_oof_train.csv (per la validazione)
SD3_DIR  = os.environ.get("AML_SD3", "")
CLIP_ID  = "openai/clip-vit-base-patch32"
HF_SD3   = "stabilityai/stable-diffusion-3-medium-diffusers"
HF_ROOT  = os.environ.get("AML_HF_DIR", "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp/hf_models")
HP = dict(n_max=int(os.environ.get("AML_NMAX", "33")), g_src=3.5, g_tar=13.5, seed=0, side=512)      # FlowEdit
DIL, FEA = int(os.environ.get("AML_DIL", "0")), float(os.environ.get("AML_FEA", "1.0"))               # compositing
N_VAL    = int(os.environ.get("AML_NVAL", "20"))            # esempi di train per la validazione end-to-end (0 = salta)
N_TEST_LIMIT = int(os.environ.get("AML_NTEST", "0")) or None # prova rapida: solo i primi N del test
ID_FORMAT = os.environ.get("AML_ID_FORMAT", "auto")          # "name" = example_013, "int" = 13, "auto" = come in un eventuale file di esempio nel dataset (altrimenti "name")
CROP_MARGIN, GRAY, SEED = 0.1, 128, 0
EXPECTED = dict(score=0.473, E=0.113, B=0.923)               # stime sul train (notebook B, maschere predette fuori campione, n_max=33, dil=0, feather=1)
# ================================================================
assert torch.cuda.is_available(), "serve la GPU"
DEVICE = "cuda:0"; NG = max(torch.cuda.device_count(), 1)
CACHE = Path(OUT_DIR) / "final_cache"; CACHE.mkdir(parents=True, exist_ok=True); os.makedirs(f"{OUT_DIR}/figs", exist_ok=True)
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
    c = [p for p in Path(DATA_DIR).rglob(name) if p.is_dir() and any(p.glob("example_*"))]; assert c, f"split {name} non trovato"; return sorted(c, key=lambda p: len(p.parts))[0]
print(f"GPU: {NG} × {torch.cuda.get_device_name(0)} | {gpu_free()}")

# %% [markdown]
# ## 1. Dati del test, maschere predette, testi

# %%
TEST_DIR = find_split("test"); TRAIN_DIR = find_split("train")
TEST_IDS = sorted(p.name for p in TEST_DIR.glob("example_*"))[:N_TEST_LIMIT]; print("test:", len(TEST_IDS), "esempi |", TEST_DIR)
def load_img(split_dir, ex, name): return Image.open(split_dir / ex / name).convert("RGB")
T_IMG = {ex: load_img(TEST_DIR, ex, "T.png") for ex in TEST_IDS}; assert all(im.size == (256, 256) for im in T_IMG.values()), "T non è 256×256"
def find_files(name, hint=""):
    roots = [Path(p) for p in (hint, "/kaggle/input", OUT_DIR) if p and Path(p).exists()]; out = []
    for r in roots: out += [r] if (r.is_file() and r.name == name) else list(r.rglob(name))
    return out
mc, lc = find_files("pred_masks_test.npz", LOC_DIR), find_files("loc_test.csv", LOC_DIR)
assert mc and lc, "non trovo pred_masks_test.npz e loc_test.csv: imposta AML_LOC (cartella con i file del notebook di localizzazione)"
print("pred_masks_test.npz trovati:", [str(p) for p in mc]); print("loc_test.csv trovati:", [str(p) for p in lc])
ZM = np.load(mc[0]); LOCT = pd.read_csv(lc[0]).set_index("id"); print("uso:", mc[0], "e", lc[0])
MASK_T = {ex: ZM[ex].astype(bool) for ex in TEST_IDS}
miss = [ex for ex in TEST_IDS if ex not in ZM.files or ex not in LOCT.index]; empty = [ex for ex in TEST_IDS if ex in MASK_T and not MASK_T[ex].any()]
cen = {ex: (np.nonzero(MASK_T[ex])[1].mean(), np.nonzero(MASK_T[ex])[0].mean()) for ex in TEST_IDS if ex not in miss and ex not in empty}
dcen = np.array([np.hypot(cen[ex][0] - LOCT.loc[ex, "x"], cen[ex][1] - LOCT.loc[ex, "y"]) for ex in cen]); area = np.array([MASK_T[ex].mean() for ex in cen])
P("=== [1] CONTROLLI SULLE MASCHERE PREDETTE ===")
P(f"mancanti: {len(miss)} {miss[:5]} | vuote: {len(empty)} {empty[:5]} | area mediana {np.median(area):.1%} (min {area.min():.1%}, max {area.max():.1%})")
P(f"distanza fra centroide della maschera e (x,y) di loc_test.csv: mediana {np.median(dcen):.2f}px, max {dcen.max():.2f}px → " + ("OK (coerenti)" if dcen.max() < 1.5 else "ATTENZIONE: i file potrebbero non provenire dalla stessa esecuzione; usa quelli del notebook di localizzazione finale"))
assert not miss, "maschere/coordinate mancanti per alcuni esempi del test"
cands_ = [SPEC_CSV, f"{OUT_DIR}/und_spec.csv"] + [str(p) for p in find_files("und_spec.csv")]; SPEC = {}
for c_ in cands_:
    if c_ and os.path.exists(c_): SPEC = {r["id"]: r for r in pd.read_csv(c_).fillna("").to_dict("records")}; print("und_spec letto da", c_, "| righe", len(SPEC)); break
assert all(SPEC.get(f"test/{ex}", {}).get("cap_S") and SPEC[f"test/{ex}"].get("cap_Sp") for ex in TEST_IDS), "mancano cap_S/cap_Sp per alcuni esempi del test"
for ex in TEST_IDS[:2]: print(f"  {ex}: {SPEC[f'test/{ex}']['cap_S'][:60]!r} → {SPEC[f'test/{ex}']['cap_Sp'][:60]!r}")

# validazione: esempi di train con maschere fuori campione (se disponibili)
VAL = []; OOFM = {}
if N_VAL > 0:
    try:
        zp = np.load(find_files("oof_masks_train.npz", OOF_DIR)[0]); keys_tr = sorted(f"train/{p.name}" for p in TRAIN_DIR.glob("example_*")); VAL = [keys_tr[i] for i in np.linspace(0, len(keys_tr) - 1, N_VAL).round().astype(int)]
        OOFM = {k: zp[k.split("/")[1]].astype(bool) for k in VAL}; assert all(SPEC.get(k, {}).get("cap_S") for k in VAL); print(f"validazione su {len(VAL)} esempi di train con le maschere fuori campione")
    except Exception as e: VAL = []; print("validazione end-to-end saltata:", repr(e)[:120])

# %% [markdown]
# ## 2. Elenco degli edit e codifica dei testi (solo codificatori di testo, ultima GPU)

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
def raw_file(key): return CACHE / "raw" / (key.replace("/", "__") + f"_n{HP['n_max']}.png")
ALLJ = [dict(key=f"test/{ex}", img=str(TEST_DIR / ex / "T.png")) for ex in TEST_IDS] + [dict(key=k, img=str(TRAIN_DIR / k.split("/")[1] / "T.png")) for k in VAL]
TODO = []
for j in ALLJ:
    if raw_file(j["key"]).exists(): continue
    j["src"], j["tar"], j["out"] = SPEC[j["key"]]["cap_S"], SPEC[j["key"]]["cap_Sp"], str(raw_file(j["key"])); TODO.append(j)
print(f"edit totali: {len(ALLJ)} | già in cache: {len(ALLJ) - len(TODO)} | da generare: {len(TODO)} | stima ≈ {len(TODO) * 22 / 60 / NG:.0f} min con {NG} GPU")
SD3_PATH = find_sd3()
if TODO and not SD3_PATH:
    from huggingface_hub import snapshot_download
    t0 = time.time(); SD3_PATH = snapshot_download(HF_SD3, local_dir=f"{HF_ROOT}/sd3", token=hf_token(), ignore_patterns=["*.md", ".gitattributes", "*.jpg", "*.png", "*.jpeg"], max_workers=8); print(f"SD3 scaricato in {(time.time()-t0)/60:.1f} min")
print("SD3:", SD3_PATH); EMB_FILE = f"{HF_ROOT}/emb3_final.pt"; os.makedirs(HF_ROOT, exist_ok=True)
def encode_all(prompts):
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
    prompts = list(dict.fromkeys(t for j in TODO for t in (j["src"], j["tar"]))); old = torch.load(EMB_FILE, map_location="cpu") if os.path.exists(EMB_FILE) else dict(prompts={}, uncond=None); need = [p for p in prompts if p not in old["prompts"]]; t0 = time.time()
    if need: new, unc = encode_all(need); old["prompts"].update(new); old["uncond"] = old["uncond"] or unc; torch.save(old, EMB_FILE)
    print(f"testi: {len(prompts)} richiesti, {len(need)} codificati in {time.time() - t0:.0f}s | {gpu_free()}"); del old; gc.collect()

# %% [markdown]
# ## 3. Generazione su 2 GPU (un worker per GPU)

# %%
WORKER = r"""
import os, sys, json, copy, time, traceback
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np, torch
from PIL import Image
from pathlib import Path
cfg = json.load(open(sys.argv[1])); shard, nsh = int(sys.argv[2]), int(sys.argv[3]); HP = cfg["hp"]; dev = "cuda"
from diffusers import StableDiffusion3Pipeline
pipe = StableDiffusion3Pipeline.from_pretrained(cfg["sd3"], torch_dtype=torch.float16, text_encoder=None, text_encoder_2=None, text_encoder_3=None, tokenizer=None, tokenizer_2=None, tokenizer_3=None)
pipe.set_progress_bar_config(disable=True); pipe.transformer.to(dev).eval(); pipe.vae.to(dev).eval()
EE = torch.load(cfg["emb"], map_location="cpu"); EMB, UNC = EE["prompts"], EE["uncond"]; NPE, NPP = UNC[0].to(dev), UNC[1].to(dev)
SCALE, SHIFT = pipe.vae.config.scaling_factor, pipe.vae.config.shift_factor
_s = copy.deepcopy(pipe.scheduler); _s.set_timesteps(50, device=dev); TS, SG = _s.timesteps, _s.sigmas.float().cpu().numpy()
print(f"worker {shard}: pronto, GPU in uso {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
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
    pe_s, pp_s = (x.to(dev) for x in EMB[src]); pe_t, pp_t = (x.to(dev) for x in EMB[tar])
    pe, pp = torch.cat([NPE, pe_s, NPE, pe_t]), torch.cat([NPP, pp_s, NPP, pp_t]); g = torch.Generator(device=dev).manual_seed(HP["seed"])
    def v_fn(i, zs, zt):
        v = pipe.transformer(hidden_states=torch.cat([zs, zs, zt, zt]).half(), timestep=TS[i].expand(4), encoder_hidden_states=pe, pooled_projections=pp, return_dict=False)[0].float()
        a, b, c, d = v.chunk(4); return a + HP["g_src"] * (b - a), c + HP["g_tar"] * (d - c)
    return flowedit_core(x0, SG, HP["n_max"], v_fn, lambda: torch.randn(x0.shape, generator=g, device=dev, dtype=torch.float32))
jobs = cfg["jobs"][shard::nsh]; t_all = time.time(); fails = 0
for i, j in enumerate(jobs):
    out = Path(j["out"])
    if out.exists(): continue
    try:
        im = dec(flowedit(enc_img(Image.open(j["img"]).convert("RGB")), j["src"], j["tar"])); out.parent.mkdir(parents=True, exist_ok=True); im.save(out)
    except Exception as e:
        fails += 1; print(f"worker {shard}: FALLITO {j['key']}: {repr(e)[:200]}", flush=True); traceback.print_exc(); torch.cuda.empty_cache()
    if (i + 1) % 10 == 0: print(f"worker {shard}: {i + 1}/{len(jobs)} in {(time.time() - t_all) / 60:.1f} min | picco memoria {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
print(f"worker {shard} finito: {len(jobs)} lavori, {fails} falliti, {(time.time() - t_all) / 60:.1f} min", flush=True)
"""
if TODO:
    open(f"{OUT_DIR}/final_worker.py", "w").write(WORKER); json.dump(dict(sd3=SD3_PATH, emb=EMB_FILE, hp=HP, jobs=TODO), open(f"{OUT_DIR}/final_jobs.json", "w")); free_gpu(); procs = []
    for g in range(NG):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)); lg = open(f"{OUT_DIR}/final_worker{g}.log", "w")
        procs.append(subprocess.Popen([sys.executable, f"{OUT_DIR}/final_worker.py", f"{OUT_DIR}/final_jobs.json", str(g), str(NG)], env=env, stdout=lg, stderr=subprocess.STDOUT)); time.sleep(25)
    bar = tqdm(total=len(TODO), desc="immagini generate"); prev = 0; last = 0; t0 = time.time()
    while any(p.poll() is None for p in procs):
        done = sum(Path(j["out"]).exists() for j in TODO); bar.update(done - prev); prev = done
        if time.time() - last > 300: print(f"{elapsed()} {done}/{len(TODO)} | {gpu_free()}"); last = time.time()
        time.sleep(15)
    done = sum(Path(j["out"]).exists() for j in TODO); bar.update(done - prev); bar.close(); print(f"generate {done}/{len(TODO)} in {(time.time() - t0) / 60:.1f} min | codici di uscita: {[p.returncode for p in procs]}")
    missing = [j["key"] for j in TODO if not Path(j["out"]).exists()]
    if missing or any(p.returncode for p in procs):
        for g in range(NG): print(f"--- ultime righe del log worker {g} ---"); print("".join(open(f"{OUT_DIR}/final_worker{g}.log").readlines()[-15:]))
        raise RuntimeError(f"mancano {len(missing)} immagini ({missing[:5]}): rilancia la cella (riprende solo le mancanti) e incollami i log")
free_gpu(); print("OK: tutte le immagini grezze sono in cache |", gpu_free())

# %% [markdown]
# ## 4. Compositing, controlli e scrittura della consegna

# %%
def composite(T, Tp, mask, dil=DIL, feather=FEA):
    m = ndi.binary_dilation(mask, iterations=dil) if dil > 0 else mask; w = np.clip(ndi.gaussian_filter(m.astype(np.float32), feather) if feather > 0 else m.astype(np.float32), 0, 1)[..., None]
    return Image.fromarray(np.clip(np.asarray(T).astype(np.float32) * (1 - w) + np.asarray(Tp).astype(np.float32) * w, 0, 255).astype(np.uint8))
RAW = {ex: Image.open(raw_file(f"test/{ex}")).convert("RGB") for ex in TEST_IDS}; FINAL = {ex: composite(T_IMG[ex], RAW[ex], MASK_T[ex]) for ex in TEST_IDS}
# controllo: fuori dalla maschera (allargata del necessario) T' deve coincidere con T
viol = []; outside = []
for ex in TEST_IDS:
    near = ndi.binary_dilation(MASK_T[ex], iterations=DIL + 4); d = np.abs(np.asarray(FINAL[ex]).astype(int) - np.asarray(T_IMG[ex]).astype(int)).max(-1); outside.append(d[~near].max() if (~near).any() else 0)
    if outside[-1] > 0: viol.append(ex)
chg = np.array([(np.abs(np.asarray(FINAL[ex]).astype(int) - np.asarray(T_IMG[ex]).astype(int)).max(-1) > 8).mean() for ex in TEST_IDS]); fm = np.array([MASK_T[ex].mean() for ex in TEST_IDS])
P(); P("=== [2] CONTROLLI SULLE IMMAGINI FINALI ===")
P(f"T′ prodotte: {len(FINAL)} | dimensione: {sorted({im.size for im in FINAL.values()})} | modo: {sorted({im.mode for im in FINAL.values()})}")
P(f"differenza massima fuori dalla maschera allargata: {max(outside)} (atteso 0) | esempi che violano: {len(viol)} {viol[:5]}")
P(f"quota di pixel realmente cambiati (>8/255): mediana {np.median(chg):.1%} (area della maschera: mediana {np.median(fm):.1%}) | esempi senza alcun cambiamento: {int((chg == 0).sum())}")
# ---- consegna: predictions/<id>/image.png + point.json, poi submission.csv (id,x,y,image) ----
import base64, io
def sample_ids():
    out = []
    for r in (Path(DATA_DIR), Path(DATA_DIR).parent, Path(DATA_DIR).parent.parent):
        if r.exists(): out += [p for p in r.rglob("*.csv") if any(w in p.name.lower() for w in ("sample", "submission"))]
    for p in out:
        try:
            d = pd.read_csv(p)
            if "id" in d.columns: return p, d["id"].astype(str).tolist()
        except Exception: pass
    return None, None
sp, sid = sample_ids(); ALL_TEST = sorted(q.name for q in TEST_DIR.glob("example_*"))
if ID_FORMAT == "auto":
    if sid is None: ID_FMT = "name"; print("nessun file di esempio della submission trovato nel dataset: uso gli ID come nomi delle cartelle (example_013). VERIFICA con la traccia che l'ID richiesto sia questo")
    elif set(sid) == set(ALL_TEST): ID_FMT = "name"; print(f"ID come in {sp.name}: nomi delle cartelle")
    elif set(sid) == {str(int(e.split('_')[-1])) for e in ALL_TEST}: ID_FMT = "int"; print(f"ID come in {sp.name}: numeri interi")
    else: ID_FMT = "name"; print(f"ATTENZIONE: gli ID di {sp.name} ({sid[:3]}...) non coincidono con le cartelle del test: controlla il formato")
else: ID_FMT = ID_FORMAT
def id_out(ex): return ex if ID_FMT == "name" else str(int(ex.split("_")[-1]))
PRED = Path(OUT_DIR) / "predictions"
if PRED.exists(): shutil.rmtree(PRED)
rows = []
for ex in TEST_IDS:
    x, y = float(np.clip(LOCT.loc[ex, "x"], 0, 255)), float(np.clip(LOCT.loc[ex, "y"], 0, 255)); img = FINAL[ex].convert("RGB"); assert img.size == (256, 256) and np.isfinite([x, y]).all()
    d = PRED / id_out(ex); d.mkdir(parents=True); img.save(d / "image.png"); json.dump({"x": x, "y": y}, open(d / "point.json", "w"))
    buf = io.BytesIO(); img.save(buf, format="PNG"); rows.append(dict(id=id_out(ex), x=x, y=y, image=base64.b64encode(buf.getvalue()).decode("ascii")))
SUBDF = pd.DataFrame(rows, columns=["id", "x", "y", "image"]); SUB_CSV = Path(OUT_DIR) / "submission.csv"; SUBDF.to_csv(SUB_CSV, index=False)
EXTRA = Path(OUT_DIR) / "extras"; EXTRA.mkdir(exist_ok=True); np.savez_compressed(EXTRA / "pred_masks_test.npz", **{ex: MASK_T[ex] for ex in TEST_IDS})
json.dump(dict(hp=HP, dil=DIL, feather=FEA, n=len(TEST_IDS), id_format=ID_FMT, loc_files=[str(mc[0]), str(lc[0])], expected=EXPECTED), open(EXTRA / "config.json", "w"), indent=1)
# ---- rilettura e controlli come farà il verificatore ----
chk = pd.read_csv(SUB_CSV, dtype={"id": str}); errs = []
if list(chk.columns) != ["id", "x", "y", "image"]: errs.append(f"colonne: {list(chk.columns)}")
if chk.id.duplicated().any(): errs.append(f"ID duplicati: {chk.id[chk.id.duplicated()].tolist()[:3]}")
exp_ids = {id_out(e) for e in (ALL_TEST if N_TEST_LIMIT is None else TEST_IDS)}
if set(chk.id) != exp_ids: errs.append(f"ID diversi dal test: mancanti {sorted(exp_ids - set(chk.id))[:3]}, in più {sorted(set(chk.id) - exp_ids)[:3]}")
if not (np.isfinite(chk.x).all() and np.isfinite(chk.y).all() and chk.x.between(0, 255).all() and chk.y.between(0, 255).all()): errs.append("coordinate non finite o fuori da [0,255]")
bad_img = 0; max_diff = 0
for r in chk.itertuples():
    try:
        raw_b = base64.b64decode(r.image, validate=True); im = Image.open(io.BytesIO(raw_b)); ex_ = next(e for e in TEST_IDS if id_out(e) == r.id)
        if im.format != "PNG" or im.mode != "RGB" or im.size != (256, 256) or r.image.startswith("data:"): bad_img += 1
        else: max_diff = max(max_diff, int(np.abs(np.asarray(im).astype(int) - np.asarray(FINAL[ex_]).astype(int)).max()))
    except Exception as e: bad_img += 1
if bad_img: errs.append(f"{bad_img} immagini non valide (PNG RGB 256×256 in base64 senza prefisso)")
if max_diff: errs.append(f"l'immagine decodificata differisce da quella salvata (max {max_diff})")
files_ok = all((PRED / id_out(e) / "image.png").exists() and (PRED / id_out(e) / "point.json").exists() for e in TEST_IDS)
P(f"scritti: {PRED} ({len(TEST_IDS)} cartelle con image.png + point.json: {'OK' if files_ok else 'MANCANTI'}) | {SUB_CSV} ({os.path.getsize(SUB_CSV) / 2**20:.1f} MB, {len(chk)} righe) | ID in formato '{ID_FMT}': es. {chk.id.iloc[0]}")
P("[CHECK] submission.csv → " + ("TUTTO OK (colonne, ID unici e completi, coordinate in [0,255], immagini PNG RGB 256×256 decodificabili e identiche a quelle salvate)" if not errs and files_ok else "ERRORI: " + " | ".join(errs)))
if errs: raise RuntimeError("submission non valida: " + " | ".join(errs))

# %% [markdown]
# ## 5. Validazione end-to-end su esempi di train (maschere fuori campione, stessa pipeline)
# Il test non ha MT, quindi la metrica vera non si può calcolare lì. Qui si ripete la stessa pipeline su un sottoinsieme di train e si confrontano E, B e punteggio con le stime fatte sul train (E≈0.113, B≈0.923, punteggio≈0.473 con n=99; con pochi esempi i numeri oscillano).

# %%
VALRES = None
if VAL:
    from transformers import CLIPModel, CLIPProcessor
    try: import lpips
    except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips"], check=False); import lpips
    def masked_crop(img, m, margin=CROP_MARGIN, minsz=32, gray=GRAY):
        a = np.asarray(img).copy(); a[~m] = gray
        if not m.any(): return Image.fromarray(a)
        ys, xs = np.nonzero(m); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        pw, ph = max(minsz - (x1 - x0), 0) / 2 + margin * (x1 - x0), max(minsz - (y1 - y0), 0) / 2 + margin * (y1 - y0)
        c = Image.fromarray(a).crop((int(max(0, x0 - pw)), int(max(0, y0 - ph)), int(min(img.width, x1 + pw)), int(min(img.height, y1 + ph)))); w, h = c.size; s = max(w, h)
        cv = Image.new("RGB", (s, s), (gray,) * 3); cv.paste(c, ((s - w) // 2, (s - h) // 2)); return cv
    CLIP = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE).eval(); CLIPP = CLIPProcessor.from_pretrained(CLIP_ID); LP = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval()
    @torch.no_grad()
    def clip_img(imgs):
        x = CLIPP(images=imgs, return_tensors="pt")["pixel_values"].to(DEVICE); f = CLIP.get_image_features(pixel_values=x); f = f if isinstance(f, torch.Tensor) else f.pooler_output; return TF.normalize(f.float(), dim=-1).cpu().numpy()
    rows = []
    for k in VAL:
        ex = k.split("/")[1]; S, Sp, T = (load_img(TRAIN_DIR, ex, n) for n in ("S.png", "Sp.png", "T.png")); ms = np.array(Image.open(TRAIN_DIR / ex / "MS.png").convert("L")) > 127; mt = np.array(Image.open(TRAIN_DIR / ex / "MT.png").convert("L")) > 127
        out = composite(T, Image.open(raw_file(k)).convert("RGB"), OOFM[k]); f = clip_img([masked_crop(S, ms), masked_crop(Sp, ms), masked_crop(T, mt), masked_crop(out, mt)]); dS, dT = f[1] - f[0], f[3] - f[2]; nS, nT = np.linalg.norm(dS), np.linalg.norm(dT)
        c = float(dS @ dT / (nS * nT + 1e-12)); r = nT / nS; E = max(0.0, c) * min(1.0, r) if nT > 1e-6 else 0.0
        near = ndi.binary_dilation(mt, iterations=3); a = np.asarray(T).astype(np.float32); b = np.where(near[..., None], a, np.asarray(out).astype(np.float32)); tt = lambda x: (torch.from_numpy(x).permute(2, 0, 1)[None] / 127.5 - 1).to(DEVICE)
        with torch.no_grad(): Bv = math.exp(-float(LP(tt(a), tt(b)).mean()) / 0.1)
        rows.append(dict(key=k, E=E, B=Bv, cos=c, ratio=r))
    VALRES = pd.DataFrame(rows).set_index("key"); Ls = pd.read_csv(find_files("loc_oof_train.csv", OOF_DIR)[0]).set_index("key").loc[VAL, "L"].values; sc_val = 0.3 * Ls + 0.5 * VALRES.E.values + 0.2 * VALRES.B.values
    P(); P(f"=== [3] VALIDAZIONE END-TO-END (n={len(VAL)} esempi di train, maschere fuori campione) ===")
    P(f"E={VALRES.E.mean():.3f} (atteso ≈{EXPECTED['E']}) | B={VALRES.B.mean():.3f} (atteso ≈{EXPECTED['B']}) | L={Ls.mean():.3f} | punteggio stimato={sc_val.mean():.3f} (atteso ≈{EXPECTED['score']}; errore standard ≈ {sc_val.std() / math.sqrt(len(sc_val)):.3f})")
    ok = abs(VALRES.B.mean() - EXPECTED["B"]) < 0.08 and abs(sc_val.mean() - EXPECTED["score"]) < 0.06; P("[CHECK] la pipeline finale riproduce i numeri misurati → " + ("OK" if ok else "ATTENZIONE: scostamento maggiore del previsto; con pochi esempi può essere rumore, ma controlla le immagini nella galleria"))
    del CLIP, LP; free_gpu()
else: P("\nvalidazione end-to-end saltata (nessun esempio di train/maschere fuori campione disponibili)")

# %% [markdown]
# ## 6. Galleria del test (controllo visivo: l'edit è nella zona giusta e il resto è intatto?)

# %%
rng = np.random.default_rng(0); pick = list(rng.choice(TEST_IDS, size=min(8, len(TEST_IDS)), replace=False)); fig, ax = plt.subplots(len(pick), 6, figsize=(17, 2.7 * len(pick)))
for r_, ex in enumerate(pick):
    S, Sp = load_img(TEST_DIR, ex, "S.png"), load_img(TEST_DIR, ex, "Sp.png"); ms = np.array(Image.open(TEST_DIR / ex / "MS.png").convert("L")) > 127
    ovS = np.asarray(S).copy(); ovS[ndi.binary_dilation(ms, iterations=1) & ~ndi.binary_erosion(ms)] = (255, 0, 0); ovT = np.asarray(T_IMG[ex]).copy(); ovT[ndi.binary_dilation(MASK_T[ex], iterations=1) & ~ndi.binary_erosion(MASK_T[ex])] = (255, 0, 0)
    pan = [(ovS, "S + MS"), (Sp, "Sp (edit dimostrato)"), (ovT, "T + maschera predetta"), (RAW[ex], "uscita grezza SD3"), (FINAL[ex], "T′ finale (compositing)"), (np.abs(np.asarray(FINAL[ex]).astype(int) - np.asarray(T_IMG[ex]).astype(int)).max(-1), "|T′ − T|")]
    for c, (im, tt) in enumerate(pan): ax[r_, c].imshow(im, cmap="magma" if c == 5 else None); ax[r_, c].axis("off"); ax[r_, c].set_title(tt, fontsize=7)
    ax[r_, 0].set_title(f"{ex}\nS + MS", fontsize=7, loc="left")
savefig("FINAL_galleria")

# %% [markdown]
# ## 7. Riepilogo

# %%
P(); P("##### RIEPILOGO_FINALE v1 #####")
P(f"test: {len(TEST_IDS)} esempi | pipeline: strategia B, n_max={HP['n_max']}, CFG {HP['g_src']}/{HP['g_tar']}, seme {HP['seed']}, {HP['side']}px → 256 | compositing: dil={DIL}, feather={FEA:g}, maschere predette da {mc[0].name} | GPU={NG} | tempo={elapsed()}")
P(f"maschere: vuote {len(empty)}, mancanti {len(miss)}, area mediana {np.median(area):.1%}, scarto centroide/CSV max {dcen.max():.2f}px")
P(f"immagini: {len(FINAL)} da 256×256 | violazioni fuori maschera: {len(viol)} | senza cambiamento: {int((chg == 0).sum())} | pixel cambiati (mediana): {np.median(chg):.1%}")
if VALRES is not None: P(f"validazione train (n={len(VAL)}): E={VALRES.E.mean():.3f} B={VALRES.B.mean():.3f} punteggio={sc_val.mean():.3f} (attesi ≈{EXPECTED['E']} / {EXPECTED['B']} / {EXPECTED['score']})")
P(f"punteggio atteso sul test (stima dal train, maschere predette): ≈{EXPECTED['score']}")
P(f"consegna: {SUB_CSV} (id,x,y,image; {len(chk)} righe; ID formato '{ID_FMT}') | cartella intermedia: {PRED} | extra (maschere, config): {EXTRA}")
P("##### FINE #####")
open(f"{OUT_DIR}/final_summary.txt", "w").write("\n".join(OUT))
