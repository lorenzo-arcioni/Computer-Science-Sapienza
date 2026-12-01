# AML Challenge 2026/27 — DINOv3-L, ricetta F2
## Report tecnico completo: K-fold → epoca di stop → retrain su tutto → submission

> **Cosa contiene questo documento.** Una descrizione, passo per passo, di tutto ciò che fa il notebook: dati, split senza leakage, backbone, testa addestrabile, funzione di loss, schedule, selezione del modello, retrain finale e inferenza. Per ogni scelta si spiega *perché* è stata fatta e si formalizza *matematicamente* cosa calcola il codice. Le figure (SVG) sono generate da `make_figures.py`; le curve sperimentali sono i numeri reali dei log, le figure concettuali usano dati sintetici ma le stesse formule del notebook.
>
> **Assunzione sul task.** Dal codice si deduce che il task è di *corrispondenza tra punti*: data una coppia di immagini (sorgente, target) e dei punti query sulla sorgente, bisogna predire dove si trova lo stesso punto semantico/geometrico sul target. Il target può contenere più posizioni valide (`targets` è una lista) e l'errore è normalizzato da una `scale` per query.

---

## Indice

1. [Visione d'insieme](#1-visione-dinsieme)
2. [Notazione](#2-notazione)
3. [Configurazione e iperparametri](#3-configurazione-e-iperparametri)
4. [Dati, split senza leakage, metrica](#4-dati-split-senza-leakage-metrica)
5. [Backbone DINOv3-L: tronco congelato e cache dei token](#5-backbone-dinov3-l-tronco-congelato-e-cache-dei-token)
6. [La testa addestrabile](#6-la-testa-addestrabile)
7. [Dalle feature al matching: campionamento, similarità, softmax](#7-dalle-feature-al-matching-campionamento-similarità-softmax)
8. [Unità di training e data augmentation](#8-unità-di-training-e-data-augmentation)
9. [La loss](#9-la-loss)
10. [Ottimizzazione: AdamW, schedule, EMA](#10-ottimizzazione-adamw-schedule-ema)
11. [Protocollo di selezione: argmax finché cresce, poi F2](#11-protocollo-di-selezione-argmax-finché-cresce-poi-f2)
12. [Motore di inferenza F2](#12-motore-di-inferenza-f2)
13. [K-fold, epoca di stop E\*, retrain finale](#13-k-fold-epoca-di-stop-e-retrain-finale)
14. [Submission](#14-submission)
15. [Risultati e lettura critica](#15-risultati-e-lettura-critica)
16. [Limiti, rischi e possibili miglioramenti](#16-limiti-rischi-e-possibili-miglioramenti)
17. [Appendice: riproducibilità e file](#17-appendice-riproducibilità-e-file)

---

## 1. Visione d'insieme

![Pipeline](figures/fig01_pipeline.svg)

L'idea è questa:

1. Si parte da **DINOv3 ViT-L/16**, un backbone self-supervised le cui feature locali (patch token) sono già buone per il matching semantico: all'epoca 0, senza alcun training, l'accuratezza argmax sui fold è circa 0.24–0.28.
2. Si **fine-tunano solo gli ultimi 4 blocchi** (su 24) più un piccolo modulo convoluzionale di raffinamento. I primi 20 blocchi restano congelati, quindi i loro output si possono calcolare **una volta sola** e mettere in cache.
3. Si addestra con una loss di **cross-entropy tra una softmax delle similarità** (con temperatura $\tau$) e una **label gaussiana** centrata sul punto vero, con $\sigma$ decrescente nel tempo.
4. L'inferenza ("F2") non è un semplice argmax: usa **multiscala** (512 e 768), **soft-argmax locale** con precisione sub-cella e uno **zoom a 1 giro** sui ritagli attorno alla zona d'interesse.
5. Per sapere **quante epoche** addestrare si usa un **K-fold (K=4) senza leakage** con early stopping basato sulla metrica finale F2. L'epoca di stop $E^\*$ è la media arrotondata delle epoche migliori ($[6,5,8,6]\to 6$).
6. Si **riaddestra su tutto il train** con la stessa schedule (calcolata su 12 epoche), ci si ferma a $E^\*=6$ e si genera la submission con la testa finale.

La logica complessiva è quella classica *"scegli gli iperparametri (qui: il numero di epoche) con la CV, poi riaddestra su tutti i dati"*, adattata a un training in cui il numero di epoche cambia anche la schedule di LR e $\sigma$.

---

## 2. Notazione

| Simbolo | Significato |
|---|---|
| $I_s, I_t$ | immagine sorgente e target; dimensioni $(W_s,H_s)$, $(W_t,H_t)$ |
| $q_i\in\mathbb{R}^2$ | punto query $i$ sulla sorgente (pixel) |
| $\mathcal{T}_i=\{t_{i1},\dots,t_{im_i}\}$ | insieme dei target validi per la query $i$ (pixel sul target) |
| $s_i$ | `scale` della query (normalizzatore dell'errore) |
| $P=16$ | lato della patch del ViT |
| $(g_h,g_w)$ | griglia di patch: $g_h=\mathrm{round}(H\cdot r/P)$, $g_w=\mathrm{round}(W\cdot r/P)$, con $r=\text{size}/\max(W,H)$ |
| $U=2$ | fattore di upsampling delle feature |
| $(h,w)=(U g_h,\,U g_w)$ | risoluzione del feature map finale |
| $C=1024$ | dimensione dell'embedding |
| $F\in\mathbb{R}^{C\times h\times w}$ | feature map L2-normalizzato per pixel |
| $\tau$ | temperatura della softmax di training ($0.05$) |
| $\sigma$ | deviazione standard delle label gaussiane (in celle di $F$) |
| $E=12$ | numero di epoche su cui è calcolata la schedule |
| $E^\*$ | epoca di stop scelta con la CV |

---

## 3. Configurazione e iperparametri

| Parametro | Valore | Motivazione |
|---|---|---|
| `K_TRAIN` | 4 | Fine-tuning degli ultimi 4 blocchi: abbastanza capacità per adattare le feature al task, abbastanza pochi da poter mettere in cache l'uscita del blocco 20 (§5). |
| `UP` | 2 | Il ViT/16 dà celle da 16 px; con ×2 le celle sono da 8 px, quindi il target di matching ha una granularità più fine. |
| `TRAIN_SIZE` / `CROP_SIZE` | 512 | Lato lungo a 512 → griglia fino a $32\times32$ patch → $64\times64$ feature dopo l'upsampling. Compromesso memoria/dettaglio. |
| `EPOCHS`, `BATCH` | 12, 8 | 12 è un tetto generoso (i fold si fermano a 5–8); batch 8 per accumulo di gradiente. |
| `PATIENCE`, `MIN_EPOCHS` | 4, 5 | L'early stopping non scatta prima dell'epoca 5 e richiede 4 epoche senza miglioramento. |
| `LR_BLOCKS` | $4\cdot10^{-5}$ | LR basso per i blocchi pre-addestrati: evita il *catastrophic forgetting* delle feature DINOv3. |
| `LR_HEAD` | $3\cdot10^{-4}$ | LR più alto per il modulo `refine` inizializzato da zero. |
| `WD` | 0.1 | Regolarizzazione AdamW tipica dei ViT. |
| `TAU` | 0.05 | Temperatura bassa: la softmax sulle similarità coseno ($\in[-1,1]$) diventa selettiva (§7). |
| `SIGMA_MAX/MIN` | 3.0 / 2.0 | Curriculum coarse-to-fine sulle label (§9). |
| `EMA_BETA` | 0.99 | Media mobile dei pesi con orizzonte ≈100 passi. |
| `CROP_VARIANTS` | 3 | Ritagli per coppia per aumentare la risoluzione effettiva dei dettagli. |
| `K_FOLDS` | 4 | Compromesso costo (≈1.4 h per fold) / stabilità. |
| `INF_SIZES` | (512, 768) | Inferenza multiscala. |
| `CANON` | 128 | Risoluzione di riferimento in cui si fondono le mappe a scale diverse. |
| `SOFT` | $\tau_d=0.03$, rad $=3$ | Parametri del soft-argmax locale (§12). |
| `ZOOM1` | margin 0.3, max\_frac 0.9, sizes (512, 768) | Parametri dello zoom a un giro. |

---

## 4. Dati, split senza leakage, metrica

### 4.1 Caricamento

`load_split` legge `train.csv`/`test.csv` e i file `*_pairs.json`, aggiunge per ogni query le dimensioni di sorgente e target (`sw, sh, tw, th`). Per il train converte `target_points` da JSON in lista di punti (`targets`) e calcola `rel_scale = scale / max(tw, th)`. Dimensioni: **2495 query di train**, **577 query di test su 98 coppie**.

### 4.2 Perché serve uno split "a gruppi"

Le stesse immagini compaiono in più coppie. Se si dividesse a caso per coppia o per query, la stessa immagine finirebbe sia nel fold di training sia in quello di validazione: il modello potrebbe memorizzarla e la validazione sarebbe **ottimistica** (*leakage*). La soluzione è raggruppare per **componenti connesse**.

**Formalizzazione.** Sia $G=(V,E)$ il grafo non orientato con $V$ = insieme delle immagini e $(a,b)\in E$ se esiste una coppia con sorgente $a$ e target $b$. La funzione `components` calcola con **union-find** (con *path halving*) la componente connessa $c(v)$ di ogni nodo; ogni query eredita la componente della sua immagine sorgente. Per costruzione, se due query stanno in componenti diverse non condividono **nessuna** immagine.

![Split](figures/fig02_split_folds.svg)

### 4.3 Assegnazione ai fold (bin packing greedy)

Sia $n_c$ il numero di query della componente $c$. Il notebook:

1. mescola le componenti con un `RandomState(SEED)` (così a parità di dimensione l'ordine è casuale ma riproducibile);
2. le ordina per $n_c$ decrescente (sort stabile);
3. assegna ciascuna al fold con carico minore: $k^\*=\arg\min_k \mathrm{load}_k$.

È l'euristica **LPT** (*Longest Processing Time first*) per il *multiway number partitioning*: garantisce fold ben bilanciati ($1870/625$, $1873/622$, $1871/624$, $1871/624$ query train/val). Un `assert` verifica esplicitamente che per ogni fold l'insieme di immagini del validation sia **disgiunto** da quello del training.

### 4.4 Metrica: errore normalizzato e PCK

Per una predizione $\hat p$ e l'insieme dei target validi $\mathcal{T}$:

$$
\varepsilon(\hat p)=\frac{\min_{t\in\mathcal{T}}\lVert t-\hat p\rVert_2}{s}.
$$

Il minimo sull'insieme dei target è la scelta naturale: se un punto ha più corrispondenze valide, basta colpirne una. **PCK@$\theta$** (*Percentage of Correct Keypoints*) è la frazione di query con $\varepsilon\le\theta$:

$$
\mathrm{PCK}(\theta)=\frac1N\sum_{i=1}^N\mathbb{1}[\varepsilon_i\le\theta].
$$

La metrica ufficiale usata per selezione e report è **PCK@0.10** (le soglie 0.05 e 0.20 sono definite in `PCK_THRS` ma non usate nel flusso). `boot_ci` è un *bootstrap per gruppi* (campiona i gruppi con reinserimento, non le singole query) per un intervallo di confidenza che rispetti la correlazione intra-gruppo; nel notebook è definito ma non invocato.

![Metrica](figures/fig13_metrica.svg)

---

## 5. Backbone DINOv3-L: tronco congelato e cache dei token

### 5.1 Caricamento dei pesi

`load_dino` costruisce un `DINOv3ViTModel` con la configurazione ViT-L/16 (1024 dim, 24 layer, 16 head, 4 register token), carica un checkpoint in formato HF cercando automaticamente la variante di nomi di chiave con meno chiavi mancanti, e **verifica** che non manchino pesi di `layer`/`embeddings` e che il modello sia davvero un ViT-L. Si rifiutano esplicitamente pesi ConvNeXt o in formato Meta. Il modello è portato in `float32`, in `eval()` e con `requires_grad=False`.

**Perché le asserzioni?** Un checkpoint caricato male darebbe un modello con pesi casuali che "funziona" senza errori ma produce risultati pessimi: meglio fallire subito.

### 5.2 Griglia di patch e RoPE

Un'immagine di dimensioni $(W,H)$ viene ridimensionata (bicubica) a $(g_wP)\times(g_hP)$, con $g_h,g_w$ interi come in §2: **si mantiene l'aspect ratio** (a meno dell'arrotondamento alla patch) invece di deformare in un quadrato. Il ViT di DINOv3 usa **RoPE** (embedding posizionale rotazionale) che si adatta a qualunque griglia; `Trunk.rope(gh,gw)` calcola e mette in cache gli embedding per ciascuna griglia.

Il token di input ha la forma $[\text{CLS},\,r_1..r_4,\,p_{1}..p_{g_hg_w}]$: 1 CLS, 4 register e $g_hg_w$ patch.

### 5.3 Perché congelare 20 blocchi e metterli in cache

Sia $f=g\circ h$ il modello completo con $h$ = primi 20 blocchi (congelati) e $g$ = ultimi 4 blocchi + norm + upsampling. Poiché $h$ è **deterministico e non addestrato**, per ogni input $x$ l'uscita $h(x)$ è sempre la stessa: calcolarla una volta e salvarla è **matematicamente equivalente** a ricalcolarla (a meno dell'arrotondamento bf16/fp16). Nel codice è `hidden_states[L-K]`: `hidden_states[0]` è l'output dell'embedding, quindi `hidden_states[20]` è l'uscita del blocco 20 e l'ingresso del blocco 21.

![Architettura](figures/fig03_architettura.svg)

**Cache.**
- Chiave: $(\text{spec},\text{size},\text{flip})$, dove `spec` è il percorso (con eventuale `|x0,y0,x1,y1` per i ritagli).
- Valore: tensore $(g_hg_w+5)\times1024$ in **bf16**, salvato come `int16` in un `.npz` (stesso numero di bit, nessuna perdita oltre al bf16).
- Il **flip è applicato ai pixel** prima del tronco: la versione specchiata non è lo specchio dei token, quindi serve una cache a parte. Per questo `precache` calcola entrambe le versioni.
- Due livelli: LRU in RAM (3000 voci) e file su disco con nome `md5(chiave, K, "bf16")`.
- I file dei **ritagli** sono tracciati e cancellati a fine fold con `purge_crop_cache()` per non saturare il disco (19 GB liberi dopo ogni pulizia, come nei log).

![Cache](figures/fig04_cache.svg)

### 5.4 Precisione numerica

Il tronco gira in `torch.autocast(float16)`: veloce, ma i ViT-L possono produrre **attivazioni enormi** che in fp16 diventano `inf`. Il codice:
- controlla che `hidden_states` siano finiti (`FloatingPointError` altrimenti);
- esegue un **self-check** (§6.3) e, se il coseno con il modello originale è $\le0.98$, **ricade automaticamente su fp32** svuotando la cache.

Nei log: `[autocast] self-check coseno = 1.0000`, quindi si è usato autocast.

---

## 6. La testa addestrabile

### 6.1 Struttura

`Head` contiene:

1. **Copia (fp32) degli ultimi $K=4$ blocchi** del ViT e della `norm` finale, con `requires_grad=True`: fine-tuning *pieno* di questi blocchi.
2. Dall'uscita si scartano CLS e register: $H\in\mathbb{R}^{B\times N\times C}$ con $N=g_hg_w$.
3. Reshape a mappa e **normalizzazione L2** per pixel:
$$
F_0=\frac{\mathrm{reshape}(H)}{\lVert\mathrm{reshape}(H)\rVert_2}\in\mathbb{R}^{C\times g_h\times g_w}.
$$
4. **Upsampling bilineare ×2** e raffinamento residuale:
$$
F_1=\mathrm{up}_{\times2}(F_0),\qquad
F=\frac{F_1+R(F_1)}{\lVert F_1+R(F_1)\rVert_2},
$$
con $R$ = `Conv1×1(1024→128)` → GELU → `DWConv3×3(128, groups=128)` → GELU → `Conv1×1(128→1024)`.

### 6.2 Perché questa struttura

- **Ultimi blocchi addestrabili:** sono quelli più "semantici" e specifici per il task; adattarli dà il guadagno principale (da 0.26 a ≈0.50 argmax). Più blocchi = più capacità ma meno possibilità di cache e più rischio di overfitting con ~2.5k query.
- **L2-normalizzazione:** rende il prodotto scalare una **similarità coseno** limitata in $[-1,1]$, quindi la temperatura $\tau$ ha un significato ben definito.
- **Upsampling + residuo:** l'interpolazione bilineare da sola non aggiunge informazione; il blocco `refine` (convoluzione depthwise 3×3 tra canali separati) può imparare dettagli locali ad alta frequenza a basso costo. Il **residuo con ultimo strato inizializzato a zero** fa sì che all'inizio $R\equiv0$ e la testa coincida *esattamente* con DINOv3-L + upsampling bilineare: si parte dal modello pre-addestrato senza perturbarlo.
- Parametri addestrati: ≈ $4\times12.6$ M (blocchi) + ≈ 0.26 M (refine) ≈ **50 M** su ≈ 300 M totali.

### 6.3 Self-check a epoca 0

Il notebook confronta la testa appena creata con l'output completo del modello originale (`last_hidden_state`, normalizzato e upsamplato): la media del coseno per pixel deve essere $>0.98$. Risultato: **1.0000**. Questo garantisce che (i) l'indicizzazione di `hidden_states[L-K]`, (ii) la copia dei blocchi, (iii) RoPE e (iv) lo scarto di CLS/register siano corretti. È un test di regressione contro errori silenziosi.

---

## 7. Dalle feature al matching: campionamento, similarità, softmax

### 7.1 Campionamento del descrittore sulla sorgente

Un punto $q=(x,y)$ in pixel dell'immagine $W\times H$ va mappato in coordinate del feature map $w\times h$. Con la convenzione "centro del pixel":

$$
u=\frac{x}{W}\,w-\tfrac12,\qquad v=\frac{y}{H}\,h-\tfrac12 .
$$

`grid_sample(align_corners=True)` vuole coordinate normalizzate $g=\tfrac{2u}{w-1}-1$ (e analoga per $v$), che corrispondono esattamente all'indice di pixel $u$. Il descrittore è l'**interpolazione bilineare** (`padding_mode="border"`) rinormalizzata:

$$
d_q=\frac{\mathrm{bilin}(F_s;u,v)}{\lVert\mathrm{bilin}(F_s;u,v)\rVert_2}.
$$

La rinormalizzazione serve perché la media di vettori unitari ha norma $<1$.

### 7.2 Similarità e distribuzione di matching

Sul target, per ogni cella $p=(a,b)$:

$$
S_q(p)=\langle d_q,\,F_t(p)\rangle\in[-1,1],\qquad
P_q(p)=\frac{\exp\!\big(S_q(p)/\tau\big)}{\sum_{p'}\exp\!\big(S_q(p')/\tau\big)} .
$$

![Effetto della temperatura](figures/fig07_tau.svg)

**Ruolo di $\tau$.** Con $\tau=1$ la softmax sulle similarità coseno è quasi piatta (un coseno 0.6 contro 0.0 dà un rapporto $e^{0.6}\approx1.8$): il gradiente non spinge a distinguere. Con $\tau=0.05$ lo stesso scarto vale $e^{12}\approx1.6\cdot10^5$: la distribuzione diventa selettiva e la loss ha gradienti informativi. $\tau$ troppo piccolo renderebbe la distribuzione quasi one-hot e i gradienti instabili.

---

## 8. Unità di training e data augmentation

Un'**unità** è una tupla (immagine sorgente, immagine target, punti query, target validi, size). Si costruiscono tre famiglie.

![Unità](figures/fig15_unita.svg)

### 8.1 Unità "intere" (`build_units`)

Per ogni coppia: tutte le query di quella coppia con immagini intere a 512.

**Reverse augmentation** (`REVERSE_AUG=True`): per le query con **un solo** target valido si crea l'unità inversa, dove il target diventa sorgente e il punto sorgente diventa il target. Perché solo con un target? Se ce ne sono più di uno, l'inversione è ambigua (da quale dei target risalire alla sorgente?). Con un solo target la corrispondenza è biunivoca e si raddoppia il segnale gratis.

### 8.2 Unità "ritaglio" (`build_crop_units`)

Per ogni coppia e per ciascuna di $V=3$ varianti:

- si calcola un box attorno ai punti con `box_from`: $b=[\min x-m,\ \min y-m,\ \max x+m,\ \max y+m]$, con $m=\mathrm{margin}\cdot\max(\Delta x,\Delta y,\,0.1\max(W,H))$ e *clamp* ai bordi. Il margine è campionato in $\mathcal{U}(0.15,0.5)$ per la sorgente e $\mathcal{U}(0.15,0.6)$ per il target;
- si applica un **jitter** al box ($\pm8\%$ della dimensione) per non avere ritagli sempre centrati sul punto;
- si scartano ritagli con lato $<48$ px; si tengono solo le query la cui sorgente sta nel ritaglio e che hanno almeno un target dentro; i target fuori dal ritaglio sono rimossi e le coordinate traslate.

**Perché i ritagli.** Il modello viene poi usato in inferenza anche su ritagli (zoom, §12); allenarlo con ritagli ravvicinati a 512 px (cioè ingrandimenti dell'oggetto) riduce lo *shift* tra training e test e dà più dettaglio sugli oggetti piccoli. Il generatore di numeri casuali è **un unico `RandomState(seed)` sequenziale** (non per coppia/crc32): riproducibile e identico al notebook di riferimento "full retraining".

Il numero di unità cresce rispetto alle query: $2495$ query → **2834** unità nel retrain finale (≈2138 nei fold).

### 8.3 Flip orizzontale

In ogni passo di training, con probabilità 0.5, entrambe le immagini vengono specchiate (a livello di pixel, §5.3) e le coordinate trasformate: $x\mapsto W-x$ per i punti sorgente e target (`flip_unit`). Il flip è un'augmentation che preserva la corrispondenza.

---

## 9. La loss

### 9.1 Label gaussiane

Sia $c_j=\big(\tfrac{x_j}{W_t}w-\tfrac12,\ \tfrac{y_j}{H_t}h-\tfrac12\big)$ la posizione di ogni target nel feature map. La label è una **mistura di gaussiane normalizzata**:

$$
y_q(p)=\frac{\sum_{j}\exp\!\Big(-\frac{\lVert p-c_j\rVert^2}{2\sigma^2}\Big)}{\sum_{p'}\sum_{j}\exp\!\Big(-\frac{\lVert p'-c_j\rVert^2}{2\sigma^2}\Big)} .
$$

![Label](figures/fig06_labels.svg)

**Perché non una label one-hot?**
- La posizione vera è continua, ma il feature map è discreto: una one-hot imporrebbe di scegliere arbitrariamente la cella più vicina e penalizzerebbe in modo uguale celle vicine e lontane.
- Una label gaussiana è una forma di **label smoothing spaziale**: celle prossime al target ricevono probabilità alta, e il modello impara una mappa di similarità *liscia e unimodale* attorno al target, esattamente ciò che serve al soft-argmax in inferenza.
- Con **più target validi** la mistura distribuisce la massa su tutti, senza costringere a sceglierne uno.

### 9.2 Curriculum su $\sigma$

$$
\sigma(e)=\sigma_{\min}+\tfrac12(\sigma_{\max}-\sigma_{\min})\Big(1+\cos\!\frac{\pi(e-1)}{E-1}\Big),\qquad e=1,\dots,E,
$$

da $\sigma=3.0$ (epoca 1) a $\sigma=2.0$ (epoca 12). In unità di pixel dell'immagine ridimensionata, una cella vale $P/U=8$ px, quindi $\sigma\in[16,24]$ px. Perché decrescente: all'inizio il modello è impreciso e una label larga dà un segnale facile da seguire; man mano che migliora, una label più stretta impone una localizzazione più fine (*coarse-to-fine*). Poiché $\sigma$ è calcolata su $E=12$ anche nel retrain che si ferma a 6, **a $E^\*=6$ si ha $\sigma=2.57$**, esattamente come nei fold all'epoca 6.

![Schedule](figures/fig05_schedule.svg)

### 9.3 Cross-entropy

Per una query:

$$
\mathcal{L}_q=-\sum_p y_q(p)\,\log P_q(p)=\underbrace{\mathrm{KL}(y_q\Vert P_q)}_{\text{da minimizzare}}+\underbrace{H(y_q)}_{\text{costante rispetto ai pesi}}.
$$

Il codice calcola `-(lab * log_softmax(logits)).sum(1).mean()`, cioè la media sulle query dell'unità. Minimizzare la cross-entropia equivale a minimizzare la KL tra label e distribuzione predetta. Il gradiente rispetto alla similarità è:

$$
\frac{\partial\mathcal{L}_q}{\partial S_q(p)}=\frac{1}{\tau}\big(P_q(p)-y_q(p)\big),
$$

quindi alza la similarità nelle celle in cui $y>P$ e la abbassa dove $P>y$, spingendo allo stesso tempo il descrittore sorgente e le feature target. Nota: il valore della loss non si avvicina a zero (nei log scende da ≈6.6 a ≈4.6) perché $H(y)\approx\ln(2\pi e\sigma^2)$ in nat per una gaussiana 2D discreta è un **pavimento** non nullo: ciò che conta è la discesa, non lo zero. Ad esempio con $\sigma=3$: $H\approx\ln(2\pi e\cdot 9)\approx 5.0$.

![Loss](figures/fig11_loss.svg)

---

## 10. Ottimizzazione: AdamW, schedule, EMA

### 10.1 Mini-batch con accumulo

Il batch è di 8 unità. Le unità hanno dimensioni diverse, quindi non si impilano: ogni unità è processata da sola, si fa `backward` su $\mathcal{L}_k/n$ e i gradienti si **accumulano**, equivalente al gradiente della media sul batch. Seguono *gradient clipping* a norma 1.0 e `AdamW.step()`.

### 10.2 Due gruppi di parametri

- Blocchi ViT + norm: $\eta_{\text{blocks}}=4\cdot10^{-5}$.
- `refine` (nuovo, init a zero): $\eta_{\text{head}}=3\cdot10^{-4}$.

Weight decay 0.1 su tutto (decoupled, come in AdamW).

### 10.3 Schedule di LR: warm-up + coseno

Con $s$ passi globali, $s_e$ passi per epoca, $T=E\cdot s_e$ e warm-up di una epoca:

$$
\eta(s)=\eta_0\cdot\min\!\Big(1,\frac{s+1}{s_e}\Big)\cdot\tfrac12\Big(1+\cos\frac{\pi\min(s,T)}{T}\Big).
$$

Il warm-up evita che i primi passi (con Adam ancora senza statistiche affidabili) distruggano il pre-training. Il coseno porta il LR a zero a fine training.

> **Punto cruciale per il retrain:** la schedule è calcolata su $E=12$ epoche *anche se si ferma a 6*. A $e=6$ il fattore coseno vale $\tfrac12(1+\cos(\pi/2))=0.5$: il LR **non è annullato** quando si ferma. È coerente con i fold (che hanno la stessa schedule e che sono stati valutati a quell'epoca), quindi la traiettoria validata viene riprodotta senza "comprimerla".

### 10.4 EMA dei pesi

Dopo ogni passo:

$$
\bar\theta\leftarrow\beta\,\bar\theta+(1-\beta)\,\theta,\qquad\beta=0.99 .
$$

L'EMA ha un orizzonte efficace $\approx1/(1-\beta)=100$ passi (circa un terzo di epoca con ≈270–355 passi/epoca). Riduce il rumore dell'SGD e dà pesi più "piatti" e stabili; **la valutazione e il modello finale usano i pesi EMA**, non quelli istantanei. Questo è particolarmente utile quando il LR non è ancora annullato (come a $E^\*=6$).

---

## 11. Protocollo di selezione: argmax finché cresce, poi F2

Valutare la pipeline completa F2 (multiscala + zoom) a ogni epoca è costoso (+≈70 s/epoca, §15). Il notebook adotta quindi due fasi:

![Tempi](figures/fig14_tempi.svg)

**Fase 1 — metrica economica (argmax a 512).** Si valuta `eval_units` (argmax su una sola scala, nessuno zoom) sull'EMA. Finché la metrica **cresce strettamente**, si memorizza lo snapshot (`arg_best`).

**Passaggio a fase 2.** Alla prima epoca $e_0$ in cui l'argmax **non cresce**, si valutano su **F2 completo** sia lo snapshot argmax-migliore $e_a$ sia l'EMA corrente, si prende il migliore e si inizializza il contatore del *patience*.

**Fase 2 — selezione su F2.** A ogni epoca si calcola F2; se migliora **strettamente** il miglior valore, si salva lo snapshot e si azzera il patience. Early stopping se $e\ge\text{MIN\_EPOCHS}=5$ e $e-e_{\text{last imp}}\ge\text{PATIENCE}=4$. Se l'argmax cresce fino alla fine, si valuta F2 sull'ultimo snapshot.

**Perché due fasi?**
- L'argmax è un buon *proxy* della qualità delle feature ma non coincide con la metrica finale: nei log l'argmax satura a ≈0.50 mentre F2 continua a variare (es. fold 0: argmax 0.50→0.53 mentre F2 0.73→0.75). Scegliere l'epoca sull'argmax significherebbe ottimizzare la cosa sbagliata.
- La valutazione F2 è costosa: usarla solo quando l'argmax ha smesso di informare risparmia tempo (nei fold 2 e 3, 5–6 epoche vengono valutate solo con l'argmax).

![Curve CV](figures/fig10_cv_curve.svg)

Si noti che la scelta di $e_a$ vs $e_0$ al passaggio è già un confronto su F2 *tra snapshot diversi*: i valori sono molto vicini (es. fold 1: 0.638 vs 0.632), segno che siamo su un plateau.

---

## 12. Motore di inferenza F2

F2 è l'inferenza usata sia in validazione sia sul test. È composta da quattro elementi.

### 12.1 Mappa di similarità a una scala (`view_map`)

Per una scala (size) $z\in\{512,768\}$: si estraggono $F_s,F_t$ con la testa, si calcolano $S_q\in\mathbb{R}^{h\times w}$ per ogni query (§7) e si **ricampiona in bicubica su una griglia canonica** $(H_c,W_c)$ con $\max(H_c,W_c)=128$, che mantiene l'aspect ratio del target. Il bicubico rende la mappa liscia e permette di leggere massimi **sub-cella**.

### 12.2 Multiscala

$$
\bar S_q=\frac1{|\mathcal{Z}|}\sum_{z\in\mathcal{Z}}\mathrm{Resample}_{128}\big(S_q^{(z)}\big),\quad\mathcal{Z}=\{512,768\}.
$$

Scale diverse hanno griglie diverse (64×64 contro 96×96 feature): il ricampionamento su una griglia comune ($\text{CANON}=128$) permette di mediarle. **Perché mediare:** a 512 si ha contesto più ampio e robustezza, a 768 più dettaglio; la media è un *ensemble* a costo basso che riduce errori isolati di una singola scala.

### 12.3 Decodifica soft-argmax locale (`decode_soft`)

Sia $(i_0,j_0)=\arg\max\bar S_q$ e $\mathcal{N}$ la finestra $(2\,\text{rad}+1)^2$ con rad $=3$ attorno al massimo (troncata ai bordi):

$$
w_{ij}=\frac{\exp\big((\bar S_{ij}-\bar S_{i_0j_0})/\tau_d\big)}{\sum_{(i',j')\in\mathcal{N}}\exp\big((\bar S_{i'j'}-\bar S_{i_0j_0})/\tau_d\big)},\quad
(\hat i,\hat j)=\sum_{(i,j)\in\mathcal{N}}w_{ij}\,(i,j),\quad \tau_d=0.03,
$$

$$
\hat p=\Big(\frac{\hat j+\tfrac12}{W_c}W_t,\ \frac{\hat i+\tfrac12}{H_c}H_t\Big).
$$

![Soft-argmax](figures/fig08_softargmax.svg)

**Perché locale e non globale?** Un soft-argmax sull'intera mappa verrebbe trascinato da picchi secondari lontani (es. oggetti simili o strutture ripetitive) e darebbe un punto "in mezzo" tra due modi. La finestra attorno al massimo globale prende la **media pesata solo del picco principale**, ottenendo una precisione sub-cella e restando robusta. Il valore $\tau_d=0.03$ è piccolo: i pesi decadono rapidamente, quindi il risultato è vicino al massimo ma raffinato dai vicini.

### 12.4 Zoom a un giro (`predict_pair_zoom`)

1. Si fa la predizione base $\hat P=\{\hat p_q\}$ con le due scale.
2. Se le query sono $<3$, niente zoom.
3. Si definisce il "core" dei punti predetti: percentili 10–90 per coordinata (se $\ge5$ punti), altrimenti min–max. I percentili **escludono gli outlier** (qualche predizione sbagliata lontana non allarga il box).
4. Box sorgente da $\{q_i\}$ e box target dal core, entrambi con `margin=0.3` (`box_from`).
5. Si salta lo zoom se il box occupa più del 90% di una delle due immagini (*non c'è nulla da ingrandire*) o se un lato è $<32$ px.
6. Altrimenti si rifà il matching sui **ritagli**, con le scale $(512,768)$ applicate al ritaglio, e si somma l'offset del box target per tornare alle coordinate originali:
$$
\hat p^{\text{zoom}}=\hat p^{\text{crop}}+(x_0^{t},y_0^{t}).
$$

![Zoom](figures/fig09_zoom.svg)

**Perché funziona.** Lo zoom aumenta la risoluzione effettiva (pixel dell'oggetto per patch) e restringe lo spazio di ricerca al solo oggetto, eliminando distrattori. È un raffinamento coarse-to-fine: il primo giro localizza grossolanamente, il secondo precisa. È coerente col training perché il modello ha visto ritagli (§8.2). Si fa **un solo giro**: iterare ulteriormente aumenta il rischio che un errore del primo giro escluda il target dal box (la scelta più sicura).

### 12.5 Clipping

Sul test si applica $\hat p\leftarrow\big(\mathrm{clip}(\hat x,0,W_t-1),\ \mathrm{clip}(\hat y,0,H_t-1)\big)$: il soft-argmax con coordinate di cella (+½) e l'offset dello zoom non possono in pratica uscire dall'immagine, ma il clip è una **salvaguardia a costo nullo** (allineata al notebook di riferimento F).

---

## 13. K-fold, epoca di stop $E^\*$, retrain finale

### 13.1 Cosa si stima con la CV

Il numero di epoche è un iperparametro che dipende anche dalla schedule. In ogni fold si addestra con la schedule su $E=12$ e si registra l'**epoca migliore** $e_k$ (su F2 del fold di validazione). Poi:

$$
E^\*=\max\Big(1,\ \mathrm{round}\Big(\tfrac1K\sum_{k=1}^K e_k\Big)\Big),\qquad e=[6,5,8,6]\Rightarrow\bar e=6.25\Rightarrow E^\*=6.
$$

![Epoche migliori](figures/fig12_best_epochs.svg)

La **media** è una scelta robusta: l'epoca migliore dei singoli fold ha rumore (differenze di F2 tra epoche vicine sono dell'ordine di 0.5–1 punto, vedi §15), e la media su 4 fold riduce la varianza dello stimatore. Il PCK CV è la media ponderata:

$$
\mathrm{PCK}_{CV}=\frac{\sum_k n_k\,\mathrm{PCK}_k}{\sum_k n_k}=0.648 .
$$

Il notebook segnala (correttamente) che è **leggermente ottimistico**, perché l'epoca è scelta sullo stesso fold su cui si misura (*selection bias*).

### 13.2 Perché riaddestrare su tutto

Dopo la CV i fold sono "gettati via": il modello finale usa **tutti** i 2495 query invece di ≈1870 (+33% di dati), che di norma migliora la generalizzazione. Poiché non esiste più un set di validazione, l'unico controllo possibile è di *sanità* (sul train) e il numero di epoche deve venire dalla CV.

### 13.3 Cosa significa "traiettoria identica"

- La schedule di LR e di $\sigma$ è calcolata su $E=12$, come nei fold, e il training si **interrompe** a $E^\*=6$ (non si ricalcola una schedule "corta" a 6 epoche, che sarebbe una traiettoria diversa non validata).
- Si usano i pesi **EMA** all'epoca 6.
- Il seed è lo stesso (0) e le unità di ritaglio sono generate con lo stesso `RandomState`.

**Nota di onestà.** "Identica" vale in termini di *epoche*. Poiché il dataset è più grande, i passi per epoca sono 355 invece di ≈268, quindi a $E^\*$ il retrain ha fatto ≈2130 passi contro ≈1600 dei fold. Non è un problema dimostrato (più dati → più passi per la stessa epoca è la convenzione standard), ma è una differenza da tenere presente.

### 13.4 Sanity check

Il PCK@0.10 sul training (20 coppie, 134 query) vale **0.970**: serve solo a verificare che nulla sia rotto (un valore basso indicherebbe un bug), non a stimare la generalizzazione. Il notebook lo dichiara esplicitamente.

---

## 14. Submission

1. Si individua la colonna id (`id`).
2. Per ogni coppia di test si esegue F2 con la testa finale; le predizioni sono clippate ai bordi del target.
3. Si scrive `submission.csv` con colonne `id`, `prediction` (stringa JSON `[x, y]`), con asserzioni su: numero di righe (577), unicità degli id, assenza di valori non finiti.

---

## 15. Risultati e lettura critica

### 15.1 Tabella dei fold

| Fold | Train / Val (query) | Argmax ep 0 | Argmax migliore | Ep migliore (F2) | F2 val | Early stop |
|---|---|---|---|---|---|---|
| 0 | 1870 / 625 | 0.261 | 0.531 | 6 | **0.754** | ep 10 |
| 1 | 1873 / 622 | 0.278 | 0.505 | 5 | **0.650** | ep 9 |
| 2 | 1871 / 624 | 0.256 | 0.500 | 8 | **0.564** | ep 12 |
| 3 | 1871 / 624 | 0.239 | 0.489 | 6 | **0.627** | ep 11 |
| **CV ponderato** | | | | $E^\*=6$ | **0.648** | |

### 15.2 Cosa dicono i numeri

1. **Il fine-tuning serve molto.** L'argmax passa da ≈0.26 (DINOv3-L congelato) a ≈0.50 nel giro di 3–5 epoche: è quasi un raddoppio.
2. **La pipeline F2 dà un ulteriore guadagno grande** rispetto all'argmax: da circa +6 punti (fold 2) a oltre +20 (fold 0), confrontando con il miglior argmax. Multiscala + soft-argmax + zoom sono quindi parte sostanziale delle prestazioni, non rifiniture.
3. **Grande variabilità tra fold** (0.564–0.754): i fold sono per costruzione componenti diverse di immagini e la difficoltà è eterogenea. Un intervallo binomiale naïf su ≈625 query ha ampiezza ≈ ±3.7 punti ($1.96\sqrt{p(1-p)/n}$); ma le query nello stesso gruppo non sono indipendenti, quindi l'incertezza reale è **maggiore**. Il bootstrap per gruppi (`boot_ci`), pensato per questo, non viene eseguito nel notebook.
4. **Il plateau è piatto.** Dopo l'epoca 4–5, F2 oscilla entro ±1 punto (es. fold 0: 0.733 → 0.754 → 0.741 → 0.750 → 0.744). Questo giustifica la scelta della **media** come $E^\*$: la scelta esatta tra 5, 6 e 8 ha un effetto probabilmente trascurabile, e un errore di ±1–2 epoche non è critico.
5. **Overfitting leggero.** La loss di training scende ancora (6.6→4.6) mentre la validazione argmax satura a ≈0.50: il modello continua ad adattarsi al train senza migliorare in validazione. Early stopping, EMA, weight decay e la schedule con $\sigma$ decrescente lo contengono.
6. **Retrain.** La loss del retrain (6.526, 5.639, 5.439, 5.320, 5.207, 5.095) è quasi sovrapposta a quella dei fold (≈6.5–6.6, 5.65, 5.44, 5.32, 5.20, 5.09 alle stesse epoche): la traiettoria è davvero la stessa, ed è la verifica empirica più diretta che il retrain riproduca ciò che è stato validato.

### 15.3 Costo computazionale

Tempo per epoca ≈448 s (solo argmax), ≈520 s (con F2), ≈589 s nel retrain. Il totale stimato dai log è **≈6.8 ore** di GPU (4 fold ≈5.8 h + retrain ≈1 h).

---

## 16. Limiti, rischi e possibili miglioramenti

**Limiti noti (alcuni dichiarati dal notebook):**

- **Selection bias della CV.** L'epoca è scelta sul fold di validazione stesso: 0.648 è una stima ottimistica del PCK atteso. Una CV nidificata la eliminerebbe a costo molto maggiore.
- **Una sola esecuzione per fold, un solo seed.** Le differenze di F2 tra epoche vicine sono nel rumore; non si conosce la varianza dovuta al seed.
- **Retrain non validato.** Dopo il retrain non esiste alcun controllo indipendente; fa fede la coerenza della traiettoria (loss sovrapposta).
- **Diff nei passi per epoca** (§13.3).
- **Zoom basato sulle predizioni.** Se il primo giro sbaglia in modo sistematico la regione, il box target può escludere il vero target; i percentili 10–90 e il limite `max_frac` mitigano ma non eliminano il rischio.
- **bf16 nella cache.** Perdita di precisione trascurabile per il tronco (verificato dal self-check) ma non nulla.
- **Reverse augmentation solo con un target.** Le query multi-target non beneficiano dell'inversione.
- **Il metodo non usa la `scale`** in inferenza (non disponibile nel test); la sola informazione di scala è implicita nel box dello zoom.

**Possibili miglioramenti:**

- Ensemble di più teste/fold (i 4 modelli dei fold sono un ensemble gratuito, qui scartati) o di più seed.
- Più di 4 blocchi addestrabili o LoRA sui blocchi precedenti, con cache più grande.
- Scelta di $E^\*$ con mediana o con curve CV *medie* (media delle curve F2 per epoca) invece di media degli argmax per fold.
- Tuning di $\tau_d$, rad e margini di zoom su un set di validazione indipendente.
- Calibrare la confidenza e filtrare/ripetere lo zoom solo se la mappa di similarità è unimodale.
- Eseguire `boot_ci` per intervalli di confidenza per gruppi.

---

## 17. Appendice: riproducibilità e file

**Variabili d'ambiente.** `AML_DATA`, `AML_WORK` (cartella di lavoro, ora `./work5`), `AML_OUT`, `AML_DINO_L` (pesi), `AML_DINO_L_DIR` (directory HF), `AML_TRUNK` (`autocast`|`fp32`), `AML_KFOLD`, `AML_FOLDS` (fold da eseguire in questa sessione; i risultati già calcolati vengono ricaricati da `cv/foldKofN.json`), `AML_QUICK` (smoke test, **submission non valida**).

**Struttura della work dir.** `tok_cache/` (token in bf16, i ritagli vengono eliminati dopo ogni fold), `cv/fold{k}of4.json` (esito per fold), `headL_full_ep6.pt` e `.json` (testa finale e storia di training).

**Riproducibilità.** Seed 0 per Python, NumPy, PyTorch; un solo `RandomState` per i ritagli; fold deterministici. Eventuali piccole differenze possono venire da non-determinismo CUDA/autocast.

**Figure.** Tutte generate da `make_figures.py` (`python make_figures.py figures`):

| File | Contenuto |
|---|---|
| `fig01_pipeline.svg` | pipeline complessiva |
| `fig02_split_folds.svg` | componenti connesse e bilanciamento dei fold |
| `fig03_architettura.svg` | tronco congelato + testa |
| `fig04_cache.svg` | costo e struttura della cache |
| `fig05_schedule.svg` | LR e $\sigma$ per epoca |
| `fig06_labels.svg` | label gaussiane e softmax |
| `fig07_tau.svg` | effetto di $\tau$ |
| `fig08_softargmax.svg` | decodifica soft-argmax |
| `fig09_zoom.svg` | zoom a un giro |
| `fig10_cv_curve.svg` | curve di validazione per fold |
| `fig11_loss.svg` | loss di training |
| `fig12_best_epochs.svg` | epoche migliori e F2 per fold |
| `fig13_metrica.svg` | errore normalizzato e PCK |
| `fig14_tempi.svg` | tempi per epoca e totali |
| `fig15_unita.svg` | unità di training e augmentation |

> **Nota sulle figure.** `fig06`, `fig07`, `fig08`, `fig09`, `fig13` usano dati sintetici per illustrare le formule; `fig10`, `fig11`, `fig12`, `fig14` usano i numeri reali dei log (il tempo totale in `fig14` è una stima sommando i tempi per epoca stampati nei log).
