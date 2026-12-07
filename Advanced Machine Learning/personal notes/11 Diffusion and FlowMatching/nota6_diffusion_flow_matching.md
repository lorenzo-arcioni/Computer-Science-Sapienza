# Advanced Machine Learning and Computer Vision — Formalizzazione matematica (6)

**Contenuto:** *12 – Diffusion & Flow Matching* (S. Facchiano, AML 2026, 23/11/2026), 85 slide. Parte 1a: modelli di diffusione (score, Langevin, DDPM, classifier-free guidance); parte 1b: diffusione latente e DiT; parte 2: flow matching, MM-DiT, image editing.
**Scopo:** formalizzare ogni concetto delle slide, esplicitare tutti i passaggi e aggiungere ciò che nelle slide è solo accennato o mostrato come immagine. La nota continua le precedenti: «nota 1» = *Recap su classificazione, NN e CNN*, «nota 2» = *Training Neural Networks*, «nota 3» = *Sequence Models I*, «nota 4» = *Transformer Networks*, «nota 5» = *Detection and Segmentation*.

> **[Aggiunta]** = non è nelle slide ma completa il ragionamento.
> **[Nota]** = imprecisione, convenzione o dettaglio delle slide.
> **Numerazione.** Le slide **non hanno numero stampato**: cito il **numero di pagina del PDF** (1–85).
> **Figure.** Sono generate da `genera_figure_diffusion_flow.py` (stessa cartella). Le figure con numeri (Box–Muller, Tweedie, Langevin, forward/reverse DDPM con score esatto, CFG, denoiser GMM, DiT, ODE, flow marginale, inversione, FlowEdit) sono **calcolate** con seed fissi, non disegnate a mano; i numeri citati nella nota escono dallo script.
> **Limite.** Molte slide sono immagini o link a video; dove una cifra o un'affermazione non è nel testo lo segnalo. Le formule di articoli citati (DDPM, DiT, SD3, FlowEdit…) sono ricostruite da me e vanno lette come tali.

---

## 0. Notazione e mappa della lezione

| Simbolo | Significato |
|---|---|
| $x,\,z$ | dato (immagine, latente); $z\sim p_{data}$ nelle slide di flow matching |
| $\epsilon,\,v,\,w$ | rumore gaussiano standard (la slide 16 usa $v$, la 73 $\epsilon$) |
| $p(x)$, $p_\sigma(x)=p\circledast\mathcal N(0,\sigma^2I)$ | densità dei dati e densità dei dati sporcati con rumore $\sigma$ |
| $s(x)=\nabla_x\log p(x)$ | **score** |
| $D_\theta(y,\sigma)\approx\mathbb E[x\mid y]$ | denoiser |
| $\beta_t,\ \alpha_t=1-\beta_t,\ \bar\alpha_t=\prod_{s\le t}\alpha_s$ | schedule di DDPM |
| $q(\cdot)$, $p_\theta(\cdot)$ | forward (fisso) e reverse (appreso) |
| $u_t(x)$, $u_t^\theta(x)$ | campo vettoriale (target / rete) |
| $\psi_t$ | flusso: $\psi_t(x_0)=X_t$ |
| $p_{init},\ p_{data}$ | distribuzione di partenza (rumore) e dei dati |
| $s$ | scala della guida (CFG) |

**[Nota] Notazione di $\alpha$.** Nelle slide 40–41 compare $\alpha_t$ in $\frac{1-\alpha_{t-1}}{1-\alpha_t}\beta_t$: lì $\alpha_t$ è la **produttoria cumulata**, che qui chiamo $\bar\alpha_t$. Il simbolo $\alpha_t=1-\beta_t$ senza barra indica il passo singolo. Il «Langevine» delle slide è **Langevin**.

**Convenzione del tempo.** Nelle slide di flow matching (63–73) $t=0$ è **rumore** e $t=1$ è **dato**. Nei lavori di DDPM il tempo va al contrario ($t=0$ dato, $t=T$ rumore), e anche FlowEdit/SD3 usano $t=1$ = rumore (sez. 12–13). Segnalo ogni volta.

**Perché questa lezione.** Nelle note 1–5 la rete *predice un'etichetta* (o una struttura). Qui deve **generare** un dato: campionare da una distribuzione $p(x)$ che non conosciamo. Tutta la lezione risponde a una domanda: *come si trasforma rumore in dati?* Le due risposte sono la **diffusione** (SDE/Markov chain, parte 1) e il **flow matching** (ODE, parte 2).

```
Diffusion & Flow Matching
 ├─ Motivazione                                              (2-5)
 ├─ Parte 1a: modelli di diffusione                          (6-46)
 │    ├─ modellazione generativa, score, Tweedie             (8-17)
 │    ├─ Langevin → Langevin annealed, ipotesi della varietà (18-35)
 │    ├─ DDPM: forward e reverse                             (36-41)
 │    └─ classifier-free guidance                            (42-46)
 ├─ Parte 1b: diffusione latente e DiT                       (47-61)
 │    ├─ LDM, VQGAN, addestramento a due stadi, REPA-E       (48-52)
 │    └─ architettura: attenzione, DiT, adaLN-Zero           (53-61)
 └─ Parte 2: flow matching                                   (62-85)
      ├─ traiettorie, campi, ODE, Eulero                      (63-70)
      ├─ cammini/campi condizionali e marginali, loss         (71-73)
      ├─ Stable Diffusion 3, MM-DiT                           (74-77)
      └─ image editing: inversione, FlowEdit                  (78-85)
```

**Collegamenti con le note precedenti.**
- **MSE e backprop** (note 1–2): tutte le loss della lezione sono errori quadratici.
- **Transformer, LayerNorm, attenzione** (nota 4): DiT e MM-DiT sono Transformer con modulazioni; la sez. 8.4 mostra che l'attenzione è il denoiser ottimo di un modello a sottospazi.
- **U-Net, convoluzione trasposta, upsampling** (nota 5): è il backbone dei primi modelli di diffusione; il passaggio a DiT lo sostituisce.
- **Inizializzazione e normalizzazione** (nota 2): adaLN-Zero è un'inizializzazione a zero con normalizzazione condizionata.
- **Fine-tuning e transfer** (nota 2): l'autoencoder dei modelli latenti è pre-addestrato e congelato.

---

## 1. Perché la diffusione (slide 2–5)

La slide 2 contrappone la generazione **autoregressiva** (un token alla volta: «The model picks words one by one») alla generazione **per raffinamento di un tensore intero** a partire da rumore. La slide 3 elenca i campi dove la diffusione domina: video (Kling), musica (Suno), world model (Genie 4, Atlas), generazione di voxel 3D e perfino LLM (Mercury). **[Nota]** I nomi dei prodotti sono quelli delle slide; non li ho verificati.

**Denoising = proiezione (slide 4).** La slide cita *Learning Deep Representations of Data Distributions* (Buchanan, Pai, Wang, Ma). Per dati a basso rango $x=Uz$, $U\in\mathbb R^{D\times d}$ ortonormale, osservati con rumore $y=x+\text{rumore}$, il problema (2.1.5) è
$$
\min_{\tilde U,\{\tilde z_i\}}\ \frac1N\sum_i\|x_i-\tilde U\tilde z_i\|_2^2=\min_{\tilde U}\ \frac1N\sum_i\|x_i-\tilde U\tilde U^\top x_i\|_2^2 ,
$$
cioè **PCA**; il punto «denoised» $\hat x=UU^\top y$ è la **proiezione ortogonale** di $y$ sul sottospazio. Se il rumore ha varianza $\sigma^2$ per coordinata, l'errore atteso passa da $\sigma^2D$ a $\sigma^2d$ (solo le $d$ direzioni del sottospazio trattengono rumore).

**Esempio [calcolato].** $D=50$, $d=3$, $\sigma=0.5$, 2000 campioni: errore quadratico per campione **12.51** (teoria $12.5$) prima, **0.76** (teoria $0.75$) con $U$ noto, **0.78** con $U$ stimato dalla SVD dei dati rumorosi. È il caso lineare dell'idea generale: *denoising = tornare sulla varietà dei dati*.

<img src="./fig_pca_denoise.svg" alt="Denoising come proiezione" width="100%"/>

**Disclaimer (slide 5).** Non si può comprimere la diffusione in un'ora; le risorse principali (slide 7) sono il libro *The Principles of Diffusion Models* (MIT Press, 2027) e il corso di Michael Elad (Technion) su Generative AI – Diffusion Models.

---

## 2. Modellazione generativa (slide 8–14)

**Che cosa non è (slide 8–10).** Recuperare un'immagine da una collezione (1985), trasformarne una esistente (Photoshop, 1990), disegnare a caso con regole fisse (pipes, ~2000). **Che cosa è (slide 11):** *imparare la distribuzione del dataset e campionare da essa.*

**Campionare una distribuzione nota è facile (slide 12): Box–Muller.** Con $u_1,u_2\sim\mathrm{Unif}(0,1)$ indipendenti,
$$
r=\sqrt{-2\ln u_1},\quad\theta=2\pi u_2,\qquad Z_1=r\cos\theta,\ \ Z_2=r\sin\theta\ \ \Rightarrow\ \ Z_1,Z_2\ \text{i.i.d.}\ \mathcal N(0,1).
$$
**Dimostrazione.** Se $(Z_1,Z_2)$ sono gaussiane standard indipendenti, la densità congiunta è $\frac1{2\pi}e^{-(z_1^2+z_2^2)/2}$; in coordinate polari ($dz_1dz_2=r\,dr\,d\theta$) diventa $\frac1{2\pi}e^{-r^2/2}r\,dr\,d\theta$: $\theta\sim\mathrm{Unif}(0,2\pi)$ e $\mathbb P(R>r)=e^{-r^2/2}$, indipendenti. Ora, per $u_1$ uniforme, $\mathbb P(\sqrt{-2\ln u_1}>r)=\mathbb P(u_1<e^{-r^2/2})=e^{-r^2/2}$: stessa legge. Si ottiene $\mathcal N(\mu,\sigma^2)$ con $\mu+\sigma Z$. **[Nota]** La slide scrive $\mathcal N(\mu,\theta)$: il secondo parametro è la varianza $\sigma^2$ (o la covarianza $\Sigma$), non $\theta$; e Box–Muller dà la gaussiana *standard*.

**Verifica [calcolata].** 200 000 campioni: media di $Z_1$ $=0.004$, varianza $0.998$, $\mathrm{corr}(Z_1,Z_2)=0.002$; distanza di Kolmogorov dalla $\mathcal N(0,1)$ $=0.003$.

<img src="./fig_boxmuller.svg" alt="Box-Muller" width="100%"/>

**Il problema (slide 13–14).** Per le immagini (es. CIFAR, slide 12) $p(X)$ vive in dimensione enorme e **non è nota**. Due osservazioni delle slide:
1. Conoscere $p(X)$ risolverebbe ogni compito *classico* (classificazione, riconoscimento, segmentazione): per la classificazione, ad esempio, $p(c\mid x)=p(x\mid c)p(c)/p(x)$.
2. **Conoscere $p(X)\ne$ saper campionare da $p(X)$**. Anche con la formula di $p$ in mano, in alta dimensione non c'è un algoritmo come Box–Muller.

**[Aggiunta] Perché lo score aiuta.** Un modello energetico ha $p(x)=e^{-E(x)}/Z$ con costante di normalizzazione $Z=\int e^{-E}$ **intrattabile**. Ma
$$
\nabla_x\log p(x)=-\nabla_xE(x)-\underbrace{\nabla_x\log Z}_{=0},
$$
quindi **lo score non richiede $Z$**: è «usare $p(X)$ senza conoscere $p(X)$» (sottotitolo della slide 15).

---

## 3. La funzione score e la formula di Tweedie (slide 15–17)

**Setting (slide 16).** Sia $x$ una variabile con densità $p_x$ e $y=x+v$, con $v\sim\mathcal N(0,\sigma^2I)$ indipendente. La slide enuncia
$$
\mathbb E[x\mid y]=y+\sigma^2\nabla_y\log p(y)\qquad\Longleftrightarrow\qquad \sigma^2\nabla_y\log p(y)=\mathbb E[x\mid y]-y\approx-v ,
$$
dove $p$ è la densità di $y$. I tre nomi: **score function** ($\nabla\log p$), **denoiser bayesiano ottimo** ($\mathbb E[x\mid y]$), **formula di Tweedie**.

**Dimostrazione [Aggiunta].** $p(y)=\int p_x(x)\,\mathcal N(y;x,\sigma^2I)\,dx$. Derivando, $\nabla_y\mathcal N(y;x,\sigma^2I)=-\frac{y-x}{\sigma^2}\mathcal N(y;x,\sigma^2I)$, quindi
$$
\nabla_yp(y)=\int p_x(x)\frac{x-y}{\sigma^2}\mathcal N(y;x,\sigma^2I)\,dx
\ \Rightarrow\ \nabla_y\log p(y)=\frac{1}{\sigma^2}\int\!(x-y)\frac{p_x(x)\mathcal N(y;x,\sigma^2I)}{p(y)}dx=\frac{\mathbb E[x\mid y]-y}{\sigma^2}.\ \blacksquare
$$
**Lettura.** $\mathbb E[x\mid y]-y=-\mathbb E[v\mid y]$: lo score di $y$ è (a meno di $\sigma^2$) la **stima del rumore che si deve togliere**; è la direzione in cui la densità cresce di più.

**Verifica numerica [calcolata].** Mistura $0.4\,\mathcal N(-2,0.5^2)+0.6\,\mathcal N(1.5,0.8^2)$, $\sigma=0.7$: in forma chiusa l'identità vale a $2\cdot10^{-15}$; con $10^6$ campioni Monte Carlo la media di $(x-y)$ a $y$ fissato coincide con $\sigma^2\nabla\log p(y)$ entro $0.011$ (figura).

<img src="./fig_tweedie.svg" alt="Formula di Tweedie" width="100%"/>

**Il denoising è difficile (slide 17).** «Ti do 17, somma di due numeri: trova i due numeri.» Il problema $y\mapsto x$ è mal posto senza conoscere la distribuzione di $x$. L'articolo *Is Denoising Dead?* (Chatterjee, Milanfar, 2010) si chiedeva se ci fossero limiti teorici; il deep learning ha **addestrato** un denoiser:
$$
\min_\theta\ \mathbb E_{x,v}\big\|D_\theta(x+v,\sigma)-x\big\|^2\ \Rightarrow\ D^\star(y,\sigma)=\mathbb E[x\mid y],
$$
perché l'MSE è minimizzata dalla media condizionata (stesso argomento della regressione, nota 1). Questa è la **denoising score matching**: addestrando un denoiser si impara lo score
$$
\nabla_y\log p_\sigma(y)=\frac{D_\theta(y,\sigma)-y}{\sigma^2}.
$$

---

## 4. Dinamica di Langevin (slide 18–27)

**Contesto (slide 18).** Paul Langevin (1872–1946), fisico francese, introdusse un modello della dinamica di sistemi molecolari soggetti a forze e a rumore termico.

**Equazione (slide 19).** In tempo continuo, con $w_t$ moto browniano,
$$
dx_t=\nabla_x\log p(x_t)\,dt+\sqrt2\,dw_t .
$$
**[Nota]** La slide scrive $x_t=\ldots$ (manca il differenziale: è una SDE, non un'equazione per il valore).

**Stazionarietà [Aggiunta].** L'equazione di Fokker–Planck per la densità $\rho_t$ di $x_t$ è $\partial_t\rho=-\nabla\!\cdot(\rho\nabla\log p)+\Delta\rho$. Se $\rho=p$: $\nabla\!\cdot(p\nabla\log p)=\nabla\!\cdot\nabla p=\Delta p$, quindi $\partial_t\rho=-\Delta p+\Delta p=0$. **$p$ è stazionaria**: simulare la SDE a lungo dà campioni di $p$ (sotto ipotesi di ergodicità). È «lo stesso setting della modellazione generativa: ho $p(x)$ e voglio campionare».

**Perché il rumore (slide 20–21).** Il termine di drift da solo è la **discesa del gradiente** (sull'energia $-\log p$): $\theta_{n+1}=\theta_n-\nabla J(\theta_n)$. Tutte le particelle cadono sul **picco** (moda) e si perde la distribuzione. Il rumore $\sqrt2\,w_t$ le mantiene sparse in proporzione alla densità.

**Discretizzazione (slide 22–24).** Euler–Maruyama con passo $\tau$:
$$
x_{k+1}=x_k+\tau\,\nabla_x\log p(x_k)+\sqrt{2\tau}\,z_k,\qquad z_k\sim\mathcal N(0,I).
$$
Il fattore $\sqrt{2\tau}$ (e non $2\tau$) è perché la varianza dell'incremento browniano cresce **linearmente** in $\tau$ (deviazione standard $\propto\sqrt\tau$).

**Con il denoiser (slide 25–26).** Dalla sez. 3, $\nabla\log p_\sigma(x)=\frac{D_\theta(x,\sigma)-x}{\sigma^2}$, quindi
$$
x_{k+1}=x_k+\frac{\tau}{\sigma^2}\big(D_\theta(x_k,\sigma)-x_k\big)+\sqrt{2\tau}\,z_k,\qquad x_0\sim\mathcal N(0,I),\ \sigma=0.01 \ \ \text{(Algorithm 1)}.
$$
**Problema (slide 27):** serve ben oltre 100 000 iterazioni.

**Esperimento [calcolato].** Target $0.3\,\mathcal N(-4,1)+0.7\,\mathcal N(4,1)$, 4000 particelle da $\mathcal N(0,1)$, $\tau=0.05$, 3000 passi:
- **solo gradiente:** tutte collassano nei due punti-moda (deviazione standard $0$), 53% a destra;
- **Langevin:** forma dei modi corretta (std $\approx1.03$) ma **57%** a destra invece di 70%: i pesi dei modi dipendono da dove si parte, perché tra i due modi la densità è $\sim e^{-8}$ volte più bassa e il campionatore non attraversa la barriera.

---

## 5. Langevin annealed e ipotesi della varietà (slide 28–35)

### 5.1 Perché lo score è inaffidabile (slide 29)

*«Lo score (cioè il denoiser) è affidabile solo nelle regioni ad alta densità della varietà.»* Motivo [Aggiunta]: l'obiettivo di score matching è
$$
\mathbb E_{x\sim p}\big\|s_\theta(x)-\nabla\log p(x)\big\|^2=\int p(x)\,\|s_\theta(x)-\nabla\log p(x)\|^2dx ,
$$
**pesato da $p(x)$**: dove $p$ è piccola quasi nessun campione di training, quindi nessun vincolo sulla rete. Ma Langevin parte da $\mathcal N(0,I)$, cioè proprio da regioni a bassa densità: è la causa della lentezza.

### 5.2 Ipotesi della varietà (slide 30–32)

Le immagini reali occupano una **varietà** di dimensione molto minore di quella ambiente (nelle slide: una superficie in un cubo; il rumore puro è fuori). Se si **sporcano** i dati con rumore crescente la nuvola di punti si «gonfia» e riempie lo spazio (le 4 scatole di slide 32).

**Esempio [calcolato].** 400 punti su un cerchio in $\mathbb R^2$, 20 000 campioni rumorosi, griglia $20\times20$ su $[-2,2]^2$: frazione di celle con almeno 5 campioni
| $\sigma$ | 0.05 | 0.1 | 0.3 | 0.6 | 1.0 |
|---|---|---|---|---|---|
| celle coperte | 17.5% | 28% | 63% | 93% | 100% |

A $\sigma$ piccolo il training «vede» solo un anello sottile; a $\sigma$ grande copre tutto lo spazio.

### 5.3 Perturbare i dati (slide 33–34)

$$
p_\sigma(X)=p(X)\circledast\mathcal N(0,\sigma^2I)\qquad(\text{convoluzione}):
$$
è la densità di $x+\sigma\epsilon$. Con $\sigma$ grande la densità è liscia e lo score accurato ovunque (riquadri verdi della slide 33); con $\sigma$ piccolo è accurato solo vicino ai dati. Idea (slide 34, livelli $\sigma_3>\sigma_2>\sigma_1$): si parte dal livello più rumoroso e si **ricuoce** (*anneal*) verso quello pulito.

<img src="./fig_manifold.svg" alt="Ipotesi della varietà e livelli di rumore" width="100%"/>

### 5.4 Algoritmo (slide 35, Algorithm 2)

$$
\text{per } j=1..L\ (\sigma_1>\cdots>\sigma_L):\quad\text{per } k=1..K:\quad x\leftarrow x+\tau_j\nabla\log p_{\sigma_j}(x)+\sqrt{2\tau_j}\,z .
$$
La slide dice che si passa «da 100k iterazioni a 1000». **[Nota]** L'elenco numerato della slide ha i due cicli in ordine invertito; il ciclo esterno è sui livelli di rumore. **[Aggiunta]** Nell'articolo originale (Song e Ermon) il passo scala come $\tau_j=\epsilon\,\sigma_j^2/\sigma_L^2$, per mantenere costante il rapporto segnale/rumore del passo.

**Esperimento [calcolato].** Stesso target della sez. 4, $L=12$ livelli da $\sigma=8$ a $0.1$ (geometrici), 100 passi per livello, $\epsilon=4\cdot10^{-4}$: **69%** delle particelle nel modo destro (target 70%) e std $\approx1.05$. A $\sigma=8$ i due modi sono fusi in un solo blob; scendendo di livello i pesi si fissano **in proporzione corretta**.

<img src="./fig_langevin.svg" alt="Langevin e Langevin annealed" width="100%"/>

---

## 6. DDPM (slide 36–41)

### 6.1 Forward (slide 37–39)

$$
x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,v_t,\ v_t\sim\mathcal N(0,I)\quad\Longleftrightarrow\quad q(x_t\mid x_{t-1})=\mathcal N\big(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_tI\big).
$$
**Il fattore $\sqrt{1-\beta_t}$ conserva la varianza:** se $\mathrm{Var}(x_{t-1})=I$ allora $\mathrm{Var}(x_t)=(1-\beta_t)+\beta_t=I$ (*variance preserving*).

**Forma chiusa [Aggiunta].** Con $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{s\le t}\alpha_s$:
$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\ \epsilon\sim\mathcal N(0,I)\qquad\Longleftrightarrow\qquad q(x_t\mid x_0)=\mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big).
$$
*Prova per induzione.* Se $x_{t-1}=\sqrt{\bar\alpha_{t-1}}x_0+\sqrt{1-\bar\alpha_{t-1}}\epsilon_1$, allora
$x_t=\sqrt{\alpha_t\bar\alpha_{t-1}}x_0+\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\epsilon_1+\sqrt{1-\alpha_t}\epsilon_2$; la somma dei due rumori è gaussiana con varianza $\alpha_t-\alpha_t\bar\alpha_{t-1}+1-\alpha_t=1-\bar\alpha_t$. $\blacksquare$ Quindi per addestrare non serve simulare la catena: si campiona $x_t$ in un colpo.

**Numeri [calcolati].** Schedule lineare $\beta_t\in[10^{-4},0.02]$, $T=1000$: $\bar\alpha_T=4.04\cdot10^{-5}$ ($\sqrt{\bar\alpha_T}=0.0064$), quindi $q(x_T)\approx\mathcal N(0,I)$. Rapporto segnale/rumore $\bar\alpha_t/(1-\bar\alpha_t)$: $10^4$ ($t=1$), $8.7$ ($t=100$), $0.66$ ($t=300$), $0.085$ ($t=500$), $4\cdot10^{-5}$ ($t=1000$). Verifica della forma chiusa simulando $2\cdot10^5$ catene con $x_0\sim\mathcal N(1.5,0.5^2)$: a $t=300$ media $0.947$ (chiusa $0.944$), varianza $0.705$ ($0.703$).

La slide 39 mostra le distribuzioni diffuse $q(x_0),\dots,q(x_T)$: dal bimodale alla gaussiana.

<img src="./fig_forward.svg" alt="Processo forward" width="100%"/>

### 6.2 Reverse (slide 40–41)

**Risultato citato (slide 40):** se il forward è abbastanza lento (passi piccoli) anche il reverse è gaussiano (Feller, 1949; la slide dice «in 1949 it was proved»). Quindi si parametrizza
$$
p_\theta(x_{t-1}\mid x_t)=\mathcal N\big(\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)\big),\qquad \Sigma_\theta=\tilde\beta_tI,\ \ \tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t .
$$

**Posterior del forward (dimostrazione) [Aggiunta].** $q(x_{t-1}\mid x_t,x_0)\propto q(x_t\mid x_{t-1})\,q(x_{t-1}\mid x_0)=\mathcal N(x_t;\sqrt{\alpha_t}x_{t-1},\beta_t)\,\mathcal N(x_{t-1};\sqrt{\bar\alpha_{t-1}}x_0,1-\bar\alpha_{t-1})$. Prodotto di gaussiane in $x_{t-1}$: precisione $\frac{\alpha_t}{\beta_t}+\frac1{1-\bar\alpha_{t-1}}=\frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})}$, quindi
$$
\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t,\qquad
\tilde\mu_t(x_t,x_0)=\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}x_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t .
$$
Sostituendo $x_0=\big(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon\big)/\sqrt{\bar\alpha_t}$ e usando $\sqrt{\bar\alpha_{t-1}/\bar\alpha_t}=1/\sqrt{\alpha_t}$ e $\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t$:
$$
\boxed{\ \tilde\mu_t=\frac1{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\Big)\ }
$$
Si fa predire alla rete $\hat\epsilon(x_t,t)$ (**$\epsilon$-prediction**), con loss
$$
\mathcal L=\mathbb E_{x_0,\,t,\,\epsilon}\big\|\epsilon-\hat\epsilon_\theta\big(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\|^2 .
$$

**Algorithm 3 (slide 41).** $x_T\sim\mathcal N(0,I)$; per $t=T..1$: $z_t\sim\mathcal N(0,I)$,
$$
x_{t-1}=\frac1{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\epsilon(x_t,t)\Big)+\sqrt{\tilde\beta_t}\,z_t,\qquad\text{output }x_0 .
$$
**[Nota]** Sulla slide il fattore davanti a $z_t$ è $\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$, cioè la **varianza** $\tilde\beta_t$: davanti a $z_t$ ci va la sua **radice**. Con la sola varianza il rumore è troppo piccolo (vedi esperimento). **[Nota]** La slide scrive $\tfrac1{\sqrt{1-\beta_t}}=\tfrac1{\sqrt{\alpha_t}}$: coincide.

**Legame con lo score [Aggiunta].** Da $q(x_t\mid x_0)$: $\nabla_{x_t}\log q(x_t\mid x_0)=-\epsilon/\sqrt{1-\bar\alpha_t}$, quindi
$$
s_\theta(x_t,t)=-\frac{\hat\epsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}},\qquad \mathbb E[x_0\mid x_t]=\frac{x_t+(1-\bar\alpha_t)\,s(x_t,t)}{\sqrt{\bar\alpha_t}}\ \ (\text{Tweedie, sez. 3}).
$$
Predire $\epsilon$, lo score o $x_0$ sono la **stessa informazione**.

**Esperimento con $\hat\epsilon$ esatto [calcolato].** Dati $0.3\,\mathcal N(-2,0.3^2)+0.7\,\mathcal N(2,0.3^2)$; $q_t$ è una mistura con medie $\sqrt{\bar\alpha_t}m_k$ e varianze $\bar\alpha_ts_k^2+1-\bar\alpha_t$, quindi $\hat\epsilon^\star=-\sqrt{1-\bar\alpha_t}\,\nabla\log q_t$ è esatto. 20 000 campioni, $T=1000$:
| std del rumore del passo | $P(x>0)$ | std nei modi |
|---|---|---|
| $\sqrt{\tilde\beta_t}$ (corretto) | **0.70** | 0.29 / 0.30 |
| $\tilde\beta_t$ (slide letta alla lettera) | 1.00 | 0.016 (un solo modo) |
| $0$ | 1.00 | 0.001 (un punto) |

<img src="./fig_ddpm_sampler.svg" alt="DDPM con epsilon esatto" width="100%"/>

---

## 7. Classifier-free guidance (slide 42–46)

**Problema (slide 42).** Come guidare la generazione con un testo/una classe $c$? (Slide 44: gerarchia di classi ImageNet, «watercraft»).

**Classificatore (slide 45).** Per Bayes, $p_\sigma(x\mid c)=\frac{p_\sigma(c\mid x)p_\sigma(x)}{p(c)}$ e, poiché $p(c)$ non dipende da $x$,
$$
\nabla_x\log p_\sigma(x\mid c)=\nabla_x\log p_\sigma(c\mid x)+\nabla_x\log p_\sigma(x).
$$
Basta aggiungere al drift il gradiente di un **classificatore** addestrato su immagini rumorose, con una scala $s$ (slide 46, *classifier guidance*):
$$
x_{k+1}=x_k+\tau\big[\nabla\log p_\sigma(x_k)+s\,\nabla\log p_\sigma(c\mid x_k)\big]+\sqrt{2\tau}z_k .
$$
**[Nota]** Le slide 45–46 scrivono «$\log\nabla_xP_\sigma(\cdot)$» con l'ordine invertito: l'operatore giusto è $\nabla_x\log P_\sigma(\cdot)$. E nella slide 46 manca il fattore $\tau$ davanti al termine con $s$ (lo si può assorbire in $s$). Problema (slide 46): *i gradienti dei classificatori sono «cattivi»* (instabili/adversarial).

**Senza classificatore.** Si addestra **un solo** denoiser $D(x,\sigma,c)$ con $c$ sostituito da un token vuoto $\varnothing$ con probabilità $p_{drop}$ [Aggiunta, dettaglio di Ho e Salimans]; poi
$$
\nabla\log p_\sigma(c\mid x)=\nabla\log p_\sigma(x\mid c)-\nabla\log p_\sigma(x)=\frac{D(x,\sigma_j,c)-D(x,\sigma_j)}{\sigma^2}
$$
e il passo (slide 46) diventa
$$
x_{k+1}=x_k+\tau\frac1{\sigma^2}\big[D(x,\sigma_j)-x\big]+s\,\frac1{\sigma^2}\big[D(x,\sigma_j,c)-D(x,\sigma_j)\big]+\sqrt{2\tau}z_k .
$$
In termini di score: $\hat s=s_u+s\,(s_c-s_u)$, con $s=0$ non condizionato, $s=1$ condizionato, $s>1$ **extrapolazione**. **[Nota]** Molte librerie usano $\hat s=s_c+w(s_c-s_u)$, cioè $s=1+w$.

**Cosa campiona davvero [Aggiunta].** L'integrale del campo guidato è la densità $p_s(x)\propto p(x\mid c)^s\,p(x)^{1-s}=p(x\mid c)\,p(c\mid x)^{s-1}\cdot\text{cost}$: si **pesa** la condizionata per la probabilità che $x$ sia riconosciuto come classe $c$.

**Esempio [calcolato].** Classi $\mathcal N(\mp2,1)$ equiprobabili, $c=$ quella a sinistra:
| $s$ | media | std | media di $p(c\mid x)$ sotto $p_s$ |
|---|---|---|---|
| 0 | 0.00 | 2.24 | 0.500 |
| 1 | −2.00 | 1.00 | 0.966 |
| 2 | −2.07 | 0.94 | 0.982 |
| 4 | −2.12 | 0.90 | 0.990 |
| 8 | −2.17 | 0.87 | 0.994 |

Più guida = più aderenza alla classe e **meno diversità** (std in calo).

<img src="./fig_cfg.svg" alt="Classifier-free guidance" width="100%"/>

---

## 8. Diffusione latente e architetture (slide 47–61)

### 8.1 Il costo (slide 48)

Una diffusione in pixel ripete $N$ denoise sul tensore $1024\times1024$ (slide 48). Citazione del 2021 (Rombach et al.): addestrare i DM più potenti richiede centinaia di giorni-GPU (150–1000) e produrre 50k campioni circa 5 giorni su una A100. **[Nota]** Nell'articolo originale i giorni-GPU sono su V100; è da verificare.

### 8.2 Autoencoder: VQGAN (slide 49) e LDM (slide 50–51)

**VQGAN (2020).** Encoder CNN $E$ → mappa $\hat z$ → **quantizzazione** alla voce più vicina del codebook $\mathcal Z$, $z_q=\arg\min_{z_i\in\mathcal Z}\|\hat z-z_i\|$ → decoder $G$; discriminatore adversarial (real/fake) e **Transformer autoregressivo** $p(s)=\prod_ip(s_i\mid s_{<i})$ sulla sequenza di indici.

**LDM (Rombach, Blattmann, Lorenz, Esser, Ommer).** Si fa la diffusione **nello spazio latente** $z=\mathcal E(x)$ e si decodifica $\tilde x=\mathcal D(z)$ (nelle slide l'encoder è $\varepsilon$ e il decoder $\delta$). Il denoiser (U-Net nello schema, con attenzione incrociata per testo, semantic map, immagini) lavora su $z$.

**Conti [calcolati].** Immagine $1024\times1024\times3$ (3 145 728 numeri) → latente con fattore $f=8$ e 4 canali, $128\times128\times4$ (65 536): **48 volte meno**. Con patch $2\times2$ i token diventano $262\,144$ (pixel) contro $4096$ (latente): **64 volte meno** e, poiché l'attenzione costa $\sim T^2$, **4096 volte meno** coppie di attenzione.

<img src="./fig_latent.svg" alt="Diffusione latente: costi e taglie DiT" width="100%"/>

### 8.3 Addestramento a due stadi e REPA-E (slide 51–52)

Lo spazio dei pixel è **congelato** nello schema LDM: prima si addestra l'autoencoder, poi la diffusione (**two-stage**). Perché non fare tutto *end-to-end*? REPA-E (slide 52) osserva che propagare la diffusion loss fino al VAE **non funziona** e degrada il risultato (collasso dello spazio latente). Soluzione: una **loss di allineamento delle rappresentazioni (REPA)** che permette di addestrare VAE e diffusione insieme, con *stop-gradient* sulla diffusion loss verso il VAE; dichiarati speed-up di training di $17\times$ rispetto a REPA e $45\times$ rispetto alla ricetta vanilla (grafico: gFID-50K in funzione dei passi di training). **[Nota]** Ricavo la struttura (a: LDM tradizionale, b: end-to-end ingenuo, c: REPA-E) dalla figura; i dettagli dell'allineamento non sono nelle slide.

### 8.4 Quale architettura per il denoiser? Mistura di sottospazi e attenzione (slide 53)

Dal libro citato, sez. 3.2: per un **modello a mistura gaussiana di sottospazi** il denoiser ottimo è
$$
\bar x^\star(t,x_t)=\frac1{1+t^2}\sum_{k=1}^K\frac{\exp\!\big(\frac1{2t^2(1+t^2)}\|U_k^\top x_t\|^2\big)}{\sum_{i}\exp\!\big(\frac1{2t^2(1+t^2)}\|U_i^\top x_t\|^2\big)}\,U_kU_k^\top x_t .
$$
**Derivazione [Aggiunta].** Dati $x\sim\frac1K\sum_k\mathcal N(0,U_kU_k^\top)$ ($U_k$ ortonormali, stessa dimensione $p$) e $x_t=x+t\,w$. Dato il sottospazio $k$, $x_t\sim\mathcal N(0,\Sigma_k)$ con $\Sigma_k=U_kU_k^\top+t^2I$, che ha autovalore $1+t^2$ su $\mathrm{span}(U_k)$ e $t^2$ altrove. Da cui
$$
\Sigma_k^{-1}=\frac1{t^2}I-\frac1{t^2(1+t^2)}U_kU_k^\top,\qquad x_t^\top\Sigma_k^{-1}x_t=\frac{\|x_t\|^2}{t^2}-\frac{\|U_k^\top x_t\|^2}{t^2(1+t^2)} .
$$
I determinanti $|\Sigma_k|$ sono uguali, quindi il **posterior** su $k$ è proprio il softmax di $\frac{\|U_k^\top x_t\|^2}{2t^2(1+t^2)}$. La media a posteriori dato $k$ (formula gaussiana $\Sigma_{x}\Sigma_{x_t}^{-1}x_t$) è $\mathbb E[x\mid x_t,k]=U_kU_k^\top(U_kU_k^\top+t^2I)^{-1}x_t=\frac{1}{1+t^2}U_kU_k^\top x_t$. Mediando sul posterior si ottiene la formula. $\blacksquare$

**Verifica [calcolata].** $D=8$, $K=3$ sottospazi di dimensione 2: la formula della slide coincide con il posterior bayesiano esatto (calcolato con $\Sigma_k$ completa) a $10^{-15}$. Peso medio sul sottospazio vero: $0.97$ a $t=0.11$, $0.63$ a $t=0.5$, $0.39$ a $t=1.1$, $0.34$ a $t=2.8$ ($1/K=0.33$). Errore quadratico: denoiser $0.024$ vs campione rumoroso $0.091$ ($t=0.11$); $0.56$ vs $1.99$ ($t=0.5$); $1.49$ vs $9.4$ ($t=1.1$).

**Lettura come attenzione.** «Query» $x_t$, «chiavi» le proiezioni $U_k^\top x_t$, softmax dei punteggi quadratici, «valori» $U_kU_k^\top x_t$: la slide conclude che *la teoria a mistura gaussiana motiva l'uso di reti simil-Transformer per il denoising* (il legame con la compressione è nel capitolo 4 del libro).

<img src="./fig_gmm_denoiser.svg" alt="Denoiser ottimo e attenzione" width="100%"/>

### 8.5 Diffusion Transformer (slide 54–61)

**Scalabilità (slide 54).** *Scalable Diffusion Models with Transformers* (Peebles e Xie): famiglia S, B, L, XL e patch $p\in\{8,4,2\}$; il FID-50K migliora **monotonamente** con più calcolo (modello più grande o patch più piccola); nei grafici XL/2 è il migliore.

**Patchify (slide 55–57).** Latente $32\times32\times4$ (immagine $256\times256$); ogni patch $p\times p\times4$ diventa un vettore di $4p^2$ numeri, proiettato linearmente a dimensione $d$ e sommato a un'embedding posizionale. Token: $T=(32/p)^2$.

**[Calcolato]** $p=2$: 256 token di dimensione 16; $p=4$: 64 di 64; $p=8$: 16 di 256. L'attenzione costa $T^2$: dimezzare la patch moltiplica il costo per 16.

**Blocco Transformer (slide 58).** Un blocco di nota 4 ha $x'=x+\mathrm{Attn}(\mathrm{LN}(x))$, $x''=x'+\mathrm{MLP}(\mathrm{LN}(x'))$. La domanda della slide: *come entrano $t$ e il condizionamento?*

**adaLN-Zero (slide 59–61).** Si calcola un vettore di condizionamento $c=\mathrm{MLP}(\mathrm{emb}(t)+\mathrm{emb}(y))$ e una Linear $d\to6d$ ne ricava $(\gamma_1,\beta_1,\alpha_1,\gamma_2,\beta_2,\alpha_2)$:
$$
x'=x+\alpha_1\odot\mathrm{Attn}\big((1+\gamma_1)\odot\mathrm{LN}(x)+\beta_1\big),\qquad x''=x'+\alpha_2\odot\mathrm{MLP}\big((1+\gamma_2)\odot\mathrm{LN}(x')+\beta_2\big).
$$
- La **LayerNorm senza parametri** porta ogni token a media 0 e varianza 1 (slide 59); poi $\gamma,\beta$ **dipendenti dal condizionamento** scalano e traslano (stile FiLM).
- **«Zero»**: la Linear è inizializzata a 0, quindi $\alpha=0$ e ogni blocco parte come **identità** (stesso principio di inizializzare i residui a zero, nota 2).
**[Nota]** La slide 60 scrive $\mathrm{Attn}(1+\gamma\times\mathrm{LN}(x)+\beta)$: la forma corretta è $(1+\gamma)\odot\mathrm{LN}(x)+\beta$.

**Uscita (slide 57).** «Linear and Reshape» produce due tensori $32\times32\times4$: il rumore predetto e una covarianza $\Sigma$ (varianza appresa).

**Verifica [calcolata].** Blocco con $T=16$ token, $d=32$: con $W_{mod}=0$ la differenza massima tra uscita e ingresso è **0.0**; con $W_{mod}$ casuale **7.2**. LN: $|{\rm media}|\le10^{-16}$, $|{\rm std}-1|\le10^{-6}$.

**Conto dei parametri [Aggiunta, calcolato].** Per blocco: QKV e proiezione $4d^2$, MLP (rapporto 4) $8d^2$, modulazione $6d^2$: $\approx18d^2+15d$. S (12 blocchi, $d=384$): 31.9 M; B (12, 768): 127.5 M; L (24, 1024): 453.4 M; XL (28, 1152): **669.3 M** (nell'articolo DiT-XL ha ~675 M con embedding e strati d'uscita: i numeri di taglia sono dal mio ricordo dell'articolo, non dalle slide).

<img src="./fig_dit.svg" alt="DiT: patchify e adaLN-Zero" width="100%"/>

---

## 9. Flow matching: traiettorie, campi vettoriali, ODE (slide 62–70)

### 9.1 Background (slide 63–65)

1. **Traiettoria:** $t\mapsto X_t\in\mathbb R^d$.
2. **Campo vettoriale dipendente dal tempo:** $(x,t)\mapsto u_t(x)\in\mathbb R^d$ (slide 63: frecce nel piano).
3. **ODE** (slide 64): una condizione iniziale $X_0=x_0$ e l'evoluzione
$$
\frac{d}{dt}X_t=u_t(X_t)\qquad(\text{velocità} = \text{campo vettoriale}).
$$
Il **flusso** $\psi_t$ è la mappa $x_0\mapsto X_t$.

**Esistenza e unicità (slide 65).** *Se il campo è continuamente differenziabile con derivate limitate, la soluzione esiste ed è unica.* **[Aggiunta]** È il teorema di Picard–Lindelöf nella versione globale: derivate limitate $\Rightarrow$ $u$ è **Lipschitz in $x$**. Conseguenze: (i) due traiettorie distinte **non si incrociano mai**; (ii) il flusso $\psi_t$ è un **diffeomorfismo**, quindi invertibile (sez. 12).

**Metodo di Eulero (slide 65, Algorithm 1).** Passo $h=1/n$:
$$
X_{t+h}=X_t+h\,u_t(X_t),\qquad X_0=x_0 .
$$
**Esempio calcolato.** Dati $\mathcal N(0,s^2)$, $s=0.3$, con il cammino $x_t=tz+(1-t)\epsilon$: $x_t\sim\mathcal N(0,v(t))$, $v(t)=t^2s^2+(1-t)^2$, il campo marginale è $u_t(x)=\frac{v'(t)}{2v(t)}x$ e il flusso esatto $\psi_t(x_0)=\sqrt{v(t)}\,x_0$, che porta $\mathcal N(0,1)$ in $\mathcal N(0,s^2)$ ($\psi_1(x_0)=s\,x_0$). Errore di Eulero a $t=1$ (massimo su 4 punti) per $n=1,2,4,8,16,32,64,128$: $0.60,\ 0.43,\ 0.25,\ 0.13,\ 0.068,\ 0.035,\ 0.018,\ 0.0090$, cioè **ordine 1** (pendenza log-log misurata $-0.96$). Con $n=1$ si finisce in 0 invece che in $s\,x_0$.

<img src="./fig_ode_euler.svg" alt="ODE ed Eulero" width="100%"/>

### 9.2 ODE per la modellazione generativa (slide 66–68)

**Un modello generativo** (slide 66) parte da $p_{init}$ (rumore) e lo trasforma in $p_{data}$. Con un flusso $\psi_t$ la densità evolve come $p_t=(\psi_t)_\#p_{init}$ (slide 67: $p\to p_t\to q$). **[Aggiunta]** La condizione perché un campo $u_t$ generi un cammino di densità $p_t$ è l'**equazione di continuità**
$$
\partial_tp_t(x)=-\nabla\!\cdot\big(p_t(x)\,u_t(x)\big).
$$
**Flow model** (slide 69, Algorithm 1): rete $u_t^\theta$; si campiona $X_0\sim p_{init}$, si integra con Eulero e si restituisce $X_1$.

### 9.3 Da Langevin a diffusione a flusso (slide 69–70)

L'equazione di Langevin (sez. 4) è *ancora un'ODE… con un termine stocastico*, cioè una **SDE**: $dX_t=u_t(X_t)dt+\sigma_tdW_t$. La slide 70 contrappone:
- **diffusione:** traiettorie **irregolari** (rumore browniano), $X_0\to X_t\to X_1$;
- **flow matching:** traiettorie **lisce** e deterministiche.

**[Aggiunta]** Le due famiglie sono legate: per ogni SDE di diffusione esiste una *probability-flow ODE* con le **stesse densità marginali**, il cui campo contiene lo score. Qui si arriva a una ODE direttamente, con un obiettivo di regressione semplice.

---

## 10. Training di un flow model (slide 71–73)

**Risorse (slide 71):** il corso MIT 6.S184 (Holderrieth, Erives), *Flow Matching for Generative Modeling* (Lipman et al.), *Flow Straight and Fast: Rectified Flow* (Liu et al.). Concetti chiave: **cammini condizionali vs marginali**, **campi condizionali vs marginali**.

**Obiettivo (slide 72).** Si vorrebbe la regressione
$$
\mathcal L_{FM}(\theta)=\mathbb E_{t,\;x\sim p_t}\big\|u_t^\theta(x)-u_t^{target}(x)\big\|^2 ,
$$
ma il campo $u_t^{target}$ che trasforma $p_{init}$ in $p_{data}$ **non si conosce**. Si costruisce a partire da un singolo dato.

### 10.1 Cammino e campo condizionali, poi marginali

Fissato un dato $z\sim p_{data}$, il **cammino condizionale** (slide 73, *optimal transport path*) è lineare:
$$
x_t=tz+(1-t)\epsilon,\ \epsilon\sim\mathcal N(0,I)\ \Longleftrightarrow\ p_t(x\mid z)=\mathcal N\big(tz,\,(1-t)^2I\big),
$$
con $p_0(\cdot\mid z)=\mathcal N(0,I)$ e $p_1(\cdot\mid z)=\delta_z$. Il **campo condizionale** è la sua derivata: lungo il cammino $\dot x_t=z-\epsilon$, cioè $u_t(x\mid z)=\dfrac{z-x}{1-t}$ (infatti $z-\epsilon=z-\frac{x-tz}{1-t}=\frac{z-x}{1-t}$).

**Marginali:** media sul dato,
$$
p_t(x)=\int p_t(x\mid z)\,p_{data}(z)\,dz,\qquad u_t(x)=\int u_t(x\mid z)\,\frac{p_t(x\mid z)p_{data}(z)}{p_t(x)}\,dz=\mathbb E\big[z-\epsilon\mid x_t=x\big].
$$
**Teorema (trucco della marginalizzazione) [Aggiunta].** Il campo marginale genera $p_t$. *Prova.* Ogni $u_t(\cdot\mid z)$ soddisfa la continuità per $p_t(\cdot\mid z)$; integrando su $z$ con peso $p_{data}$:
$$
\partial_tp_t=\int\partial_tp_t(x\mid z)p_{data}(z)dz=-\nabla\!\cdot\!\!\int p_t(x\mid z)u_t(x\mid z)p_{data}(z)dz=-\nabla\!\cdot(p_tu_t).\ \blacksquare
$$
Il campo marginale è quindi quello cercato, e $p_0=\mathcal N(0,I)$, $p_1=p_{data}$.

### 10.2 Loss di flow matching condizionale (Algorithm 3, slide 73)

$$
\mathcal L_{CFM}(\theta)=\mathbb E_{z\sim p_{data},\,t\sim\mathrm{Unif}[0,1],\,\epsilon\sim\mathcal N(0,I)}\Big\|u_t^\theta\big(tz+(1-t)\epsilon\big)-(z-\epsilon)\Big\|^2 .
$$
L'algoritmo della slide: per ogni minibatch campiona $z$, $t$, $\epsilon$; costruisci $x=tz+(1-t)\epsilon$; calcola la loss; aggiorna $\theta$. **[Nota]** Nel disegno della slide la freccia è etichettata $z_1-z_0$: sono gli estremi del segmento ($z_0=\epsilon$, $z_1=z$).

**Perché si può usare (Lipman et al., Thm. 2) [Aggiunta].** $\nabla_\theta\mathcal L_{CFM}=\nabla_\theta\mathcal L_{FM}$. *Prova.* Espandendo il quadrato, i termini $\mathbb E\|u^\theta\|^2$ coincidono; per il termine misto
$$
\mathbb E_{x\sim p_t}\langle u^\theta_t(x),u_t(x)\rangle=\!\int\!\!p_t(x)\Big\langle u^\theta_t(x),\!\int\! u_t(x\mid z)\frac{p_t(x\mid z)p_{data}(z)}{p_t(x)}dz\Big\rangle dx=\mathbb E_{z,\,x\sim p_t(\cdot|z)}\langle u^\theta_t(x),u_t(x\mid z)\rangle .
$$
Quindi $\mathcal L_{CFM}-\mathcal L_{FM}$ è una costante **indipendente da $\theta$**: la regressione su un singolo $(z,\epsilon)$ ha come minimizzatore il campo marginale $u_t(x)=\mathbb E[z-\epsilon\mid x_t=x]$ (la media di tutti i cammini che passano da $x$).

**Verifica [calcolata].** Dati $0.3\,\mathcal N(-2,0.2^2)+0.7\,\mathcal N(2,0.2^2)$, $4\cdot10^5$ campioni, campo marginale esatto $u^\star$. Modello A ($u=0$): $\mathcal L_{CFM}=5.036$, $\mathcal L_{FM}=2.969$, differenza $\mathbf{2.067}$. Modello B ($u^\star+0.5x$): $2.478$ e $0.421$, differenza $\mathbf{2.057}$. La costante è la varianza irriducibile $\mathbb E\|(z-\epsilon)-u^\star\|^2=2.059$. Poi Eulero a 200 passi da $\mathcal N(0,1)$ ritrova la mistura: $P(x>0)=0.70$ (target 0.7), std 0.20 e 0.20.

**Lettura geometrica.** I cammini condizionali (linee rette) si **incrociano**; il campo marginale è la loro media, e le traiettorie dell'ODE marginale **non si incrociano mai** (unicità, sez. 9.1).

<img src="./fig_cond_marginal.svg" alt="Percorsi condizionali e campo marginale" width="100%"/>

### 10.3 Legame con la diffusione [Aggiunta]

Con il cammino gaussiano $x_t=tz+(1-t)\epsilon$ il campo marginale è legato a denoiser e score:
$$
u_t(x)=\frac{\mathbb E[z\mid x_t=x]-x}{1-t},\qquad u_t(x)=\frac{x+(1-t)\,\nabla\log p_t(x)}{t}.
$$
*Prova della seconda.* $\nabla_x\log p_t(x\mid z)=-\frac{x-tz}{(1-t)^2}$, mediando su $z\mid x$ si ha $\nabla\log p_t(x)=\frac{t\,\mathbb E[z\mid x]-x}{(1-t)^2}$, quindi $\mathbb E[z\mid x]=\frac{x+(1-t)^2\nabla\log p_t}{t}$; sostituendo nella prima si ottiene la formula. **Controllo** (dati gaussiani standard, $v=t^2+(1-t)^2$, score $=-x/v$): $u=\frac{(2t-1)}{v}x$, uguale a $\frac{v'}{2v}x$ (sez. 9.1).
Quindi **imparare il campo di flusso = imparare il denoiser = imparare lo score**: solo la parametrizzazione e il cammino cambiano. È il filo che lega la parte 1 alla parte 2.

### 10.4 Retta contro arco (slide 70, 73)

Il cammino a varianza costante del forward di DDPM è un **arco** di cerchio, $\cos(\tfrac{\pi t}2)\epsilon+\sin(\tfrac{\pi t}2)z$ (norma costante). La retta è più corta ma passa «vicino a 0».

**[Calcolato]** $\epsilon\perp z$ unitari: $\|x_{0.5}\|=0.707$ (retta) contro $1$ (arco); lunghezze $\sqrt2=1.414$ contro $\pi/2=1.571$; velocità costanti $1.414$ e $1.571$. Per dati gaussiani standard la varianza $t^2+(1-t)^2$ scende a $0.5$ a metà cammino.

<img src="./fig_paths.svg" alt="Retta contro arco" width="100%"/>

---

## 11. Scalare i flow model: Stable Diffusion 3 e MM-DiT (slide 74–77)

**SD3 (slide 74–75).** *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (Esser et al., Stability AI): flow matching con cammino rettilineo («rectified flow») e un Transformer **multimodale**. Architettura della slide 75:
- il **caption** è codificato da CLIP-G/14, CLIP-L/14 e T5 XXL; i due CLIP forniscono un vettore **pooled** (MLP → $y$) e token (77) concatenati ai 77 token di T5 (canali 4096), per **$77+77$ token** → Linear → $c$;
- il **latente rumoroso** passa per patching, Linear e embedding posizionale → $x$;
- il **timestep** ha embedding sinusoidale + MLP; si somma al vettore pooled per formare il condizionamento di **modulazione** $y$;
- $d$ blocchi **MM-DiT**; poi Modulation, Linear, Unpatching → output.

**Attenzione congiunta (slide 76–77).** Con *cross-attention* il testo $c$ è fisso: solo l'immagine $x^l$ si aggiorna, con $Q$ da $x$ e $K,V$ da $c$. Nel blocco **multimodale** entrambi i flussi hanno **pesi propri** (proiezioni $Q,K,V$, MLP, modulazioni), ma i token sono **concatenati** in una sola sequenza:
$$
Q=\begin{pmatrix}Q_c\\Q_x\end{pmatrix},\ K=\begin{pmatrix}K_c\\K_x\end{pmatrix},\ V=\begin{pmatrix}V_c\\V_x\end{pmatrix},\qquad O=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d}}\Big)V,
$$
poi $O$ si separa e ogni parte passa per il proprio $O$-proiezione e MLP, producendo $(c^{l+1},x^{l+1})$. Nella matrice di attenzione ci sono **quattro quadranti**: $c\!\leftarrow\!c$, $c\!\leftarrow\!x$, $x\!\leftarrow\!c$, $x\!\leftarrow\!x$; l'informazione scorre **in entrambe le direzioni**.

**Verifica [calcolata].** 4 token testo + 8 immagine, $d=16$, pesi casuali: perturbando $x$ il flusso testo dopo l'attenzione varia di $0.395$ nella congiunta e di **0** nella cross-attention. **Costo [Aggiunta].** A $1024\times1024$ SD3 ha $64\times64=4096$ token immagine (latente $128\times128$, patch 2; il latente a 16 canali è dal mio ricordo dell'articolo) e 154 token testo: la matrice ha $(4096+154)^2/4096^2=1.077$ volte le coppie del solo-immagine, cioè **+7.7%**.

**[Nota]** SD3 definisce il rectified flow con il tempo invertito rispetto alle slide 72–73 ($t=0$ dato, $t=1$ rumore) e campiona $t$ con una distribuzione non uniforme (logit-normale); dettagli ricordati dall'articolo, non nelle slide.

<img src="./fig_mmdit.svg" alt="Cross-attention e attenzione congiunta" width="100%"/>

---

## 12. Image editing con un flow model (slide 78–85)

### 12.1 Il problema: out-of-distribution (slide 79)

Un modello generativo mappa **rumore → immagine**. Ma se vogliamo *modificare* un'immagine reale (un gatto) l'ingresso non è rumore: la rete è sensibile al *mismatch* tra distribuzione di training e di test. Serve un modo per **riportare l'immagine nello spazio del rumore**.

### 12.2 Invertire il campo (slide 80–82)

Per unicità (sez. 9.1) il flusso è invertibile: dato $z$ si integra l'ODE **all'indietro** da $t=1$ a $t=0$ ottenendo $\epsilon_{inv}$ tale che rigenerare da $\epsilon_{inv}$ restituisce $z$ (slide 81). L'alternativa è sporcare con **rumore nuovo** $t z+(1-t)\epsilon_{new}$ (**SDEdit**): più semplice, ma $\epsilon_{new}$ non contiene l'informazione di $z$. **Slide 82:** l'inversione con Eulero *ingenuo* è sub-ottimale e dà molti errori numerici.

**Esperimento [calcolato].** Campo marginale esatto della mistura di sez. 10; $2\cdot10^4$ campioni $z$; Eulero all'indietro con $n$ passi ($x_{t-h}=x_t-hu_t(x_t)$) e poi in avanti dallo stesso $\epsilon_{inv}$:
| $n$ | 2 | 5 | 10 | 20 | 50 | 200 |
|---|---|---|---|---|---|---|
| RMSE $z\to\epsilon_{inv}\to\hat z$ | 2.09 | 1.28 | 0.72 | 0.47 | 0.27 | 0.13 |
| std di $\epsilon_{inv}$ (ideale 1) | 0.19 | 0.60 | 0.79 | 0.89 | 0.95 | 0.99 |

Con pochi passi non si riesce a ricostruire $z$ e $\epsilon_{inv}$ non è nemmeno gaussiano.
**SDEdit (stesso campo, 100 passi dopo $t_0$):**
| $t_0$ | 0.2 | 0.4 | 0.6 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| RMSE rispetto a $z$ | 2.04 | 1.10 | 0.27 | 0.17 | 0.10 |
| stesso modo di $z$ | 0.73 | 0.92 | 1.00 | 1.00 | 1.00 |

A $t_0$ piccolo (molto rumore) si perde l'identità; a $t_0$ grande si resta fedeli ma si edita poco.

### 12.3 Inversioni migliori (slide 83–84)

Tre lavori citati: *Taming Rectified Flow for Inversion and Editing* (Wang et al.), *Semantic Image Inversion and Editing using Rectified SDEs* (Rout et al.), *FireFlow* (Deng et al.). **[Aggiunta, da verificare]** In sintesi: usano solventi di ordine superiore (o riuso della velocità per ottenere ordine 2 a costo di ordine 1) o un campo controllato stocastico per ridurre l'errore dell'inversione. **Per editare** (slide 84): si inverte $z\to\epsilon_{inv}$ e si rigenera da $\epsilon_{inv}$ cambiando il condizionamento (es. «aggiungi \<oggetto\>»), ottenendo $z_{edit}$.

### 12.4 Editing senza inversione: FlowEdit (slide 85)

*FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models* (Kulikov et al., Technion). Figura: (a) editing per inversione ($Z_0^{src}\to$ rumore $\to Z_0^{tar}$ lungo due ODE), (b) la stessa cosa rivista come una differenza di campi, (c) FlowEdit.

**Algoritmo [ricostruito, convenzione dell'articolo $t=1$ rumore, $t=0$ dato].** Dato $X^{src}$ e due condizionamenti (testo sorgente e testo target) con campi $V^{src},V^{tar}$:
$$
Z_t^{src}=(1-t)X^{src}+tN_t,\quad Z_t^{tar}=Z_t^{FE}+Z_t^{src}-X^{src},\quad V_t^{\Delta}=V^{tar}(Z_t^{tar},t)-V^{src}(Z_t^{src},t),
$$
$$
\frac{dZ_t^{FE}}{dt}=V_t^\Delta,\qquad Z_{t_{max}}^{FE}=X^{src}\ \ (\text{si integra fino a }t=0),
$$
con **rumore fresco** $N_t\sim\mathcal N(0,I)$ a ogni passo; l'uscita è $Z_0^{FE}$. Non c'è inversione e il percorso dell'edit è un'ODE «tra» le due traiettorie sorgente e target; $t_{max}$ regola la forza dell'edit.

**Caso gaussiano risolvibile [Aggiunta, calcolato].** Sorgente $\mathcal N(m_{src},1)$, target $\mathcal N(m_{tar},1)$, campi esatti per $Z_t=(1-t)X+tN$. Posto $D=Z^{FE}-X^{src}$, $\Delta m=m_{tar}-m_{src}$ e $v(t)=t^2+(1-t)^2$, si trova che $V^\Delta$ **non dipende da $N_t$**: $V^\Delta=\frac{2t-1}{v}\big(D-(1-t)\Delta m\big)-\Delta m$. L'ODE per $e=D-(1-t)\Delta m$ è lineare ($\dot e=\frac{v'}{2v}e$) e dà lo spostamento finale
$$
D_0=\Delta m\Big(1-\frac{1-t_{max}}{\sqrt{t_{max}^2+(1-t_{max})^2}}\Big).
$$
Con $t_{max}=1$ è l'**edit ideale** $x\mapsto x+\Delta m$ (pari a invertire esattamente e rigenerare). Simulazione (2000 campioni, 200 passi, $\Delta m=4$): $t_{max}=0.2,0.4,0.6,0.8,1$ danno spostamenti **0.120, 0.675, 1.787, 3.034, 4.000** (formula: 0.119, 0.672, 1.781, 3.030, 4.000) con dispersione $\sim10^{-15}$: l'edit è deterministico. **Limite:** è un toy gaussiano a varianze uguali; non dice nulla sulle immagini reali.

<img src="./fig_inversion.svg" alt="Inversione, SDEdit, FlowEdit" width="100%"/>

---

## 13. Riepilogo e collegamenti

### 13.1 Formule chiave

| Concetto | Formula |
|---|---|
| Score e Tweedie | $\mathbb E[x\mid y]=y+\sigma^2\nabla_y\log p(y)$ |
| Denoiser $\leftrightarrow$ score | $\nabla\log p_\sigma(y)=(D_\theta(y,\sigma)-y)/\sigma^2$ |
| Langevin discreto | $x_{k+1}=x_k+\tau\nabla\log p(x_k)+\sqrt{2\tau}z_k$ |
| Forward DDPM | $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$ |
| Reverse DDPM | $x_{t-1}=\frac1{\sqrt{\alpha_t}}(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\epsilon)+\sqrt{\tilde\beta_t}z$, $\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$ |
| $\epsilon\leftrightarrow$ score | $s=-\hat\epsilon/\sqrt{1-\bar\alpha_t}$ |
| CFG | $\hat s=s_u+s\,(s_c-s_u)$, densità $\propto p(x|c)p(c|x)^{s-1}$ |
| Denoiser GMM | $\frac1{1+t^2}\sum_k\mathrm{softmax}_k(\|U_k^\top x_t\|^2/2t^2(1+t^2))\,U_kU_k^\top x_t$ |
| adaLN-Zero | $x'=x+\alpha\odot f((1+\gamma)\odot\mathrm{LN}(x)+\beta)$, $\alpha_0=0$ |
| ODE ed Eulero | $\dot X_t=u_t(X_t)$; $X_{t+h}=X_t+hu_t(X_t)$ |
| Continuità | $\partial_tp_t=-\nabla\cdot(p_tu_t)$ |
| Campo marginale | $u_t(x)=\mathbb E[u_t(x|z)\mid x_t=x]=\mathbb E[z-\epsilon\mid x_t=x]$ |
| Loss CFM | $\mathbb E\|u^\theta_t(tz+(1-t)\epsilon)-(z-\epsilon)\|^2$ |
| FM $\leftrightarrow$ score | $u_t=(x+(1-t)\nabla\log p_t)/t$ |
| Joint attention | $\mathrm{softmax}(QK^\top/\sqrt d)V$ con $Q,K,V$ concatenati |
| FlowEdit | $dZ^{FE}=(V^{tar}(Z^{tar})-V^{src}(Z^{src}))\,dt$ |

### 13.2 Quando usare cosa

| Situazione | Scelta | Motivo |
|---|---|---|
| Campionare immagini con un denoiser | DDPM/diffusione latente | stabilità, comprensione teorica |
| Campionare con pochi passi | flow matching (cammino rettilineo) | traiettorie lisce, Eulero basta più spesso |
| Condizionare su classe/testo | classifier-free guidance | un solo modello, niente classificatore |
| Alta risoluzione a costo contenuto | diffusione latente | 48× meno numeri, 64× meno token |
| Scalare il modello | DiT/MM-DiT | scaling prevedibile con i FLOPs |
| Testo e immagine devono dialogare | attenzione congiunta (MM-DiT) | scambio bidirezionale |
| Editare un'immagine reale | inversione migliorata o FlowEdit | evita il mismatch OOD |

### 13.3 Come si collega tutto

```
p(X) ignota ──► score  ∇log p  (non serve Z)
        │          │ Tweedie: score = denoiser
        ▼          ▼
Langevin ──► lento, score cattivo nelle zone povere
        │ ipotesi della varietà: più livelli di rumore
        ▼
Annealed Langevin ─► DDPM (catena Markov, ε-prediction)
        │                         │ guida
        │                         ▼
        │                 classifier-free guidance
        ▼
costo ──► diffusione latente (VAE congelato, REPA-E)
        │ quale rete? mistura di sottospazi ≈ attenzione
        ▼
DiT (patchify, adaLN-Zero)
        │ stessa idea, ODE invece di SDE
        ▼
Flow matching: u_t(x|z) condizionale ──► marginale, loss CFM
        │ scalare
        ▼
SD3 / MM-DiT (attenzione congiunta)
        │ editare immagini reali
        ▼
inversione dell'ODE ─► FlowEdit (senza inversione)
```

### 13.4 File generati

- `nota6_diffusion_flow_matching.md` — questa nota.
- `genera_figure_diffusion_flow.py` — script con **tutto** il codice delle figure (16 SVG); eseguendolo si riscrivono gli `fig_*.svg` nella stessa cartella e si stampano i numeri citati nella nota. Richiede solo `numpy`; seed fissi. Ogni figura ha una funzione `exp_*` (calcolo) e una `fig_*` (disegno).
- Figure: `fig_pca_denoise`, `fig_boxmuller`, `fig_tweedie`, `fig_langevin`, `fig_manifold`, `fig_forward`, `fig_ddpm_sampler`, `fig_cfg`, `fig_latent`, `fig_gmm_denoiser`, `fig_dit`, `fig_ode_euler`, `fig_cond_marginal`, `fig_paths`, `fig_mmdit`, `fig_inversion` (tutte `.svg`).
