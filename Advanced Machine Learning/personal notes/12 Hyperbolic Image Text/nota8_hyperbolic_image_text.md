# Formalizzazione matematica (8): Hyperbolic Image-Text Alignment

> **Fonte**: slide `13_AML_HypImageText.pdf` (*Advanced Machine Learning and Computer Vision*, Prof. Fabio Galasso, lezioni del 27 e 30 novembre 2026, 55 slide). I riferimenti «slide N» sono i **numeri di pagina del PDF**.
>
> **Convenzione di marcatura**: tutto ciò che è presente nelle slide è riportato senza etichetta; i passaggi aggiunti per rendere completa la formalizzazione sono marcati **[Aggiunta]**, i chiarimenti e le avvertenze **[Nota]**.

## Contenuto / Scopo

| Parte | Argomento | Slide |
|---|---|---|
| 1 | Contesto e ripasso di SimCLR | 2–6 |
| 2 | CLIP: obiettivo, dati, classificatore zero-shot, scala | 7–19 |
| 3 | Perché uno spazio latente condiviso *iperbolico*; la gerarchia immagine–testo | 20–22 |
| 4 | MERU: modello di Lorentz, architettura, loss contrastiva e di entailment, risultati | 23–27 |
| 5 | Oltre l'allineamento globale: box locali e gerarchia composizionale | 28–34 |
| 6 | HyCoCLIP: generazione dei box, hCE, hCC | 35–41 |
| 7 | Dati e risultati: classificazione, retrieval, metriche gerarchiche, detection, scene | 42–47 |
| 8 | Interpretabilità dello spazio: traversal e geodetiche | 48–51 |
| 9 | Conclusioni, collegamenti, quando usare cosa | 52–54 |

**Scopo**: dare a ogni elemento (loss, spazio, mappe, coni, gerarchia) la sua formulazione completa, e verificare i punti critici con esperimenti numerici dello script delle figure (identità di Lorentz, equivalenza con il modello di Poincaré, formula dell'angolo esterno confrontata con la costruzione geometrica, tabelle delle slide ricalcolate).

---

## 0. Convenzioni e notazione

Vettori **colonna** (come nelle note 3–7). Curvatura della varietà $-c$, con $c=1$ salvo diversa indicazione.

| Simbolo | Significato | Nota di disambiguazione |
|---|---|---|
| $I,\ T$ | immagine e testo (didascalia) di una coppia; anche i loro embedding quando non crea ambiguità | $I$ non è la matrice identità |
| $I^{box},\ T^{box}$ | **box locale** dell'immagine (ritaglio) e **box testuale** (frase nominale) | $^{box}$ è un'etichetta, non un esponente |
| $u_i,\ v_j$ | embedding euclidei (normalizzati) di immagine $i$ e testo $j$ nella loss di CLIP (slide 11) | in HyCoCLIP gli embedding sono punti $I_i,T_j$ dell'iperboloide |
| $\tau$ | temperatura | **[Aggiunta]**: assente dalle slide, presente nel CLIP reale |
| $N$ | numero di coppie nel batch | |
| $\mathbf x=[\mathbf x_{space},\,x_{time}]$ | punto di $\mathbb R^{n+1}$: parte spaziale $\in\mathbb R^n$ e componente temporale (slide 23) | $x_{time}$ è uno scalare |
| $\langle\mathbf x,\mathbf y\rangle_{\mathcal L}$ | prodotto di Lorentz $\langle\mathbf x_{space},\mathbf y_{space}\rangle-x_{time}y_{time}$ | non è il prodotto scalare di CLIP |
| $\mathcal L^n$ | iperboloide (falda superiore) di curvatura $-c$: $\{\mathbf x:\langle\mathbf x,\mathbf x\rangle_{\mathcal L}=-1/c\}$ | $\mathcal L$ corsivo = Lorentz; $\mathcal L$ calligrafico senza apice = loss |
| $O$ | origine dell'iperboloide $O=[\mathbf 0,\,1/\sqrt c]$ («ROOT» nelle figure) | non è il simbolo $O(\cdot)$ della complessità |
| $d_{\mathcal L}$ | distanza di Lorentz | in nota 7: $d_{\mathbb D}$ (Poincaré) |
| $\mathrm{expm}_{\mathbf z}$ | mappa esponenziale in $\mathbf z$ ($\mathrm{expm}_O$ in $O$) | era $\mathrm{Exp}_x$ nel modello a palla (nota 7) |
| $\alpha_{img},\alpha_{txt}$ | scalari che riscalano i vettori prima di $\mathrm{expm}_O$ (slide 24) | **non** sono gli angoli $\alpha,\beta,\gamma$ della nota 7 |
| $K$ | costante dei coni di entailment | come nella nota 7 §5.4 |
| $\mathrm{aper}(\mathbf x),\ \omega(\mathbf x)$ | semi-apertura del cono con vertice in $\mathbf x$ (slide 25; $\omega$ nella slide 42) | stessa grandezza |
| $\mathrm{ext}(\mathbf x,\mathbf y),\ \varphi(\mathbf x,\mathbf y)$ | angolo esterno (slide 25; $\varphi$ nella slide 42) | stessa grandezza |
| $\eta$ | fattore di scala (restringimento) del cono in HyCoCLIP (slide 42) | **non** è il learning rate |
| $\mathcal L_{cont},\ \mathcal L_{entail},\ \mathcal L^{*}_{ent},\ hCE,\ hCC,\ \gamma$ | loss contrastiva, di entailment (MERU), di entailment (HyCoCLIP), somma dei 4 termini di entailment, parte contrastiva, peso | $\gamma$: **[Aggiunta]** |

**[Nota]** Argomenti di $\mathcal L^*_{ent}$ nelle slide 42–44: nell'espressione $\max(0,\ \varphi(T,T^{box})-\eta\,\omega(T^{box}))$ il **secondo** argomento è il **genitore** (vertice del cono, quello di cui compare l'apertura $\omega$) e il **primo** è il **figlio**. In questa nota si scrive sempre $\mathcal L^*_{ent}(\text{figlio},\text{genitore})$.

---

## 1. Contesto e ripasso di SimCLR (slide 2–6)

### 1.1 Perché (slide 2)

I dati visivi e le etichette sono spesso **gerarchici**: lo spazio euclideo distorce le gerarchie, quello iperbolico è compatto e geometricamente naturale per esse; il raggio iperbolico permette la stima **end-to-end** dell'incertezza; il campo cresce esponenzialmente (dettagli nella nota 7). Questa lezione (slide 3) applica l'idea all'**allineamento immagine–testo**: CLIP $\to$ MERU $\to$ HyCoCLIP.

### 1.2 SimCLR (slide 5–6)

Dato un batch di $N$ immagini, si producono **due augmentation** per ciascuna ($2N$ viste), si estraggono le feature e si costruisce una matrice di similarità $2N\times2N$: per ogni vista c'è **un solo positivo** (l'altra vista della stessa immagine, in verde) e $2N-2$ negativi (in rosso; la diagonale è esclusa). L'idea (slide 6): imparare concetti **senza etichette** con un obiettivo auto-supervisionato che **avvicina** (*pull together*) i positivi e **allontana** (*push apart*) i negativi; sopra le feature si addestrano poi piccoli classificatori supervisionati (slide 5). La formulazione completa (NT-Xent / InfoNCE) è nella nota 6.

---

## 2. CLIP (slide 7–19)

### 2.1 Da SimCLR a CLIP (slide 7–9)

![obiettivo](./fig_clip_objective.svg)

*Figura 1 — La loss di CLIP su un batch giocattolo: logit, softmax per righe e per colonne.*

Idea (slide 7): se lo spazio di rappresentazione potesse incorporare anche **frasi** (es. «a cute cat», «That orango at the zoo»)? Rispetto a SimCLR (slide 8) il secondo ramo non è più un secondo encoder di immagini ma un **encoder di testo**: la coppia positiva è (immagine, sua didascalia), i negativi sono le altre didascalie del batch. Con $u_i$ embedding dell'immagine $i$ e $v_j$ embedding del testo $j$ (slide 9):

$$
\mathcal L_{\text{CLIP}}=\sum_{i=1}^{n}-\log\frac{e^{\langle u_i,v_i\rangle}}{\sum_{j=1}^{n}e^{\langle u_i,v_j\rangle}}\;+\;\sum_{i=1}^{n}-\log\frac{e^{\langle u_i,v_i\rangle}}{\sum_{j=1}^{n}e^{\langle u_j,v_i\rangle}}
$$

«La loss è la stessa di SimCLR, ma imponiamo anche ai testi di avvicinarsi alle immagini associate.»

**Lettura (aggiunta).** Sono **due cross-entropie a $N$ classi** (nota 1): il primo termine, per righe, risponde a «data l'immagine $i$, qual è il suo testo?»; il secondo, per colonne, a «dato il testo $i$, qual è la sua immagine?». I logit sono i prodotti scalari tra embedding normalizzati (= coseno).

**[Aggiunta] Temperatura.** Il CLIP reale divide i prodotti scalari per $\tau$ (appresa): $\langle u_i,v_j\rangle\to\langle u_i,v_j\rangle/\tau$. Le slide la omettono.

**[Aggiunta] Esempio numerico** (script): batch di $N=6$ coppie in dimensione 16, $\tau=0.1$, testo $=$ immagine $+$ rumore. Le due somme valgono **0.429** (immagine$\to$testo) e **0.434** (testo$\to$immagine); in entrambe le direzioni l'argmax di ogni riga/colonna è la diagonale (accuratezza di allineamento $1.00$).

**[Nota]** Nelle slide 11–12 il passo 1 è descritto come «pretext task che non richiede supervisione». Le coppie immagine–testo sono però una forma di **supervisione linguistica debole**, come dice il titolo della slide 3 («*Language Supervision*»): ciò che manca è l'etichetta di classe, non la supervisione.

### 2.2 Dati (slide 10)

I dati di CLIP sono **raccolti su scala web**: immagini con il loro *alt-text* (esempi della slide: una didascalia su una foto di LeCun, una su una veduta del Monte Rainier). Il testo è quindi **rumoroso e di lunghezza/qualità molto variabile**: questo spiega perché la scala (§2.6) sia determinante.

### 2.3 Pre-training e trasferimento (slide 11–12)

Slide 11: **passo 1**, pre-training con l'obiettivo contrastivo (matrice $N\times N$ di prodotti $I_i\cdot T_j$ con diagonale evidenziata); **passo 2**, si trasferisce l'encoder di immagini ai task a valle (classificazione, segmentazione, detection...) tramite un **classificatore lineare** sopra le feature. Slide 12: l'analogo per i **LLM**: pre-training su «*I love ___*$\to$*cake*», poi uso *out-of-the-box* in modo creativo («*The movie review «I hated the movie» is ___*$\to$*negative*»): è lo **zero-shot**, che CLIP trasferisce alla visione (§2.4).

**[Nota]** Nella slide 12 il pre-training del LLM è etichettato «*Contrastive Objective*»: nell'esempio mostrato (predire la parola mancante) l'obiettivo è invece di **language modeling / riempimento di parole**, non contrastivo. L'etichetta sembra ereditata dalla slide 11.

### 2.4 CLIP come classificatore zero-shot (slide 13–16)

![zeroshot](./fig_clip_zeroshot.svg)

*Figura 2 — Embedding testuale per classe, media dei template, effetto sull'accuratezza.*

Si crea un **embedding testuale per ogni categoria** (slide 14): per «Cat», «Dog», «Plane» si calcola $f_T(\cdot)$ e si assegna l'immagine alla classe il cui testo è più simile (nella slide: similarità $0.02$, $0.27$, $0.12$ $\Rightarrow$ «Dog»). Con $f_I$ encoder di immagini, $f_T$ encoder di testo:

$$
\hat y=\arg\max_k\ \langle \bar f_I(x),\ w_k\rangle,\qquad w_k=\frac{f_T(\text{«}k\text{»})}{\|f_T(\text{«}k\text{»})\|}\quad(\bar f_I=f_I/\|f_I\|).
$$

**Usare frasi** (slide 15) è più coerente con il pre-training («*A photo of a Dog*»): **+1.3%** su ImageNet. **Usare più frasi e mediare** (slide 16: «*A photo of a …*», «*A drawing of a …*», con i punti medi in arancione nel grafico) dà **+5.0%** su ImageNet. In formule, con $M$ template $t_m(\cdot)$:

$$
w_k=\frac{\bar w_k}{\|\bar w_k\|},\qquad \bar w_k=\frac1M\sum_{m=1}^{M}\frac{f_T(t_m(k))}{\|f_T(t_m(k))\|}.
$$

**[Nota]** La slide non esplicita la base di confronto dei due valori (+1.3%, +5.0%); dal contesto è l'uso del solo nome di classe. Non è detto dalla slide se il secondo valore sia cumulativo rispetto al primo.

**[Aggiunta] Perché la media aiuta.** Ogni template restituisce un embedding $=$ «direzione della classe» $+$ rumore specifico del template; la media tra $M$ template riduce la varianza del rumore di un fattore $\approx M$ (e la sua norma di $\approx\sqrt M$), avvicinando $w_k$ alla direzione della classe. **Esperimento sintetico** (script; $d=32$, 20 classi, rumore gaussiano, 20 prove; *non* è CLIP): l'accuratezza passa da $48.8\pm4.0\%$ con un template a $64.7,\ 80.6,\ 88.9,\ 92.7,\ 94.6\%$ con $M=2,4,8,16,32$ (deviazioni standard $3.4,\ 2.3,\ 1.4,\ 0.8,\ 0.8$): guadagno rapido all'inizio, poi saturazione.

**[Aggiunta]** Nello spazio iperbolico la «media» tra punti non è la media euclidea (richiederebbe un baricentro di Fréchet / punto medio di Einstein): le slide non lo trattano.

### 2.5 Risultati e perché funziona (slide 17–18)

Slide 17: CLIP (ViT-L) in zero-shot eguaglia la **ResNet-101 addestrata su ImageNet** ($76.2\%$ contro $76.2\%$), pur non usando alcuna etichetta ImageNet. Inoltre l'addestramento su ImageNet **generalizza male** ad altri dataset (V2, Rendition, ObjectNet, Sketch, Adversarial) mentre CLIP zero-shot lavora bene. *Perché? Come possono «nessuna etichetta» battere le etichette?* — **La scala.**

![scala](./fig_clip_scale.svg)

*Figura 3 — ResNet-101 contro CLIP: parametri e dati.*

Slide 18: ResNet-101 $44.5$ M parametri, CLIP $307$ M ($\times6.9$); ImageNet $1.28$ M immagini, CLIP $400$ M campioni ($\times312$).

**[Nota]** La slide 17 dice «*no human labels at all*»: in senso stretto CLIP non usa etichette di classe ma usa **testo scritto da persone** (alt-text), e «zero-shot» significa che **nessun campione ImageNet** è visto in training. Nella slide è riportato un solo numero per riga: i confronti sulle varianti ImageNet sono nelle barre del grafico originale, non nel testo.

### 2.6 Sintesi (slide 19)

CLIP: (1) l'idea potente è incorporare $T$ e $I$ in uno **spazio latente condiviso**; (2) il pre-training prepara a molti task a valle; (3) l'ingrediente segreto è la **scala**. Domanda finale: **e se lo spazio condiviso fosse iperbolico?**

---

## 3. Perché uno spazio condiviso iperbolico (slide 20–22)

Per usare bene lo spazio iperbolico serve **descrivere una gerarchia** tra immagini e testi: *che cosa è più generale, un'immagine o un testo?* (slide 21). Due risposte, entrambe nelle slide:

- «*An image is worth a thousand words*»: un'immagine è **molto più specifica** di una didascalia (contiene dettagli che il testo non dice);
- **relazione uno-a-molti**: a «*dog*» corrispondono moltissime immagini, quindi il testo è il **più generale** e le immagini sono le sue istanze.

Slide 22 (Desai et al.): sul dataset **RedCaps** si definisce la gerarchia in cui le **didascalie implicano (*entail*) le immagini**; la figura mostra che didascalie diverse sulle stesse immagini formano una gerarchia («*exhausted doggo*» copre due immagini; «*so cute <3*» le copre tutte). Il modello proposto è **MERU**, un «clone» iperbolico di CLIP.

![ordine](./fig_partial_order.svg)

*Figura 4 — Gerarchia di HyCoCLIP e disposizione sul disco (richiamata in §5–6).*

**[Aggiunta] Perché CLIP non può rappresentarlo.** Con embedding normalizzati tutti i punti stanno sulla **sfera** (norma 1): l'unico dato geometrico è la direzione, e la similarità coseno è **simmetrica**; non c'è alcun modo di dire che «$T$ è più generale di $I$». Nell'iperboloide la **distanza dall'origine** e l'**angolo con l'asse radiale** sono due gradi di libertà in più, che si usano per codificare «generale/specifico» e «implica» (§4.4).

---

## 4. MERU (slide 23–27)

### 4.1 Il modello di Lorentz (slide 23)

![lorentz](./fig_lorentz_model.svg)

*Figura 5 — Iperboloide, crescita di $\mathrm{expm}_O$, isometria con il modello di Poincaré.*

Gli autori usano il **modello di Lorentz**, cioè la **falda superiore dell'iperboloide**. Un punto è $[x_1,\dots,x_n,x_{n+1}]=[\mathbf x_{space},\,x_{time}]$. **Prodotto di Lorentz**:

$$
\langle\mathbf x,\mathbf y\rangle_{\mathcal L}=\langle\mathbf x_{space},\mathbf y_{space}\rangle-x_{time}\,y_{time}.
$$

**Iperboloide di curvatura $-c$**:

$$
\mathcal L^n=\Big\{\mathbf x\in\mathbb R^{n+1}:\ \langle\mathbf x,\mathbf x\rangle_{\mathcal L}=-\tfrac1c\Big\}.
$$

**Distanza iperbolica** e **mappa esponenziale** in un punto $\mathbf z$:

$$
d_{\mathcal L}(\mathbf x,\mathbf y)=\sqrt{\tfrac1c}\ \cosh^{-1}\!\big(-c\,\langle\mathbf x,\mathbf y\rangle_{\mathcal L}\big),\qquad
\mathbf x=\mathrm{expm}_{\mathbf z}(\mathbf v)=\cosh\!\big(\sqrt c\,\|\mathbf v\|_{\mathcal L}\big)\,\mathbf z+\frac{\sinh\!\big(\sqrt c\,\|\mathbf v\|_{\mathcal L}\big)}{\sqrt c\,\|\mathbf v\|_{\mathcal L}}\,\mathbf v,
$$

con $\|\mathbf v\|_{\mathcal L}=\sqrt{\langle\mathbf v,\mathbf v\rangle_{\mathcal L}}$ (positivo per i vettori **tangenti**).

**[Aggiunta] Conseguenze utili.**

1. **Componente temporale determinata dalla spaziale**: da $\langle\mathbf x,\mathbf x\rangle_{\mathcal L}=-1/c$ segue $x_{time}=\sqrt{1/c+\|\mathbf x_{space}\|^2}$. Un punto è quindi fissato dalla sola parte spaziale $\in\mathbb R^n$: nessuna dimensione extra da apprendere.
2. **Origine** $O=[\mathbf 0,\,1/\sqrt c]$. Un vettore tangente in $O$ è $\mathbf v=[\mathbf v_{space},0]$, e la mappa esponenziale in $O$ diventa
$$
\mathrm{expm}_O(\mathbf v)=\Big[\ \frac{\sinh(\sqrt c\,\|\mathbf v_{space}\|)}{\sqrt c\,\|\mathbf v_{space}\|}\,\mathbf v_{space},\ \ \frac{\cosh(\sqrt c\,\|\mathbf v_{space}\|)}{\sqrt c}\ \Big]
$$
e vale $d_{\mathcal L}(O,\mathrm{expm}_O(\mathbf v))=\|\mathbf v_{space}\|$: la **norma del vettore tangente** è la **distanza iperbolica dall'origine**. Con $c=1$: $\|\mathbf x_{space}\|=\sinh\|\mathbf v\|$ e $x_{time}=\cosh\|\mathbf v\|$, entrambi $\approx e^{\|\mathbf v\|}/2$ per $\|\mathbf v\|$ grande (pannello centrale della figura): **crescita esponenziale** della parte spaziale con la distanza.
3. **Isometria con la palla di Poincaré** (nota 7): la proiezione $\mathbf p=\mathbf x_{space}/(1+\sqrt c\,x_{time})$ porta $\mathcal L^n_c$ nella palla di raggio $1/\sqrt c$ e preserva le distanze; l'inversa è $\mathbf x=\big[\tfrac{2\mathbf p}{1-c\|\mathbf p\|^2},\ \tfrac1{\sqrt c}\tfrac{1+c\|\mathbf p\|^2}{1-c\|\mathbf p\|^2}\big]$. Il vantaggio dell'iperboloide, già visto nella tabella dei modelli (nota 7 §2.3), è la **stabilità numerica**: le formule sono somme di $\cosh/\sinh$ senza divisioni per $1-\|\mathbf p\|^2$ vicino a zero.

**Verifiche numeriche** (script; $c\in\{1,0.5,2\}$, 200 coppie casuali): $\max|\langle\mathbf x,\mathbf x\rangle_{\mathcal L}+1/c|\le4\cdot10^{-12}$; $\max|d_{\mathcal L}-d_{\text{Poincaré}}|\le4\cdot10^{-12}$; l'andata e ritorno palla$\leftrightarrow$iperboloide ha errore $\le3\cdot10^{-12}$; $\mathrm{expm}_{\mathbf x}(\mathbf v)$ resta sull'iperboloide e $d_{\mathcal L}(\mathbf x,\mathrm{expm}_{\mathbf x}(\mathbf v))=\|\mathbf v\|_{\mathcal L}$ (errori $\le10^{-14}$); $d_{\mathcal L}(O,\mathrm{expm}_O(\mathbf v))=\|\mathbf v\|$ (errore $\le4\cdot10^{-15}$).

### 4.2 L'architettura (slide 24)

![arch](./fig_meru_arch.svg)

*Figura 6 — CLIP contro MERU.*

MERU **riproduce l'architettura di CLIP** (encoder $\to$ proiezione lineare) con **due differenze**:

1. si **sostituisce la normalizzazione $L^2$** con la **mappa esponenziale in $O$**, preceduta da un riscalamento per uno scalare $\alpha_{img}$ (immagini) o $\alpha_{txt}$ (testo);
2. per sfruttare la gerarchia nella loss si **aggiunge la loss di entailment**; la parte contrastiva usa la **distanza di Lorentz negativa** invece del coseno.

In formule, con $\mathbf h\in\mathbb R^n$ l'uscita della proiezione lineare:

$$
\mathbf x=\mathrm{expm}_O\big(\,[\alpha\,\mathbf h,\ 0]\,\big),\qquad \alpha\in\{\alpha_{img},\alpha_{txt}\}.
$$

**[Nota]** Le slide non dicono se $\alpha_{img},\alpha_{txt}$ e la curvatura $c$ siano parametri appresi; l'unico fatto riportato è la loro presenza nello schema. Il ruolo di $\alpha$ è **controllare la scala** dei vettori tangenti (e quindi il raggio dei punti) prima dell'esponenziale, che altrimenti li spingerebbe verso la parte «esponenziale» dello spazio (§4.1, punto 2).

### 4.3 La loss contrastiva iperbolica (slide 25)

Come in CLIP, ma con $-d_{\mathcal L}$ al posto del prodotto scalare. Con $T_i,I_i$ punti di $\mathcal L^n$ (testo e immagine della coppia $i$):

$$
\mathcal L_{cont}=\sum_{i}-\log\frac{e^{-d_{\mathcal L}(I_i,T_i)}}{\sum_{j}e^{-d_{\mathcal L}(I_i,T_j)}}\;+\;\sum_{i}-\log\frac{e^{-d_{\mathcal L}(I_i,T_i)}}{\sum_{j}e^{-d_{\mathcal L}(I_j,T_i)}}.
$$

La parte contrastiva ha il compito di **separare concetti con semantica diversa**.

**[Nota]** Nella slide 25 i due termini sono scritti con indici leggermente diversi e commentati «*Contrastive among pairs*» e «*Contrastive among text and images*»; qui sono letti, in analogia con CLIP, come le **due direzioni** (immagine$\to$testo e testo$\to$immagine). **[Aggiunta]** Come in CLIP si divide per una temperatura $\tau$ (non scritta nella slide).

### 4.4 La loss di entailment (slide 25)

![coni](./fig_entailment_lorentz.svg)

*Figura 7 — Coni di entailment nel modello di Lorentz: apertura, regione, hinge.*

La loss di entailment impone nello spazio latente un **ordine parziale** (slide 25):

1. i **genitori** (didascalie) hanno **norma minore** dei loro figli (immagini);
2. i **figli** stanno nella **regione di entailment** (il cono) del genitore.

Con $\mathbf x$ il genitore e $\mathbf y$ il figlio:

$$
\mathcal L_{entail}(\mathbf x,\mathbf y)=\max\big(0,\ \mathrm{ext}(\mathbf x,\mathbf y)-\mathrm{aper}(\mathbf x)\big),\qquad
\mathrm{aper}(\mathbf x)=\sin^{-1}\!\left(\frac{2K}{\sqrt c\,\|\mathbf x_{space}\|}\right).
$$

La loss vale $0$ quando $\mathbf y$ è nel cono (figura della slide: «*loss = 0*»).

**[Aggiunta] L'angolo esterno.** $\mathrm{ext}(\mathbf x,\mathbf y)$ è l'angolo, **nello spazio tangente in $\mathbf x$**, tra la direzione **radiale uscente** (opposta a quella verso $O$) e la direzione della geodetica $\mathbf x\to\mathbf y$ (vettore $\mathbf y+c\langle\mathbf x,\mathbf y\rangle_{\mathcal L}\,\mathbf x$, che è tangente in $\mathbf x$). In forma chiusa:

$$
\mathrm{ext}(\mathbf x,\mathbf y)=\cos^{-1}\!\left(\frac{y_{time}+x_{time}\,c\,\langle\mathbf x,\mathbf y\rangle_{\mathcal L}}{\|\mathbf x_{space}\|\ \sqrt{\big(c\langle\mathbf x,\mathbf y\rangle_{\mathcal L}\big)^2-1}}\right).
$$

**Verifica** (script): il valore della formula chiusa coincide con quello della costruzione geometrica (prodotto di Lorentz tra le due direzioni tangenti, normalizzato) con errore massimo $7\cdot10^{-13}$ su 500 punti casuali; e per un figlio costruito come $\mathrm{expm}_{\mathbf x}(\rho\,\mathbf u(\alpha))$, con $\mathbf u(\alpha)$ tangente a angolo $\alpha$ dall'asse, $\mathrm{ext}=\alpha$ con errore $8\cdot10^{-14}$ (da qui il pannello destro: la loss è **esattamente** l'hinge $\max(0,\alpha-\mathrm{aper})$).

**[Aggiunta] Proprietà della semi-apertura.**

- **Dipende solo dalla norma** del genitore e **decresce** con essa: i genitori vicini all'origine hanno coni larghi, quelli vicini al «bordo» coni stretti (pannello centrale). Con $K=0.3$ e $c=1$ il genitore a distanza $\rho=1,\,1.6,\,2.2$ da $O$ ha $\mathrm{aper}=30.7^\circ,\ 14.6^\circ,\ 7.7^\circ$.
- **Sotto la soglia** $\|\mathbf x_{space}\|\le 2K/\sqrt c$ l'argomento dell'arcoseno è $\ge1$: lo script usa il valore $\pi/2$ (il cono diventa un intero semispazio). $K$ è dunque anche il **raggio minimo** consentito ai genitori.
- **Coincide con la formula della nota 7 §5.4**: con $c=1$, $\mathbf x_{space}=2\mathbf p/(1-\|\mathbf p\|^2)$ e $\mathrm{aper}=\arcsin\!\big(K(1-\|\mathbf p\|^2)/\|\mathbf p\|\big)$. Verificato numericamente ($K=0.1$): $\rho=0.6,\ 1,\ 2,\ 3\Rightarrow 18.309^\circ,\ 9.798^\circ,\ 3.161^\circ,\ 1.144^\circ$ in entrambe le forme.
- **La condizione 1 segue dalla 2.** Se $\mathrm{ext}(\mathbf x,\mathbf y)\le\mathrm{aper}(\mathbf x)\le\pi/2$, nel triangolo geodetico $O\mathbf x\mathbf y$ l'angolo in $\mathbf x$ vale $\pi-\mathrm{ext}\ge\pi/2$: è l'angolo **massimo** e il lato opposto, $O\mathbf y$, è il **più lungo**. Perciò $d_{\mathcal L}(O,\mathbf y)>d_{\mathcal L}(O,\mathbf x)$: **i figli sono sempre più lontani dall'origine del genitore**. Verifica (script, $K=0.3$): tutti i punti campionati dentro i coni (86, 12, 5 su 2182) hanno $d_{\mathcal L}(O,\mathbf y)$ maggiore di quella del genitore (minimi $1.142,\ 1.751,\ 2.436$ contro $1.0,\ 1.6,\ 2.2$).

### 4.5 Risultati di MERU (slide 26)

- **Retrieval immagine$\leftrightarrow$testo**: MERU (ViT-L) è allo stato dell'arte per il recupero e **supera CLIP (ViT-L)**. **[Aggiunta] Ricalcolo** sulla tabella della slide (ViT-L/16): i guadagni su tutte le 8 metriche (testo$\to$immagine e immagine$\to$testo, COCO e Flickr, R@5 e R@10) sono $+0.9,\ +0.8,\ +0.6,\ +1.0,\ +1.3,\ +2.0,\ +2.5,\ +2.1$ punti, media **$+1.4$**.
- **Classificazione zero-shot**: MERU ViT-L è allo stato dell'arte su un benchmark di **16 dataset**.
- **Ordine parziale rispettato** (istogrammi delle norme, ViT-L/16): i **testi** si concentrano su norme **minori** delle **immagini**, come imposto da $\mathcal L_{entail}$; in CLIP, dove le norme sono fisse, i due istogrammi non hanno questo ordine significativo.

**[Nota]** La tabella completa della slide 26 non permette di leggere tutti i 16 dataset in modo affidabile; per un confronto dataset per dataset si veda invece §7.1 (HyCoCLIP/MERU/CLIP, ViT-B/16, dati trascritti dalla slide 43).

### 4.6 Risultati qualitativi (slide 27)

Gli esperimenti di **traversal** mostrano che lo spazio di MERU è **interpretabile**: partendo da un'immagine e muovendosi verso la radice si incontrano concetti correlati e via via più generali (es. «*a bengal cat sitting beside wheatgrass...*» $\to$ «*bengal*» $\to$ «*cat*» $\to$ «*domestic*» $\to$ [ROOT]); con CLIP la sequenza equivalente è più corta e meno graduale. Il meccanismo è approfondito in §8.

---

## 5. Oltre l'allineamento globale (slide 28–34)

### 5.1 Il limite dell'allineamento globale (slide 29–31)

La loss di CLIP (e di MERU) allinea l'**immagine intera** con la **didascalia intera** («*Mineral water with fresh herbs in a glass carafe on a garden table*»). Ma immagini e testi sono **composti da parti** (slide 30): nel testo le frasi nominali («*fresh herbs*», «*glass carafe*», «*garden table*»); nell'immagine i **box locali** corrispondenti. Slide 31: la stessa parte compare in contesti diversi («*Apple cider cocktail infused with fresh herbs*», «*Fresh herbs used to cook*»):

> **I box descrivono concetti generali; le immagini forniscono il contesto specifico.**

### 5.2 La gerarchia proposta (slide 32)

Quattro livelli, **dal più generale al più specifico**, con «*entails*» tra un livello e il successivo:

$$
\underbrace{T^{box}}_{\text{text boxes}}\ \succ\ \underbrace{T}_{\text{text}}\ \succ\ \underbrace{I^{box}}_{\text{image boxes}}\ \succ\ \underbrace{I}_{\text{images}}.
$$

Motivazione (slide 32): **gli oggetti più generali sono le parti (box), perché si possono estendere al tutto**, più «*an image is worth a thousand words*» (immagine più specifica del testo).

### 5.3 Non è un albero (slide 33–34)

La slide 33 («**Problem!**») mostra il grafo delle relazioni per l'esempio *fresh herbs*: un concetto generale con tre didascalie, tre box immagine e tre immagini, collegati con più archi. Essendo un grafo con **più cammini** tra gli stessi nodi (es. $T^{box}\to T\to I$ e $T^{box}\to I^{box}\to I$) non è un albero, mentre gli embedding iperbolici «classici» (disco di Poincaré della figura a sinistra) sono pensati per alberi. La slide 34 mostra la soluzione: **disco con coni di entailment** che partono dai concetti generali verso il bordo (freccia «*general to specific*»).

**[Nota]** Lettura di chi scrive: la gerarchia è un **ordine parziale con struttura a diamante** (Figura 4), per cui servono **coni** (regioni) e non solo vicinanza radiale. Le slide mostrano il disegno senza formalizzarlo; il paragrafo 6.3 mostra che la loss di HyCoCLIP impone proprio quattro relazioni che formano il diamante.

---

## 6. HyCoCLIP (slide 35–41)

### 6.1 Idea (slide 35, 37)

**Hyperbolic Compositional CLIP**: posiziona i concetti **più generali vicino al centro** e quelli **più specifici verso il bordo**, usando i **coni di entailment**. Nello stesso spazio iperbolico (Lorentz) convivono **quattro tipi di embedding**: *text box*, *full text*, *image box*, *full image* (slide 37); le frecce «*hCE learning*» e «*hCC learning*» indicano i due gruppi di loss (§6.3–6.4).

![hyco](./fig_hycoclip_pipeline.svg)

*Figura 8 — Dai box agli embedding: pipeline e loss.*

### 6.2 Generare le informazioni sui box (slide 36)

Esempio: «*a dog in a field of flowers*».

1. **spaCy**: individua i **noun chunk** («*a dog*», «*a field*», «*flowers*»);
2. si **scartano i nomi astratti** (*life, humor, love, ...*), che non hanno un box visivo;
3. si **espandono** i noun chunk usando le **relazioni di dipendenza** della frase (es. «*a field*» $\to$ «*a field of flowers*», «*a dog*» $\to$ «*a dog in a field of flowers*»);
4. **GLIP** (detection grounded sul testo) $+$ post-processing associa a ciascuna frase un **box** nell'immagine: «*a dog*»: $[290,371,605,750]$, «*a field*»: $[0,264,919,921]$ (coordinate $[x_1,y_1,x_2,y_2]$).

**[Nota]** Nella slide 36 compaiono due soli box ($dog$, $field$) per tre chunk: *flowers* non figura tra i box mostrati. La slide 42 mostra invece il dataset **GRIT**, in cui frasi e box sono **già annotati** (frasi colorate $\leftrightarrow$ box corrispondenti).

### 6.3 La loss di entailment $\mathcal L^*_{ent}$ e hCE (slide 42–44)

![hce](./fig_hce.svg)

*Figura 9 — hCE su una configurazione coerente e su una che viola la gerarchia.*

Per una coppia **genitore** $P$ – **figlio** $C$ (slide 42, figura con $T^{box}$ vertice del cono e $T$ dentro):

$$
\mathcal L^*_{ent}(C,P)=\max\big(0,\ \varphi(C,P)-\eta\,\omega(P)\big),
$$

con $\varphi$ l'**angolo esterno** e $\omega$ la **semi-apertura** del cono di $P$ (cioè $\mathrm{ext}$ e $\mathrm{aper}$ del §4.4) e $\eta$ un fattore di scala. Per $\eta=1$ si ritrova la loss di MERU; con $\eta<1$ il cono è **ristretto**, quindi il figlio deve stare **ben dentro** il cono (un margine).

**[Nota]** Le slide non danno il valore di $\eta$ né quello di $K$; nello script sono scelti a scopo illustrativo ($\eta=0.7$; $K=1$ nella Figura 9, $K=0.3$ nella Figura 7).

Le slide 43–44 aggiungono i termini uno alla volta, fino alla **hCE** (*hyperbolic Compositional Entailment*):

$$
hCE(I,T,I^{box},T^{box})=\underbrace{\mathcal L^*_{ent}(I^{box},T^{box})+\mathcal L^*_{ent}(I,T)}_{\text{inter-modality entailment}}+\underbrace{\mathcal L^*_{ent}(I,I^{box})+\mathcal L^*_{ent}(T,T^{box})}_{\text{intra-modality entailment}}.
$$

| Termine | Figlio $\in$ cono di | Significato |
|---|---|---|
| $\mathcal L^*_{ent}(T,T^{box})$ | $T^{box}$ | la didascalia implica la frase nominale che la contiene (*intra*, testo) |
| $\mathcal L^*_{ent}(I,I^{box})$ | $I^{box}$ | l'immagine intera sta nel cono del suo ritaglio (*intra*, immagine) |
| $\mathcal L^*_{ent}(I,T)$ | $T$ | l'immagine sta nel cono della sua didascalia (*inter*) |
| $\mathcal L^*_{ent}(I^{box},T^{box})$ | $T^{box}$ | il ritaglio sta nel cono della sua frase (*inter*) |

**[Nota] Quattro relazioni, non una catena.** La gerarchia concettuale del §5.2 è una catena $T^{box}\succ T\succ I^{box}\succ I$, ma la hCE impone **quattro** relazioni: $T^{box}\to T$, $T\to I$, $T^{box}\to I^{box}$, $I^{box}\to I$. **Non** c'è un termine $T\to I^{box}$: nella slide 43 il punto $I^{box}$ sta nel cono di $T^{box}$ ma **fuori** da quello di $T$. $T$ e $I^{box}$ sono quindi non confrontabili: l'ordine è parziale, con struttura a diamante (Figura 4). La relazione $I$ nel cono di $T$ **e** di $I^{box}$ restringe $I$ all'**intersezione** dei due coni, che è molto stretta lontano dall'origine.

**[Aggiunta] Esempio numerico** (script; $c=1$, $K=1$, $\eta=0.7$, raggi iperbolici $d_{\mathcal L}(O,\cdot)=1.5,\ 2.0,\ 2.0,\ 3.8$ per $T^{box},T,I^{box},I$; $T$ e $I^{box}$ a $\pm3^\circ$ dall'asse):

- **configurazione coerente**: coni scalati $\eta\,\omega=48.9^\circ$ per $T^{box}$ e $23.4^\circ$ per $T$ e $I^{box}$; $\varphi(T,T^{box})=20.4^\circ$ e $\varphi(I,T)=22.5^\circ$, tutti dentro $\Rightarrow$ **i 4 termini valgono 0**, $hCE=0$;
- **configurazione violata** (con $T$ a raggio $0.7$, **più vicino all'origine** del genitore, e $I$ dalla parte opposta): $\mathcal L^*_{ent}(I^{box},T^{box})=0^\circ$ (rispettato), $\mathcal L^*_{ent}(I,T)=55.8^\circ$, $\mathcal L^*_{ent}(I,I^{box})=152.9^\circ$, $\mathcal L^*_{ent}(T,T^{box})=112.0^\circ$, $hCE=320.6^\circ$.

### 6.4 La parte contrastiva hCC (slide 37, 41)

Oltre all'entailment (slide 41): «*They also add **contrastive loss to semantically align boxes***». La parte contrastiva ($hCC$ nella slide 37, «*hCC learning*») allinea semanticamente i box: $T^{box}$ deve avvicinarsi al **suo** $I^{box}$ e allontanarsi dagli altri. In analogia con §4.3:

$$
\mathcal L_{hCC}=\mathcal L_{cont}(I,T)+\mathcal L_{cont}(I^{box},T^{box}),\qquad \mathcal L=\mathcal L_{hCC}+\gamma\,\mathcal L_{hCE}.
$$

**[Aggiunta]** Le slide non danno né questa scrittura né il peso $\gamma$ (peso scalare di bilanciamento). **Ruoli complementari**: la contrastiva separa concetti diversi; l'entailment organizza i concetti simili in una gerarchia.

---

## 7. Dati e risultati (slide 42–47)

### 7.1 Dati (slide 42)

RedCaps contro GRIT: RedCaps ha didascalie brevi e spesso poco informative (esempio: «*woof*» per la foto di un cane), GRIT ha **didascalie lunghe con frasi collegate ai box** (esempio: la scena del pupazzo di neve accanto al fuoco). **Per equità di confronto** gli autori usano le coppie $(t_{box},i_{box})$ come **campioni extra** anche per l'addestramento di MERU e CLIP. Nelle tabelle: $20.5$ M campioni di coppie $(I,T)$; con i box si arriva a $35.9$ M ($+15.4$ M, **$+75\%$**).

### 7.2 Classificazione zero-shot (slide 43–44)

![risultati](./fig_results.svg)

*Figura 10 — Differenze rispetto a CLIP (ViT-B/16): zero-shot e retrieval.*

HyCoCLIP **supera le baseline su 15 dei 16 dataset** di valutazione e **scala bene con backbone più grandi**; solo HyCoCLIP **sfrutta le coppie di box** (slide 44).

**[Aggiunta] Ricalcolo sulla tabella (ViT-B/16, slide 43).** Accuratezza media sui 16 dataset: CLIP $39.81$, MERU $39.76$, HyCoCLIP $44.82$ ($+5.0$ punti). HyCoCLIP contro **CLIP**: 15 vittorie, 0 pareggi, **1 sconfitta** (EuroSAT: $35.8$ contro $37.1$). Contro il **migliore tra CLIP e MERU**: 14 vittorie, **1 pareggio** (Aircraft: $3.7$ contro $3.7$ di MERU) e 1 sconfitta (EuroSAT). La formula «15 su 16» della slide è quindi coerente se il pareggio su Aircraft è conteggiato come successo.

**[Nota]** Non tutto il guadagno dipende dalla quantità di dati: nella tabella ViT-S/16, **CLIP addestrato anche con le coppie di box** ($20.5\,[35.9]$ M) non migliora in modo uniforme (ImageNet $36.2$ contro $36.7$; CIFAR-10 $84.2$ contro $70.2$; retrieval COCO testo R@5 $60.7$ contro $69.3$, slide 45): il vantaggio di HyCoCLIP viene dal **modo** in cui i box sono usati (entailment + contrastiva sui box), non dalla sola aggiunta di campioni.

### 7.3 Retrieval (slide 45)

HyCoCLIP «supera i competitor forti» su testo $\leftrightarrow$ immagine. **[Aggiunta] Ricalcolo** (ViT-B/16, 8 metriche: COCO e Flickr, R@5 e R@10, nelle due direzioni): contro CLIP 6 vittorie e 2 sconfitte, contro MERU 4 vittorie, 1 pareggio e 3 sconfitte. Medie: **recupero di immagini** (*Image retrieval* nella tabella) CLIP $74.83$, MERU $75.00$, HyCoCLIP $75.73$; **recupero di testi** (*Text retrieval*) CLIP $85.85$, MERU $86.00$, HyCoCLIP $85.50$.

**[Nota]** Il vantaggio è netto sull'*image retrieval* ma **non** sul *text retrieval*, dove CLIP e MERU sono migliori su Flickr (CLIP R@5 $93.6$, R@10 $96.9$ contro $92.6$, $95.4$) e MERU su COCO R@5 ($72.3$ contro $72.0$): l'affermazione della slide va letta come «migliora in media, soprattutto nel recupero di immagini».

### 7.4 Metriche gerarchiche (slide 46)

![traversal-mappa](./fig_landscape_clip.svg)

*Figura 11 — Mappa dei modelli (CLIP, MERU, HyCoCLIP).*

Valutazione su **WordNet** con: $TIE$ (*tree induced error*, $\downarrow$), $LCA$ (*lowest common ancestor*, $\downarrow$), $J$ (Jaccard, $\uparrow$), $P_H$ e $R_H$ (precisione e richiamo gerarchici, $\uparrow$). La slide afferma che HyCoCLIP **migliora tutti i task gerarchici**, con **$+13\%$ su TIE** e **$+9\%$ su LCA**.

**[Aggiunta] Definizioni standard** (non nelle slide). Sia $y$ la classe vera, $\hat y$ la predetta e $A(\cdot)$ l'insieme formato dalla classe e dai suoi antenati nell'albero: $TIE=d_{albero}(y,\hat y)$ (numero di archi del cammino); $LCA=$ distanza (in archi) tra $y$ e il più basso antenato comune; $J=\dfrac{|A(y)\cap A(\hat y)|}{|A(y)\cup A(\hat y)|}$; $P_H=\dfrac{|A(y)\cap A(\hat y)|}{|A(\hat y)|}$; $R_H=\dfrac{|A(y)\cap A(\hat y)|}{|A(y)|}$. Nella figura della slide: $LCA=2$, $TIE=3$.

**[Aggiunta] Ricalcolo** delle riduzioni relative di TIE e LCA (valori della tabella): ViT-S/16 contro CLIP $-11.7\%$ (TIE $4.02\to3.55$) e $-9.2\%$ (LCA $2.39\to2.17$); ViT-B/16 contro CLIP $-11.9\%$ e $-7.2\%$ ($3.60\to3.17$; $2.21\to2.05$), contro MERU $-12.7\%$ e $-7.7\%$. Le percentuali della slide ($13\%$, $9\%$) sono quindi **compatibili con questi ordini di grandezza**, ma la **base di confronto** non è dichiarata (le riduzioni vanno da circa $7\%$ a circa $13\%$ a seconda di backbone e baseline).

### 7.5 Detection e comprensione della scena (slide 47)

| Modello | AP (detection zero-shot, COCO) | VL-CO | VG-A |
|---|---|---|---|
| CLIP | 51.2 | 49.3 | 63.3 |
| MERU | 55.8 | 50.5 | 61.8 |
| RegionCLIP | 65.2 | – | – |
| **HyCoCLIP** | **68.5** | **59.8** | **68.4** |

HyCoCLIP supera le baseline su detection e comprensione di scena (**VL-Checklist-Object** e **Visual Genome-Attribution**, con grafici radar per sottocategorie: dimensione/posizione degli oggetti e coppie di colori/materiali). **[Nota]** MERU è **peggiore di CLIP su VG-A** ($61.8$ contro $63.3$): l'iperbolicità da sola, senza i box, non garantisce un miglioramento nella comprensione degli attributi.

---

## 8. Interpretabilità dello spazio (slide 48–51)

![traversal](./fig_traversal.svg)

*Figura 12 — Geodetiche tra immagini e traversal verso la radice.*

### 8.1 Le norme rispecchiano la gerarchia (slide 48)

Dagli istogrammi della norma $\|\tilde p\|$ degli embedding di HyCoCLIP (valori **letti dal grafico, approssimati**): **text boxes** $\approx0.32$, **texts** $\approx0.38$, **images** e **image boxes** $\approx0.63$. L'ordine $T^{box}<T<I^{box}\lesssim I$ **riproduce la gerarchia** (testi vicini al centro, immagini verso il bordo; nella proiezione a destra, nuvole separate). **[Nota]** Le norme di $I$ e $I^{box}$ sono quasi sovrapposte ($0.635$ contro $0.63$): la distinzione tra immagine e box è affidata soprattutto al **cono** (angolo), non alla norma.

### 8.2 Traversal verso la radice (slide 48–49)

Si parte da un'immagine sorgente (il Brooklyn Bridge con lo skyline di New York) e si percorre la **geodetica verso la radice** $O$; a punti equispaziati si **recupera il testo più vicino**:

- **HyCoCLIP**: «*A typical picture of NYC*» $\to$ «*NYC skyline*» $\to$ «*skyline*» $\to$ «*The city*» $\to$ «*middle*» $\to$ ROOT: una sequenza **coerente e sempre più generale**;
- **MERU**: «*the skyline of NYC*», «*A typical picture of NYC*» e poi la radice: più corta;
- **CLIP**: «*New Yorkers*», «*A high place*», «*This photo*», «*The pic*»: testi generici, **non ordinati** per generalità.

**[Aggiunta] Esempio numerico** (script): per una sorgente a raggio euclideo $0.9$ (distanza iperbolica $2\,\mathrm{artanh}\,0.9=2.944$ da $O$), 6 punti equispaziati in distanza iperbolica sulla geodetica verso $O$ hanno raggi euclidei $0.900,\ 0.827,\ 0.708,\ 0.529,\ 0.286,\ 0$: la **distanza iperbolica** è uniforme, il **raggio euclideo** si comprime verso il bordo.

### 8.3 Da un'immagine all'altra (slide 50–51)

Tra l'immagine sorgente (NYC) e una **target** (Taj Mahal) la geodetica **si piega verso la radice** (nella slide il percorso tratteggiato curva verso il centro) e attraversa concetti **più generali**: HyCoCLIP recupera «*A bridge of old and new Asia*» e «*A photograph of an indian landmark*», poi immagini di monumenti; MERU produce soprattutto immagini; CLIP salta direttamente a un'immagine.

**[Aggiunta] Perché la geodetica si piega.** Nel disco, la geodetica tra due punti è l'arco di circonferenza perpendicolare al bordo; più i punti sono distanti, più l'arco si avvicina a $O$ (nello spazio euclideo il segmento tra due punti a raggio $0.9$ non scenderebbe così). Per due punti a raggio $0.9$ separati dall'angolo $\theta$ (script) il **raggio minimo** lungo la geodetica vale
$$
\theta=30^\circ,60^\circ,90^\circ,120^\circ,150^\circ,180^\circ\ \Rightarrow\ 0.752,\ 0.571,\ 0.411,\ 0.266,\ 0.131,\ 0,
$$
con distanze iperboliche $3.26,\ 4.52,\ 5.20,\ 5.60,\ 5.82,\ 5.89$. Per $\theta=180^\circ$ la geodetica **passa per $O$**: come in un albero, il cammino tra due foglie lontane passa per l'antenato comune.

---

## 9. Chiusura, riepilogo, collegamenti (slide 52–54)

### 9.1 Messaggi finali (slide 53)

- CLIP ha mostrato che uno **spazio latente condiviso** per due modalità è la chiave per uno spazio **allineato e interpretabile**;
- la strategia funziona anche negli **spazi iperbolici** ed è utile con **gerarchie strutturate**;
- la **entailment loss** è un metodo efficace per organizzare lo spazio iperbolico in modo che rifletta le gerarchie apprese;
- nell'apprendimento iperbolico, le gerarchie apprese corrispondono a una **speciale organizzazione spaziale** (norma $\Rightarrow$ generalità, cono $\Rightarrow$ implicazione).

Riferimenti (slide 54): CLIP (paper, blog; crediti a Ranjay Krishna), MERU (paper, GitHub), HyCoCLIP (paper, GitHub), dataset GRIT / RedCaps.

### 9.2 Formule chiave

| Concetto | Formula |
|---|---|
| Loss CLIP | $\sum_i-\log\dfrac{e^{\langle u_i,v_i\rangle}}{\sum_je^{\langle u_i,v_j\rangle}}+\sum_i-\log\dfrac{e^{\langle u_i,v_i\rangle}}{\sum_je^{\langle u_j,v_i\rangle}}$ |
| Classificatore zero-shot | $\hat y=\arg\max_k\langle u,w_k\rangle$, $w_k=\mathrm{norm}\big(\tfrac1M\sum_m\mathrm{norm}(f_T(t_m(k)))\big)$ |
| Prodotto di Lorentz | $\langle\mathbf x,\mathbf y\rangle_{\mathcal L}=\langle\mathbf x_{space},\mathbf y_{space}\rangle-x_{time}y_{time}$ |
| Iperboloide | $\langle\mathbf x,\mathbf x\rangle_{\mathcal L}=-1/c$, $x_{time}=\sqrt{1/c+\|\mathbf x_{space}\|^2}$ |
| Distanza | $d_{\mathcal L}(\mathbf x,\mathbf y)=\tfrac1{\sqrt c}\cosh^{-1}(-c\langle\mathbf x,\mathbf y\rangle_{\mathcal L})$ |
| Esponenziale in $O$ | $\mathrm{expm}_O([\mathbf v,0])=\big[\tfrac{\sinh(\sqrt c\|\mathbf v\|)}{\sqrt c\|\mathbf v\|}\mathbf v,\ \tfrac{\cosh(\sqrt c\|\mathbf v\|)}{\sqrt c}\big]$ |
| Contrastiva iperbolica | $\mathcal L_{cont}$ di CLIP con $-d_{\mathcal L}$ al posto di $\langle u,v\rangle$ |
| Apertura del cono | $\mathrm{aper}(\mathbf x)=\sin^{-1}\!\big(\tfrac{2K}{\sqrt c\|\mathbf x_{space}\|}\big)$ |
| Angolo esterno | $\mathrm{ext}(\mathbf x,\mathbf y)=\cos^{-1}\!\Big(\tfrac{y_{time}+x_{time}c\langle\mathbf x,\mathbf y\rangle_{\mathcal L}}{\|\mathbf x_{space}\|\sqrt{(c\langle\mathbf x,\mathbf y\rangle_{\mathcal L})^2-1}}\Big)$ |
| Entailment (MERU) | $\mathcal L_{entail}(\mathbf x,\mathbf y)=\max(0,\mathrm{ext}(\mathbf x,\mathbf y)-\mathrm{aper}(\mathbf x))$ |
| Entailment (HyCoCLIP) | $\mathcal L^*_{ent}(C,P)=\max(0,\varphi(C,P)-\eta\,\omega(P))$ |
| hCE | $\mathcal L^*_{ent}(I^{box},T^{box})+\mathcal L^*_{ent}(I,T)+\mathcal L^*_{ent}(I,I^{box})+\mathcal L^*_{ent}(T,T^{box})$ |
| Loss totale | $\mathcal L=\mathcal L_{hCC}+\gamma\,\mathcal L_{hCE}$ (**[Aggiunta]**) |

### 9.3 Quando usare cosa

| Situazione | Scelta | Motivo |
|---|---|---|
| Allineamento immagine–testo su larga scala, nessuna struttura | CLIP | semplice; la scala fa il lavoro |
| Si vuole una **gerarchia** testo $\succ$ immagine senza annotazioni locali | MERU | basta l'entailment tra didascalia e immagine |
| Si hanno **annotazioni locali** (box $\leftrightarrow$ frasi), es. GRIT | HyCoCLIP | usa le parti: entailment intra e inter-modale |
| Retrieval **testo$\to$immagine** prevalente | HyCoCLIP | guadagno netto sull'image retrieval (§7.3) |
| Retrieval **immagine$\to$testo** prevalente | verificare caso per caso | su Flickr CLIP/MERU sono migliori (§7.3) |
| Si cerca **interpretabilità** (traversal, concetti intermedi) | MERU / HyCoCLIP | norma e cono hanno significato (§8) |
| Pochi dati o didascalie molto rumorose | **attenzione** | l'entailment su didascalie povere (es. RedCaps «*woof*») impone relazioni deboli |

### 9.4 Collegamenti con le note precedenti

- **Nota 1** (softmax, cross-entropy): la loss di CLIP è la somma di **due cross-entropie a $N$ classi**; il classificatore zero-shot è un **classificatore lineare i cui pesi sono embedding di testo** ($w_k$), non appresi con etichette.
- **Nota 6** (SSL): SimCLR/InfoNCE; CLIP sostituisce la seconda vista con il **testo** (due encoder diversi), e MERU sostituisce il coseno con $-d_{\mathcal L}$.
- **Note 3–4** (Transformer): encoder di immagine (ViT-S/16, B/16, L/16) e di testo sono Transformer; l'unico cambiamento in MERU è lo strato finale ($\alpha$ e $\mathrm{expm}_O$).
- **Nota 7** (Hyperbolic Deep Learning): il modello di Lorentz è isometrico alla palla di Poincaré (§4.1, verificato); la formula di apertura del cono è la stessa (§4.4); il **raggio** è qui un indicatore di **generalità** (non di incertezza, come in HypAD/HYSP); «Hyperbolic CLIP» è l'esempio *sample-to-sample* della nota 7 §4.

### 9.5 Come si collega tutto

```
SimCLR: positivi = 2 viste della stessa immagine; negativi = resto del batch
        │  (secondo ramo -> encoder di testo)
        ▼
CLIP: sfera, coseno, 2 cross-entropie ── scala (400M coppie) ── zero-shot con template mediati
        │  "e se lo spazio fosse iperbolico?"
        ▼
Serve una gerarchia:  testo (generale, uno-a-molti)  ≻  immagine (specifica)
        │
        ▼
MERU: iperboloide, expm_O(α·h), contrastiva con -d_L
      + entailment: max(0, ext - aper)  ->  figli nel cono  =>  figli più lontani da O
        │  "allineamento globale ignora le parti"
        ▼
HyCoCLIP: box testuali (spaCy) e visivi (GLIP) -> 4 embedding T^box, T, I^box, I
      hCE = 4 termini (diamante) + hCC (contrastiva su coppie intere e su box)
        │
        ▼
Spazio interpretabile: norme T^box < T < I^box ≲ I ; traversal verso O = concetti via via più generali
```

### 9.6 Esercizi (con soluzione)

1. **Loss di CLIP.** Con $N=2$, $\tau=0.1$, similarità $\langle u_i,v_i\rangle=0.8$ e $\langle u_i,v_j\rangle=0.2$ ($i\ne j$), quanto valgono i 4 termini e la somma? *Sol.*: logit $8$ e $2$; $p_{ii}=\dfrac{e^8}{e^8+e^2}=\dfrac1{1+e^{-6}}=0.99753$; ogni termine $-\log p_{ii}=0.002476$; due direzioni $\times$ due coppie: $4\cdot0.002476=0.0099$.
2. **Esponenziale in $O$.** Con $c=1$ e $\|\mathbf v\|=2$: parte spaziale, temporale, distanza da $O$. *Sol.*: $\sinh2=3.6269$, $\cosh2=3.7622$; $\langle\mathbf x,\mathbf x\rangle_{\mathcal L}=3.6269^2-3.7622^2=-1$; $d_{\mathcal L}(O,\mathbf x)=2$.
3. **Distanza.** $\mathbf x=[\sinh1,0,\cosh1]$, $\mathbf y=[0,\sinh1,\cosh1]$ ($c=1$). *Sol.*: $\langle\mathbf x,\mathbf y\rangle_{\mathcal L}=0-\cosh^21=-2.3811$; $d_{\mathcal L}=\cosh^{-1}(2.3811)=1.5134$ (la distanza euclidea tra le parti spaziali sarebbe $\sqrt{2}\sinh1=1.662$).
4. **Apertura.** $K=0.1$, $c=1$, $\|\mathbf x_{space}\|=2$: $\mathrm{aper}$? E sotto quale norma l'apertura è $\pi/2$? *Sol.*: $\arcsin(0.2/2)=\arcsin0.1=5.74^\circ$; per $\|\mathbf x_{space}\|\le2K/\sqrt c=0.2$.
5. **Hinge.** Con $\mathrm{aper}=5.74^\circ$ e $\mathrm{ext}=8^\circ$: loss MERU e loss HyCoCLIP con $\eta=0.7$? *Sol.*: $8-5.74=2.26^\circ$ ($0.0395$ rad); con $\eta$: $8-0.7\cdot5.74=3.98^\circ$ ($0.0695$ rad): il margine $\eta<1$ penalizza anche figli «quasi» dentro il cono.
6. **Ordine delle norme.** Perché un figlio dentro il cono è sempre più lontano da $O$ del genitore? *Sol.*: nel triangolo $O\mathbf x\mathbf y$ l'angolo in $\mathbf x$ vale $\pi-\mathrm{ext}\ge\pi/2$, è l'angolo massimo e il lato opposto $O\mathbf y$ è il più lungo (§4.4).
7. **Termini di hCE.** Per un batch di $B$ quadruple $(I,T,I^{box},T^{box})$ quanti termini di entailment si calcolano? Quali coppie non sono vincolate? *Sol.*: $4B$; non è vincolata la coppia $(T,I^{box})$.
8. **Scala dei dati.** Di quanto aumentano i campioni passando da $20.5$ M a $35.9$ M? *Sol.*: $+15.4$ M, cioè $+75.1\%$.
9. **Guadagno relativo.** HyCoCLIP contro CLIP su ImageNet (B/16): $45.8$ contro $40.6$. *Sol.*: $+5.2$ punti, $+12.8\%$ relativo.
10. **Geodetiche.** Due punti antipodali a raggio $0.9$: quanto vale il raggio minimo lungo la geodetica? *Sol.*: $0$, la geodetica è un diametro e passa per $O$ (§8.3; distanza $=2\cdot2\,\mathrm{artanh}0.9=5.889$).

### 9.7 File generati

- `nota8_hyperbolic_image_text.md` — questa nota.
- `genera_figure_hyp_clip.py` — script con **tutto** il codice delle figure (12 SVG): libreria del **modello di Lorentz** (prodotto, $\mathrm{expm}_O$, $\mathrm{expm}_{\mathbf x}$, $d_{\mathcal L}$, proiezione e sollevamento da/verso la palla di Poincaré, $\mathrm{aper}$, $\mathrm{ext}$ in forma chiusa e geometrica, $\mathcal L^*_{ent}$, hCE), i **dati delle tabelle delle slide** (dizionario `RES`), gli esperimenti numerici (loss CLIP, ensembling sintetico, verifiche, traversal) e le figure calcolate con quelle funzioni. Eseguendolo si riscrivono gli `.svg` nella stessa cartella e si stampano i numeri citati nella nota. Richiede solo `numpy` e `matplotlib`; formule in sintassi LaTeX con font Computer Modern.
- `fig_*.svg` — le figure referenziate nel testo: `fig_clip_objective`, `fig_clip_zeroshot`, `fig_clip_scale`, `fig_lorentz_model`, `fig_meru_arch`, `fig_entailment_lorentz`, `fig_partial_order`, `fig_hycoclip_pipeline`, `fig_hce`, `fig_results`, `fig_traversal`, `fig_landscape_clip`.
