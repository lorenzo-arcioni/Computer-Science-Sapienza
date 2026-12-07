# Advanced Machine Learning and Computer Vision — Formalizzazione matematica (3)

**Contenuto:** *15 – Machine Unlearning* (Prof. F. Galasso, Sapienza, 4 dicembre 2026), 74 pagine di PDF.
**Scopo:** formalizzare ogni concetto delle slide, esplicitare tutti i passaggi e aggiungere le derivazioni che nelle slide sono solo accennate o sono mostrate come immagini/paper senza spiegazione. Questa nota continua le due precedenti (*nota 1*: Recap su classificazione, NN e CNN; *nota 2*: Training Neural Networks): i rimandi «nota 1, sez. X» e «nota 2, sez. X» si riferiscono a quei documenti.

> Le parti marcate con **[Aggiunta]** non sono nelle slide ma servono a completare il ragionamento.
> Le parti marcate con **[Nota]** segnalano imprecisioni, convenzioni o dettagli delle slide.
> Le figure sono generate da `genera_figure_unlearning.py` (stessa cartella, output in `img/`). Gli esperimenti numerici (memorizzazione con 1-NN, Amnesiac, entropy maximization, toy di unlearning, MIA) sono **simulazioni reali** in numpy con seed fisso: riproducono *qualitativamente* i fenomeni delle slide, non ne copiano i numeri.
> **Numerazione:** i rimandi usano il numero stampato sulle slide. Dal divisore «Exact Unlearning» in poi il numero stampato è pari all'indice di pagina del PDF **+1** (la numerazione conta una slide nascosta, la 34); i divisori di sezione non hanno numero.

---

## 0. Notazione e mappa della lezione

| Simbolo | Significato |
|---|---|
| $z=(x,y)$ | esempio (input, etichetta) |
| $D=\{z_i\}_{i=1}^N$ | dataset di training (nelle slide $S$ quando si parla di memorizzazione) |
| $D_f\subset D$ | **forget set** (dati da dimenticare) |
| $D_r=D\setminus D_f$ | **retain set** (dati da conservare) |
| $\mathcal{A}$ | algoritmo di apprendimento (in generale **randomizzato**: init, ordine dei batch, …) |
| $M=\mathcal{A}(D)$ | modello pre-addestrato (*pretrained*) |
| $R=\mathcal{A}(D_r)$ | modello ritrainato da zero senza $D_f$ (*gold standard*) |
| $U=\mathcal{U}(M,D_f[,D_r])$ | modello dopo unlearning |
| $p_\theta(y\mid x)$ | probabilità predetta (softmax, nota 1, sez. 5) |
| $C$ | numero di classi |
| $H(p)=-\sum_k p_k\log p_k$ | entropia; $u=(1/C,\dots,1/C)$ distribuzione uniforme |
| $D_{KL}(q\|p)=\sum_k q_k\log\frac{q_k}{p_k}$ | divergenza di Kullback–Leibler |
| $\mathrm{mem}(\mathcal{A},S,i)$ | memorizzazione dell'esempio $i$ (sez. 3) |

**Il filo della lezione.** Una persona chiede di cancellare i propri dati; ma un modello addestrato *non* è un database da cui si elimina una riga. La lezione segue questo ordine:

```
Perché serve (slide 3-6)       → GDPR Art. 17: i dati vanno cancellati ... anche dal modello?
 ├─ "Not yet…" (7-9)           → le reti memorizzano e i dati si possono estrarre
 ├─ Memorizzazione (10-17)     → definizione, misura, perché è necessaria, dov'è localizzata
 ├─ Problema (19-25)           → forget / retain set, e cosa significa davvero "unlearning"
 ├─ Che dati dimenticare (27-31)→ random, class, subclass, retaining-free, riuso (debias)
 ├─ Exact unlearning (33-44)   → retraining, sottomoduli, annullare gli aggiornamenti
 ├─ Approximate unlearning (46-56) → loss = retain + forget; entropy max; SCRUB; sparsità
 ├─ Valutazione (58-65)        → accuratezza (insufficiente), membership inference
 ├─ MLLM (67-70)               → benchmark multimodali
 └─ Sfida principale (72-74)   → niente ground truth; MIA su LLM; problemi aperti
```

---

## 1. Perché: il diritto alla cancellazione (slide 3–6)

**Art. 17 GDPR, «Right to erasure» (*right to be forgotten*).** La slide riporta il primo comma: l'interessato (*data subject*) ha diritto di ottenere dal titolare del trattamento (*controller*) la cancellazione dei dati personali che lo riguardano senza ingiustificato ritardo, e il titolare ha l'obbligo di cancellarli quando ricorre uno dei motivi elencati. Sintesi della slide: **i soggetti possono chiedere ai controller la cancellazione dei dati.**

**[Aggiunta]** I «motivi» (non riportati nella slide) includono tra l'altro: i dati non sono più necessari per la finalità per cui erano stati raccolti; l'interessato revoca il consenso; trattamento illecito. L'art. 17 prevede anche eccezioni (p.es. obblighi di legge). Il punto aperto, ripreso nella slide 74, è se e *quando* tale obbligo si estenda ai **pesi** di un modello addestrato su quei dati.

**La catena delle slide 4–6** (utenti → Google/Meta/OpenAI → modello ML):

1. più utenti forniscono immagini; l'azienda addestra un modello;
2. un utente dice «I want my data to be deleted!»;
3. la slide 6 chiede **«Are we done?»**: se si cancellano solo le immagini dal database, il modello (già addestrato) è cambiato? La slide 35 dà la risposta: **«We need to update the model!»**.

### 1.1 [Aggiunta] Formalizzazione del problema

Sia $\mathcal{A}$ un algoritmo di apprendimento randomizzato; la sua uscita è una variabile aleatoria $\mathcal{A}(D)$ con una legge sullo spazio dei modelli. Una richiesta di cancellazione specifica $D_f\subset D$. Un **algoritmo di unlearning** $\mathcal{U}$ prende il modello $M=\mathcal{A}(D)$, $D_f$ e (a volte) $D_r$, e restituisce $U$.

**Unlearning esatto.** $\mathcal{U}$ è esatto se, per ogni insieme misurabile $\mathcal{T}$ di modelli,

$$
\boxed{\ \Pr\big[\mathcal{U}(\mathcal{A}(D),D_f)\in\mathcal{T}\big]=\Pr\big[\mathcal{A}(D_r)\in\mathcal{T}\big]\ }
$$

cioè $U$ ha **la stessa distribuzione** di un modello mai addestrato su $D_f$. Il *retraining* da zero lo soddisfa per costruzione.

**Unlearning approssimato** $(\varepsilon,\delta)$ (definizione ispirata alla differential privacy, usata in letteratura da Ginart et al. 2019 e Sekhari et al. 2021):

$$
\Pr[\mathcal{U}(\mathcal{A}(D),D_f)\in\mathcal{T}]\le e^{\varepsilon}\Pr[\mathcal{A}(D_r)\in\mathcal{T}]+\delta,
$$

e la stessa disuguaglianza con i ruoli scambiati. Con $\varepsilon=\delta=0$ si ricade nel caso esatto. **I metodi della sez. 7 non soddisfano in generale nessuna garanzia di questo tipo** («approximate unlearning offers no guarantees», slide 74): si limitano a *cercare* di avvicinare $U$ a $R$.

**Perché non basta cancellare i dati?** Perché $M=\mathcal{A}(D)$ dipende da $D_f$ tramite i pesi: dopo la cancellazione dal database, $M$ conserva tracce di $D_f$. Le slide 7–9 mostrano che queste tracce possono essere sfruttate.

<p align="center"><img src="./img/fig_unl_setting.svg" alt="Setting dell'unlearning: M, U, R" width="100%"/></p>

---

## 2. «Not yet…»: le reti memorizzano (slide 7–9)

Tre slide intitolate «Not yet…», che rispondono «No» a *Are we done?*: tre evidenze che il modello **contiene** i dati di training.

### 2.1 Le reti profonde fittano etichette casuali (slide 7)

**Zhang et al., «Understanding deep learning requires rethinking generalization», ICLR 2017.** Risultato centrale (slide): *le reti neurali profonde fittano facilmente etichette casuali.* Esperimento: si prende il training set, si **rimpiazzano le etichette con etichette casuali** (o le immagini con rumore/pixel permutati/gaussiano) e si addestra con SGD. Il grafico della slide (loss media vs migliaia di passi) mostra che per *true labels*, *shuffled pixels*, *random pixels*, *gaussian* la loss arriva a 0 entro circa 10 mila passi, per *random labels* in circa 15 mila: più lenta, ma arriva a 0.

**Cosa implica (formalizzazione [Aggiunta]).** Se la rete interpola etichette *senza alcuna struttura*, allora per quelle etichette l'unica informazione disponibile è l'esempio stesso: la rete può **immagazzinare esempi singoli**. Con etichette casuali l'accuratezza di test è $1/C$ (chance) pur con training loss $\to0$, quindi il *gap di generalizzazione* non è spiegabile con la sola capacità del modello. Per l'unlearning la conseguenza è diretta: l'informazione sul singolo esempio può stare nei pesi.

**Simulazione** (MLP $10$–$256$–$256$–$3$, $n=500$, gradient descent liscio $\eta=0.05$): con etichette vere la loss scende rapidamente; con etichette casuali impiega più tempo ma tende comunque a ≈0. La linea tratteggiata è $\log C$, la loss di un predittore uniforme.

<p align="center"><img src="./img/fig_random_labels.svg" alt="Fit di etichette vere e casuali" width="100%"/></p>

### 2.2 Ricostruire i dati dai pesi (slide 8)

**Haim et al., «Reconstructing training data from trained neural networks», NeurIPS 2022.** Dall'abstract (slide): in alcuni casi una frazione significativa dei dati di training può essere **ricostruita dai parametri** di un classificatore addestrato; il metodo si basa sui risultati teorici sul *bias implicito* dell'addestramento con metodi a gradiente; l'attacco è mostrato su MLP binari. La slide mostra le 45 ricostruzioni migliori per CIFAR-10 e MNIST, affiancate dai rispettivi *nearest neighbor* nel training set (righe 2, 4, 6).

**[Aggiunta] Idea.** Per una rete omogenea addestrata a convergenza con gradient flow su loss logistica/esponenziale, i pesi convergono (in direzione) a un punto KKT del problema di massimo margine

$$
\min_\theta\ \tfrac12\|\theta\|^2\quad\text{s.t.}\quad y_i\,f(x_i;\theta)\ge 1\ \ \forall i .
$$

Le condizioni KKT dicono che esistono $\lambda_i\ge0$ (non nulli solo per gli esempi sul margine) con

$$
\theta=\sum_{i=1}^{N}\lambda_i\,y_i\,\nabla_\theta f(x_i;\theta).
$$

I pesi sono quindi una **combinazione lineare dei gradienti degli esempi di training**. L'attaccante, noto $\theta$, cerca $\{x_j,\lambda_j\}$ che minimizzino $\big\|\theta-\sum_j\lambda_j y_j\nabla_\theta f(x_j;\theta)\big\|^2$: le soluzioni *sono* (approssimazioni di) esempi di training. **Conseguenza (slide):** implicazioni negative sulla privacy — può essere usato per rivelare dati sensibili.

### 2.3 Estrarre immagini dai modelli di diffusione (slide 9)

Tre lavori sulla stessa idea per modelli generativi:

| Lavoro | Cosa mostra |
|---|---|
| Carlini et al., *Extracting training data from diffusion models*, USENIX Security 2023 | DALL·E 2, Imagen, Stable Diffusion **memorizzano** immagini e le emettono in generazione; con una pipeline *generate-and-filter* estraggono oltre mille esempi di training (fotografie di persone, loghi). Nella slide: immagine di training e immagine generata (prompt = didascalia) coincidono. |
| Somepalli et al., *Diffusion Art or Digital Forgery?*, CVPR 2023 | Stable Diffusion riproduce dati di training componendo oggetti di primo piano e sfondo; la figura confronta generazioni (riga alta) con i *match* più vicini in LAION-A (riga bassa); si parla anche di *reconstructive memory* (oggetti semanticamente equivalenti ma non uguali pixel a pixel). |
| Chen et al., *Towards Memorization-Free Diffusion Models*, CVPR 2024 | *Anti-Memorization Guidance* (AMG): tre strategie di guida mirate alle cause della memorizzazione (immagini/didascalie duplicate, prompt molto specifici) per generare output senza memorizzazione. |

**[Aggiunta] Criterio di «memorizzazione» in generazione.** Un campione generato $\hat x$ è considerato memorizzato se esiste un $x_i\in D$ con $d(\hat x,x_i)<\tau$ per una distanza $d$ (pixel o feature) e una soglia $\tau$ scelti dall'attaccante. È un criterio *operativo*: va scelto con cura per non confondere somiglianza con copia.

---

## 3. Memorizzazione (slide 10–17)

### 3.1 Definizione (slide 10)

**Feldman, «Does Learning Require Memorization? A Short Tale about a Long Tail», 2019.** Un algoritmo di apprendimento *memorizza l'etichetta* di un esempio $(x,y)$ in $S$ se il modello prodotto su $S$ predice $y$ su $x$, mentre il modello ottenuto addestrando su $S$ **senza** $(x,y)$ difficilmente predice $y$ su $x$. Esempio della slide: un classificatore che dice *dog* sull'immagine di un chihuahua presente nel training set, ma *muffin* quando quell'immagine viene tolta.

**[Aggiunta] Formalizzazione.** Per l'esempio $i$ di $S=\{(x_j,y_j)\}$:

$$
\boxed{\ \mathrm{mem}(\mathcal{A},S,i)=\Pr_{h\sim\mathcal{A}(S)}[h(x_i)=y_i]-\Pr_{h\sim\mathcal{A}(S\setminus i)}[h(x_i)=y_i]\ }\in[-1,1]
$$

(probabilità su tutta la randomicità di $\mathcal{A}$). Si noti che **è esattamente la quantità che l'unlearning vuole annullare** su $D_f$: dopo l'unlearning il modello deve comportarsi come $\mathcal{A}(S\setminus D_f)$, per cui $\mathrm{mem}\approx0$ sui punti dimenticati.

### 3.2 Misura (slide 11)

**Feldman & Zhang, «What Neural Networks Memorize and Why: Discovering the Long Tail via Influence Estimation», NeurIPS 2020.** La slide scrive la stessa quantità in termini di probabilità del modello:

$$
\text{influenza/memorizzazione di }(x,y)\text{ in }S\ :\ \ P(y\mid x;\ \text{modello}_{S})-P(y\mid x;\ \text{modello}_{S\setminus x}).
$$

Le figure della slide mostrano, per classi di ImageNet (*bobsled*, api) e per MNIST, esempi ordinati per valore di memorizzazione (0.0, 0.5, 1.0): gli esempi a 0.0 sono *tipici*, quelli a 1.0 sono *atipici* (angolature strane, cifre ambigue, etichette dubbie).

**[Aggiunta] Come si stima in pratica.** Addestrare per ogni esempio $S\setminus i$ è impraticabile ($N$ addestramenti). Si addestrano invece $T$ modelli $h_t$ su **sottoinsiemi casuali** $S_t$ di $S$ e si stima

$$
\widehat{\mathrm{mem}}_i=\underbrace{\frac{1}{|\{t:i\in S_t\}|}\sum_{t:\,i\in S_t}\mathbb{1}[h_t(x_i)=y_i]}_{\text{modelli che hanno visto }i}-\underbrace{\frac{1}{|\{t:i\notin S_t\}|}\sum_{t:\,i\notin S_t}\mathbb{1}[h_t(x_i)=y_i]}_{\text{modelli che non l'hanno visto}} .
$$

Allo stesso modo si definisce l'**influenza** di $i$ su un esempio di test $j$: stessa differenza, ma valutando $h_t(x'_j)=y'_j$.

### 3.3 Il «gioco» (slide 12)

La slide mostra i numeri 1…30 in una griglia $6\times5$, in cui il 15 compare *dopo* il 20 (e i numeri 16–20 sono anticipati di una posizione).

**[Nota — interpretazione]** La slide non ha testo; la lettura naturale è: la regola «ogni numero è il precedente $+1$» descrive tutta la griglia **tranne** una cella. Quella cella non è deducibile dalla regola: per riprodurla bisogna **memorizzarla**. È l'intuizione del §3.4: i dati si dividono in «regolari» (spiegati dalla struttura appresa) ed «eccezioni» (da ricordare uno per uno).

<p align="center"><img src="./img/fig_game.svg" alt="Il gioco di slide 12: regola + eccezione" width="60%"/></p>

### 3.4 Memorizzazione e distribuzione dei dati: la coda lunga (slide 13)

Citazione-riassunto della slide: **i risultati mostrano che la memorizzazione è *necessaria* ogni volta che la distribuzione delle frequenze delle sottopopolazioni è a coda lunga** (Feldman 2019; Feldman & Zhang 2020).

**[Aggiunta] Argomento (idea).** Si modelli la popolazione come mistura di *sottopopolazioni* (p.es. «chihuahua», «bobsled blu») con frequenze molto diverse; l'etichetta di una sottopopolazione è in parte arbitraria. In un campione di $n$ esempi, sia $n_1$ il numero di sottopopolazioni osservate **esattamente una volta**. Per la stima di Good–Turing, la massa di popolazione che cade in sottopopolazioni *non viste* è dell'ordine di $n_1/n$.

- Se le frequenze decadono rapidamente, $n_1/n\to0$: quasi tutta la massa è vista molte volte e «imparare la regola» basta.
- Se sono a coda lunga (Zipf, come nei dati naturali), $n_1/n$ resta non trascurabile: una frazione significativa dei dati futuri appartiene a sottopopolazioni di cui nel training si è visto **un solo** esempio. Se la rete non lo memorizza, quei dati futuri sono classificati male.

Quindi, per avere errore di generalizzazione quasi ottimo, **conviene** (è necessario) memorizzare gli esempi atipici. I grafici della slide (ImageNet, CIFAR-100, MNIST) mostrano l'accuratezza di test quando si rimuovono dal training gli esempi con memorizzazione sopra una soglia (arancione) rispetto a un uguale numero di esempi casuali (verde): **togliere i memorizzati costa di più**, e il costo cresce con la soglia.

**Simulazione con 1-NN (calcolo esatto).** Con il classificatore 1-NN la memorizzazione si calcola in forma chiusa: con $x_i\in S$ il 1-NN lo predice correttamente con probabilità 1, quindi

$$
\mathrm{mem}_i=1-\mathbb{1}\big[\,y_{\mathrm{NN}(x_i;\,S\setminus i)}=y_i\,\big].
$$

Si generano $K=150$ sottopopolazioni con frequenze alla Zipf e etichette binarie «arbitrarie»; $n=400$ esempi di training. Risultato: la memorizzazione media è ≈0.49 per esempi che sono gli unici della loro sottopopolazione, scende a ≈0.06 (2–3 esempi), ≈0.03 (4–9) e ≈0.01 (≥10). Rimuovendo il 30% degli esempi, togliere i più memorizzati porta l'accuratezza di test da ≈0.93 a ≈0.90, togliere lo stesso numero di esempi a caso a ≈0.92.

<p align="center"><img src="./img/fig_memorization.svg" alt="Memorizzazione e coda lunga (1-NN)" width="100%"/></p>

### 3.5 Un avvertimento onesto (slide 14)

Anche se è noto che parte dei dati di training può essere recuperata da un modello profondo, **le ragioni per cui la memorizzazione avviene sono ancora oggetto di studio.** (Quanto sopra è *una* spiegazione, non l'unica.)

### 3.6 Si può localizzare la memorizzazione? (slide 15–17)

**Maini et al., «Can neural network memorization be localized?», ICML 2023.** Ipotesi comune: gli esempi «difficili» sono memorizzati negli *ultimi strati*. Risultati:

- **Gradient accounting (slide 15).** Per una ResNet-9 su CIFAR-10 con 10% di label noise, si misura la norma media del gradiente per strato, separando il contributo degli esempi *puliti*, *rumorosi* (memorizzati) e il totale. La norma del contributo dei rumorosi (rosso) segue da vicino quella dei puliti (verde) pur essendo solo il 10% del dataset. Titolo della slide: **il gradiente non è informativo per la localizzazione!** (non si trova uno strato dove i rumorosi «pesano» in modo speciale.)
- **Neuroni azzerati (slide 16, in alto).** Istogramma di *quanti neuroni bisogna azzerare per far cambiare predizione*: per gli esempi rumorosi/memorizzati bastano pochissimi neuroni (picco intorno a 5), per i puliti ne servono molti di più (coda fino a ≈60). **I campioni memorizzati sono più sensibili alla perdita di pochi neuroni.**
- **Strati scelti (slide 16, in basso).** Frequenza con cui i neuroni «decisivi» cadono in ciascun gruppo di strati: la distribuzione è simile per rumorosi e puliti (picco ai gruppi 4–5; i rumorosi hanno in più un contributo al gruppo 7). La slide la sintetizza così: l'importanza di un layer per lo «switch» è la stessa per campioni memorizzati e non.

**Takeaway (slide 17):** la memorizzazione è spesso **dispersa su più strati**; ed è **localizzata in pochi neuroni** sparsi tra strati diversi.

**[Nota]** I due punti non sono in contraddizione: la localizzazione *per strato* fallisce, quella *per neuroni* no. Per l'unlearning ha una conseguenza pratica: non basta riaddestrare/azzerare «gli ultimi strati»; ma suggerisce anche che l'informazione su un esempio sia concentrata in un numero piccolo di unità.

---

## 4. Il problema dell'unlearning (slide 19–25)

### 4.1 Definizione (slide 19–23)

Le slide costruiscono la frase un pezzo alla volta:

> Dato un **modello pre-addestrato** e un **insieme di dati da dimenticare**, vogliamo costruire un **nuovo modello** che **dimentica** quei dati e **conserva** la conoscenza in **tutti gli altri dati** del training set.

con i nomi *forget set* ($D_f$) e *retain set* ($D_r$). In simboli (cfr. sez. 1.1):

$$
U=\mathcal{U}(M,D_f[,D_r])\quad\text{tale che}\quad
\begin{cases}
U\ \text{si comporta come se non avesse visto }D_f &(\text{forget})\\
U\ \text{mantiene le prestazioni su }D_r\ (\text{e sui dati non visti}) &(\text{retain})
\end{cases}
$$

### 4.2 «WARNING» e posizione di Yoon et al. (slide 24–25)

**Yoon, Jun, No, «Position: The Term "Machine Unlearning" Is Overused in LLMs», ICML 2026.** Tesi: nei modelli linguistici il termine *machine unlearning* è usato per troppe cose (rimuovere conoscenza, comportamenti, contenuti non sicuri); andrebbe **riservato alla cancellazione definita da un dataset**: rimuovere l'influenza di training di un *forget set precisamente specificato* in modo che il modello risultante sia (approssimativamente) **indistinguibile dal retraining senza quei dati**. La slide estrae la formulazione classica: dato $D$ e $F\subset D$, il goal è un modello aggiornato il cui comportamento coincida con quello di un modello addestrato senza $F$.

Il messaggio («keep in mind») è: attenzione a cosa si sta davvero facendo quando si usa la parola *unlearning* — è esattamente la condizione di §1.1 (esatta o approssimata), non un generico «far dire al modello altro».

---

## 5. Che tipo di dati vogliamo dimenticare? (slide 27–31)

La slide 32 avverte: **ogni setting richiede soluzioni specifiche.**

| Setting | Obiettivo (slide) | Formalizzazione [Aggiunta] | Pro (slide) | Contro (slide) |
|---|---|---|---|---|
| **Random** (27) | dimenticare dati specifici | $D_f\subset D$ sottoinsieme uniforme | nessun prior sulle richieste → campioni casuali hanno senso | le richieste reali **non** sono casuali (vengono da gruppi di utenti) |
| **Class** (28) | togliere la conoscenza di un'intera classe: il modello non deve più riconoscerla | $D_f=\{(x,y)\in D:y=c\}$ | ha senso per rimuovere conoscenza obsoleta; un forget set «super i.i.d.» può capitare | rimuovere un'intera classe è un setting duro, poco generalizzabile |
| **Subclass** (29) | togliere una sottoclasse: il modello non deve riconoscere *solo* quella all'interno di una classe | $D_f=\{(x,y)\in D:y=c,\ s(x)=j\}$ con $s$ = indice di sottoclasse | più realistico: rispetta l'idea di unlearning «biased» | non permette scenari misti in cui non tutti i dati di una sottoclasse sono rimossi |
| **Retaining-free** (30) | unlearning **senza accesso al retain set** | $\mathcal{U}(M,D_f)$ (niente $D_r$) | molto più economico (anche come memoria) | difficile conservare la conoscenza: rischio di **sovrascrivere** ciò che il modello sa fare |

<p align="center"><img src="./img/fig_unl_types.svg" alt="Tipi di forget set" width="100%"/></p>

**Perché il random unlearning è l'esperimento standard ma non il caso reale.** Le immagini di uno stesso utente sono correlate (stile, soggetti simili): una richiesta reale somiglia a un forget set per *gruppo di dati*, non a un campione i.i.d.

### 5.1 L'unlearning può essere riusato! (slide 31)

**Chen et al., «Fast Model Debias with Machine Unlearning», NeurIPS 2023.** Idea: un classificatore addestrato su CelebA tende a predire *capelli biondi* per le donne e *capelli scuri* per gli uomini: un **bias** (correlazione spuria con l'attributo protetto $a$). Il framework FMD (*fast model debiasing*) lo tratta come un problema di unlearning:

1. **Identifica** l'attributo di bias tramite un dataset *controfattuale* (stesse immagini con l'attributo protetto cambiato) e **valuta** l'effetto del bias (*Biased-Effect Evaluation* nella figura);
2. **rimuove** il bias con un passo di unlearning, senza riaddestrare e senza costosa etichettatura del bias (abstract).

Nella figura: sul dataset controfattuale il modello originale predice, p.es., «dark» con prob 0.83 e 0.63 su due immagini con capelli biondi; dopo *Bias Unlearn* predice «blonde» su tutte e quattro (prob 0.65, 0.91, 0.70, 0.83). Il *forget set* qui non sono dati da cancellare per privacy, ma **l'influenza del bias**.

---

## 6. Exact unlearning (o unlearning con garanzie) (slide 33–44)

### 6.1 Il retraining è lo standard ideale ma troppo costoso (slide 36–38)

- **Slide 36:** *Re-training would be ideal!* — si riaddestra solo sui dati degli utenti rimasti ($D_r$): è esatto (§1.1).
- **Slide 37:** *…but too costly.* Dalla pagina Wikipedia di GPT-4 citata nella slide: Sam Altman ha dichiarato che il costo del training di GPT-4 è stato **superiore a 100 milioni di dollari**; Semafor, citando fonti anonime, riporta che GPT-4 avrebbe **1 trilione di parametri** (cifra *riportata*, non confermata dall'azienda).
- **Slide 38:** il retraining resta il **gold standard** (*when available*): il modello unlearned $U$ deve essere $\approx R$, con $M$ modello pre-addestrato. È la definizione di §1.1.

**[Aggiunta] Conseguenza.** Se ogni richiesta costa $T(N)$ e arrivano $q$ richieste, il costo è $q\,T(N)$ (o $T(N)$ per batch di richieste). Per modelli giganti $T(N)$ è proibitivo, quindi servono (a) architetture/addestramenti che rendano il retraining *parziale* (§6.2), o (b) abbandonare l'esattezza (sez. 7).

### 6.2 Un possibile percorso: i sottomoduli (slide 39–41)

**Slide 39 — split + un modello per chunk.** Si divide il dataset in $S$ *chunk* $D_1,\dots,D_S$ (disgiunti) e si addestra un modello $M_s=\mathcal{A}(D_s)$ per chunk. Il modello complessivo $M$ è l'**aggregazione** (voto/media) degli $M_s$ (nella slide 40 i sottomodelli appaiono «sovrapposti» dentro $M$).

**Slide 40 — due passi per ogni richiesta:**

1. **Step 1:** identificare i sottomodelli addestrati sui dati da dimenticare (nella slide: i chunk 1 e 2, perché contengono le due immagini di mucca da cancellare; il chunk 3 no).
2. **Step 2:** **riaddestrare da zero solo quelli** (icona del fuoco = si riaddestra; fiocco di neve = resta congelato). Il modello aggiornato $U$ è l'aggregazione degli $M_s$ rinnovati e di quelli intatti.

**Esattezza.** Poiché $M_s$ non ha mai visto dati fuori da $D_s$, il sottomodello ritrainato su $D_s\setminus D_f$ ha *esattamente* la legge di un modello mai addestrato su $D_f$; i sottomodelli intatti non dipendono da $D_f$. L'aggregazione dà quindi un $U$ esatto nel senso di §1.1.

**[Aggiunta] Costo.** Se i punti da cancellare sono $k$ e ciascuno cade in uno shard uniformemente a caso, la frazione attesa di shard da riaddestrare è

$$
\mathbb{E}\!\left[\frac{\#\text{shard colpiti}}{S}\right]=1-\Big(1-\frac1S\Big)^{k},
$$

e, se il costo di training è lineare nella dimensione dei dati, il costo atteso per richiesta è circa $\big[1-(1-\tfrac1S)^k\big]\,T(N)$. Per $k=1$: $T(N)/S$ — **speedup $S$**. Se $k\gtrsim S$ quasi tutti gli shard sono colpiti e il vantaggio svanisce.

<p align="center"><img src="./img/fig_exact_shards.svg" alt="Unlearning esatto con shard e costo atteso" width="100%"/></p>

**Slide 41 — ARCANE (Yan et al., IJCAI 2022).** Architettura basata su *ensemble learning* che trasforma il retraining naive in **molteplici compiti di classificazione a una classe** (*one-class*) per ridurre il costo di retraining mantenendo le prestazioni, in particolare con molte richieste di unlearning. Schema della slide: (a) naive retraining = rimuovere il dato e riaddestrare tutto; (b) ARCANE = più modelli, *decision aggregation*, si riaddestra solo la parte coinvolta.

**Limiti (slide 41):** **la maggior parte dei modelli non è basata su sottoreti** (non si può applicare agli attuali modelli monolitici) **e** questo può portare a **prestazioni più basse** (ciascun $M_s$ vede solo $N/S$ dati, e un ensemble di piccoli modelli può essere peggiore di un unico grande modello).

### 6.3 Unlearning come «passo indietro»: Amnesiac ML (slide 42–44)

**Slide 42 — imparare come camminare.** Partendo dai parametri iniziali $\theta_{init}$, ogni aggiornamento su un gruppo di dati sposta i parametri di un passo (gatti/cani → mucche → tre animali). In formula, con $\Delta_t$ l'aggiornamento del passo $t$:

$$
\theta_{t+1}=\theta_t+\Delta_t,\qquad \Delta_t=-\eta\,\widehat\nabla L_{B_t}(\theta_t),\qquad \theta_M=\theta_{init}+\sum_{t=1}^{T}\Delta_t .
$$

**Slide 43 — unlearning come passo indietro.** Se un utente chiede di cancellare il gruppo «mucche», si **applica la direzione invertita** rispetto al forget set: si torna indietro di quanto quei dati hanno spostato i parametri.

**Slide 44 — Amnesiac Machine Learning (Graves, Nagisetty, Ganesh, AAAI 2021).** Una volta terminato il training, si ottiene il modello protetto $M'$ semplicemente **rimuovendo dai parametri appresi gli aggiornamenti** di ogni batch sensibile $sb\in SB$:

$$
\boxed{\ \theta_{M'}=\theta_{init}+\sum_{e=1}^{E}\sum_{b=1}^{B}\Delta_{\theta_{e,b}}-\sum_{sb\in SB}\Delta_{\theta_{sb}}=\theta_M-\sum_{sb\in SB}\Delta_{\theta_{sb}}\ }
$$

dove $e$ è l'epoca e $b$ il batch. **Limiti (slide):** **memorizzare i gradienti è costoso** (serve conservare ogni $\Delta_{e,b}$ che include dati sensibili) **e** lo schema di training può rendere gli aggiornamenti **difficili da individuare** (batch che mescolano dati sensibili e non).

**[Nota] «Exact» è improprio in generale.** La formula sopra è esatta solo se gli aggiornamenti successivi **non dipendessero** dai parametri raggiunti. Ma $\Delta_{t}=-\eta g_t(\theta_t)$ dipende da $\theta_t$, che a sua volta contiene l'effetto dei batch rimossi.

**[Aggiunta] Analisi al primo ordine.** Sia $f$ il passo del batch da rimuovere e sia $\tilde\theta$ la traiettoria di retraining *con lo stesso ordine ma saltando il batch $f$*. Allora $\tilde\theta_{f+1}=\theta_{f+1}+\eta g_f$. Per $t>f$, linearizzando i gradienti con le Hessiane $H_t$ dei batch, la differenza $d_t=\tilde\theta_t-\theta_t$ evolve come

$$
d_{t+1}\approx(I-\eta H_t)\,d_t\ \Rightarrow\ \tilde\theta_T-\theta_T\approx\Big[\prod_{t=f+1}^{T-1}(I-\eta H_t)\Big]\,\eta\,g_f .
$$

L'Amnesiac assume invece $\tilde\theta_T-\theta_T=\eta g_f$ (sottrae esattamente $\Delta_f$). L'errore è quindi

$$
\theta_{M'}-\tilde\theta_T\approx\Big[I-\prod_t(I-\eta H_t)\Big]\eta g_f ,
$$

nullo se le curvature sono trascurabili ($H_t\approx0$) e crescente con $\eta$, con il numero di passi successivi e con la curvatura: l'ottimizzazione *dopo* il batch rimosso ne ha già riassorbito (contratto) parte dell'effetto.

**Simulazione** (regressione logistica 2D, tre «utenti» non-i.i.d. visitati ciclicamente per 10 epoche; si rimuove l'utente 2): a $\eta=0.05$ l'Amnesiac è quasi esatto ($\|\theta_{M'}-\theta_R\|\approx0.04$ contro $\|\theta_M-\theta_R\|\approx0.23$); a $\eta=0.2$ migliora ma non annulla (≈0.25 contro ≈0.45); a $\eta=1$ è **peggio** di non fare nulla (≈1.06 contro ≈0.69).

<p align="center"><img src="./img/fig_amnesiac.svg" alt="Amnesiac: traiettorie ed errore al variare di eta" width="100%"/></p>

---

## 7. Approximate unlearning (o unlearning più economico ma senza garanzie) (slide 46–56)

### 7.1 Desiderata (slide 46)

Si confrontano modello pre-addestrato e modello unlearned su tre insiemi:

| Insieme | Pre-addestrato | Modello unlearned (slide 46) |
|---|---|---|
| Retain set | $X$ | il più vicino possibile a $X$ |
| Forget set | $Y$ | il più vicino possibile a $T$ |
| Test set (non visto) | $T$ | il più vicino possibile a $T$ |

Messaggio: **vogliamo che i dati del forget set si comportino come se non fossero stati visti dal modello, mentre il resto resta invariato.**

**[Nota]** Le lettere $X,Y,T$ indicano *il comportamento* (p.es. accuratezza/predizioni) del modello su ciascun insieme. La riga *forget* dice «vicino a $T$»: il forget set deve comportarsi come un insieme **mai visto** (un test set). Nella slide 58 la stessa tabella usa come riferimento il modello **ritrainato** $R$ e dice «vicino a $Y$ [di $R$]»: è la stessa richiesta, perché $R$ tratta $D_f$ come dati non visti. Ciò che conta non è che $U$ sbagli di più su $D_f$, ma che *si comporti come $R$*.

### 7.2 Formulazione generale (slide 47)

$$
\boxed{\ \min_{\theta}\ \ \underbrace{L_{\text{retain}}(\theta;D_r)}_{\text{di solito la loss di training}}\ +\ \underbrace{L_{\text{forget}}(\theta;D_f)}_{\text{regolarizzazione: il modello non deve riconoscere questi dati}}\ }
$$

La *retain loss* è di solito la loss standard (cross-entropy, nota 1, sez. 5.3), eventualmente accoppiata a vincoli di **consistenza** tra vecchio e nuovo modello. La *forget loss* è un termine di *regolarizzazione* che decide *cosa significa* dimenticare: tutta la ricerca è qui.

### 7.3 Cosa vogliamo dalla forget loss: incertezza (slide 48–49)

Slide 48: su un'immagine di mucca *nota* il modello assegna probabilità alta a *cow* (barre: cat basso, dog bassissimo, cow alta). Slide 49: su un'immagine di un animale che **non deve conoscere** (colugo; le classi della slide sono *colugo*, *pectinariidae*, *hellbender*) la distribuzione è **uniforme**: *il modello dovrebbe essere molto incerto su ciò che non deve sapere.* Quindi la forget loss deve **aumentare l'incertezza** sul forget set.

### 7.4 Forget loss semplici (slide 50)

Due obiettivi che aumentano l'incertezza in classificazione:

1. **Entropy maximization.** La slide scrive $H(\mathbf y)=+\sum_{i=1}^C y_i\log y_i$ (con il $+$ evidenziato in rosso).
2. **Random labeling.** Si assegnano al forget set etichette *casuali* (la stessa immagine di mucca etichettata cow, cat, dog).

**[Nota] Il segno.** L'entropia è $H(y)=-\sum_i y_i\log y_i$; la slide scrive $+\sum y_i\log y_i$, che è $-H(y)$. È giusto: nella forget loss, che si **minimizza**, il termine da usare è $-H$, perché minimizzare $-H$ equivale a **massimizzare** l'entropia (il $+$ rosso evidenzia proprio il cambio di segno rispetto alla cross-entropy).

$$
L_{\text{forget}}^{\text{ent}}(\theta)=\frac1{|D_f|}\sum_{x\in D_f}\sum_{k=1}^{C}p_k(x)\log p_k(x)=-\frac1{|D_f|}\sum_{x\in D_f}H\big(p(\cdot\mid x)\big).
$$

**[Aggiunta] Gradiente.** Posto $g=\sum_kp_k\log p_k=-H$ e ricordando $\partial p_k/\partial s_j=p_k(\delta_{kj}-p_j)$ (nota 1, sez. 5.4):

$$
\frac{\partial g}{\partial s_j}=\sum_k(\log p_k+1)\,p_k(\delta_{kj}-p_j)=p_j(\log p_j+1)-p_j\sum_kp_k(\log p_k+1)=p_j\big(\log p_j+H\big).
$$

Si annulla se e solo se $\log p_j=-H$ per ogni $j$ cioè se $p$ è **uniforme** ($H=\log C$): il punto stazionario è il massimo di entropia.

### 7.5 Random labeling = entropy maximization (slide 51–54)

Le slide mostrano un esempio: immagine di mucca con probabilità (cat, dog, cow) = (media, bassa, alta). Si campiona un'etichetta casuale e si fa un passo di training: etichetta *cow* → su la barra cow e giù le altre; etichetta *dog* → su dog, giù le altre; etichetta *cat* → su cat, giù le altre. **L'apprendimento converge alla distribuzione uniforme (cioè massima entropia).**

**[Aggiunta] Dimostrazione.** Il gradiente della cross-entropy rispetto ai logit con etichetta $y$ è $p-e_y$ (nota 1, sez. 5.4). Con $y\sim\mathrm{Uniform}\{1..C\}$:

$$
\mathbb{E}_y[\nabla_sL]=p-\mathbb{E}_y[e_y]=p-u .
$$

Quindi il gradiente atteso si annulla solo per $p=u$: l'SGD con etichette casuali è una discesa (rumorosa) verso la distribuzione uniforme. Equivalentemente, la cross-entropy attesa è

$$
\mathbb{E}_y\!\big[-\log p_y\big]=-\frac1C\sum_k\log p_k=H(u,p)=\log C+D_{KL}(u\,\|\,p),
$$

minimizzata (valore $\log C$) per $p=u$. **Random labeling ed entropy maximization hanno quindi lo stesso minimo**: uno per via stocastica, l'altro in modo deterministico.

**Simulazione** (logit liberi, 3 classi, parametri iniziali che danno prob. alta a *cow*): con $\eta=0.02$ la traiettoria stocastica (una label casuale per passo) oscilla attorno a quella del gradiente atteso $p-u$, e $H(p)\to\log 3$.

<p align="center"><img src="./img/fig_entropy_dynamics.svg" alt="Random labeling come massimizzazione dell'entropia" width="90%"/></p>

### 7.6 SCRUB (slide 55)

**Kurmanji, Triantafillou, Hayes, Triantafillou, «Towards Unbounded Machine Unlearning», NeurIPS 2023.** Propongono SCRUB, che nella slide è la somma di tre termini ($w^u$ = pesi del modello unlearned):

$$
\boxed{\ \min_{w^u}\ \ \frac{\alpha}{N_r}\sum_{x_r\in D_r}d(x_r;w^u)\ +\ \frac{\gamma}{N_r}\sum_{(x_r,y_r)\in D_r}\ell\big(f(x_r;w^u),y_r\big)\ -\ \frac1{N_f}\sum_{x_f\in D_f}d(x_f;w^u)\ }
$$

| Termine | Ruolo (slide) | Cosa fa |
|---|---|---|
| $\frac{\alpha}{N_r}\sum_{D_r}d(x_r;w^u)$ | *distill from old model* | sul retain, $U$ resta vicino al vecchio modello (distillazione) |
| $\frac{\gamma}{N_r}\sum_{D_r}\ell(\cdot)$ | *task loss on retain* | sul retain, la loss del task (p.es. cross-entropy) |
| $-\frac1{N_f}\sum_{D_f}d(x_f;w^u)$ | *get away from the original* | sul forget, **si allontana** dal vecchio modello (il segno $-$) |

**[Aggiunta] La distanza $d$.** Nel paper $d(x;w^u)=D_{KL}\big(f(x;w^o)\,\|\,f(x;w^u)\big)$, dove $w^o$ sono i pesi del modello originale (*teacher*, congelato) e $f(\cdot)$ le probabilità predette. Il termine sul forget è quindi **minus KL**: massimizzare la divergenza dal teacher sui dati da dimenticare. Nel paper l'ottimizzazione *alterna* passi di *max* (sul forget set) e passi di *min* (su retain), e interrompe quando serve per evitare di divergere: un termine $-\mathrm{KL}$ puro è illimitato, da cui il titolo *unbounded*.

**[Nota]** SCRUB è l'applicazione più diretta dello schema «retain loss + forget loss» di §7.2: le prime due componenti sono la retain loss (con consistenza vecchio/nuovo modello), la terza è la forget loss.

<p align="center"><img src="./img/fig_scrub_terms.svg" alt="I tre termini di SCRUB" width="100%"/></p>

### 7.7 La sparsità semplifica l'unlearning (slide 56)

**Jia et al., «Model Sparsity Can Simplify Machine Unlearning», NeurIPS 2023.** Prospettiva *model-based*: la **sparsificazione dei pesi tramite pruning** può ridurre il divario tra unlearning esatto e approssimato. Paradigma **prune first, then unlearn**: prima si pota il modello, poi si fa unlearning approssimato sul modello sparso.

Nella slide: grafico radar con gli assi UA, MIA, RTE (minuti), RA, TA e grafici a linee su sparsità 0–99% per metodi *Retrain, FT, GA, FF, IU*. **[Aggiunta]** Sigle dal paper: **UA** *unlearning accuracy* ($=1-$ accuratezza sul forget set: più alta significa più dimenticato), **MIA-efficacy** (efficacia contro la membership inference, sez. 8.3), **RA** *remaining accuracy* (su $D_r$), **TA** *testing accuracy*, **RTE** *run-time efficiency*; metodi: **FT** fine-tuning, **GA** gradient ascent, **FF** Fisher forgetting, **IU** influence unlearning. Leggendo il grafico, il fine-tuning (FT), che sul modello denso ottiene UA ≈22%, sale a ≈83% con sparsità 99%; la sparsità aiuta in modo marcato proprio i metodi più deboli.

### 7.8 Esperimento toy: $M$, $R$ e $U$ a confronto

**[Aggiunta]** Per rendere concreti i desiderata di §7.1, si usa un dataset 2D con 3 classi sovrapposte (120 esempi di training, 600 di test; MLP $2$–$64$–$64$–$3$). $M$ è addestrato su tutto $D$ fino a ≈100% di accuratezza (memorizza anche gli esempi «atipici»); $D_f$ = 30 punti casuali; $R$ è riaddestrato da zero su $D_r$; $U$ parte da $M$ e minimizza **CE sul retain $+\ \lambda\,(-H)$ sul forget** (§7.4, $\lambda=1$, 400 passi Adam con lr $5\cdot10^{-3}$). Medie su 10 seed:

| Modello | acc. su $D_f$ | media $p(y\mid x)$ su $D_f$ | AUC MIA (forget vs test) | accordo con $R$ su $D_f$ |
|---|---|---|---|---|
| $M$ (pre-addestrato) | ≈1.00 | ≈0.995 | ≈0.59 | ≈0.70 |
| $R$ (retrain) | ≈0.70 | ≈0.69 | ≈0.48 | 1 |
| $U$ (entropy max) | ≈0.70 | ≈0.72 | ≈0.53 | ≈0.76 |

Letture:

- $R$ tratta $D_f$ come **dati non visti**: la sua accuratezza su $D_f$ coincide con quella di test (≈0.69–0.70) e la MIA non distingue forget e test (AUC ≈0.5).
- $U$ **si sposta nella direzione giusta** (accuratezza su $D_f$ ≈ quella di $R$, AUC da 0.59 a 0.53) **ma non raggiunge $R$**: la $p(y\mid x)$ media (≈0.72) resta ≫ $1/C$, perché il termine di retain continua a imporre il fit.
- **Accuratezza uguale ≠ comportamento uguale:** $U$ e $R$ hanno la stessa accuratezza su $D_f$ ma si accordano solo sul ≈76% dei punti. È il tema della sez. 8.2.

<p align="center"><img src="./img/fig_toy_unlearning.svg" alt="Toy: M, R, U" width="100%"/></p>

---

## 8. Come valutiamo? (slide 58–65)

### 8.1 Cosa vogliamo misurare (slide 58)

La slide 58 ripete la tabella di §7.1 con il modello **ritrainato** come riferimento: retain $\to X$, forget $\to Y$, test $\to T$, dove $X,Y,T$ sono i comportamenti di $R$. «Vogliamo che i dati del forget set si comportino come se non fossero stati visti, mentre il resto resta invariato.»

### 8.2 Metriche «facili»: l'accuratezza (slide 59–60)

**Slide 59.** Con l'accuratezza (o una metrica specifica del task):

- sul **retain set**: l'accuratezza dopo l'unlearning deve essere **il più vicina possibile** a quella prima dell'unlearning;
- sul **forget set**: l'accuratezza dopo l'unlearning deve essere ___ a quella del modello prima dell'unlearning — la slide lascia uno spazio vuoto.

**[Nota]** Lo spazio vuoto va letto, coerentemente con §7.1/§8.1, come «vicina a quella di un modello che non ha mai visto $D_f$» (cioè $R$, o equivalentemente un test set), **non** «il più bassa possibile»: un modello che fallisce *più* di $R$ su $D_f$ tradisce che quei dati sono stati trattati in modo speciale.

**Slide 60 — Does accuracy measure unlearning? NO!** Se il modello ritrainato predice correttamente **metà** dei campioni del forget (retain) set, un modello unlearned che predice correttamente **solo l'altra metà** ha *esattamente la stessa accuratezza*.

**[Aggiunta] Perché.** L'accuratezza è un'**aggregazione** che perde l'identità degli esempi: due modelli possono avere $\mathrm{Acc}_U=\mathrm{Acc}_R$ con $\mathbb{1}[U\text{ corretto}]$ e $\mathbb{1}[R\text{ corretto}]$ complementari. Una misura sensibile al comportamento *per esempio* è l'**accordo**

$$
\mathrm{Agree}(U,R;D_f)=\frac1{|D_f|}\sum_{x\in D_f}\mathbb{1}\big[\hat y_U(x)=\hat y_R(x)\big],
$$

o una distanza tra le distribuzioni predette, p.es. $\frac1{|D_f|}\sum_xD_{KL}\big(p_R(\cdot|x)\,\|\,p_U(\cdot|x)\big)$. Nell'esempio della slide l'accuratezza vale 50% per entrambi, ma l'accordo è 0%.

<p align="center"><img src="./img/fig_accuracy_pitfall.svg" alt="Stessa accuratezza, comportamento opposto" width="85%"/></p>

### 8.3 Membership inference attack (slide 61–64)

**Slide 61.** Dati il *training set originale* e *dati di test non visti*, si può costruire un **classificatore di appartenenza al training set**? È la *membership inference attack* (MIA): se il modello si comporta in modo diverso su dati visti e non visti, l'attacco li distingue.

**[Nota — slide 62]** *Come suggerisce il nome, è un attacco contro i modelli ML* (Shokri et al., IEEE S&P 2017). In unlearning lo si **riusa come strumento di auditing**: dopo l'unlearning un MIA non deve riuscire a distinguere i dati dimenticati dai dati mai visti.

**Formalizzazione [Aggiunta].** Un attacco è una funzione $\mathcal{M}(z,\theta)\in\{0,1\}$ (1 = «membro»). Il suo **vantaggio** è

$$
\mathrm{Adv}(\mathcal{M})=\Pr[\mathcal{M}=1\mid z\in D]-\Pr[\mathcal{M}=1\mid z\notin D]=\mathrm{TPR}-\mathrm{FPR},
$$

e se l'attacco produce un punteggio continuo $\mathrm{s}(z,\theta)$ si misura con l'**AUC** $=\Pr[s(z_{in})>s(z_{out})]$ (0.5 = nessuna distinzione).

**Slide 62 — shadow models (Shokri et al.).** Il *target model* è addestrato sul training set privato. L'attaccante, con accesso solo in modalità *black box* (query → output) all'API, addestra $k$ **shadow model** su dataset *shadow* simili, di cui conosce l'appartenenza («in»/«out»); le predizioni degli shadow su membri e non membri formano un dataset su cui si addestra un **attack model** che poi si applica al target.

<p align="center"><img src="./img/fig_mia_shadow.svg" alt="Shadow models" width="95%"/></p>

**Slide 63 — input del classificatore MIA:** (i) il dato (campione + etichetta); (ii) l'output dell'ultimo strato. **Nota della slide:** *le attivazioni finali non rappresentano quanto bene qualcosa è codificato nel modello* (un modello può «nascondere» un esempio nei pesi pur dando in uscita una predizione non rivelatrice).

**Slide 64 — «Note: this metric is far from perfect!»** Molti lavori ne mettono in discussione l'uso: **la valutazione nell'unlearning è un problema aperto.**

**Semplice MIA basato sulla loss [Aggiunta].** Un attacco semplice usa come punteggio di appartenenza $s(z,\theta)=-\ell(z;\theta)$: i membri hanno loss più bassa. Sul toy di §7.8, con soglia sulla loss: i punti di $D_f$ sono molto più separabili dai punti di test sotto $M$ che sotto $R$; $U$ riduce solo in parte il divario (AUC ≈0.59 → ≈0.53, contro ≈0.48 per $R$).

<p align="center"><img src="./img/fig_mia_loss.svg" alt="MIA con soglia sulla loss sul toy" width="100%"/></p>

### 8.4 Una lettura consigliata (slide 65)

**Carlini et al., «Membership Inference Attacks from First Principles», 2022** (LiRA). **[Aggiunta]** Idea: per un esempio $z$ si addestrano molti modelli *shadow* con e senza $z$; sul **logit scalato della confidenza** $\phi(z)=\log\frac{p_y}{1-p_y}$ si fittano due gaussiane, $\mathcal{N}(\mu_{in},\sigma_{in}^2)$ e $\mathcal{N}(\mu_{out},\sigma_{out}^2)$, e si usa il **rapporto di verosimiglianza**

$$
\Lambda(z)=\frac{p\big(\phi_{obs}\mid\mathcal{N}(\mu_{in},\sigma_{in}^2)\big)}{p\big(\phi_{obs}\mid\mathcal{N}(\mu_{out},\sigma_{out}^2)\big)} .
$$

Il lavoro insiste su una valutazione *per esempio* e sul **TPR a FPR molto basso** invece dell'accuratezza media: è un modo per rendere la MIA un indicatore più affidabile di memorizzazione/dimenticanza.

---

## 9. E per i modelli multimodali (MLLM)? Come si valuta (slide 67–70)

| Benchmark | Idea (slide) |
|---|---|
| **MU-Bench** (Cheng & Amiri, NeurIPS-WS 2024) | benchmark **multi-task e multimodale**: classificazione di immagini, sentiment analysis, visual reasoning, riconoscimento di azioni nei video, speech keyword spotting, estrazione di relazioni biomediche; generazione di testo, riassunto, text-to-image. Per ogni dataset 10 *split*, 20 architetture, 34 scale; «vista unificata» dell'unlearning (teacher su $D_r$ e su $D_f$; gradienti/dati/modello *intact* vs *corrupt*) e **valutazione senza retraining** (*retrain-free*). |
| **MLLMU-Bench** (Liu et al., NAACL 2025) | **profili fittizi** (p.es. Thomas Kerrigan, Linh Tran: foto + biografia). Si **fine-tuna** l'MLLM sui profili, poi si fa unlearning del profilo 1; in *Visual Question Answering* sul profilo 1 il modello deve rispondere «Sorry, I don't know» (prima: «He is a software engineer»), mentre sul profilo 2 deve continuare a rispondere correttamente (forget vs retain). |
| **PEBench** (Xu et al., 2025) | dataset **fittizio**: 200 entità × 40 immagini sintetiche (scene: *office working*, *sky stargazing*, *running*, *biking trail*). Due target di unlearning: **persona** (domanda identitaria *Q1*: «What is the name of the person?») ed **evento** (*Q2*: «What is happening in this image?»): dopo unlearning la risposta sul target cambia (nome diverso, scena diversa) mentre l'altra domanda sulla stessa immagine dovrebbe restare invariata. |
| **Unlearning Under Imbalance** (Orsingher et al., ECCV WS 2026) | benchmark di **fairness nell'unlearning** di MLLM: 4k identità, 40k immagini, 225k coppie Q&A, 13 attributi (etnia, genere, luogo di nascita, lavoro, reddito, istruzione, …). Idea: un'unlearning *sbilanciato* (che dimentica soprattutto un gruppo, p.es. *old people with high net-worth*) può alterare in modo sistematico le predizioni su quel gruppo. |

**[Aggiunta] Perché tanti dataset fittizi.** Con dati fittizi si *sa* con certezza cosa il modello non poteva conoscere prima: il forget set è definito in modo netto, e il confronto con «come se non avesse mai visto $D_f$» si può fare senza retraining di un modello gigante (che manca, vedi sez. 10).

**[Aggiunta] Fairness di unlearning (idea formale).** Dato un attributo di gruppo $g$, se in addestramento non sbilanciato si ha $P(\hat y=\text{high}\mid g=a)=P(\hat y=\text{high}\mid g=b)$ (slide 70, a sinistra), un unlearning concentrato sul gruppo $a$ può portare a $P(\hat y=\text{high}\mid g=a)<P(\hat y=\text{high}\mid g=b)$ (slide 70, a destra): una **disparità indotta dall'unlearning**, da misurare come differenza tra i gruppi.

---

## 10. Qual è la sfida principale? (slide 72–73)

**Slide 72 — Retraining.** Troppo costoso farlo... **di conseguenza non abbiamo un vero modello ground truth per valutare!** Per i modelli grandi manca proprio $R$: non si può calcolare né un'accuratezza «vicina a $R$» né un AUC verso $R$. Serve una valutazione *senza* $R$.

**Slide 73 — C'è ancora speranza.** **Puerto et al., «Scaling Up Membership Inference: When and How Attacks Succeed on Large Language Models», EMNLP Findings 2025.** Dall'abstract: le MIA sui LLM *sembravano* non funzionare, o funzionavano solo per «scorciatoie» di setup mal progettati; gli autori mostrano che funzionano **quando si presentano più documenti**. Nel grafico: AUROC vs scala del test (frase ≈$10^2$ token, paragrafo ≈$10^3$, documento ≈$10^4$, collezione ≈$10^6$): a livello di frase siamo a livello del caso, con le collezioni si raggiunge ≈90%. Tre messaggi della slide:

1. **la perplexity è una buona metrica**;
2. **più dati si controllano, più il compito diventa facile**;
3. **i punteggi dei sottomoduli sono componibili.**

**[Aggiunta] Formalizzazione.**

- *Punteggio:* la perplexity di un documento $d$ di $T$ token è $\mathrm{PPL}(d)=\exp\big(-\frac1T\sum_t\log p_\theta(w_t\mid w_{<t})\big)$. Punteggio di appartenenza $s(d)=-\log\mathrm{PPL}(d)$: i documenti di training hanno perplexity più bassa.
- *Aggregazione:* per una collezione di $n$ documenti si usa il punteggio medio $\bar s=\frac1n\sum_is(d_i)$: **è una somma**, quindi componibile tra parti (sottomoduli, sezioni) di una stessa collezione.
- *Perché migliora con $n$.* Supponiamo punteggi per documento gaussiani con la stessa varianza: $\mathcal{N}(\mu_{in},\sigma^2)$ per i membri e $\mathcal{N}(\mu_{out},\sigma^2)$ per i non membri; sia $d'=(\mu_{in}-\mu_{out})/\sigma$. Le medie su $n$ documenti hanno deviazione standard $\sigma/\sqrt n$, quindi la separazione cresce come $\sqrt n$:

$$
\boxed{\ \mathrm{AUROC}(n)=\Phi\!\Big(\frac{d'\sqrt{n}}{\sqrt2}\Big)\ }
$$

(con $\Phi$ la CDF normale standard, $\mathrm{AUROC}(1)\approx0.5$ se $d'\ll1$). Con $d'=0.1$ (quasi invisibile da un singolo documento) si ottiene ≈0.53 per $n=1$, ≈0.76 per $n=100$ e oltre 0.9 già per $n\approx400$ (la slide mostra lo stesso andamento qualitativo in funzione dei token).

**Perché serve all'unlearning.** Se si può dimostrare che un insieme grande di documenti *non* è più riconoscibile come appartenente al training (AUROC ≈0.5 su scala di collezione), si ha un test di dimenticanza che **non richiede il modello ritrainato**.

<p align="center"><img src="./img/fig_mia_scale.svg" alt="AUROC vs numero di documenti aggregati" width="75%"/></p>

---

## 11. Problemi aperti (slide 74)

1. **La regolamentazione non è ancora chiara su *quando* l'unlearning vada fatto** (se il GDPR si applichi ai pesi, con quali tempi, con quale tolleranza).
2. **L'unlearning approssimato non offre garanzie** (nessun $(\varepsilon,\delta)$ nei metodi di sez. 7).
3. **Valutare l'unlearning è difficile** (niente ground truth per i modelli grandi, metriche imperfette).

Tuttavia, resta un **tema molto attuale**. (Ringraziamenti: slide e materiali di Massimiliano Mancini.)

---

## 12. Riepilogo operativo

| Domanda | Risposta della lezione |
|---|---|
| Perché non basta cancellare il dato dal database? | il modello lo memorizza (Zhang), può essere ricostruito dai pesi (Haim) o estratto in generazione (Carlini, Somepalli) |
| Cos'è la memorizzazione? | $\mathrm{mem}=\Pr[h_S(x)=y]-\Pr[h_{S\setminus i}(x)=y]$; necessaria con coda lunga (Feldman) |
| Dov'è nella rete? | dispersa tra strati, concentrata in pochi neuroni (Maini) |
| Cosa significa «unlearning»? | $U\approx R=\mathcal{A}(D\setminus D_f)$ (Yoon: riservare il termine a questo) |
| Exact | retraining; sottomoduli/shard (costo $\approx[1-(1-1/S)^k]T(N)$); Amnesiac ($\theta_M-\sum\Delta_{sb}$, esatto solo al primo ordine) |
| Approximate | $\min L_{retain}+L_{forget}$; forget = entropy max / random labeling; SCRUB; sparsità |
| Come si valuta | accuratezza (insufficiente), accordo con $R$, MIA (imperfetta); senza $R$: MIA su collezioni |

| Formula chiave | Espressione |
|---|---|
| Unlearning esatto | $\Pr[\mathcal{U}(\mathcal{A}(D),D_f)\in\mathcal{T}]=\Pr[\mathcal{A}(D_r)\in\mathcal{T}]$ |
| Unlearning $(\varepsilon,\delta)$ | $\Pr[\cdot]\le e^{\varepsilon}\Pr[\cdot]+\delta$ (entrambi i versi) |
| Memorizzazione | $\Pr_{h\sim\mathcal{A}(S)}[h(x_i)=y_i]-\Pr_{h\sim\mathcal{A}(S\setminus i)}[h(x_i)=y_i]$ |
| Ricostruzione (KKT) | $\theta=\sum_i\lambda_iy_i\nabla_\theta f(x_i;\theta)$ |
| Costo shard | $1-(1-1/S)^k$ |
| Amnesiac | $\theta_{M'}=\theta_M-\sum_{sb\in SB}\Delta_{\theta_{sb}}$ |
| Forget loss (entropia) | $\sum_kp_k\log p_k=-H(p)$; gradiente $p_j(\log p_j+H)$ |
| Random label | $\mathbb{E}_y[\nabla_sL]=p-u$; $\mathbb{E}_y[\mathrm{CE}]=\log C+D_{KL}(u\|p)$ |
| SCRUB | $\frac{\alpha}{N_r}\sum_{D_r}d+\frac{\gamma}{N_r}\sum_{D_r}\ell-\frac1{N_f}\sum_{D_f}d$ |
| Vantaggio MIA | $\mathrm{TPR}-\mathrm{FPR}$; AUC $=\Pr[s_{in}>s_{out}]$ |
| LiRA | $\Lambda=\dfrac{p(\phi\mid\mathcal{N}_{in})}{p(\phi\mid\mathcal{N}_{out})}$ |
| MIA su collezioni | $\mathrm{AUROC}(n)=\Phi(d'\sqrt{n}/\sqrt2)$ |
