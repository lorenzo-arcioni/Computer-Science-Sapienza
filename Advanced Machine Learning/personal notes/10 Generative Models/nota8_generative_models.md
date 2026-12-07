# Formalizzazione matematica (8): Modelli generativi — autoregressivi, VAE e GAN

> **Fonte**: slide `11_AML_GenAI_VAE_GAN.pdf` (*Generative Models*, *Advanced Machine Learning and Computer Vision*, Prof. Fabio Galasso, 9 novembre 2026, 145 slide). I riferimenti «slide N» sono i **numeri di pagina del PDF** (1–145). **[Nota]** Il numero stampato nel footer è diverso (da 11 a 153, con salti): ad esempio la slide con footer 56 è la pagina PDF 46.
>
> **Convenzione di marcatura**: tutto ciò che è presente nelle slide è riportato senza etichetta; i passaggi aggiunti per rendere completa la formalizzazione sono marcati **[Aggiunta]**, i chiarimenti e le avvertenze **[Nota]**.
>
> **Figure.** Sono generate da `genera_figure_generative.py` (stessa cartella) e referenziate come `fig_*.svg`. Sono **calcolate**, non disegnate a mano, tranne dove la didascalia dice «illustrativa» (configurazioni scelte per riprodurre qualitativamente le slide; i numeri riportati sono comunque calcolati con le formule).
>
> **Limite.** Molte formule delle slide (MLE, ELBO, minimax) sono immagini: le ho lette dalle immagini. Il corpo del ciclo «While True» (slide 133) non è leggibile come testo: riporto lo schema standard di Goodfellow et al. (2014) e lo segnalo.

## Contenuto / Scopo

| Parte | Argomento | Slide |
|---|---|---|
| 1 | Apprendimento supervisionato e non supervisionato | 2–10 |
| 2 | Che cos'è un modello generativo; discriminativo contro generativo; Bayes; a cosa serve | 11–34 |
| 3 | Tassonomia dei modelli generativi | 35–41 |
| 4 | Massima verosimiglianza | 43–46 |
| 5 | Modelli autoregressivi (testo e immagini) | 47–53 |
| 6 | Autoencoder non variazionali e PCA | 55–68 |
| 7 | Variational Autoencoder: modello, ELBO, addestramento, campionamento | 69–114 |
| 8 | Riepilogo intermedio | 115–119 |
| 9 | Generative Adversarial Networks: minimax, D ottimo, saturazione, DC-GAN | 120–144 |
| 10 | Chiusura: formule, confronto, collegamenti, esercizi | — |

**Scopo**: dare a ogni elemento (densità, verosimiglianza, ELBO, riparametrizzazione, gioco minimax) la formulazione completa, con le derivazioni che le slide lasciano come immagine o «proof omitted», e verificare i punti critici con numeri calcolati dallo script (in particolare un **modello lineare-gaussiano** in cui $\log p(x)$, il posterior vero e l'ELBO sono in forma chiusa).

---

## 0. Convenzioni e notazione

Vettori **colonna** (come nelle note 3–7).

| Simbolo | Significato | Nota di disambiguazione |
|---|---|---|
| $x\in\mathbb R^{d_x}$ | dato (immagine, sequenza) | $d_x$ = dimensione del dato |
| $y$ | etichetta o condizione (classe, testo) | |
| $z\in\mathbb R^{k}$ | variabile **latente** (VAE) o **rumore** (GAN) | $k<d_x$ per l'autoencoder |
| $p_{data}(x)$ | distribuzione ignota da cui provengono i dati | |
| $p_\theta(x)$, $p_\theta(x\mid z)$ | modello; decoder del VAE | nelle slide 43–46 i parametri sono $W$ |
| $p(z)$ | prior sul latente, $\mathcal N(0,I)$ | |
| $q_\phi(z\mid x)$ | encoder = posterior approssimato | $\phi$ = parametri dell'encoder |
| $\mu_{z\mid x},\ \Sigma_{z\mid x}$ | media e covarianza **diagonale** prodotte dall'encoder; $\sigma_{z\mid x}=\sqrt{\operatorname{diag}\Sigma_{z\mid x}}$ | nella slide 106 «$\Sigma$» compare dove serve la dev. std. (**[Nota]**) |
| $\mu_{x\mid z},\ \sigma^2$ | media del decoder e sua varianza **fissata** | $\sigma^2$ del decoder $\ne$ varianza del posterior |
| $\epsilon\sim\mathcal N(0,I)$ | rumore della riparametrizzazione | |
| $\odot$ | prodotto elementwise | |
| $D_{KL}(q\Vert p)$ | divergenza di Kullback–Leibler, **asimmetrica** | |
| $\mathrm{ELBO}$ | *evidence lower bound* | |
| $G,\ D$ | generatore, discriminatore | **$D$ è il discriminatore**: per le dimensioni uso $d$ |
| $p_G$ | distribuzione di $G(z)$ | |
| $V(G,D)$ | valore del gioco minimax | |
| $\mathrm{JSD}$ | divergenza di Jensen–Shannon | |
| $\sigma(a)$ | sigmoide $1/(1+e^{-a})$ **con argomento** | $\sigma$ senza argomento = deviazione standard |
| $W$ | slide 43–46: parametri; slide 64: matrice della PCA | |
| $T$ | lunghezza di una sequenza | |

Tutti i logaritmi sono **naturali** (nat) salvo dove indicato $\log_2$ o $\log_{10}$.

---

## 1. Apprendimento supervisionato e non supervisionato (slide 2–10)

**Supervisionato (slide 2–6).** Dati $(x,y)$, $y$ etichetta; obiettivo: imparare una funzione $f:x\mapsto y$ (o $p(y\mid x)$). Esempi: classificazione («Cat», slide 3), captioning (slide 4), detection («DOG, DOG, CAT», slide 5), segmentazione semantica (slide 6).

**Non supervisionato (slide 7–10).** Dati solo $x$, nessuna etichetta; obiettivo: imparare la **struttura nascosta**. Esempi: *clustering* (K-means, slide 8), *riduzione di dimensione* (PCA da 3-d a 2-d, slide 9), *stima di densità* (modellare $p(x)$, slide 10, casi 1-d e 2-d).

![sup_unsup](./fig_sup_vs_unsup.svg)

*Figura 1 — Quattro compiti delle slide 2–10 su dati sintetici.*

**[Aggiunta] Formalizzazione.**

- **K-means:** si cercano centroidi $c_1..c_K$ e assegnazioni $a(i)$ che minimizzano $\sum_i\|x_i-c_{a(i)}\|^2$ (algoritmo di Lloyd: alterna assegnazione e media).
- **Stima di densità:** $p(x)\ge0$, $\int p(x)\,dx=1$ (slide 18).
- **PCA (slide 9, 64):** $W\in\mathbb R^{d\times k}$ con $W^\top W=I$, $z=W^\top x$, $\hat x=Wz$. Per un vettore unitario $v$ e dati a media nulla con covarianza $\Sigma_x$:
$$
\mathbb E\|x-(v^\top x)v\|^2=\operatorname{tr}\Sigma_x-v^\top\Sigma_xv ,
$$
quindi **minimizzare l'errore di ricostruzione = massimizzare la varianza proiettata** $v^\top\Sigma_xv$, massimo $\lambda_1$ (autovalore maggiore).
- **Esempio calcolato.** $\Sigma_x=\begin{pmatrix}2&1.2\\1.2&1\end{pmatrix}$: autovalori $\lambda_1=2.8$, $\lambda_2=0.2$, quindi la prima componente spiega $2.8/3=93.3\%$ della varianza; l'asse è $v_1=(0.832,0.555)$, a $33.69^\circ$. L'errore atteso di ricostruzione in 1D è $\lambda_2=0.2=\operatorname{tr}\Sigma_x-\lambda_1$.

---

## 2. Che cos'è un modello generativo (slide 11–34)

### 2.1 Distribuzioni sullo spazio dei dati (slide 12–16)

La slide 12 contrappone **captioning** (immagine $\to$ testo) e **generazione** (testo $\to$ immagine). Le slide 13–14 mostrano lo «spazio delle distribuzioni»: in $\mathbb R^2$ tre punti $p_1,p_2,p_3$; in $\mathbb R^{250\times250\times3}$ i punti sono **immagini** (gatto, cane, uccello).

**[Aggiunta]** Un'immagine $250\times250\times3$ è un punto di $\mathbb R^{187\,500}$. Un modello generativo assegna una **densità** su questo spazio: le immagini plausibili occupano una regione minuscola, e il modello deve concentrare lì la massa.

- **Non condizionato (slide 15):** rumore (i «dadi») $\to$ modello $\to$ immagini; **nessuna supervisione**. Formalmente $x\sim p_\theta(x)$.
- **Condizionato (slide 16):** rumore **più** una condizione $y$ (es. «Black cat with brown shades») $\to$ immagini; **servono dati supervisionati** $(x,y)$. Formalmente $x\sim p_\theta(x\mid y)$.

### 2.2 Discriminativo, generativo, condizionato: chi compete per la probabilità (slide 17–25)

| Modello | Si impara | Vincolo di normalizzazione |
|---|---|---|
| **Discriminativo** | $p(y\mid x)$ | per **ogni** $x$: $\sum_yp(y\mid x)=1$ |
| **Generativo** | $p(x)$ | $\int p(x)\,dx=1$ su **tutti** gli $x$ |
| **Generativo condizionato** | $p(x\mid y)$ | per **ogni** $y$: $\int p(x\mid y)\,dx=1$ |

La densità $p(x)$ assegna un numero positivo a ogni $x$ (più alto = più probabile) ed è normalizzata: «valori diversi di $x$ competono per la densità» (slide 18).

- **Discriminativo (slide 19–21).** Per ogni immagine le **etichette competono**; **non c'è competizione tra immagini** (slide 20). Conseguenza (slide 21): una scimmia o un'immagine astratta ricevono **comunque** una distribuzione su {gatto, cane}: *nessun modo di gestire input irragionevoli*.
- **Generativo (slide 22–24).** **Tutte le immagini possibili competono** per la massa di probabilità (22): serve una comprensione profonda (23: «un cane a 3 zampe è più probabile di una scimmia con 3 braccia?»); il modello può **«rifiutare»** gli input irragionevoli dando loro poca massa (24).
- **Condizionato (slide 25).** Ogni etichetta induce una competizione tra tutte le immagini.

![disc_gen](./fig_disc_vs_gen.svg)

*Figura 2 — Sinistra: righe che sommano a 1. Centro e destra: esempio unidimensionale (sotto).*

**[Aggiunta] Esempio numerico.** Due classi con $p(x\mid\text{gatto})=\mathcal N(-2,1)$, $p(x\mid\text{cane})=\mathcal N(2,1)$, prior uniforme. Il log-odds è $\frac{-(x-2)^2+(x+2)^2}{2}=4x$, quindi $p(\text{cane}\mid x)=\sigma(4x)$.

| $x$ | $p(x\mid\text{gatto})$ | $p(x\mid\text{cane})$ | $p(x)$ | $p(\text{cane}\mid x)$ |
|---|---|---|---|---|
| 0 | 0.0540 | 0.0540 | 0.0540 | 0.5 |
| 2 | $1.34\cdot10^{-4}$ | 0.3989 | 0.1995 | 0.99966 |
| 8 | $7.69\cdot10^{-23}$ | $6.08\cdot10^{-9}$ | $3.04\cdot10^{-9}$ | $1-1.3\cdot10^{-14}$ |

In $x=8$ il classificatore è **certo** («cane»), ma $p(8)$ è circa $6.6\cdot10^{7}$ volte più piccola di $p(2)$: il modello generativo lo marca come outlier. La normalizzazione sulle etichette **nasconde** l'evidenza $p(x)$.

### 2.3 Regola di Bayes (slide 26–27)
$$
p(x\mid y)=\frac{p(y\mid x)\,p(x)}{p(y)} ,
$$
cioè *modello generativo condizionato* = *modello discriminativo* $\times$ *modello generativo non condizionato* $/$ *prior sulle etichette*. La slide 27 osserva che si può costruire un condizionato da altri componenti, «ma non è comune in pratica».

**[Aggiunta]** Il verso opposto è il **classificatore generativo**: $p(y\mid x)\propto p(x\mid y)p(y)$ (es. Naive Bayes, LDA): l'esempio numerico qui sopra è proprio questo. La parte difficile resta modellare $p(x)$ (o $p(x\mid y)$) per dati ad alta dimensione.

### 2.4 A cosa servono (slide 28–31)

| Modello | Usi |
|---|---|
| Discriminativo $p(y\mid x)$ | assegnare etichette ai dati; *feature learning* (con etichette) |
| Generativo $p(x)$ | **rilevare outlier**; *feature learning* (senza etichette); **campionare** nuovi dati |
| Generativo condizionato $p(x\mid y)$ | assegnare etichette **rifiutando gli outlier**; campionare dati a partire da etichette |

Slide 31: «modelli generativi» significa l'uno o l'altro; **i condizionati sono i più comuni**.

**[Aggiunta] Cautela.** Usare $p(x)$ basso come criterio di outlier funziona in 1D (tabella sopra) ma in alta dimensione le densità dei modelli profondi possono essere fuorvianti (Nalisnick et al., 2019: alcuni modelli assegnano densità più alta a dati fuori distribuzione).

### 2.5 Perché servono: modellare l'ambiguità (slide 32–34)

Se per un input $y$ esistono **molti** output $x$ plausibili, bisogna modellare $P(x\mid y)$ (slide 32–34): **language modeling** (testo $\to$ testo, es. poesia sui modelli generativi), **text-to-image**, **image-to-video** («cosa succede dopo?»).

![ambiguita](./fig_ambiguity.svg)

*Figura 3 — Sinistra: $p(x\mid y)$ bimodale e uscita di una regressione $L_2$. Destra: errori attesi.*

**[Aggiunta] Perché la regressione $L_2$ non basta.** Sia $p(x\mid y)=\tfrac12\mathcal N(-1.5,0.3^2)+\tfrac12\mathcal N(1.5,0.3^2)$. Il minimizzatore di $\mathbb E[(x-\hat x)^2]$ è la **media** $\hat x=0$, con errore $\mathrm{Var}=m^2+s^2=2.34$ (predire un modo: $4.59$; un campione casuale: $2\cdot2.34=4.68$). Ma la densità in $0$ è $4.96\cdot10^{-6}$ contro $0.665$ nei modi: l'uscita «ottimale» è un'immagine **inesistente** (in pratica: sfocata). Campionare da $p(x\mid y)$ cade sui modi. Lo stesso fenomeno spiega perché i VAE con decoder gaussiano producono campioni sfocati (§7.9).

---

## 3. Tassonomia dei modelli generativi (slide 35–41)

La figura (Goodfellow, 2017) divide i modelli in due rami:

- **Densità esplicita** (il modello può calcolare $P(x)$): **trattabile** (si calcola davvero $P(x)$) $\to$ **autoregressivi**; **approssimata** $\to$ **VAE**.
- **Densità implicita** (non si calcola $p(x)$, ma si può **campionare**): **diretta** $\to$ **GAN**; **indiretta** (procedura iterativa che approssima i campioni) $\to$ **modelli di diffusione**.

![tassonomia](./fig_taxonomy.svg)

*Figura 4 — Tassonomia (slide 35–41).*

| Famiglia | Calcola $p(x)$? | Campiona? | Obiettivo |
|---|---|---|---|
| Autoregressivi | sì, esatto | sì, passo dopo passo | $\sum\log p_\theta(x)$ |
| VAE | no, solo limite inferiore | sì, $z\sim p(z)$ poi decoder | ELBO |
| GAN | no | sì, $x=G(z)$ | minimax $G$ contro $D$ |
| Diffusione | (non nelle slide) | sì, iterativo | (non nelle slide) |

**[Aggiunta]** Un modello implicito definisce $p_G$ come **push-forward** di $p(z)$ attraverso $G$. Una formula per la densità, $p_G(x)=p(z)\,|\det J_G(z)|^{-1}$, vale solo se $G$ è invertibile con $\dim z=\dim x$ (*normalizing flows*, non nelle slide): per un $G$ generico $p_G(x)$ non è calcolabile.

---

## 4. Massima verosimiglianza (slide 43–46)

**Obiettivo (slide 43):** scrivere una funzione esplicita $p(x)=f(x,W)$. Dato $x^{(1)},\dots,x^{(N)}$ (slide 44):
$$
W^*=\arg\max_W\prod_ip(x^{(i)})\qquad\text{(massimizza la probabilità dei dati)}
$$
**Log trick (slide 45–46):** si scambiano prodotto e somma:
$$
W^*=\arg\max_W\sum_i\log p(x^{(i)})=\arg\max_W\sum_i\log f(x^{(i)},W),
$$
che è la funzione di perdita (con segno meno). **[Nota]** La slide dice «maximize it with gradient descent»: si tratta di *gradient ascent* sulla log-verosimiglianza, equivalente a *descent* sulla NLL $-\sum_i\log f$.

![mle](./fig_mle.svg)

*Figura 5 — Massimo comune di $L$ e $\log L$; underflow del prodotto; MLE come minimizzazione della KL.*

**[Aggiunta] Tre fatti.**

1. **Perché il log.** È monotono, quindi non cambia l'argmax. Inoltre il prodotto va in underflow: con fattori $0.1$ in `float64` diventa `0.0` già da $n=324$ fattori, mentre la somma dei log per $n=1000$ vale $1000\ln0.1=-2302.585$. La somma permette anche SGD su minibatch.
2. **Esempio gaussiano.** Dati $(2.1,1.9,3.2,2.7,2.3)$. Da $\partial_\mu\log L=0$ e $\partial_{\sigma^2}\log L=0$: $\hat\mu=\bar x=2.44$, $\hat\sigma^2=\frac1N\sum(x_i-\bar x)^2=0.2144$ (divide per $N$, non $N-1$), $\hat\sigma=0.463$. Valore massimo $-\frac N2(\ln2\pi\hat\sigma^2+1)=-3.2449$; in $\mu=2.0$ la log-verosimiglianza scende a $-5.5024$.
3. **MLE = minimizzare una KL.** Per la legge dei grandi numeri $\frac1N\sum_i\log p_\theta(x_i)\to\mathbb E_{p_{data}}[\log p_\theta]=-H(p_{data})-D_{KL}(p_{data}\Vert p_\theta)$. $H(p_{data})$ non dipende da $\theta$, quindi $\arg\max_\theta\mathbb E[\log p_\theta]=\arg\min_\theta D_{KL}(p_{data}\Vert p_\theta)$. Esempio categorico: $p_{data}=(0.5,0.3,0.2)$, $p_\theta=(0.4,0.4,0.2)$: $H=1.0297$, entropia incrociata $1.0549$, $D_{KL}=0.0253$ nat.

---

## 5. Modelli autoregressivi (slide 47–53)

**Setup (slide 47–48).** Il dato è una sequenza $x=(x_1,\dots,x_T)$ e si applica la **regola della catena**:
$$
p(x)=p(x_1,\dots,x_T)=p(x_1)\,p(x_2\mid x_1)\,p(x_3\mid x_1,x_2)\cdots=\prod_{t=1}^Tp(x_t\mid x_{<t}).
$$
**[Nota]** La slide mostra il prodotto troncato con «…». La fattorizzazione è **esatta** per qualunque ordinamento (nessuna ipotesi); la scelta di modellazione sta in *come si parametrizza* ogni condizionale: una rete $f_\theta$ che dato il prefisso restituisce una distribuzione su $x_t$.

![ar](./fig_autoregressive.svg)

*Figura 6 — Sinistra: regola della catena su 3 bit. Centro: immagine come sequenza. Destra: costo.*

**[Aggiunta] Esempio con 3 bit.** Congiunta $p(000..111)=(.20,.05,.10,.15,.05,.10,.05,.30)$. Condizionali: $p(x_1{=}1)=0.5$; $p(x_2{=}1\mid x_1{=}0)=0.5$, $p(x_2{=}1\mid x_1{=}1)=0.7$; $p(x_3{=}1\mid 00,01,10,11)=(0.2,\,0.6,\,0.667,\,0.857)$. Il prodotto dei condizionali riproduce la congiunta con errore massimo $0$: ad esempio $p(110)=0.5\cdot0.7\cdot(1-0.857)=0.05$. La tabella completa ha $2^3-1=7$ parametri liberi, pari a $1+2+4$ dei condizionali: la catena **non comprime**; a comprimere è la condivisione dei parametri nella rete.

**RNN e Transformer (slide 49–50).** «Lo abbiamo già visto»: *language modeling* con RNN (nota 3) e con **Transformer mascherato** (nota 4). La maschera causale della self-attention implementa esattamente $p(x_t\mid x_{<t})$: gli **LLM sono modelli autoregressivi**.

**[Aggiunta] Addestramento e generazione.** Con *teacher forcing* la perdita è $-\sum_t\log p_\theta(x_t\mid x_{<t})$ (entropia incrociata per token = MLE della sez. 4), calcolabile in parallelo su $t$ nel Transformer. La generazione è invece **sequenziale**: $x_t\sim p_\theta(\cdot\mid x_{<t})$, un passo per elemento.

**Immagini (slide 51–53).** Si tratta l'immagine come sequenza di **subpixel a 8 bit** in ordine di scansione (*scanline*); ogni subpixel è una **classificazione a 256 classi** $[0..255]$; modello RNN o Transformer (PixelRNN, PixelCNN: van den Oord et al., 2016).

- **Problema (slide 52):** troppo costoso. Un'immagine $1024\times1024\times3$ ha $3\,145\,728\approx3$M subpixel.
- **Soluzione «guardando avanti» (slide 53):** modellare una **sequenza di tile**, non di subpixel.

**[Aggiunta] Numeri.** Con tile $16\times16$ i token passano da $3\,145\,728$ a $64\times64=4096$. Le coppie di attention scendono da $9.90\cdot10^{12}$ a $1.68\cdot10^{7}$, cioè **$589\,824=768^2$ volte meno** (il rapporto $(3\cdot16^2)^2$ non dipende dalla risoluzione). Il modello uniforme costa $\log_2256=8$ bit per subpixel, cioè $3$ MiB per immagine: ogni modello utile deve stare sotto gli 8 bit/subpixel. Il numero di immagini possibili è $256^{3\,145\,728}\approx10^{7\,575\,668}$. **[Nota]** Come si rendono i tile simboli discreti o distribuzioni continue non è nelle slide.

**Pro e contro [Aggiunta].** Verosimiglianza esatta, addestramento stabile; ma campionamento sequenziale ($O(T)$ passi) e nessuna rappresentazione latente esplicita.

---

## 6. Autoencoder non variazionali e PCA (slide 55–68)

La slide 55 imposta il confronto: PixelRNN/PixelCNN parametrizzano esplicitamente la densità e massimizzano la verosimiglianza; i **VAE** definiscono una densità **intrattabile** che non si può calcolare né ottimizzare direttamente, ma di cui si ottimizza **un limite inferiore**.

### 6.1 Autoencoder (slide 57–63)

**Idea (slide 57–60).** Imparare senza etichette le feature $z$ degli input $x$. Un **encoder** (MLP, CNN, Transformer…) $z=f_\phi(x)$ e un **decoder** $\hat x=g_\theta(z)$; la perdita è la distanza $L_2$ tra ingresso e ricostruzione:
$$
\mathcal L(\theta,\phi)=\frac1N\sum_i\|x_i-g_\theta(f_\phi(x_i))\|_2^2 .
$$
«Autoencoding = encoding yourself»: **nessuna etichetta**, solo dati grezzi.

- **Uso a valle (slide 61):** dopo l'addestramento si riusa l'encoder, aggiungendo un classificatore con perdita softmax sulle feature.
- **Generazione (slide 62–63):** se potessimo generare nuovi $z$ useremmo il decoder; **problema:** generare nuovi $z$ non è più facile che generare nuovi $x$ (non conosciamo la distribuzione degli $z$).

### 6.2 PCA come autoencoder lineare (slide 64–65)

$z=W^\top x$ (proiezione), $\hat x=Wz$ (ricostruzione); iperpiani che catturano la massima varianza. **Limite (slide 64):** «gli iperpiani sono lineari, le correlazioni interessanti spesso non lo sono». **Generazione (slide 65):** si campiona $z_{new}\in\mathbb R^k$; la figura mostra $x_{new}=\tfrac12W(z_1+z_2)$ come media di due volti.

![ae](./fig_autoencoder_pca.svg)

*Figura 7 — Autoencoder, PCA su dati lineari, PCA contro AE non lineare su una semicirconferenza.*

**[Aggiunta]**

- **Collo di bottiglia (slide 66).** Se $k\ge d_x$ la scelta $f=g=\mathrm{id}$ dà perdita $0$: soluzione banale. Il collo di bottiglia ($k<d_x$) obbliga a comprimere.
- **Autoencoder lineare = PCA.** Con encoder e decoder lineari e perdita $L_2$ il minimo genera lo stesso sottospazio della PCA (Baldi e Hornik, 1989).
- **Varietà curva.** Punti sulla semicirconferenza $x=(\cos\theta,\sin\theta)$, $\theta\in[0,\pi]$: autovalori $(0.5017,\,0.0958)$, quindi l'errore della PCA a 1 componente è $0.0958$ (valore esatto per $n\to\infty$: $\tfrac12-\tfrac4{\pi^2}=0.0947$); un AE non lineare con $z=\theta$ e $g(\theta)=(\cos\theta,\sin\theta)$ ha errore **0**.

### 6.3 Concetti chiave e limiti (slide 66–68)

**Concetti (slide 66):** il collo di bottiglia evita soluzioni banali; la metrica dipende dal compito ma si minimizza sempre una perdita di ricostruzione; **gli AE mappano input simili in regioni arbitrariamente distanti** dello spazio latente (la slide 68 mostra un latente 2D con classi separate e «buchi»).

**Contro (slide 67):** (i) si generano solo campioni simili ai dati di ingresso; (ii) ogni input è codificato in **un solo latente, deterministicamente**, quindi generare è più difficile; (iii) lo spazio latente può non essere **continuo**, rendendo difficili interpolazioni e cambi graduali.

**[Aggiunta]** Il motivo: nulla nella perdita vincola la **geometria** di $z$; il decoder è addestrato solo sui punti $\{f(x_i)\}$ e fuori da essi è libero.

La slide 69 pone la domanda che apre i VAE: **«e se forzassimo tutti gli $z$ a venire da una distribuzione nota?»**

---

## 7. Variational Autoencoder (slide 69–114)

### 7.1 Il modello generativo (slide 70–74)

Kingma e Welling, *Auto-Encoding Variational Bayes*, ICLR 2014. «Versione probabilistica» dell'autoencoder: (1) imparare feature latenti $z$ dai dati grezzi; (2) campionare dal modello per generare dati nuovi.

**Ipotesi (slide 72).** I dati $\{x^{(i)}\}_{i=1}^N$ sono generati da una rappresentazione **latente non osservata** $z$ ($x$ immagine; $z$ fattori come attributi, orientazione…). **Generazione (slide 73–74):**
$$
z\sim p(z)\ \ (\text{prior semplice, es. gaussiano}),\qquad x\sim p_\theta(x\mid z),\qquad p_\theta(x,z)=p(z)\,p_\theta(x\mid z).
$$

### 7.2 Perché la MLE diretta non è possibile (slide 75–83)

Se avessimo coppie $(x,z)$ addestreremmo $p_\theta(x\mid z)$ per massima verosimiglianza (slide 75). Ma $z$ **non è osservato**: si **marginalizza** (slide 76):
$$
p_\theta(x)=\int p_\theta(x\mid z)\,p(z)\,dz .
$$
«Il termine $p_\theta(x\mid z)$ lo calcoliamo con il decoder» (77); «il prior gaussiano lo abbiamo assunto» (78); **problema: non si può integrare su tutti gli $z$** (79).

**Alternativa con Bayes (slide 80–83).**
$$
p_\theta(x)=\frac{p_\theta(x\mid z)\,p(z)}{p_\theta(z\mid x)} .
$$
Numeratore calcolabile (81–82); **il posterior $p_\theta(z\mid x)$ no** (83): per Bayes vale $p_\theta(z\mid x)=p_\theta(x\mid z)p(z)/p_\theta(x)$, cioè richiede proprio la $p_\theta(x)$ che stiamo cercando (circolare).

**[Aggiunta]** Con un decoder non lineare l'integrale non ha forma chiusa; la stima Monte Carlo con campioni del prior, $\frac1M\sum_mp_\theta(x\mid z_m)$, ha varianza enorme perché quasi tutti gli $z_m$ danno verosimiglianza trascurabile. Nel modello lineare-gaussiano della §7.5, invece, tutto è esatto.

### 7.3 L'encoder come posterior approssimato (slide 84–90)

**Soluzione (slide 84–86):** addestrare **un'altra rete** $q_\phi(z\mid x)\approx p_\theta(z\mid x)$; allora
$$
p_\theta(x)\approx\frac{p_\theta(x\mid z)\,p(z)}{q_\phi(z\mid x)} .
$$
- **Decoder:** ingresso $z$, uscita una distribuzione su $x$. **Encoder:** ingresso $x$, uscita una distribuzione su $z$. Si addestrano **insieme** (slide 86).
- **Come una rete produce una distribuzione (slide 87):** emette media (e std) di una distribuzione **diagonale** (slide 88):
$$
p_\theta(x\mid z)=\mathcal N(\mu_{x\mid z},\sigma^2),\qquad q_\phi(z\mid x)=\mathcal N(\mu_{z\mid x},\Sigma_{z\mid x}).
$$
- **Slide 89:** massimizzare $\log p_\theta(x\mid z)$ equivale a minimizzare la distanza $L_2$ tra $x$ e l'uscita. Infatti
$$
\log\mathcal N(x;\mu,\sigma^2I)=-\frac{\|x-\mu\|^2}{2\sigma^2}-\frac{d_x}2\log(2\pi\sigma^2),
$$
e con $\sigma$ fissata il secondo termine è costante.

**[Aggiunta]** Con $\Sigma_{z\mid x}=\operatorname{diag}(\sigma_1^2,..,\sigma_k^2)$ si ha $q_\phi(z\mid x)=\prod_j\mathcal N(z_j;\mu_j(x),\sigma_j^2(x))$; in pratica la rete emette $\log\sigma_j^2$ per garantire $\sigma_j>0$.

La slide 90 chiede: **qual è l'obiettivo di addestramento?**

![arch](./fig_vae_architecture.svg)

*Figura 8 — Architettura, perdite e generazione del VAE.*

### 7.4 Derivazione dell'ELBO (slide 91–101)

Passo per passo, nell'ordine delle slide.

1. **Bayes (91):**
$$
\log p_\theta(x)=\log\frac{p_\theta(x\mid z)\,p(z)}{p_\theta(z\mid x)} .
$$
2. **Moltiplico sopra e sotto per $q_\phi(z\mid x)$ (92):**
$$
=\log\frac{p_\theta(x\mid z)\,p(z)\,q_\phi(z\mid x)}{p_\theta(z\mid x)\,q_\phi(z\mid x)} .
$$
3. **Logaritmi e riordino (93):**
$$
=\log p_\theta(x\mid z)-\log\frac{q_\phi(z\mid x)}{p(z)}+\log\frac{q_\phi(z\mid x)}{p_\theta(z\mid x)} .
$$
(verifica: i termini $\log p(z)$ e $\log q$ si compensano come richiesto.)
4. **Prendo l'aspettativa su $z\sim q_\phi(z\mid x)$ (94–95):** il membro sinistro non dipende da $z$, quindi $\log p_\theta(x)=\mathbb E_{z\sim q_\phi}[\log p_\theta(x)]$ e
$$
\log p_\theta(x)=\mathbb E_q[\log p_\theta(x\mid z)]-\mathbb E_q\Big[\log\frac{q_\phi(z\mid x)}{p(z)}\Big]+\mathbb E_q\Big[\log\frac{q_\phi(z\mid x)}{p_\theta(z\mid x)}\Big].
$$
5. **Riconosco le KL (96–99):**
$$
\boxed{\log p_\theta(x)=\underbrace{\mathbb E_{z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{ricostruzione}}-\underbrace{D_{KL}\big(q_\phi(z\mid x)\Vert p(z)\big)}_{\text{prior}}+\underbrace{D_{KL}\big(q_\phi(z\mid x)\Vert p_\theta(z\mid x)\big)}_{\text{approssimazione del posterior}\ \ge0}}
$$
6. **Limite inferiore (100–101).** L'ultimo termine non è calcolabile (richiede $p_\theta(z\mid x)$) ma è $\ge0$: lo si scarta.
$$
\log p_\theta(x)\ \ge\ \mathrm{ELBO}(x;\theta,\phi)=\mathbb E_{z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-D_{KL}\big(q_\phi(z\mid x)\Vert p(z)\big)
$$
**«Questo è l'obiettivo di addestramento del VAE»** (slide 101, 102: *Evidence Lower Bound*).

**Significato dei termini (slide 97–99).** *Ricostruzione:* $x\to$ encoder $\to$ decoder deve ricostruire $x$. *Prior:* l'uscita dell'encoder deve somigliare al prior. *Posterior:* l'uscita dell'encoder deve somigliare a $p_\theta(z\mid x)$.

**[Aggiunta] Conseguenze.**

- L'identità è **esatta**: $\log p_\theta(x)-\mathrm{ELBO}=D_{KL}(q_\phi\Vert p_\theta(z\mid x))\ge0$. Per $\theta$ fissato, massimizzare l'ELBO rispetto a $\phi$ **minimizza** questa KL (stringe il limite); rispetto a $\theta$ alza $\log p_\theta(x)$. Si ha $\mathrm{ELBO}=\log p_\theta(x)$ **se e solo se** $q_\phi=p_\theta(z\mid x)$.
- **Derivazione alternativa (Jensen):** $\log\int p(x,z)dz=\log\mathbb E_q\big[\tfrac{p(x,z)}{q(z\mid x)}\big]\ge\mathbb E_q\big[\log\tfrac{p(x,z)}{q(z\mid x)}\big]$, che dà lo stesso limite.
- Sul dataset si massimizza $\sum_i\mathrm{ELBO}(x_i)$ con **un solo encoder per tutti gli $x$** (inferenza *ammortizzata*).

### 7.5 Forme chiuse e verifica numerica (slide 97–98)

**KL tra gaussiane diagonali e prior $\mathcal N(0,I)$ (slide 98).** In 1D: $\mathbb E_q[\ln q]=-\tfrac12\ln(2\pi\sigma^2)-\tfrac12$ e $\mathbb E_q[-\ln p]=\tfrac12\ln2\pi+\tfrac12(\mu^2+\sigma^2)$, da cui
$$
D_{KL}\big(\mathcal N(\mu,\sigma^2)\Vert\mathcal N(0,1)\big)=\tfrac12(\mu^2+\sigma^2-1-\ln\sigma^2),\qquad
D_{KL}\big(q_\phi\Vert\mathcal N(0,I)\big)=\tfrac12\sum_{j=1}^k(\mu_j^2+\sigma_j^2-1-\ln\sigma_j^2).
$$
Verifica: per $\mathcal N(1,0.5^2)$ la formula dà $0.8181$ e l'integrazione numerica concorda a $\sim10^{-12}$ (anche per altre 4 coppie). Esempio in 2D: $\mu=(0.5,-1)$, $\sigma=(0.8,0.5)$: termini $0.1681+0.8181=\mathbf{0.9863}$.

**[Nota] Il termine di ricostruzione.** Le slide (97) lo dicono calcolabile in forma chiusa per gaussiane: è vero solo per l'integrando $\log p_\theta(x\mid z)$ a $z$ fissato. L'aspettativa su $z$ con un decoder non lineare si **stima con un campione** (§7.6); è in forma chiusa solo con decoder lineare, come qui sotto.

**Modello lineare-gaussiano (verifica completa).** Sia $p(z)=\mathcal N(0,1)$ e $p(x\mid z)=\mathcal N(az+b,\sigma^2)$ con $a=1.5$, $b=0$, $\sigma=0.5$, e il dato $x=2$. Allora:

- $p(x)=\mathcal N(b,a^2+\sigma^2)=\mathcal N(0,2.5)$, quindi $\log p(x)=-0.5\ln(2\pi\cdot2.5)-\tfrac{4}{5}=\mathbf{-2.1771}$;
- posterior vero $p(z\mid x)=\mathcal N\big(\tfrac{a(x-b)}{a^2+\sigma^2},\tfrac{\sigma^2}{a^2+\sigma^2}\big)=\mathcal N(1.2,\,0.1)$;
- per $q=\mathcal N(m,s^2)$: $\ \mathbb E_q[\log p(x\mid z)]=-\tfrac12\ln(2\pi\sigma^2)-\dfrac{(x-b-am)^2+a^2s^2}{2\sigma^2}$.

Annullando le derivate dell'ELBO in $m$ e $s^2$ si ottiene $m^*=1.2$, $s^{*2}=\sigma^2/(a^2+\sigma^2)=0.1$: **l'ottimo di $q$ è il posterior vero**, come promette la teoria.

| $q$ | ricostruzione | $D_{KL}(q\Vert p(z))$ | ELBO | $D_{KL}(q\Vert p(z\mid x))$ | $\log p-\mathrm{ELBO}-\text{gap}$ |
|---|---|---|---|---|---|
| prior $\mathcal N(0,1)$ | $-12.7258$ | $0$ | $-12.7258$ | $10.5487$ | $\approx10^{-15}$ |
| $\mathcal N(1,0.5^2)$ | $-1.8508$ | $0.8181$ | $-2.6689$ | $0.4919$ | $\approx10^{-15}$ |
| posterior vero | $-0.7558$ | $1.4213$ | $-2.1771=\log p(x)$ | $0$ | $0$ |

![elbo](./fig_elbo.svg)

*Figura 9 — ELBO $\le\log p(x)$ con gap $=D_{KL}(q\Vert p(z\mid x))$; compromesso in $s$; tre scelte di $q$.*

### 7.6 Addestramento e riparametrizzazione (slide 102–108)

I cinque passi delle slide, per un dato $x$:

1. **Encoder:** $x\mapsto(\mu_{z\mid x},\Sigma_{z\mid x})$, cioè $q_\phi(z\mid x)=\mathcal N(\mu_{z\mid x},\Sigma_{z\mid x})$.
2. **Perdita sul prior:** l'uscita dell'encoder deve essere una gaussiana unitaria: $D_{KL}(q_\phi\Vert\mathcal N(0,I))$, in forma chiusa (§7.5).
3. **Campionamento riparametrizzato (slide 106):** $\epsilon\sim\mathcal N(0,I)$, $\ z=\mu_{z\mid x}+\sigma_{z\mid x}\odot\epsilon$. **[Nota]** la slide scrive $\epsilon\odot\Sigma_{z\mid x}$: il fattore corretto è la **deviazione standard**.
4. **Decoder:** $z\mapsto\mu_{x\mid z}$ (la media dei dati predetti).
5. **Perdita di ricostruzione:** $\mu_{x\mid z}$ deve coincidere con $x$ in $L_2$.

Perdita totale per esempio: $\ -\widehat{\mathrm{ELBO}}=\dfrac{\|x-\mu_{x\mid z}\|^2}{2\sigma^2}+D_{KL}(q_\phi\Vert\mathcal N(0,I))+\text{costante}$.

**[Aggiunta] Peso delle perdite.** Moltiplicando per $2\sigma^2$: $\|x-\hat x\|^2+2\sigma^2D_{KL}$. La varianza **fissata** del decoder fa da peso relativo: $\sigma^2$ piccola $\Rightarrow$ domina la ricostruzione. Pesare liberamente la KL con $\beta$ è il $\beta$-VAE (Higgins et al., 2017).

**Perché serve la riparametrizzazione.** Campionare $z\sim q_\phi$ è un'operazione casuale: non si può derivare «attraverso» di essa rispetto a $\phi$. Scrivendo $z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon$ con $\epsilon$ **indipendente da $\phi$**:
$$
\nabla_\phi\,\mathbb E_{z\sim q_\phi}[f(z)]=\mathbb E_\epsilon\big[\nabla_\phi f(\mu_\phi+\sigma_\phi\odot\epsilon)\big],\qquad\frac{\partial z}{\partial\mu}=1,\ \ \frac{\partial z}{\partial\sigma}=\epsilon .
$$
L'alternativa è lo **stimatore score-function** $\mathbb E[f(z)\nabla_\phi\log q_\phi(z)]$: non distorto, ma molto più rumoroso.

**Verifica numerica.** $f(z)=z^2$, $\mu=1$, $\sigma=0.5$, $2\cdot10^5$ campioni. Vero: $\partial_\mu=2\mu=2$, $\partial_\sigma=2\sigma=1$.

| Stimatore | $\partial/\partial\mu$ (media, dev. std.) | $\partial/\partial\sigma$ (media, dev. std.) |
|---|---|---|
| riparametrizzazione | $2.0001$ ($1.001$) | $1.0027$ ($2.452$) |
| score-function | $2.0035$ ($4.675$) | $1.0081$ ($9.378$) |

Stessa media, ma la varianza della score-function è $\approx21.8\times$ maggiore per $\partial_\mu$.

![kl](./fig_kl_reparam.svg)

*Figura 10 — KL in forma chiusa contro integrazione numerica; riparametrizzazione contro score-function.*

### 7.7 Le perdite litigano (slide 109–112)

La slide 109: **i termini della perdita combattono tra loro.** La ricostruzione vorrebbe $\Sigma_{z\mid x}=0$ e $\mu_{z\mid x}$ **unico per ogni $x$**, così il decoder ricostruisce deterministicamente; la perdita sul prior vorrebbe $\Sigma_{z\mid x}=I$ e $\mu_{z\mid x}=0$, cioè un'uscita sempre gaussiana unitaria. Le slide 110–112 mostrano lo spazio latente 2D (classi in colore): **solo ricostruzione** (110), **solo KL** (111), **ricostruzione + KL** (112).

![latent](./fig_vae_latent.svg)

*Figura 11 — Tre configurazioni illustrative (3 classi a raggio $r$, dev. std. $s$ in 2D).*

**[Aggiunta] Numeri.** Per tre classi con centri a raggio $r$ e dev. std. $s$: $D_{KL}=\tfrac12\big(r^2+2(s^2-1-2\ln s)\big)$ per campione; «separazione» $=r\sqrt3/s$ (distanza tra centri su $s$); «prior dentro un cluster» = frazione di campioni $z\sim\mathcal N(0,I)$ a distanza $<2s$ da un centro (20 000 campioni).

| Configurazione | $r$ | $s$ | KL medio | separazione | prior dentro un cluster |
|---|---|---|---|---|---|
| solo ricostruzione | 6 | 0.15 | 20.82 | 69.3 | 0.0% |
| solo KL | 0 | 1 | 0 | 0 | 86.2% |
| ricostruzione + KL | 1.3 | 0.55 | 1.343 | 4.09 | 73.1% |

Lettura: **solo ricostruzione** separa perfettamente le classi, ma **nessun** campione del prior cade vicino a un cluster (il decoder non ha mai visto quelle zone: come per l'AE, §6.3). **Solo KL** rispetta il prior (KL $=0$) ma il latente **non contiene informazione** su $x$ (separazione $0$; fenomeno detto *posterior collapse*, non nelle slide). **Insieme**: cluster ben separati ma compatti e sovrapposti vicino all'origine, quindi i campioni del prior cadono su zone addestrate. Per $s=1$, $r=0$ la frazione teorica è $1-e^{-2}=0.8647$.

### 7.8 Campionamento e disentangling (slide 113–114)

**Campionamento (113):** (1) $z\sim\mathcal N(0,I)$; (2) si passa $z$ nel decoder; la slide mostra la media $\mu_{x\mid z}$ come immagine.

**Disentangling (114).** Il prior **diagonale** $p(z)=\prod_j\mathcal N(z_j;0,1)$ rende le dimensioni di $z$ indipendenti; la figura di Kingma e Welling varia $z_1$ (verticale) e $z_2$ (orizzontale) su cifre MNIST: ogni asse cambia un fattore di variazione. «Disentangling factors of variation.»

**[Aggiunta]** La griglia si costruisce con i **quantili gaussiani** $z_j=\Phi^{-1}(u_j)$, $u_j=(j+0.5)/9$: $(-1.593,-0.967,-0.589,-0.282,0,0.282,0.589,0.967,1.593)$, cioè celle equiprobabili per asse. **[Nota]** L'indipendenza del prior non **garantisce** fattori interpretabili (Locatello et al., 2019 mostrano che servono bias induttivi o supervisione).

![dis](./fig_disentangle.svg)

*Figura 12 — Griglia di visita e decoder illustrativo (non addestrato): $z_1\to$ rotazione, $z_2\to$ forma.*

### 7.9 Limiti e collegamenti [Aggiunta]

- **Sfocatura.** Un decoder gaussiano con $\sigma$ fissa produce la **media condizionata** $\mathbb E[x\mid z]$: stesso meccanismo della §2.5.
- **Gap dell'ELBO.** Se $q_\phi$ non è abbastanza espressiva, $\mathrm{ELBO}<\log p_\theta(x)$ e il decoder si adatta al $q$ sbagliato.
- **Collegamento con la nota 7.** La deviazione standard $\sigma_{z\mid x}$ è già una misura di **incertezza** per dato; i *Poincaré VAE* (Mathieu et al., 2019) sostituiscono il prior gaussiano con uno su palla iperbolica per codificare gerarchie.

---

## 8. Riepilogo intermedio (slide 115–119)

| Tema | Riepilogo delle slide |
|---|---|
| Supervisionato / non supervisionato (115) | $(x,y)\to f$; $x\to$ struttura nascosta |
| Discriminativo / generativo (116) | $p(y\mid x)$; $p(x)$; $p(x\mid y)$; la densità è normalizzata |
| Autoregressivi (117) | $p(x)=p(x_1)p(x_2\mid x_1)\cdots$ con RNN o Transformer |
| VAE (118) | encoder $q_\phi$, decoder $p_\theta$, massimizzare l'ELBO |
| Tassonomia (119) | esplicita (trattabile / approssimata) contro implicita (diretta / indiretta) |

---

## 9. Generative Adversarial Networks (slide 120–144)

### 9.1 Dove siamo (slide 121–122)

Gli **autoregressivi** massimizzano direttamente la verosimiglianza dei dati; i **VAE** introducono un latente $z$ e massimizzano un limite inferiore; i **GAN** «rinunciano a modellare $p(x)$» ma permettono di **campionare** da $p(x)$.

### 9.2 Setup (slide 123–127)

Goodfellow et al., NeurIPS 2014. Si hanno dati $x_i\sim p_{data}(x)$ e si vuole campionare da $p_{data}$.

- **Idea (124):** variabile latente $z\sim p(z)$ semplice (es. gaussiana unitaria) passata a una **rete generatrice** $x=G(z)$. Allora $x$ è un campione della distribuzione del generatore $p_G$; **si vuole $p_G=p_{data}$.**
- **Addestramento (125–127):** $G$ converte $z$ in dati finti **ingannando** un **discriminatore** $D$, addestrato a classificare i dati come **veri o finti**; si addestrano $G$ e $D$ **insieme**, sperando che $p_G$ converga a $p_{data}$.

![gan](./fig_gan_setup.svg)

*Figura 13 — Schema $G$–$D$ e tre fasi illustrative ($D^*$ calcolato).*

### 9.3 Obiettivo minimax (slide 128–131)
$$
\min_G\max_D\ V(G,D),\qquad V(G,D)=\mathbb E_{x\sim p_{data}}[\log D(x)]+\mathbb E_{z\sim p(z)}[\log(1-D(G(z)))].
$$
$D(x)=P(x\text{ è vero})$: $D=0\Rightarrow$ finto, $D=1\Rightarrow$ vero (129).

- **$G$ fissato (130):** $D$ vuole $D(x)=1$ sui dati veri e $D(x)=0$ sui finti: massimizza entrambi i termini.
- **$D$ fissato (131):** il primo termine non dipende da $G$; $G$ vuole $D(G(z))=1$, cioè minimizza $\log(1-D(G(z)))$.

**[Aggiunta]** Poiché $G(z)$ ha densità $p_G$, $\mathbb E_z[\log(1-D(G(z)))]=\int p_G(x)\log(1-D(x))\,dx$ e quindi
$$
V(G,D)=\int\big[p_{data}(x)\log D(x)+p_G(x)\log(1-D(x))\big]dx .
$$
$V$ è l'opposto dell'entropia incrociata binaria di $D$ (etichetta 1 per vero, 0 per finto, pesi uguali): massimizzare $V$ rispetto a $D$ è addestrare un classificatore (nota 1).

### 9.4 Addestramento alternato (slide 132–134)

Si addestrano $G$ e $D$ con **aggiornamenti alternati del gradiente**.

**[Nota]** Il corpo del ciclo «While True» (133) è un'immagine; riporto lo schema standard (Goodfellow et al., 2014):

1. *Passo di $D$* (ascesa su $V$): $\phi\leftarrow\phi+\alpha\nabla_\phi\frac1m\sum_{i}\big[\log D(x_i)+\log(1-D(G(z_i)))\big]$;
2. *Passo di $G$* (discesa su $V$): $\theta\leftarrow\theta-\alpha\nabla_\theta\frac1m\sum_i\log(1-D(G(z_i)))$.

**Slide 134:** *non si minimizza nessuna perdita complessiva: non ci sono curve di training da guardare.* Quando $G$ migliora, la perdita di $D$ **sale**: non esiste una quantità che scenda monotonicamente (§9.7).

### 9.5 Saturazione e perdita non saturante (slide 135–137)

**Problema (135–136).** All'inizio $G$ è pessimo e $D$ distingue facilmente vero e finto: $D(G(z))\approx0$. **I gradienti di $G$ sono quasi nulli.**

**Soluzione (137).** $G$ vuole $D(G(z))=1$: si addestra $G$ a minimizzare $-\log D(G(z))$ e $D$ a massimizzare $\log(1-D(G(z)))$ (oltre a $\log D(x)$), «così il generatore ha gradienti forti all'inizio».

**[Aggiunta] Perché.** Sia $a$ il logit di $D$ su $G(z)$, $D=\sigma(a)$. Allora
$$
\frac{\partial}{\partial a}\log(1-\sigma(a))=-\sigma(a)\xrightarrow{a\to-\infty}0,\qquad
\frac{\partial}{\partial a}\big[-\log\sigma(a)\big]=-(1-\sigma(a))\xrightarrow{a\to-\infty}-1 .
$$
Poiché $\partial\mathcal L/\partial\theta=(\partial\mathcal L/\partial a)(\partial a/\partial\theta)$, il fattore $\partial\mathcal L/\partial a$ moltiplica **tutto** il gradiente di $G$.

| logit $a$ | $D=\sigma(a)$ | gradiente saturante | gradiente non saturante | rapporto $(1-D)/D$ |
|---|---|---|---|---|
| $-5$ | $0.0067$ | $-0.0067$ | $-0.9933$ | $148.4=e^5$ |
| $0$ | $0.5$ | $-0.5$ | $-0.5$ | $1$ |
| $3$ | $0.9526$ | $-0.9526$ | $-0.0474$ | $0.05$ |

**[Nota]** Con la perdita non saturante il gioco non è più a somma zero; il punto fisso resta lo stesso ma la dinamica cambia. **[Aggiunta]** Con $D$ ottimo il suo gradiente coincide con quello di $D_{KL}(p_G\Vert p_{data})-2\,\mathrm{JSD}(p_G\Vert p_{data})$ (Arjovsky e Bottou, 2017: risultato noto, non nelle slide).

![sat](./fig_gan_saturation.svg)

*Figura 14 — Perdite e gradienti rispetto al logit: solo quello saturante sparisce per $D(G(z))\approx0$.*

### 9.6 Perché è un buon obiettivo (slide 138–141)

**Slide 139 (proof omitted): il $D$ ottimo.** Per $G$ fissato, $D^*_G(x)=\dfrac{p_{data}(x)}{p_{data}(x)+p_G(x)}$.

*Dimostrazione [Aggiunta].* Come $D$ è una funzione arbitraria, si massimizza l'integrando punto per punto: con $a=p_{data}(x)$, $b=p_G(x)$ si massimizza $f(D)=a\log D+b\log(1-D)$ su $D\in(0,1)$. $f'(D)=\frac aD-\frac b{1-D}=0\Rightarrow D^*=\frac a{a+b}$, e $f''<0$: è un massimo.

**Slide 140: l'obiettivo esterno.** Sostituendo $D^*$, con $m=\tfrac12(p_{data}+p_G)$:
$$
C(G)=\max_DV(G,D)=\mathbb E_{p_{data}}\Big[\log\frac{p_{data}}{2m}\Big]+\mathbb E_{p_G}\Big[\log\frac{p_G}{2m}\Big]
=-\log4+D_{KL}(p_{data}\Vert m)+D_{KL}(p_G\Vert m)=-\log4+2\,\mathrm{JSD}(p_{data}\Vert p_G).
$$
Poiché $\mathrm{JSD}\ge0$ con uguaglianza **se e solo se** $p_G=p_{data}$, $C(G)$ è minimo, $-\log4\approx-1.386$, proprio per $p_G=p_{data}$, dove $D^*=\tfrac12$.

**Slide 141: cautele.** (1) Reti a capacità fissata possono non rappresentare i $D$ e $G$ ottimi; (2) il risultato **non dice nulla** sulla convergenza alla soluzione con dati finiti. **[Aggiunta]** Il teorema riguarda l'obiettivo di popolazione nello spazio delle funzioni.

**Verifica numerica.** $p_{data}=\mathcal N(0,1)$, $p_G=\mathcal N(2,1)$ (quadratura): $D^*(x)=\sigma(-2x+2)$, cioè $D^*(0)=0.881$, $D^*(1)=0.5$, $D^*(2)=0.119$; $\mathrm{JSD}=0.3368$ nat; $V(G,D^*)=-0.7126=-\log4+2\cdot0.3368$ (le due strade coincidono).

| $D$ | $D^*$ | $D=\tfrac12$ | meno ripido $\sigma(-x+1)$ | più ripido $\sigma(-4x+4)$ |
|---|---|---|---|---|
| $V(G,D)$ | $\mathbf{-0.7126}$ | $-1.3863$ | $-0.8137$ | $-0.8643$ |

Nessun altro $D$ supera $D^*$. **JSD in funzione della distanza $\delta$ tra le medie:** $\delta=1$: $0.1114$; $2$: $0.3368$; $4$: $0.6327$; $6$: $0.6893$, che **satura** a $\ln2=0.6931$. **[Aggiunta]** Quando $p_G$ è molto lontana da $p_{data}$ la JSD è quasi piatta e poco informativa per $G$, in linea qualitativa con la slide 136.

![opt](./fig_gan_optimal_d.svg)

*Figura 15 — $D^*$, valore massimo $-\log4+2\,\mathrm{JSD}$ contro $\delta$, confronto tra discriminatori.*

### 9.7 Dinamica: niente curva di loss [Aggiunta]

Gioco bilineare $V(x,y)=xy$, $x$ minimizza, $y$ massimizza; unico equilibrio $(0,0)$.

- **Aggiornamenti simultanei:** $x'=x-\eta y$, $y'=y+\eta x$: la norma si moltiplica per $\sqrt{1+\eta^2}$ a ogni passo. Con $\eta=0.1$ e 100 passi da $(1,0)$ il raggio vale $1.01^{50}=1.6446$: **diverge**.
- **Aggiornamenti alternati:** la mappa ha determinante $1$ e traccia $2-\eta^2<2$: orbita **limitata** (raggio in $[0.976,1.026]$) ma **non converge**.

Né l'una né l'altra scende verso l'equilibrio: è il senso della slide 134. Altri problemi tipici (non nelle slide): *mode collapse*, cioè $G$ copre pochi modi di $p_{data}$.

![dyn](./fig_gan_dynamics.svg)

*Figura 16 — Gioco $V=xy$: aggiornamenti simultanei e alternati.*

### 9.8 DC-GAN (slide 142–143)

$G$ e $D$ sono reti neurali, **di solito CNN**. «I GAN sono caduti in disuso prima che diventassero popolari i ViT.» **DC-GAN** (Radford et al., ICLR 2016) è stata **la prima architettura GAN che ha funzionato su dati non giocattolo**.

Dalla figura (slide 142): $z\in\mathbb R^{100}\to$ *project and reshape* $4\times4\times1024\to$ conv $8\times8\times512\to16\times16\times256\to32\times32\times128\to64\times64\times3$, con filtri $5\times5$ e **stride 2** (convoluzioni trasposte, nota 5 §3.2).

**[Aggiunta] Numeri.** Dimensione dell'uscita $n_{out}=(n-1)s-2p+k+p_{out}$ con $k=5,s=2,p=2,p_{out}=1$: $4\to8\to16\to32\to64$. Pesi: proiezione $100\cdot4\cdot4\cdot1024=1\,638\,400$; conv: $1024\cdot512\cdot25=13\,107\,200$, $512\cdot256\cdot25=3\,276\,800$, $256\cdot128\cdot25=819\,200$, $128\cdot3\cdot25=9\,600$; **totale $18\,851\,200$** (senza bias e normalizzazioni).

**[Nota]** La slide 143 mostra le pagine dei paper GPT-1 (2018) e GPT-2 (2019) con il primo autore evidenziato, lo stesso di DC-GAN; il messaggio implicito (interpretazione mia) è il passaggio dai GAN ai modelli autoregressivi.

![dc](./fig_dcgan.svg)

*Figura 17 — Generatore DC-GAN con dimensioni e numero di parametri.*

### 9.9 Riepilogo dei GAN (slide 144)

Si addestrano insieme generatore e discriminatore con un gioco minimax. **Pro:** formulazione semplice, qualità d'immagine molto buona. **Contro:** nessuna curva di loss da guardare, addestramento instabile, difficili da scalare a modelli e dati grandi. Sono stati i modelli generativi di riferimento **dal 2016 al 2021 circa**.

---

## 10. Chiusura, riepilogo, collegamenti

### 10.1 Formule chiave

| Concetto | Formula |
|---|---|
| Normalizzazione | disc.: $\sum_yp(y\mid x)=1$; gen.: $\int p(x)dx=1$ |
| Bayes | $p(x\mid y)=p(y\mid x)p(x)/p(y)$ |
| MLE | $\arg\max_W\sum_i\log f(x^{(i)},W)=\arg\min_\theta D_{KL}(p_{data}\Vert p_\theta)$ |
| Autoregressivo | $p(x)=\prod_tp(x_t\mid x_{<t})$ |
| Autoencoder | $\min\|x-g_\theta(f_\phi(x))\|^2$ |
| PCA | $z=W^\top x$, $\hat x=Wz$, errore $=\operatorname{tr}\Sigma-\sum_{i\le k}\lambda_i$ |
| Decoder gaussiano | $\log p_\theta(x\mid z)=-\|x-\mu\|^2/(2\sigma^2)+\text{cost}$ |
| Identità dell'ELBO | $\log p_\theta(x)=\mathrm{ELBO}+D_{KL}(q_\phi\Vert p_\theta(z\mid x))$ |
| ELBO | $\mathbb E_q[\log p_\theta(x\mid z)]-D_{KL}(q_\phi(z\mid x)\Vert p(z))$ |
| KL gaussiana | $\tfrac12\sum_j(\mu_j^2+\sigma_j^2-1-\ln\sigma_j^2)$ |
| Riparametrizzazione | $z=\mu+\sigma\odot\epsilon$, $\epsilon\sim\mathcal N(0,I)$ |
| Minimax GAN | $\min_G\max_D\ \mathbb E[\log D(x)]+\mathbb E[\log(1-D(G(z)))]$ |
| $D$ ottimo | $D^*=p_{data}/(p_{data}+p_G)$ |
| Valore ottimo | $C(G)=-\log4+2\,\mathrm{JSD}(p_{data}\Vert p_G)$ |
| Perdita non saturante | $G$ minimizza $-\log D(G(z))$ |

### 10.2 Confronto delle famiglie

| | Autoregressivi | VAE | GAN |
|---|---|---|---|
| Densità | esplicita, esatta | esplicita, approssimata (ELBO) | implicita |
| Obiettivo | verosimiglianza | limite inferiore | minimax |
| Latente | no | sì, $q_\phi(z\mid x)$ | sì, $z$ (senza encoder) |
| Campionamento | lento (sequenziale) | veloce (un passaggio) | veloce (un passaggio) |
| Addestramento | stabile | stabile | instabile, senza curva di loss |
| Punto debole | costo $O(T)$ | campioni sfocati | instabilità, mode collapse |

### 10.3 Quando usare cosa

| Situazione | Scelta | Motivo |
|---|---|---|
| Testo, codice, sequenze | autoregressivo (Transformer) | verosimiglianza esatta, scala bene |
| Serve un latente continuo e interpolabile | VAE | spazio latente regolare per costruzione |
| Serve anche la densità/limite per rilevare outlier | VAE o autoregressivo | calcolano (un limite su) $p(x)$ |
| Campioni nitidi in un passaggio, con budget limitato | GAN (storicamente 2016–2021) | campionamento diretto $x=G(z)$ |
| Ambiguità: molti output per lo stesso input | modello condizionato $p(x\mid y)$ | la regressione $L_2$ restituisce la media |

### 10.4 Collegamenti con le note precedenti

- **Nota 1 (classificazione, softmax, CNN):** la classificazione a 256 classi dei subpixel e la perdita di $D$ sono entropia incrociata; $D$ è un classificatore.
- **Nota 2 (training):** gradient descent/ascent, backprop attraverso il campionamento (riparametrizzazione) e instabilità dell'ottimizzazione.
- **Nota 3 (sequence models):** RNN come modello autoregressivo (slide 49).
- **Nota 4 (Transformer):** self-attention mascherata = regola della catena; costo $O(T^2)$ che motiva i tile (§5).
- **Nota 5 (detection e segmentazione):** la convoluzione trasposta del generatore DC-GAN e la formula $n_{out}=(n-1)s-2p+k+p_{out}$.
- **Nota 6 (SSL):** l'autoencoder è un obiettivo auto-supervisionato di ricostruzione, da confrontare con quelli di tipo joint-embedding.
- **Nota 7 (iperbolica):** $\sigma_{z\mid x}$ come incertezza e VAE con latente su palla di Poincaré (§7.9).

### 10.5 Come si collega tutto

```
Dati x, nessuna etichetta ──► vogliamo p(x) o campionare da p(x)
        │
        ├─ densità esplicita ─► MLE: max Σ log p_θ(x)
        │      ├─ trattabile ──► AUTOREGRESSIVI  p(x)=Π p(x_t|x_<t)   (RNN, Transformer, PixelCNN)
        │      │                      └─ immagini troppo lunghe ──► tile
        │      └─ approssimata ► autoencoder + latente noto ──► VAE
        │                              p(x) intrattabile ─► encoder q ─► ELBO ─► riparametrizzazione
        │
        └─ densità implicita ─► campionare senza calcolare p(x)
               ├─ diretta ─────► GAN: min_G max_D V ─► D* ─► JSD ─► perdita non saturante ─► DC-GAN
               └─ indiretta ───► diffusione (fuori da queste slide)
```

### 10.6 Esercizi (con soluzione)

1. **Log trick.** Per $1000$ fattori pari a $0.1$, quanto vale la log-verosimiglianza e quando va in underflow il prodotto? *Sol.*: $1000\ln0.1=-2302.585$; il prodotto in `float64` è `0.0` da $n=324$.
2. **Catena.** Con la congiunta della §5, calcola $p(x_1{=}1,x_2{=}1,x_3{=}0)$ e $p(x_3{=}1\mid x_1{=}1,x_2{=}0)$. *Sol.*: $0.5\cdot0.7\cdot(1-0.857)=0.05$; $0.10/0.15=0.667$.
3. **Costo dei tile.** Per un'immagine $512\times512\times3$ con tile $16\times16$: token e riduzione delle coppie di attention? *Sol.*: $786\,432$ subpixel contro $32^2=1024$ tile; riduzione $(786432/1024)^2=768^2=589\,824$ (identica a $1024^2$).
4. **KL gaussiana.** $q=\mathcal N((0.5,-1),\operatorname{diag}(0.8^2,0.5^2))$ contro $\mathcal N(0,I)$. *Sol.*: $\tfrac12(0.25+0.64-1-\ln0.64)+\tfrac12(1+0.25-1-\ln0.25)=0.1681+0.8181=0.9863$.
5. **ELBO del modello giocattolo.** Per $x=2$ e $q=\mathcal N(1,0.5^2)$: ELBO e gap? *Sol.*: ricostruzione $-1.8508$, KL $0.8181$, ELBO $-2.6689$; gap $=-2.1771-(-2.6689)=0.4918$, uguale a $D_{KL}(q\Vert\mathcal N(1.2,0.1))=\ln\frac{0.3162}{0.5}+\frac{0.25+0.04}{0.2}-\frac12=0.4919$.
6. **Riparametrizzazione.** $\mu=1$, $\sigma=0.5$, $\epsilon=0.4$, $f(z)=z^2$: $z$ e gradienti campione? *Sol.*: $z=1.2$; $\partial f/\partial\mu=2z=2.4$; $\partial f/\partial\sigma=2z\epsilon=0.96$.
7. **Classificatore contro evidenza.** Nell'esempio gatto/cane, calcola $p(\text{cane}\mid x=0.5)$. *Sol.*: $\sigma(4\cdot0.5)=0.881$.
8. **$D^*$.** Se in un punto $p_{data}=0.3$ e $p_G=0.1$, quanto vale $D^*$? E quanto vale $V$ quando $p_G=p_{data}$? *Sol.*: $0.3/0.4=0.75$; $V=-\log4=-1.386$ con $D^*\equiv\tfrac12$.
9. **Saturazione.** Per $a=-4$ confronta i gradienti. *Sol.*: $D=0.0180$; saturante $-0.0180$, non saturante $-0.9820$; rapporto $e^4=54.6$.
10. **Gioco bilineare.** Con $\eta=0.1$, dopo 50 passi simultanei da $(1,0)$ quanto vale il raggio? *Sol.*: $(1+\eta^2)^{25}=1.01^{25}=1.2824$.
11. **DC-GAN.** Parametri dell'ultimo strato e dimensione dell'uscita partendo da $n=32$. *Sol.*: $128\cdot3\cdot5^2=9600$; $(32-1)\cdot2-4+5+1=64$.

### 10.7 File generati

- `nota8_generative_models.md` — questa nota.
- `genera_figure_generative.py` — script con **tutto** il codice delle figure (17 SVG). Le funzioni `num_*` (sezione 2 dello script) calcolano tutti i numeri citati nella nota (PCA, esempio gatto/cane, MLE, catena, costi, modello lineare-gaussiano, KL, riparametrizzazione, JSD, saturazione, gioco bilineare, parametri del DC-GAN); eseguendolo si riscrivono gli `.svg` nella stessa cartella e si stampano i numeri. Richiede solo `numpy` e `matplotlib`; formule in sintassi LaTeX con font Computer Modern (mathtext).
- `fig_*.svg` — le figure referenziate nel testo: `fig_sup_vs_unsup`, `fig_disc_vs_gen`, `fig_ambiguity`, `fig_taxonomy`, `fig_mle`, `fig_autoregressive`, `fig_autoencoder_pca`, `fig_vae_architecture`, `fig_elbo`, `fig_kl_reparam`, `fig_vae_latent`, `fig_disentangle`, `fig_gan_setup`, `fig_gan_saturation`, `fig_gan_optimal_d`, `fig_gan_dynamics`, `fig_dcgan`.
