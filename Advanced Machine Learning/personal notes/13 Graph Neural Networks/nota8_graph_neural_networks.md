# Formalizzazione matematica (8): Graph Neural Networks, GCN, GAT e STS-GCN

> **Fonte**: slide `14_AML_GCN.pdf` (*Advanced Machine Learning and Computer Vision*, Prof. Fabio Galasso, 30 novembre 2026, 64 slide). I riferimenti «slide N» sono i **numeri di pagina del PDF** (i numeri stampati in basso sulle slide di Leskovec e sulle ultime slide differiscono di qualche unità).
>
> **Convenzione di marcatura**: tutto ciò che è presente nelle slide è riportato senza etichetta; i passaggi aggiunti per rendere completa la formalizzazione sono marcati **[Aggiunta]**, i chiarimenti e le avvertenze **[Nota]**.

## Contenuto / Scopo

| Parte | Argomento | Slide |
|---|---|---|
| 1 | Casi di studio: forecasting autoregressivo (sforzo di taglio, traiettorie, pose) | 2–9 |
| 2 | Dati su grafo: perché non bastano array 1D/2D; setup e notazione | 10–14 |
| 3 | Da CNN a GNN: il grafo di computazione | 15–20 |
| 4 | Aggregazione dei vicini: l'encoder profondo | 21–25 |
| 5 | Forma matriciale e GCN classica | 26–28 |
| 6 | Addestramento di una GNN | 29 |
| 7 | Graph Attention Networks | 30–35 |
| 8 | Il layer GNN in pratica e come impilarlo | 36–38 |
| 9 | Receptive field e over-smoothing | 39–43 |
| 10 | Espressività di GNN poco profonde | 44–45 |
| 11 | Skip connections e jumping knowledge | 46–50 |
| 12 | Caso di studio: pose forecasting con STS-GCN | 51–62 |
| 13 | Chiusura: messaggi, formule, collegamenti, esercizi | 63–64 |

**Scopo**: dare a ogni elemento (grafo, layer di aggregazione, attenzione, over-smoothing, STS-GCN) la sua formulazione completa, e verificare i punti critici con esperimenti numerici dello script delle figure (equivarianza alle permutazioni, gradienti contro differenze finite, spettro della matrice di propagazione, ricostruzione dei parametri della tabella di slide 64, ecc.).

---

## 0. Convenzioni e notazione

Vettori **colonna** (come nelle note 3–7). Nelle slide le matrici di embedding hanno i nodi sulle **righe** ($H=[h_1\dots h_n]^\top$, slide 27): si adotta questa convenzione.

| Simbolo | Significato | Nota di disambiguazione |
|---|---|---|
| $G=(\mathcal V,\mathcal E)$, $n=\lvert\mathcal V\rvert$ | grafo, insieme dei nodi, numero di nodi | nelle sezioni 2–11; nella sez. 12 $V$ è il numero di **giunti** |
| $A\in\{0,1\}^{n\times n}$ | matrice di adiacenza (binaria; qui simmetrica) | **non è la matrice di attention della nota 4** |
| $N(v)$, $d_v=\lvert N(v)\rvert$ | vicini e grado di $v$ | |
| $D=\mathrm{diag}(d_1,\dots,d_n)$ | matrice dei gradi | |
| $\tilde A=D^{-1}A$ | adiacenza normalizzata per riga (slide 26–27) | |
| $A'=A+I$, $D'$, $\tilde A'=D'^{-1}A'$ | con self-loop (slide 28); $D'$ è il grado di $A'$ | **[Nota]** la slide 28 scrive $D$ anche per $\tilde A'$: va letto come grado di $A'$ |
| $\hat A=D'^{-1/2}A'D'^{-1/2}$ | normalizzazione simmetrica di Kipf–Welling | non è nelle slide **[Aggiunta]** |
| $x_v\in\mathbb R^m$, $X\in\mathbb R^{n\times m}$ | feature dei nodi | **[Nota]** la slide 14 scrive $X\in\mathbb R^{m\times\lvert V\rvert}$ (nodi sulle colonne) |
| $h_v^{(l)}$, $H^{(l)}\in\mathbb R^{n\times d_l}$ | embedding del nodo $v$ al layer $l$ | **non è lo stato nascosto della nota 3 né l'embedding iperbolico della nota 7** |
| $z_v=h_v^{(L)}$ | embedding finale dopo $L$ layer | |
| $W_l,\,B_l\in\mathbb R^{d_{l+1}\times d_l}$ | pesi di aggregazione e di trasformazione di sé | |
| $\sigma$ | non linearità (es. ReLU) | |
| $e_{vu},\ \alpha_{vu}$ | punteggio di attenzione e peso normalizzato di $u$ per $v$ | |
| $L$ | numero di layer = raggio del receptive field | le slide 40 e 43 usano $K$; qui $K$ è il numero di frame **futuri** (sez. 12) |
| $\lambda_i$, $\pi$ | autovalori di $\hat A$ e distribuzione stazionaria di $\tilde A'$ | $\lambda$ non è il coefficiente EMA della nota 6 né il fattore conforme della nota 7 |
| $\rho(H)$ | disaccordo relativo fra i nodi (sez. 9) | |
| $T,\ V,\ K$ | frame osservati, giunti, frame futuri | sez. 12 |
| $x_{vt}\in\mathbb R^3$ | posizione 3D del giunto $v$ al frame $t$ | |
| $\mathcal H^{(l)}\in\mathbb R^{VT\times C^{(l)}}$ | embedding spazio-temporali (slide 60) | calligrafico come nella slide; **non è l'iperboloide $\mathcal H^n$ della nota 7** |
| $A^{st},A^s,A^t$ | adiacenza spazio-temporale e suoi fattori | |
| $\mathcal L$ | loss | calligrafica come nelle note 3, 5, 6, 7 |

---

## 1. Casi di studio: forecasting autoregressivo (slide 2–9)

### 1.1 Sforzo di taglio per la previsione dei terremoti (slide 2)

Date le misure di sforzo $s_t,s_{t-1},\dots,s_{t-p}$, si prevede $s_{t+1},\dots,s_{t+n}$ **e oltre**. Un modello $f_\theta$ predice un passo; per orizzonti lunghi le predizioni rientrano come ingressi (*rollout* autoregressivo):

$$
\hat s_{t+k}=f_\theta\big(\tilde s_{t+k-p-1:\,t+k-1}\big),\qquad
\tilde s_\tau=\begin{cases}s_\tau&\tau\le t\ \ (\text{dato})\\ \hat s_\tau&\tau>t\ \ (\text{predetto})\end{cases}
\qquad
\mathcal L=\frac1n\sum_{k=1}^{n}\big\|\hat s_{t+k}-s_{t+k}\big\|^2 .
$$

I vantaggi indicati dalla slide: è **autosupervisionato** (il bersaglio è il futuro della stessa serie, nessuna etichetta), evita l'ambiguità delle etichette e il *supervision collapse* (cfr. CrossTransformers, NeurIPS'20, come nella nota 6) e **prevede oltre il prossimo evento di scarica** (nella figura della slide: dopo il primo calo di sforzo).

![autoregressivo](./fig_autoregressive.svg)

*Figura 1 — Serie stick-slip sintetica, AR($p=60$) ai minimi quadrati; sinistra: rollout; destra: errore contro orizzonte.*

**[Aggiunta] Accumulo dell'errore.** Se il modello è $s_{t+1}=\hat a\,s_t$ con $\hat a=a+\varepsilon$ ($a$ vero), allora

$$
\hat s_{t+k}-s_{t+k}=(\hat a^{k}-a^{k})\,s_t=\varepsilon\Big(\sum_{j=0}^{k-1}\hat a^{\,j}a^{\,k-1-j}\Big)s_t\ \approx\ k\,a^{k-1}\varepsilon\,s_t ,
$$

(la somma ha $k$ termini, ciascuno $\approx a^{k-1}$). Per $|a|\approx1$ l'errore cresce **linearmente** con $k$, per $|a|>1$ esponenzialmente; per $|a|<1$ resta limitato. **Numeri dello script** (serie sintetica, rumore $0.01$ MPa, $p=60$, addestramento sui primi 1500 passi): errore RMSE a un passo con storia vera $0.0197$; a orizzonte $k=1,\,10,\,50,\,100$ il rollout dà $0.0207,\ 0.0304,\ 0.0313,\ 0.0338$ MPa (cresce del 60% e poi satura), contro $0.0373,\ 0.0802,\ 0.0499,\ 0.0541$ della baseline «ripeti l'ultimo valore».

### 1.2 Traiettorie di persone (slide 3–6)

Dalle posizioni passate di ogni persona si prevedono quelle future (slide 3).

**Social LSTM** (Alahi et al., CVPR'16, slide 4): ogni individuo ha un proprio LSTM ed è influenzato dalle persone vicine. **[Aggiunta]** Nel modello originale lo stato dei vicini entra tramite un *social tensor* $H_i^t(m,n,:)=\sum_{j\in N_i}\mathbb 1_{mn}[x_j^t-x_i^t]\,h_j^{t-1}$ (somma degli stati nascosti dei vicini nella cella $(m,n)$ attorno a $i$): è già una **aggregazione sui vicini**, cioè un passaggio di messaggi (sez. 4).

**Transformer per traiettorie** (ICPR'20, PR'23, slide 5): un Transformer per ogni persona; gli ingressi sono le posizioni $(x_{-7},y_{-7}),\dots,(x_0,y_0)$ (8 frame osservati), le uscite $(x_1,y_1),\dots,(x_{12},y_{12})$ (12 frame futuri), con embedding e codifica posizionale (nota 4).

**Risultati (slide 6).** TrajNet: il Transformer è **#2 in assoluto** e **#1 fra i metodi non sociali**, l'LSTM solo #34. Sulle righe della tabella la colonna *Avg* è la media di FAD e MAD: **[Aggiunta]** $\text{Avg}=(\text{FAD}+\text{MAD})/2$ (es. TF: $(1.197+0.356)/2=0.7765\to0.776$), con scarto massimo $0.002$ su tutte le 11 righe (arrotondamenti). ETH+UCY: errori *a/b* (verosimilmente ADE/FDE: errore medio e finale **[Nota]**, la slide non li nomina) in metri; nella variante **multimodale** (20 futuri possibili) $TF_q$ ha media $0.31/0.55$.

![traiettorie](./fig_trajectory_results.svg)

*Figura 2 — Dati copiati dalla slide 6.*

### 1.3 Pose forecasting e collaborazione uomo–robot (slide 7–9)

Prevedere le pose future serve alla **cooperazione uomo-robot in spazi condivisi**: *Power and Force Limiting* (Matthias et al., ISR'16); i compagni di squadra considerano le conseguenze delle proprie azioni sugli altri mantenendo **modelli mentali** del compito e delle capacità dell'altro (Shah et al., ACM-HRI'11). La formalizzazione del problema è in sez. 12.1.

---

## 2. Dati su grafo (slide 10–14)

### 2.1 Quando array 1D e 2D non bastano (slide 10–11)

Una serie (sforzo di taglio) è un grafo-**catena** (un nodo per istante, archi fra istanti consecutivi); una griglia di posizioni è un grafo-**reticolo**; ma uno scheletro o una folla sono grafi generali: **nessun ordine fisso dei nodi né punto di riferimento**, spesso **dinamici** e con feature **multimodali** (slide 11).

**[Aggiunta] Equivarianza alle permutazioni.** Una funzione sui nodi di un grafo non deve dipendere da come si numerano. Con $P$ matrice di permutazione:

$$
f(PAP^\top,\,PX)=P\,f(A,X)\quad\text{(equivarianza, per nodi)},\qquad
f(PAP^\top,\,PX)=f(A,X)\quad\text{(invarianza, per il grafo intero)}.
$$

Un layer GCN la soddisfa: $\tilde A'$ del grafo permutato è $P\tilde A'P^\top$ e quindi $(P\tilde A'P^\top)(PH)W^\top=P(\tilde A'HW^\top)$, mentre $\sigma$ agisce elemento per elemento. Numericamente: errore massimo $1.1\cdot10^{-16}$. Una CNN invece è equivariante alle **traslazioni**, non alle permutazioni: nella griglia l'ordine è significativo.

### 2.2 Setup (slide 14)

Grafo $G$; $\mathcal V$ insieme dei nodi; $A$ adiacenza binaria; $X$ feature; $v\in\mathcal V$, $N(v)=\{u:A_{vu}=1\}$, $d_v=\sum_uA_{vu}$. Feature di esempio: social network (profilo, immagine), reti biologiche (espressione genica, funzione), **moto umano (coordinate dei giunti o delle persone nella folla)**.

---

## 3. Da CNN a GNN (slide 15–20)

### 3.1 Convoluzione come passaggio di messaggi (slide 15)

Un layer CNN con filtro $3\times3$ calcola, per un pixel $v$ con vicini $v+\delta$:

$$
h_v'=\sigma\Big(\sum_{\delta\in\{-1,0,1\}^2}W_\delta\,h_{v+\delta}\Big)\qquad(9\ \text{matrici distinte}).
$$

Idea della slide: **trasforma i messaggi** $h_i$ dei vicini ($W_ih_i$) e **sommali** ($\sum_iW_ih_i$). Nel grafo non esiste una posizione relativa canonica, quindi $W_\delta$ non può dipendere dal vicino: si usa lo **stesso** $W$ per tutti i vicini (e, a parte, la trasformazione del nodo stesso, la freccia arancione della slide). Parametri per layer, con $d$ canali in ingresso e $d'$ in uscita: CNN $3\times3$: $9dd'$; GNN: $2dd'$ ($W$ e $B$), oppure $dd'$ con $B=W$ (sez. 5.4). La somma è invariante all'ordine dei vicini.

![cnn](./fig_cnn_to_gnn.svg)

*Figura 3 — Finestra $3\times3$ con 9 pesi contro vicini con un solo peso.*

### 3.2 Il grafo di computazione (slide 16–19)

[Kipf & Welling, ICLR 2017]: **l'intorno di un nodo definisce un grafo di computazione**; si impara a propagare l'informazione per calcolare le feature. Per il nodo bersaglio $v$ (slide 17) l'albero ha come radice $v$, come figli i suoi vicini, come nipoti i vicini dei vicini, ecc. Ogni nodo ha il proprio albero (slide 19), ma tutti usano gli **stessi** pesi (le scatole).

**[Aggiunta] Dimensione dell'albero.** I nodi a profondità $k$ sono i cammini di lunghezza $k$ che partono da $v$, cioè $(A^k\mathbf 1)_v$:

$$
|{\rm albero}_L(v)|=\sum_{k=0}^{L}(A^{k}\mathbf 1)_v .
$$

Nel grafo giocattolo delle slide (archi $AB,AC,AD,BC,CE,CF,EF$; gradi $3,2,4,1,2,2$) per $A$ con $L=2$: $(A\mathbf1)_A=3$, $(A^2\mathbf1)_A=d_B+d_C+d_D=2+4+1=7$, totale $1+3+7=11$ (i nodi dell'albero della slide 17). Dallo script, dimensioni per $L=1,2,3$:

| nodo | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| $L=1$ | 4 | 3 | 5 | 2 | 3 | 3 |
| $L=2$ | 11 | 10 | 14 | 5 | 9 | 9 |
| $L=3$ | 30 | 26 | 40 | 12 | 24 | 24 |

L'albero è lo **srotolamento** del grafo, non un suo sottografo: i nodi si ripetono (in quello di $A$ compare $A$ stesso tre volte alla profondità 2).

![alberi](./fig_computation_graph.svg)

*Figura 4 — Grafo giocattolo, albero di computazione di $A$ e dimensioni al variare di $L$.*

### 3.3 Modello di profondità arbitraria (slide 20)

Il layer-0 è $h_u^{(0)}=x_u$; il layer-$k$ riceve informazione dai nodi a $k$ hop. **[Aggiunta] Enunciato preciso.** Se ogni layer contiene il termine di sé $B_lh_v^{(l)}$ (o un self-loop), $h_v^{(k)}$ è funzione **solo** di $\{x_u:\ \mathrm{dist}(u,v)\le k\}$. *Dimostrazione per induzione*: per $k=0$ vale; $h_v^{(k+1)}$ dipende da $h_v^{(k)}$ e da $h_u^{(k)}$, $u\in N(v)$, che a loro volta dipendono dai nodi a distanza $\le k$ da $v$ o da $u$, cioè $\le k+1$ da $v$. $\square$ (La slide dice «$K$ hop away»; senza self-term sarebbe «cammini di lunghezza esattamente $k$».)

---

## 4. Aggregazione dei vicini: l'encoder profondo (slide 21–25)

### 4.1 Cosa c'è nella scatola (slide 21–22)

Le diverse GNN si distinguono per **come aggregano** l'informazione fra i layer. In forma generale **[Aggiunta]**:

$$
h_v^{(l+1)}=\mathrm{UPDATE}\Big(h_v^{(l)},\ \mathrm{AGG}\big(\{h_u^{(l)}:u\in N(v)\}\big)\Big),
$$

con AGG **funzione di insieme** (invariante all'ordine dei vicini). Approccio base (slide 22): **(1) media** i messaggi dei vicini, **(2) applica una rete neurale**.

### 4.2 Formula (slide 23, 25)

$$
\boxed{\ h_v^{(0)}=x_v,\qquad
h_v^{(l+1)}=\sigma\Big(W_l\!\!\sum_{u\in N(v)}\frac{h_u^{(l)}}{|N(v)|}+B_l\,h_v^{(l)}\Big),\ \ l=0,\dots,L-1,\qquad z_v=h_v^{(L)}\ }
$$

$W_l$: pesi per l'aggregazione dei vicini; $B_l$: pesi per la trasformazione del vettore di sé; sono le **matrici addestrabili**. Il numero di parametri $\sum_l2d_ld_{l+1}$ **non dipende da $n$** né dalla struttura del grafo: lo stesso modello si applica a grafi diversi (capacità *induttiva*). La divisione per $|N(v)|$ evita che la scala dei messaggi cresca con il grado.

**Esempio numerico.** Sul grafo giocattolo con $x=(1,2,3,4,5,6)$ per $A,\dots,F$ ($d=1$, $W=B=1$, $\sigma=\mathrm{id}$): $h_A=\frac{2+3+4}3+1=4$, $h_B=\frac{1+3}2+2=4$, $h_C=\frac{1+2+5+6}4+3=6.5$, $h_D=1+4=5$, $h_E=\frac{3+6}2+5=9.5$, $h_F=\frac{3+5}2+6=10$ (calcolo dello script: $(4,4,6.5,5,9.5,10)$).

---

## 5. Forma matriciale e GCN classica (slide 26–28)

### 5.1 L'aggregazione come prodotto di matrici (slide 26)

Con $H^{(l)}=[h_1^{(l)}\dots h_n^{(l)}]^\top$: $(AH)_{vj}=\sum_uA_{vu}H_{uj}=\sum_{u\in N(v)}H_{uj}$, cioè la riga $v$ di $AH$ è la **somma** dei vicini. Poiché $D^{-1}$ è diagonale con $D^{-1}_{vv}=1/|N(v)|$,

$$
\sum_{u\in N(v)}\frac{h_u^{(l)}}{|N(v)|}\ \Longleftrightarrow\ H^{(l+1)}_{\rm agg}=D^{-1}AH^{(l)} .
$$

**[Nota]** La slide scrive $h_u^{(l-1)}$ a sinistra e $H^{(l)}$ a destra: è uno scorrimento di indice, la relazione vale a pari layer.

### 5.2 Il layer in forma matriciale (slide 27)

Trasponendo $h_v'=\sigma(Wa_v+Bh_v)$ per ottenere vettori-riga ($(Wa)^\top=a^\top W^\top$):

$$
\boxed{\ H^{(l+1)}=\sigma\big(\tilde A\,H^{(l)}W_l^\top+H^{(l)}B_l^\top\big),\qquad\tilde A=D^{-1}A\ }
$$

(rosso nella slide: aggregazione; blu: trasformazione di sé). Dimensioni: $\tilde A\in\mathbb R^{n\times n}$, $H^{(l)}\in\mathbb R^{n\times d_l}$, $W_l\in\mathbb R^{d_{l+1}\times d_l}$. Poiché $A$ è **sparsa** ($|\mathcal E|$ elementi non nulli) il costo è $O(|\mathcal E|\,d_l)$ e la memoria $O(n+|\mathcal E|)$ invece di $O(n^2)$. **[Nota]** non tutte le GNN si scrivono così: con aggregazioni complesse (max, LSTM) non esiste una matrice fissa; per l'attenzione la matrice esiste ma dipende dai dati (sez. 7).

**Proprietà [Aggiunta].** $\tilde A\mathbf 1=\mathbf 1$ (ogni riga somma a 1): $\tilde A$ è una matrice **stocastica per righe**, cioè la matrice di transizione della passeggiata casuale sul grafo. I suoi autovalori stanno in $[-1,1]$.

### 5.3 Condividere i pesi e aggiungere i self-loop (slide 28)

Con $B_l=W_l$: $H^{(l+1)}=\sigma\big((\tilde A+I)HW^\top\big)$; ponendo $A'=A+I$ si impara il peso del self-loop insieme agli altri o si limita il numero di parametri. **Normalizzando** si ottiene la **forma classica della GCN**:

$$
\boxed{\ H^{(l+1)}=\sigma\big(\tilde A'H^{(l)}W_l^\top\big),\qquad \tilde A'=D'^{-1}A'\ }\qquad\Longleftrightarrow\qquad h_v'=\sigma\Big(W\frac1{d_v+1}\sum_{u\in N(v)\cup\{v\}}h_u\Big).
$$

**[Nota]** $\tilde A'=D'^{-1}(A+I)$ **non coincide** con $D^{-1}A+I$: è una **rinormalizzazione** (media su $N(v)\cup\{v\}$, con peso di sé $1/(d_v+1)$, anziché somma di una media più un termine di sé di peso 1).

**[Aggiunta] Versione simmetrica di Kipf & Welling.** $H^{(l+1)}=\sigma(\hat AH^{(l)}W^{(l)})$ con $\hat A=D'^{-1/2}A'D'^{-1/2}$, cioè $h_v'=\sigma\big(W\sum_{u}h_u/\sqrt{(d_v+1)(d_u+1)}\big)$. Le due versioni sono **simili**: $D'^{-1}A'=D'^{-1/2}\,\hat A\,D'^{1/2}$, quindi hanno gli stessi autovalori.

Grafo giocattolo: riga $A$ di $\tilde A'$ = $(\frac14,\frac14,\frac14,\frac14,0,0)$ (peso $1/(d_A+1)=1/4$ su $A,B,C,D$); $\hat A_{AB}=1/\sqrt{4\cdot3}=0.2887$; spettro di $\tilde A'$: $1,\ 0.762,\ 0.454,\ 0,\ -0.093,\ -0.172$. Con $x=(1,\dots,6)$: $\tilde A'x=(2.5,\,2,\,3.4,\,2.5,\,4.67,\,4.67)$ e $\hat Ax=(2.91,\,1.73,\,4.18,\,2.35,\,4.44,\,4.44)$.

![matrici](./fig_gcn_matrix.svg)

*Figura 5 — $A$, $\tilde A$, $A'$, $\tilde A'$, $\hat A$ sul grafo giocattolo, ed esempio numerico.*

---

## 6. Addestramento di una GNN (slide 29)

L'embedding $z_v$ è funzione del grafo di ingresso, $\Theta=\{W_l,B_l\}$ i parametri.

**Setting supervisionato:** $\min_\Theta\mathcal L(y,f(z_v))$, con $y$ etichetta del nodo; $\mathcal L$ è L2 se $y$ è reale, **cross-entropy** se categorica (nota 1, sez. 5). **[Aggiunta]** Con testa softmax $f(z)=\mathrm{softmax}(W_oz+b_o)$ e $S\subseteq\mathcal V$ nodi etichettati: $\mathcal L=-\frac1{|S|}\sum_{v\in S}\log p_{y_v}$. È semi-supervisionato: la perdita usa solo i nodi in $S$, ma la propagazione attraversa tutto il grafo.

**[Aggiunta] Backprop attraverso un layer.** Sia $Z=\tilde A'HW^\top$, $H'=\sigma(Z)$ e $G=\partial\mathcal L/\partial H'$. Per la regola della catena e la nota 1 (sez. 9.7):

$$
G_Z=G\odot\sigma'(Z),\qquad
\frac{\partial\mathcal L}{\partial W}=G_Z^\top(\tilde A'H),\qquad
\frac{\partial\mathcal L}{\partial H}=\tilde A'^{\top}G_Z\,W .
$$

(dimensioni: $[d'\times n][n\times d]$ e $[n\times n][n\times d'][d'\times d]$). Il gradiente si propaga lungo il grafo **trasposto**. Controllo numerico con $\sigma=\tanh$ sul grafo giocattolo: errore relativo massimo contro le differenze finite centrali $5.1\cdot10^{-9}$.

**Setting non supervisionato:** nessuna etichetta, **la struttura del grafo è la supervisione**. **[Aggiunta]** Esempio tipico: ricostruzione degli archi con campionamento di non-archi, $\mathcal L=-\sum_{(u,v)\in\mathcal E}\log\sigma(z_u^\top z_v)-\sum_{(u,v')\notin\mathcal E}\log\big(1-\sigma(z_u^\top z_{v'})\big)$.

---

## 7. Graph Attention Networks (slide 30–35)

### 7.1 Obiettivo (slide 30)

Si possono **imparare** i fattori $\alpha_{vu}$ invece di fissarli a $1/|N(v)|$? Obiettivo: importanza **arbitraria** ai vicini di ciascun nodo. Idea: ogni nodo **fa attenzione** ai messaggi dei vicini (Veličković et al., ICLR 2018; Vaswani et al., NIPS 2017).

### 7.2 Meccanismo (slide 31–32)

$$
e_{vu}=a\big(W^{(l)}h_u^{(l-1)},\,W^{(l)}h_v^{(l-1)}\big),\qquad
\alpha_{vu}=\frac{\exp(e_{vu})}{\sum_{k\in N(v)}\exp(e_{vk})},\qquad
h_v^{(l)}=\sigma\Big(\sum_{u\in N(v)}\alpha_{vu}\,W^{(l)}h_u^{(l-1)}\Big).
$$

$e_{vu}$ indica l'importanza del messaggio di $u$ per $v$; la softmax garantisce $\alpha_{vu}>0$ e $\sum_u\alpha_{vu}=1$: ogni aggiornamento è una **combinazione convessa**. La media della GCN è il caso $\alpha_{vu}=1/|N(v)|$. **[Nota]** nel GAT originale $N(v)$ include $v$ stesso.

**Esempio (slide 32).** Con $e_{AB}=1,\ e_{AC}=2,\ e_{AD}=0$: $\alpha=\frac{(e^1,e^2,1)}{e+e^2+1}=(0.2447,\ 0.6652,\ 0.0900)$, e $h_A=\sigma(\alpha_{AB}Wh_B+\alpha_{AC}Wh_C+\alpha_{AD}Wh_D)$.

### 7.3 La forma di $a$ (slide 33)

L'approccio è agnostico rispetto ad $a$; un esempio è uno strato lineare sulla concatenazione, i cui parametri si addestrano **insieme** a $W^{(l)}$ end-to-end:

$$
e_{vu}=\mathrm{Linear}\big(\mathrm{Concat}(Wh_v,Wh_u)\big)=a_1^\top Wh_v+a_2^\top Wh_u ,\qquad a=[a_1;a_2]\in\mathbb R^{2d'} .
$$

(GAT originale aggiunge una LeakyReLU: $e_{vu}=\mathrm{LeakyReLU}(\cdot)$, usata nello script.)

**[Aggiunta] Attenzione statica.** Il termine $a_1^\top Wh_v$ è **costante in $u$**: nella softmax su $u$ si semplifica. Senza la LeakyReLU, $\alpha_{vu}=\mathrm{softmax}_u(a_2^\top Wh_u)$ non dipende da $v$. Con la LeakyReLU, funzione **strettamente crescente**, l'**ordinamento** dei vicini per $e_{vu}$ è ancora quello di $a_2^\top Wh_u$ per **ogni** $v$: tutti i nodi classificano i vicini allo stesso modo (*attenzione statica*, Brody et al., ICLR 2022). Il rimedio (GATv2) è applicare la non linearità **prima** dello strato lineare: $e_{vu}=a^\top\mathrm{LeakyReLU}(W_lh_v+W_rh_u)$. Verifica sul grafo casuale ($n=80$, 509 confronti fra coppie di vicini comuni a due nodi): frazione di confronti ordinati allo stesso modo **GAT $=1.000$**, **GATv2 $=0.841$**.

### 7.4 Multi-head attention (slide 34)

Per stabilizzare l'apprendimento si creano più punteggi di attenzione, ciascuno con parametri diversi, e le uscite si aggregano:

$$
h_v^{(l)}[r]=\sigma\Big(\sum_{u\in N(v)}\alpha_{vu}^{r}\,W_r^{(l)}h_u^{(l-1)}\Big),\ r=1,\dots,R;\qquad
h_v^{(l)}=\mathrm{AGG}\big(h_v^{(l)}[1],\dots,h_v^{(l)}[R]\big)
$$

con AGG concatenazione (dimensione $Rd'$) o somma/media. **[Nota]** la slide scrive la stessa $W^{(l)}$ per tutte le teste, ma il testo dice «each replica with a different set of parameters»: nel GAT originale ogni testa ha la propria $W_r$.

![gat](./fig_gat.svg)

*Figura 6 — Pesi $\alpha$ sul nodo $A$; attenzione statica contro dinamica; matrice $\alpha$ sul grafo giocattolo.*

### 7.5 Benefici (slide 35)

**Importanza diversa per ogni vicino** (implicita); **efficiente nel calcolo**: i coefficienti si calcolano in parallelo su tutti gli archi, l'aggregazione in parallelo su tutti i nodi; **efficiente in memoria**: operazioni sparse con $O(n+|\mathcal E|)$ elementi; **numero di parametri fisso** (per testa $d'd+2d'$, indipendente dal grafo); **locale** (solo i vicini); **induttivo** (meccanismo condiviso sugli archi, non dipende dalla struttura globale). **[Aggiunta]** GAT è la self-attention della nota 4 **mascherata dall'adiacenza**: sul grafo completo si riottiene l'attenzione dei Transformer.

---

## 8. Il layer GNN in pratica e come impilarlo (slide 36–38)

I layer classici sono un buon punto di partenza, ma di solito si guadagna con un **layer generale** (You, Ying, Leskovec, NeurIPS 2020): **Transformation** = Linear → BatchNorm → Dropout → Activation → Attention; poi **Aggregation**. **[Aggiunta]** In forma di messaggi:

$$
m_{u\to v}^{(l)}=\alpha_{vu}\ \mathrm{Dropout}\Big(\sigma\big(\mathrm{BN}(W^{(l)}h_u^{(l-1)})\big)\Big),\qquad h_v^{(l)}=\sum_{u\in N(v)}m_{u\to v}^{(l)}
$$

(BatchNorm e Dropout come nella nota 2, sez. 5 e 7). Collegare i layer (slide 37–38): il modo standard è **impilarli in sequenza**, $h_v^{(0)}=x_v\to h_v^{(1)}\to\dots\to h_v^{(L)}$; sono possibili **skip connection** (sez. 11).

![layer](./fig_gnn_layer.svg)

*Figura 7 — Anatomia del layer, pila con pre/post-processing e skip, forma generale dei messaggi.*

---

## 9. Receptive field e over-smoothing (slide 39–43)

### 9.1 Receptive field (slide 40–41)

Il **receptive field** di un nodo è l'insieme dei nodi che ne determinano l'embedding; in una GNN a $L$ layer è la **palla di raggio $L$** $R_L(v)=\{u:\mathrm{dist}(u,v)\le L\}$ (sez. 3.3). Se $L\ge$ diametro (grafo connesso) $R_L(v)=\mathcal V$ per ogni $v$. L'**overlap** $|R_L(u)\cap R_L(v)|$ cresce in fretta (slide 41: 1-hop un solo nodo, 2-hop circa 20, 3-hop quasi tutti).

**Numeri dello script** (grafo di Erdős–Rényi connesso, $n=80$, 213 archi, diametro 6, seme fisso): frazione media $|R_L|/n$ per $L=0,\dots,6$: $0.013,\ 0.079,\ 0.353,\ 0.808,\ 0.975,\ 0.998,\ 1$; overlap medio sulle coppie: $0,\ 0.006,\ 0.137,\ 0.676,\ 0.954,\ 0.997,\ 1$ (frazione di $n$). Per una coppia a distanza 2 con un solo vicino comune: overlap $1,\,9,\,54$ nodi a 1, 2, 3 hop (di 80).

![rf](./fig_receptive_field.svg)

*Figura 8 — Receptive field e sovrapposizione.*

### 9.2 Over-smoothing (slide 39, 42)

Problema: con molti layer **tutti gli embedding convergono allo stesso valore**, mentre servono per distinguere i nodi. Spiegazione della slide: molti layer $\to$ receptive field molto sovrapposti $\to$ embedding molto simili.

**[Aggiunta] Dimostrazione nel caso lineare.** Con $\sigma=\mathrm{id}$ e $W=I$: $H^{(L)}=\tilde A'^{L}X$. Per un grafo connesso con self-loop, $\tilde A'$ è la matrice di transizione di una catena di Markov **irriducibile e aperiodica** (i self-loop eliminano la periodicità). Sia $S=\sum_ud'_u$ e $\pi_v=d'_v/S$. Allora $\pi^\top\tilde A'=\pi^\top$:

$$
(\pi^\top\tilde A')_u=\sum_v\frac{d'_v}{S}\frac{A'_{vu}}{d'_v}=\frac1S\sum_vA'_{vu}=\frac{d'_u}{S}=\pi_u .
$$

$\hat A$ è simmetrica con autovalori $1=\lambda_1>\lambda_2\ge\dots\ge\lambda_n>-1$ (strettamente fra $-1$ e $1$ perché il grafo è connesso e non bipartito), e $\tilde A'=D'^{-1/2}\hat AD'^{1/2}$, perciò

$$
\tilde A'^{L}=\mathbf 1\pi^\top+O(\lambda_*^{L}),\quad \lambda_*=\max(|\lambda_2|,|\lambda_n|)
\quad\Longrightarrow\quad H^{(L)}\ \xrightarrow{L\to\infty}\ \mathbf 1\,(\pi^\top X):
$$

**tutte le righe diventano uguali**, che è l'enunciato della slide. La velocità è geometrica: servono circa $\ln 100/\ln(1/\lambda_*)$ layer per ridurre il disaccordo di un fattore 100.

*Grafo giocattolo* con $x=(1,\dots,6)$: $\pi=(0.20,0.15,0.25,0.10,0.15,0.15)$, limite $\pi^\top x=\frac{4\cdot1+3\cdot2+5\cdot3+2\cdot4+3\cdot5+3\cdot6}{20}=3.3$ (lo script, a $L=12$, dà $h$ prossimo a 3.3 su tutti i nodi); $\lambda_*=0.762$.

*Grafo casuale* ($n=80$): $\lambda_2=0.8145$, $\lambda_n=-0.4624$, $\lambda_*=0.8145$. Il disaccordo relativo $\rho(H)=\|H-\mathbf 1\bar h^\top\|_F/\|H\|_F$ per la mediazione semplice vale $0.989,\ 0.837,\ 0.386,\ 0.045,\ 0.0055$ a $L=1,5,10,20,30$.

**[Nota]** Con pesi e non linearità la dinamica è più complessa, ma l'analisi lineare isola il meccanismo descritto dalla slide 42.

### 9.3 Lezione 1: attenzione quando si aggiungono layer (slide 43)

A differenza delle CNN per classificazione, **più layer GNN non aiutano sempre**. Passo 1: analizzare il receptive field **necessario** (es. dal **diametro** del grafo; nel grafo giocattolo il diametro è 3, quindi $L=3$ copre già tutto). Passo 2: scegliere $L$ **poco più grande** del receptive field desiderato, **non inutilmente grande**. Domanda: come aumentare l'espressività con pochi layer (sez. 10)? E se servono molti layer (sez. 11)?

![oversmoothing](./fig_oversmoothing.svg)

*Figura 9 — Convergenza al valore comune; disaccordo con e senza skip; distanza minima con e senza jumping knowledge.*

---

## 10. Espressività di GNN poco profonde (slide 44–45)

**Soluzione 1: più espressività dentro ogni layer.** Trasformazione e aggregazione possono essere una rete profonda (es. un **MLP a 3 layer**) invece di un solo layer lineare:

$$
h_v^{(l+1)}=\psi\Big(h_v^{(l)},\ \sum_{u\in N(v)}\phi(h_u^{(l)})\Big),\qquad\phi,\psi\ \text{MLP}.
$$

**[Aggiunta]** Perché conta: la **media** (e il massimo) non distinguono insiemi di vicini che differiscono per molteplicità: $\{1,1,1\}$ e $\{1\}$ hanno entrambi media 1, mentre la **somma** dà 3 contro 1 (cfr. GIN, Xu et al., ICLR 2019). La media della sez. 4 perde quindi il «conteggio» dei vicini.

**Soluzione 2: layer che non passano messaggi.** Layer MLP (applicati a ogni nodo) **prima** e **dopo** i layer GNN: $h_v^{(0)}=\mathrm{MLP}_{pre}(x_v)$, $\ \hat y_v=\mathrm{MLP}_{post}(h_v^{(L)})$. I **pre-process** sono importanti quando serve codificare le feature (es. nodi che sono immagini o testo); i **post-process** quando serve ragionare sugli embedding (classificazione di grafi, knowledge graph). **[Aggiunta]** Per un compito sul grafo intero si inserisce un *readout* invariante: $z_G=\mathrm{READOUT}(\{h_v^{(L)}\})$, es. somma o media. «In pratica aggiungere questi layer funziona bene.»

---

## 11. Skip connections e jumping knowledge (slide 46–50)

### 11.1 Lezione 2 (slide 46)

Se serve molta profondità: **aggiungere skip connection**. Osservazione dall'over-smoothing: gli embedding dei layer **iniziali** distinguono talvolta meglio i nodi; si aumenta il loro peso sull'embedding finale con **scorciatoie** (He et al., CVPR 2016): prima $F(x)$, dopo $F(x)+x$. **[Aggiunta]** Il gradiente diventa $\partial(F(x)+x)/\partial x=\partial F/\partial x+I$: il termine $I$ fornisce un cammino diretto per la backprop (nota 2).

### 11.2 Perché funzionano: una miscela di modelli (slide 47)

Con $N$ skip connection si hanno **$2^N$ cammini**, ciascuno con fino a $N$ moduli (Veit et al., 2016): una miscela di GNN poco e molto profonde. **[Aggiunta]** Nel caso lineare $x_i=(I+F_i)x_{i-1}$, per $N=3$:

$$
x_3=(I+F_3)(I+F_2)(I+F_1)x_0=\sum_{S\subseteq\{1,2,3\}}\Big(\prod_{i\in S}^{\leftarrow}F_i\Big)x_0 ,
$$

otto termini (il cammino che salta tutto, 3 con un modulo, 3 con due, 1 con tre). In generale i cammini di lunghezza $k$ sono $\binom Nk$ e la lunghezza media è $N/2$: i cammini effettivi sono **corti** (per $N=10$ la lunghezza media è $5$).

### 11.3 GCN con skip connection (slide 48)

$$
h_v^{(l)}=\sigma\Big(\underbrace{\sum_{u\in N(v)}W^{(l)}\frac{h_u^{(l-1)}}{|N(v)|}}_{F(x)}+\underbrace{h_v^{(l-1)}}_{x}\Big)
$$

(richiede $d_{l-1}=d_l$). Nel modello lineare della sez. 9.2, $H\leftarrow(\tilde A'+I)H$ ha autovalori $1+\lambda_i$, dominante 2: il disaccordo decade come $\big((1+\lambda_2)/2\big)^L$ anziché $\lambda_*^L$. Sul grafo casuale: tasso $0.907$ contro $0.8145$, e $\rho=0.864,\ 0.438,\ 0.158$ a $L=10,20,30$ contro $0.386,\ 0.045,\ 0.0055$. Lo skip **rallenta** l'over-smoothing, non lo elimina da solo nel caso lineare.

### 11.4 Altre opzioni: jumping knowledge (slide 49)

Saltare direttamente all'ultimo layer (Xu et al., ICML 2018): l'ultimo layer aggrega **tutti** gli embedding dei layer precedenti:

$$
h_v^{(final)}=\mathrm{AGG}_{JK}\big(h_v^{(0)},h_v^{(1)},\dots,h_v^{(L)}\big),\qquad\mathrm{AGG}_{JK}\in\{\text{Concat},\ \text{Pooling},\ \text{LSTM}\}.
$$

**[Aggiunta]** Con la concatenazione, $\|h_u^{final}-h_v^{final}\|\ge\|x_u-x_v\|$ (la norma di un vettore concatenato è almeno quella di un blocco), quindi la distanza minima fra due nodi **non scende mai sotto quella in ingresso**. Sul grafo casuale: distanza minima della mediazione semplice $0.757\to0.388\to0.0439\to0.0034\to0.0004$ a $L=0,1,5,10,20$; con JK resta $\ge0.757$ ($1.32$ a $L=1$, $1.44$ a $L=30$).

![skip](./fig_skip_connections.svg)

*Figura 10 — Blocco residuo, i $2^3$ cammini, distribuzione delle lunghezze e jumping knowledge.*

### 11.5 Riepilogo (slide 50)

Prospettiva generale: **layer GNN** = trasformazione + aggregazione (classici: GCN, GAT); **connettività dei layer** = quanti layer, over-smoothing, skip connection.

---

## 12. Caso di studio: pose forecasting con STS-GCN (slide 51–62)

### 12.1 Il problema (slide 52)

Dato $\mathcal X_{in}=[X_1,\dots,X_T]$, $X_i\in\mathbb R^{3\times V}$ ($T$ frame di storia, $V$ giunti), si prevedono le coordinate dei giunti nei $K$ frame futuri $\mathcal X_{out}=[X_{T+1},\dots,X_{T+K}]$. Apprendimento **autosupervisionato**: evita l'ambiguità delle etichette (es. di azione) e il supervision collapse. **[Aggiunta]** La loss standard è l'errore medio per giunto (MPJPE): $\mathcal L=\frac1{KV}\sum_{k=1}^K\sum_{v=1}^V\|\hat x_{v,T+k}-x_{v,T+k}\|_2$. **[Nota]** le slide non la scrivono né danno l'unità dei numeri di slide 64 (millimetri nella convenzione Human3.6M); nel protocollo standard a 25 Hz 400 ms $\equiv10$ frame e 1000 ms $\equiv25$ frame (coerente con le matrici $10\times10$ di slide 62).

### 12.2 Ricerca recente (slide 53)

Relazioni **temporali** codificate con CNN (Cao et al., ECCV'20), LSTM (Yuan et al., ICCV'19), GRU (Adeli et al., RAL'20; Yuan et al., ECCV'20), Transformer (Cai et al., ECCV'20); relazioni fra **giunti** con MLP o GCN (adiacenza = albero cinematico; Mao et al., ECCV'20); decodifica corrispondente o con una CNN. Conclusione della slide: **quadri separati per tempo e spazio**.

### 12.3 L'encoder-decoder proposto (slide 54)

**Encoder solo-GCN**: ogni giunto a ogni istante osservato è un **nodo** del grafo, e gli archi codificano la cinematica del corpo (e il tempo). **Decoder TCN** (Temporal Convolutional Network, $\times4$): convoluzioni $1\times1$, per ogni giunto e canale, che portano da $T$ frame osservati a $K$ futuri. **[Aggiunta]** Formalizzazione coerente con la slide: trattando il tempo come canali, per ogni $(v,c)$ si applica $y_{v,k,c}=\sum_{t=1}^{T}U_{kt}\,h_{v,t,c}+b_k$ con $U\in\mathbb R^{K\times T}$ (la condivisione dei pesi fra giunti e canali è un'ipotesi, le slide non la precisano).

![pipeline](./fig_sts_pipeline.svg)

*Figura 11 — Pipeline e forme dei tensori.*

### 12.4 Il framework GCN spazio-temporale (slide 55)

Grafo $\mathcal G=(\mathcal V,\mathcal E)$ con nodi $x_{vt}\in\mathbb R^3$, $v=1..V$, $t=1..T$ ($VT$ nodi), archi per le relazioni spazio-temporali e matrice di adiacenza $A^{st}\in\mathbb R^{VT\times VT}$ (nodo $(v,t)\mapsto$ indice $vT+t$). Layer $l$:

$$
\mathcal H^{(l+1)}=\sigma\big(A^{st\text{-}(l)}\,\mathcal H^{(l)}\,W^{(l)}\big),\quad W^{(l)}\in\mathbb R^{C^{(l)}\times C^{(l+1)}},\quad C^{(1)}=3,\ \ \mathcal H^{(1)}=\mathcal X_{in}.
$$

**[Nota]** (i) $W$ agisce a **destra** (il $W^\top$ della sez. 5 qui è già trasposto: $W_{\rm slide}=W_l^\top$); (ii) la slide scrive gli archi come $(x_{vt},x_{vt})$: va letto $(x_{vt},x_{wk})$; (iii) l'adiacenza è diversa **per layer**. Se $A^{st}$ è interamente appresa, costa $(VT)^2$ parametri per layer.

### 12.5 STS-GCN: fattorizzare spazio e tempo (slide 56–57)

Si vuole **strozzare** il cross-talk spazio-tempo (cfr. MobileNet, Inception, Xception, che fattorizzano la convoluzione): $\ A^{st}=A^sA^t$, con $A^s$ per le relazioni fra giunti **a un dato frame**, $A^t$ per le relazioni temporali **di un dato giunto**:

$$
\mathcal H^{(l+1)}=\sigma\big(A^{s\text{-}(l)}A^{t\text{-}(l)}\mathcal H^{(l)}W^{(l)}\big).
$$

**Formulazione di Einstein (slide 57).** Con $v,w=1..V$ giunti, $m,k=1..T$ tempo:

$$
A^{st}\mathcal H=\sum_{vm}A^{st}_{wkvm}\mathcal H_{vmc},\qquad
A^s(A^t\mathcal H)=\sum_vA^s_{wkv}\Big(\sum_mA^t_{kvm}\mathcal H_{vmc}\Big)=\sum_vA^s_{wkv}\,\mathcal H^t_{kvc}.
$$

**[Aggiunta] Significato esatto di «$A^{st}=A^sA^t$».** $A^t$ è un tensore $T\times V\times T$ (una matrice $T\times T$ per **ogni giunto**) e $A^s$ un tensore $V\times T\times V$ (una matrice $V\times V$ per **ogni frame**). Come matrici $VT\times VT$ sono due operatori **diagonali a blocchi**: $\mathcal T_{(vk),(v'm)}=\delta_{vv'}A^t_{kvm}$ (blocchi $T\times T$ sui giunti) e $\mathcal S_{(wk),(vk')}=\delta_{kk'}A^s_{wkv}$ (blocchi $V\times V$ sui frame). Il loro prodotto ha elementi

$$
(\mathcal S\mathcal T)_{(wk),(vm)}=\sum_{v',k'}\mathcal S_{(wk),(v'k')}\mathcal T_{(v'k'),(vm)}=\sum_{v'}A^s_{wkv'}\,\delta_{v'v}\,A^t_{kvm}=A^s_{wkv}\,A^t_{kvm}.
$$

Un passo va da $(v,m)$ a $(v,k)$ lungo il **tempo** (stesso giunto) e poi da $(v,k)$ a $(w,k)$ nello **spazio** (stesso frame). Con $A^s,A^t$ pieni lo scambio fra *qualsiasi* coppia di nodi spazio-temporali avviene **già in un layer**, ma con un'adiacenza vincolata. **Parametri per layer:** $TV^2+VT^2$ contro $(VT)^2$, riduzione $VT/(V+T)$. Con $V=22$, $T=10$: $4840+2200=7040$ contro $48\,400$ (**6.875 volte**). Verifica numerica (dimensioni reali, $V=22,T=10,C=3$): $\max|A^s(A^t\mathcal H)-A^{st}\mathcal H|=2.1\cdot10^{-14}$ e $\mathcal S\mathcal T=A^{st}$ esattamente.

![fatt](./fig_sts_factorization.svg)

*Figura 12 — Passo tempo-poi-spazio, parametri per layer e numeri di slide 64.*

### 12.6 Apprendere $A^s$ e $A^t$: con segno e orientate (slide 57)

Prima: $A^s$ dall'albero cinematico (Yan et al., AAAI'18) o interamente connessa (Mao et al., ECCV'20). Qui: GCN **con segno** (*signed*) e **orientate** (*directed*): $A^s_{wkv}\ne A^s_{vkw}$ e le voci possono essere negative (le figure di slide 61–62 hanno scale di colore da $-4$ a $+4$ e da $-2$ a $+2$). **[Aggiunta]** Conseguenza: non sono più operatori di media, la sez. 9 (matrici stocastiche) non si applica, e si possono realizzare operatori di **derivata**: con la riga $(\dots,-1,+1)$ si ottiene la velocità $x_k-x_{k-1}$; una $A^t$ normalizzata per riga e non negativa può solo mediare. Sulla traiettoria $x_t=0.5\,t$ l'operatore con segno dà la costante $0.5$ (la velocità), la media restituisce $0.5,1,1.5,\dots$ (cioè $x_t$ stesso).

### 12.7 Relazione con l'attenzione (slide 57, 62)

L'espressione $A^s(A^t\mathcal H)$ mostra che $A^t_{kvm}$ pesa i frame $m$ per ogni giunto $v$, come un'attenzione sul tempo. Per Mao et al. (ECCV'20), **grafo spaziale + attenzione temporale**, e c'è somiglianza con GAT:

$$
\sum_m\Big(\sum_cQ^t_{kvc}K^t_{vcm}\Big)V_{vmc}=\sum_mA^{QK\text{-}t}_{kvm}V_{vmc}.
$$

Differenza: $A^{QK\text{-}t}$ **dipende dall'ingresso** (query–key) e va normalizzata con softmax (**[Nota]** la slide omette softmax e scala $1/\sqrt d$), mentre $A^t_{kvm}$ di STS-GCN è **appresa e fissa**: stessa matrice per ogni sequenza, nessuna proiezione $Q,K$ in più. Nello script: le righe dell'attenzione sommano a 1 e cambiano con l'ingresso, quelle di un $A^t$ appreso non sommano a 1.

![learned](./fig_sts_learned.svg)

*Figura 13 — Operatore con segno contro media; attenzione dipendente dall'ingresso contro $A^t$ fissa.*

### 12.8 Benchmark (slide 58)

**Human3.6M** (Ionescu et al., TPAMI 2014): 3.6M frame, 7 attori, 15 azioni. **AMASS** (Mahmood et al., ICCV 2019): collezione di 18 dataset di mocap esistenti, $>300$ persone. **3DPW** (von Marcard et al., ECCV 2018): 51k frame, 60 video, telecamera di un telefono in movimento.

### 12.9 Valutazione (slide 59)

**Human3.6M**, media (errore a 400 ms / 1000 ms): DCT-RNN-GCN $58.3\,/\,112.1$; MSR-GCN $62.9\,/\,114.1$; STS-GCN $65.8\,/\,117.0$. **[Aggiunta]** Gap relativo di STS-GCN: contro DCT-RNN-GCN $+12.9\%$ a 400 ms e $+4.4\%$ a 1000 ms; contro MSR-GCN $+4.6\%$ e $+2.5\%$: il divario **si riduce** con l'orizzonte, da cui «prestazioni confrontabili con lo stato dell'arte a lungo termine».

**Parametri.** DCT-RNN-GCN $3.4$M; *Distinct* $G^s,G^t$ $59.8$k; *Full* $G^{st}$ $222.9$k; *Separable shared* $36.4$k; *Separable (proposed)* $57.5$k: **solo l'1.7% dei parametri** del SoA ($57.5/3400=1.69\%$).

**[Aggiunta] Ricostruzione della tabella.** Con $V=22$ (matrici $22\times22$ di slide 61), $T=10$ (matrici $10\times10$ di slide 62) e 4 layer (slide 54), il «resto» (pesi $W$, decoder TCN, ecc.) è $57\,500-4\cdot7040=29\,340$. Allora:

| Variante | Calcolo | Risultato | Slide |
|---|---|---|---|
| Full $G^{st}$ | $29\,340+4\cdot48\,400$ | $222\,940$ | $222.9$k |
| Separable shared | $29\,340+7040$ | $36\,380$ | $36.4$k |
| Separable (proposed) | $29\,340+4\cdot7040$ | $57\,500$ | $57.5$k |

Il pieno concorda alla quarta cifra, e «shared» corrisponde ad $A^s,A^t$ **condivise fra i 4 layer**. **[Nota]** Per *Distinct* ($+2.3$k) le slide non danno dettagli e il valore non è ricostruibile con questi dati.

![risultati](./fig_sts_results.svg)

*Figura 14 — Errore a 400/1000 ms e parametri (dati di slide 64).*

### 12.10 Cosa impara STS-GCN (slide 60–62)

Slide 60: previsione qualitativa («Walking») con predizione e *ground truth* affiancate. Slide 61: matrici spaziali $A^s$ ($22\times22$) a layer 1 e 4, ai tempi 1 e 10. **Lettura qualitativa dalle figure [Nota]**: al layer 1 e tempo 10 la matrice è dominata dalla **diagonale** (self-loop e vicini cinematici), al tempo 1 è più sparsa e a lungo raggio; al layer 4 le due matrici sono simili. Slide 62: matrici temporali $A^t$ ($10\times10$) per sei giunti (testa, spalla destra, mano destra, ginocchio sinistro, piede destro, anca sinistra), layer 1 e 4: ogni giunto ha la propria matrice, con voci di **entrambi i segni** e non simmetriche, a conferma di ciò che la sez. 12.6 prevede.

---

## 13. Chiusura (slide 63–64)

### 13.1 Messaggi finali

- Dati su **grafo** (scheletri, folle, reti): niente ordine dei nodi $\Rightarrow$ somma/media sui vicini con pesi **condivisi**, equivarianti alle permutazioni.
- GCN: $H'=\sigma(\tilde A'HW^\top)$. GAT: pesi $\alpha_{vu}$ **appresi**, ma statici con lo strato lineare di slide 33 (GATv2 li rende dinamici).
- **Profondità**: scegliere $L$ dal diametro; l'over-smoothing è una convergenza a $\pi^\top X$ con velocità $\lambda_*^L$; rimedi: MLP pre/post, aggregazioni profonde, **skip/JK**.
- **STS-GCN**: un grafo spazio-temporale, $A^{st}=A^sA^t$ con segno e direzione, **1.7% dei parametri** per prestazioni confrontabili a lungo termine.

### 13.2 Formule chiave

$$
\begin{aligned}
&h_v^{(l+1)}=\sigma\Big(W_l\!\sum_{u\in N(v)}\tfrac{h_u^{(l)}}{|N(v)|}+B_lh_v^{(l)}\Big),\qquad H^{(l+1)}=\sigma(\tilde AHW^\top+HB^\top),\ \ \tilde A=D^{-1}A\\
&\text{GCN: }H^{(l+1)}=\sigma(\tilde A'HW^\top),\ \tilde A'=D'^{-1}(A+I);\quad\hat A=D'^{-1/2}(A+I)D'^{-1/2}\\
&\text{GAT: }\alpha_{vu}=\mathrm{softmax}_{u\in N(v)}(e_{vu}),\ \ h_v=\sigma\Big(\sum_u\alpha_{vu}Wh_u\Big)\\
&\text{skip: }F(x)+x\,;\quad 2^N\ \text{cammini};\qquad\text{JK: }\mathrm{AGG}(h^{(0)},\dots,h^{(L)})\\
&\text{STS-GCN: }\mathcal H^{(l+1)}=\sigma(A^sA^t\mathcal H W),\ \ A^{st}_{(wk),(vm)}=A^s_{wkv}A^t_{kvm}
\end{aligned}
$$

### 13.3 Quando usare cosa

| Situazione | Scelta | Motivo |
|---|---|---|
| grafo omogeneo, relazioni uniformi | GCN | economica, $dd'$ parametri |
| vicini di importanza diversa | GAT / GATv2 | pesi appresi |
| serve il conteggio dei vicini | somma + MLP | la media non distingue molteplicità |
| grafo piccolo/diametro basso, molti layer | skip + JK | evita over-smoothing |
| sequenze di pose, pochi parametri | STS-GCN | adiacenza fattorizzata con segno |

![mappa](./fig_landscape_gnn.svg)

*Figura 15 — Mappa dei modelli.*

### 13.4 Collegamenti con le note precedenti

- **Nota 1** (softmax, cross-entropy, backprop): la loss supervisionata è la stessa; la backprop del layer GCN usa il caso matriciale di nota 1, sez. 9.7. La convoluzione come somma pesata dei vicini (slide 15) è la CNN della nota 1.
- **Nota 2** (training): BatchNorm, Dropout, residual e inizializzazione sono i moduli del «layer pratico» della sez. 8; lo skip è la stessa idea dei ResNet.
- **Nota 3** (sequenze) e **nota 4** (attention): i modelli per le traiettorie (LSTM, Transformer) sono quelli delle slide 4–5; GAT è attenzione mascherata dall'adiacenza e $A^{QK\text{-}t}$ è l'attenzione temporale.
- **Nota 6** (SSL): il forecasting autoregressivo è **autosupervisionato** e aggira il supervision collapse.
- **Nota 7** (geometria iperbolica): le gerarchie (alberi) sono grafi; qui l'albero di computazione cresce come $\sum_k(A^k\mathbf 1)_v$, in modo simile all'espansione esponenziale discussa in nota 7, sez. 1.

### 13.5 Come si collega tutto

```
Dati senza griglia (scheletri, folle) ──► grafo G=(V,A,X), nessun ordine ──► equivarianza alle permutazioni
        │
        ▼
Aggregazione dei vicini (media/somma, pesi condivisi) ── grafo di computazione, receptive field = palla di raggio L
   ├─ GCN:  H' = σ(Ã' H Wᵀ)                       (pesi fissi)
   ├─ GAT:  α_vu = softmax(e_vu)                   (pesi appresi; statici o dinamici)
   └─ layer pratico: Linear→BN→Dropout→Act→Att→Agg
        │
        ▼
Profondità: L dal diametro ── over-smoothing (→ πᵀX, tasso λ*^L) ── rimedi: MLP pre/post, skip, JK
        │
        ▼
Pose forecasting: grafo (giunto,tempo), A^st = A^s A^t (segno, direzione) ──► encoder GCN + decoder TCN
```

### 13.6 Esercizi (con soluzione)

1. **Albero di computazione.** Quanti nodi ha l'albero di $C$ con $L=2$? *Sol.*: $(A\mathbf1)_C=4$, $(A^2\mathbf1)_C=d_A+d_B+d_E+d_F=3+2+2+2=9$: $1+4+9=14$.
2. **Aggregazione per media.** Con $x=(1,\dots,6)$, $W=B=1$, calcola $h_C$. *Sol.*: $\frac{1+2+5+6}4+3=6.5$.
3. **Pesi di $\tilde A'$ e $\hat A$.** Per $A$ nel grafo giocattolo, pesi su $B$? *Sol.*: $\tilde A'_{AB}=1/(d_A+1)=\frac14$; $\hat A_{AB}=1/\sqrt{(d_A+1)(d_B+1)}=1/\sqrt{12}=0.2887$.
4. **Attenzione.** $e=(1,2,0)$: $\alpha$? *Sol.*: $(e,e^2,1)/(e+e^2+1)=(0.2447,0.6652,0.0900)$.
5. **Limite dell'over-smoothing.** A quale valore convergono i nodi con $x=(1,\dots,6)$? *Sol.*: $\pi=d'/20=(0.2,0.15,0.25,0.1,0.15,0.15)$, $\pi^\top x=66/20=3.3$.
6. **Cammini residui.** $N=4$: quanti cammini e di che lunghezze? *Sol.*: $2^4=16$; $1,4,6,4,1$ cammini di lunghezza $0,\dots,4$; media $2$.
7. **Parametri STS.** $V=22$, $T=10$: $A^{st}$ contro $A^sA^t$ per layer, e per 4 layer il risparmio? *Sol.*: $48\,400$ contro $4840+2200=7040$; risparmio $4(48\,400-7040)=165\,440\approx222.9\text{k}-57.5\text{k}$.
8. **Gap a lungo termine.** Errore relativo di STS-GCN rispetto a DCT-RNN-GCN a 1000 ms? *Sol.*: $117.0/112.1-1=4.4\%$ (a 400 ms $65.8/58.3-1=12.9\%$).
9. **Receptive field.** Catena di 10 nodi, $L=3$: nodi nel receptive field del 5° nodo? *Sol.*: da 2 a 8: 7 nodi.
10. **Conteggio.** Perché media e massimo non distinguono $\{1,1,1\}$ da $\{1\}$, e la somma sì? *Sol.*: medie $1$ e $1$, massimi $1$ e $1$; somme $3$ e $1$.

### 13.7 File generati

- `nota8_graph_neural_networks.md` — questa nota.
- `genera_figure_gnn.py` — script con **tutto** il codice delle figure (15 SVG): libreria numerica (grafo giocattolo, layer di media, GCN, GAT/GATv2, receptive field, over-smoothing, skip/JK, STS-GCN con $A^s,A^t$, controllo del gradiente) e figure calcolate con quella. Eseguendolo si riscrivono gli `.svg` nella stessa cartella e si stampano i numeri citati nella nota. Richiede solo `numpy` e `matplotlib`; formule in sintassi LaTeX con font Computer Modern.
- `fig_*.svg` — le figure referenziate: `fig_autoregressive`, `fig_trajectory_results`, `fig_cnn_to_gnn`, `fig_computation_graph`, `fig_gcn_matrix`, `fig_gat`, `fig_gnn_layer`, `fig_receptive_field`, `fig_oversmoothing`, `fig_skip_connections`, `fig_sts_pipeline`, `fig_sts_factorization`, `fig_sts_learned`, `fig_sts_results`, `fig_landscape_gnn`.
